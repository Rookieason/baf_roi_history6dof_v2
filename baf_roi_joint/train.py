"""Train original BAF, capacity-matched HMD residual, and joint residual on identical origins."""
from collections import Counter,defaultdict
from pathlib import Path
import json
import time
import numpy as np
import torch
from torch.utils.data import DataLoader
from baf_roi.runtime import Predictor
from baf_roi.train import train as train_baseline,seed_everything
from baf_roi.pose import quaternion_error_deg
from baf_roi_heatmap.losses import task_loss
from baf_roi_heatmap.training_utils import CheckpointSelection
from roi_experiments.evaluation import roi_counts,summarize
from .common import output_path,write_json,write_csv,sha256
from .model import JointInternalResidual
from .data import JointDataset,freeze


def forward(model,batch,device):
    inputs={k:v.to(device) for k,v in batch['inputs'].items()}
    return model(inputs,batch['history'].to(device))


def dispatch(model,prediction,batch):
    p=prediction['p'].detach().cpu().numpy().astype(float)
    q=prediction['q'].detach().cpu().numpy().astype(float)
    fallback=np.full(len(p),model.is_zero_residual())
    if model.modality=='joint':fallback|=~batch['inputs']['joint_available'].numpy()
    return (np.where(fallback[:,None,None],batch['base_p'].numpy(),p),
            np.where(fallback[:,None,None],batch['base_q'].numpy(),q))


@torch.inference_mode()
def evaluate(model,dataset,device,batch_size=32,variant=None,permutation=None):
    if model is not None:model.eval()
    rows=[];hs=dataset.manifest['horizons_ms']
    for batch in DataLoader(dataset,batch_size=batch_size,shuffle=False):
        if model is None:p,q=batch['base_p'].numpy(),batch['base_q'].numpy()
        else:
            if permutation is not None:
                donor=[dataset[int(permutation[i])] for i in range(len(rows)//len(hs),len(rows)//len(hs)+len(batch['history']))]
                batch['inputs']['joint_features']=torch.stack([torch.as_tensor(x['inputs']['joint_features']) for x in donor])
                batch['inputs']['joint_mask']=torch.stack([torch.as_tensor(x['inputs']['joint_mask']) for x in donor])
            p,q=dispatch(model,forward(model,batch,device),batch)
        pred=dataset.scene.mask(p,q);truth=batch['supervision']['target_mask'].numpy().astype(bool)
        tp,fp,fn,tn=roi_counts(pred,truth)
        distance=np.linalg.norm(p-batch['supervision']['target_p'].numpy(),axis=-1)
        rotation=quaternion_error_deg(q,batch['supervision']['target_q'].numpy())
        changed=(pred!=dataset.scene.mask(batch['base_p'].numpy(),batch['base_q'].numpy())).any(-1)
        for i in range(len(p)):
            for j,h in enumerate(hs):
                union=int(tp[i,j]+fp[i,j]+fn[i,j])
                rows.append(dict(method=variant or ('baf' if model is None else model.modality),
                    participant_id=batch['participant_id'][i],session=batch['session'][i],event_id=batch['event_id'][i],
                    record_index=int(batch['record_index'][i]),origin_index=int(batch['origin_index'][i]),horizon_ms=h,
                    tp=int(tp[i,j]),fp=int(fp[i,j]),fn=int(fn[i,j]),tn=int(tn[i,j]),
                    iou=float(tp[i,j]/union) if union else 1.,translation_error_m=float(distance[i,j]),
                    rotation_error_deg=float(rotation[i,j]),mask_changed_vs_baf=int(changed[i,j])))
    return rows


def score(rows):
    records=defaultdict(list)
    for r in rows:records[r['session']].append(r['iou'])
    return float(np.mean([np.mean(x) for x in records.values()]))


def train_arm(out,baseline,training,validation,modality,epochs,batch_size,device):
    folder=out/'models'/modality;folder.mkdir(parents=True,exist_ok=True)
    seed_everything(42)
    model=JointInternalResidual(baseline,len(training.manifest['selected_joints']),modality).to(device)
    selected_path=folder/'residual.pt'
    completion=folder/'complete.json'
    if completion.exists():
        state=torch.load(selected_path,map_location='cpu',weights_only=True)
        if state['dataset_id']!=training.manifest['dataset_id']:raise ValueError('Checkpoint cohort differs.')
        model.residual.load_state_dict(state['residual']);return model
    optimizer=torch.optim.AdamW(model.residual.parameters(),lr=1e-3,weight_decay=1e-4)
    selection=CheckpointSelection(folder,'residual.pt');history=[];start=0
    if (folder/'resume.pt').exists():
        state=torch.load(folder/'resume.pt',map_location='cpu',weights_only=True)
        if state['dataset_id']!=training.manifest['dataset_id']:raise ValueError('Resume cohort differs.')
        model.residual.load_state_dict(state['residual']);optimizer.load_state_dict(state['optimizer'])
        history=state['history'];start=state['epoch']+1
        for k,v in state['selection'].items():setattr(selection,k,v)
    count=Counter(training.records[ri]['session'] for ri,oi in training.index)
    weights=torch.tensor([len(training)/(len(count)*count[r['session']]) for r in training.records])
    for epoch in range(start,epochs+1):
        loss_value=None;began=time.monotonic()
        if epoch:
            model.train();total=0.;n=0
            seed_everything(42+epoch)
            loader=DataLoader(training,batch_size=batch_size,shuffle=True,generator=torch.Generator().manual_seed(42+epoch))
            for batch in loader:
                optimizer.zero_grad(set_to_none=True)
                pred=forward(model,batch,device)
                target={k:v.to(device) for k,v in batch['supervision'].items()}
                loss=task_loss(pred,target,training.scene,objective='roi_iou',sample_weight=weights[batch['record_index']])
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite joint residual loss.')
                loss.backward();torch.nn.utils.clip_grad_norm_(model.residual.parameters(),5.,error_if_nonfinite=True)
                optimizer.step();total+=float(loss.detach())*len(batch['history']);n+=len(batch['history'])
            loss_value=total/n
        value=score(evaluate(model,validation,device,batch_size))
        history.append(dict(epoch=epoch,train_loss=loss_value,validation_recording_macro_iou=value,
                            elapsed_s=time.monotonic()-began))
        bundle=dict(format='baf_joint_internal_residual_v1',modality=modality,residual=model.residual.state_dict(),
            dataset_id=training.manifest['dataset_id'],baseline_sha256=training.manifest['baseline_sha256'],
            feature_names=training.manifest['feature_names'],selected_joints=training.manifest['selected_joints'],
            normalizer=training.manifest['normalizer'],horizons_ms=training.manifest['horizons_ms'],
            selected_epoch=epoch,validation_recording_macro_iou=value,
            objective='roi_iou',seed=42,selection='validation only; epoch zero eligible',
            cohort=training.manifest['cohort'],fusion_site='original BAF expert latent before original pose heads')
        status=selection.update(bundle)
        write_json(folder/'training.json',dict(history=history,epochs=epochs,batch_size=batch_size,**status))
        torch.save(dict(dataset_id=training.manifest['dataset_id'],epoch=epoch,residual=model.residual.state_dict(),
                        optimizer=optimizer.state_dict(),history=history,
                        selection={k:getattr(selection,k) for k in ('best','best_trained','selected_epoch','best_trained_epoch','baseline')}),folder/'resume.pt')
        print(f'{modality} epoch={epoch}/{epochs} loss={loss_value} valIoU={value:.6f} seconds={time.monotonic()-began:.1f}',flush=True)
    state=torch.load(selected_path,map_location='cpu',weights_only=True)
    model.residual.load_state_dict(state['residual'])
    write_json(completion,dict(dataset_id=training.manifest['dataset_id'],**status))
    return model.eval()


def summary_tables(rows):
    result=[]
    for method in sorted({r['method'] for r in rows}):
        values=[r for r in rows if r['method']==method]
        for h in [None,*sorted({r['horizon_ms'] for r in values})]:
            part=[r for r in values if h is None or r['horizon_ms']==h]
            sessions=defaultdict(list);people=defaultdict(list)
            for r in part:sessions[r['session']].append(r)
            for session,rs in sessions.items():people[rs[0]['participant_id']].append(np.mean([r['iou'] for r in rs]))
            result.append(dict(method=method,horizon_ms='all' if h is None else h,**summarize(part),
                recording_macro_iou=float(np.mean([np.mean([r['iou'] for r in rs]) for rs in sessions.values()])),
                participant_macro_iou=float(np.mean([np.mean(v) for v in people.values()])),
                mask_changed_fraction=float(np.mean([r['mask_changed_vs_baf'] for r in part])),
                participants=len(people),recordings=len(sessions),
                unique_origins=len({(r['record_index'],r['origin_index']) for r in part}),
                events=len({r['event_id'] for r in part})))
    return result


def paired_tables(rows):
    maps={}
    for row in rows:maps.setdefault(row['method'],{})[(row['session'],row['origin_index'],row['record_index'],row['horizon_ms'])]=row
    result=[]
    for candidate,reference in [('joint','baf'),('joint','hmd'),('joint','joint_shuffled')]:
        if set(maps[candidate])!=set(maps[reference]):raise ValueError('Mismatched paired cohort.')
        sessions=defaultdict(list);owners={}
        for k,row in maps[candidate].items():
            sessions[row['session']].append(row['iou']-maps[reference][k]['iou'])
            owners[row['session']]=row['participant_id']
        people=defaultdict(list)
        for session,values in sessions.items():people[owners[session]].append(np.mean(values))
        vals=np.array([np.mean(v) for v in people.values()])
        rng=np.random.default_rng(42);boot=rng.choice(vals,size=(2000,len(vals)),replace=True).mean(1)
        result.append(dict(candidate=candidate,reference=reference,participants=len(vals),
            participant_mean_delta_iou=float(vals.mean()),participants_improved=int((vals>1e-12).sum()),
            participant_bootstrap_low=float(np.percentile(boot,2.5)),participant_bootstrap_high=float(np.percentile(boot,97.5))))
    return result


def run(output,device='cpu',baseline_epochs=None,residual_epochs=20,batch_size=32):
    out=output_path(output);manifest=json.loads((out/'dataset/manifest.json').read_text())
    base_dir=out/'models/baf';base_path=base_dir/'baf_roi.pt'
    write_json(out/'progress.json',dict(stage='baseline_training',device=device,baseline_epochs_override=baseline_epochs))
    if not base_path.exists():train_baseline(manifest['baf_cache'],base_dir,device,epochs_override=baseline_epochs)
    baseline=Predictor.load(base_path,device)
    if baseline.bundle['cache_id']!=json.loads((Path(manifest['baf_cache'])/'manifest.json').read_text())['cache_id']:
        raise ValueError('BAF checkpoint was trained on a different cohort.')
    if not (out/'dataset/frozen_manifest.json').exists():freeze(out,baseline,device)
    training,validation=JointDataset(out,'train'),JointDataset(out,'valid')
    if training.manifest['baseline_sha256']!=sha256(base_path):raise ValueError('Baseline changed after freezing.')
    arms={}
    for arm in ('hmd','joint'):
        write_json(out/'progress.json',dict(stage='residual_training',arm=arm,device=device))
        arms[arm]=train_arm(out,baseline,training,validation,arm,residual_epochs,batch_size,device)
    # The test split is opened only after both checkpoints are frozen on validation.
    test=JointDataset(out,'test');rows=evaluate(None,test,device,batch_size,'baf')
    for arm,model in arms.items():rows+=evaluate(model,test,device,batch_size,arm)
    # Permute whole observed joint histories within the same original recording.
    permutation=np.arange(len(test));groups=defaultdict(list)
    for i,(ri,oi) in enumerate(test.index):groups[test.records[ri]['session']].append(i)
    rng=np.random.default_rng(99)
    for ids in groups.values():
        shuffled=np.array(ids);rng.shuffle(shuffled)
        permutation[ids]=shuffled
    rows+=evaluate(arms['joint'],test,device,batch_size,'joint_shuffled',permutation)
    report=out/'evaluation';write_csv(report/'per_origin.csv',rows)
    write_csv(report/'summary.csv',summary_tables(rows));write_csv(report/'paired.csv',paired_tables(rows))
    write_json(report/'report.json',dict(dataset_id=manifest['dataset_id'],baseline_sha256=sha256(base_path),
        methods=['baf','hmd','joint','joint_shuffled'],horizons_ms=manifest['horizons_ms'],
        code_sha256={str(p.relative_to(Path(__file__).parents[1])):sha256(p) for p in Path(__file__).parent.glob('*.py')},
        test_used_for_selection=False,cohort=manifest['cohort'],scene=manifest['scene'],device=device,
        baseline_epochs_override=baseline_epochs,residual_epochs=residual_epochs,
        warning='Conditional joint-ground-truth ROI proxy experiment, not CSI improvement or unconditional deployment evidence.'))
    from .plot import plot
    plot(out)
    write_json(out/'progress.json',dict(stage='complete',device=device,dataset_id=manifest['dataset_id']))
    print(json.dumps({'stage':'complete','summary':str(report/'summary.csv')}),flush=True)
