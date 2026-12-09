"""Export fixed-checkpoint predicted/true 6DoF alongside the existing pose errors."""
from collections import defaultdict
import csv
import json
import numpy as np
import torch
from torch.utils.data import DataLoader
from baf_roi.runtime import Predictor
from baf_roi.pose import quat_to_ypr,quaternion_error_deg
from .common import output_path,write_csv,write_json,sha256
from .data import JointDataset
from .model import JointInternalResidual
from .train import forward,dispatch


def pose_columns(prefix,p,q):
    angles=quat_to_ypr(q)
    return {**{f'{prefix}_{axis}_m':float(v) for axis,v in zip(('x','y','z'),p)},
            **{f'{prefix}_{axis}_deg':float(v) for axis,v in zip(('yaw','pitch','roll'),angles)},
            **{f'{prefix}_{axis}':float(v) for axis,v in zip(('qw','qx','qy','qz'),q)}}


@torch.inference_mode()
def export(output,device='cpu',batch_size=32):
    out=output_path(output);dataset=JointDataset(out,'test');hs=dataset.manifest['horizons_ms']
    baseline_path=out/'models/baf/baf_roi.pt'
    digest=sha256(baseline_path)
    if digest!=dataset.manifest['baseline_sha256']:raise ValueError('Frozen BAF checkpoint changed.')
    baseline=Predictor.load(baseline_path,device)
    models={'baf':None};checkpoints={}
    for arm in ('hmd','joint'):
        path=out/'models'/arm/'residual.pt'
        state=torch.load(path,map_location='cpu',weights_only=True)
        if state['dataset_id']!=dataset.manifest['dataset_id'] or state['baseline_sha256']!=digest or state['horizons_ms']!=hs:
            raise ValueError('Pose export checkpoint/prepared dataset mismatch.')
        model=JointInternalResidual(baseline,len(dataset.manifest['selected_joints']),arm).to(device)
        model.residual.load_state_dict(state['residual']);models[arm]=model.eval()
        checkpoints[arm]={'selected_epoch':state['selected_epoch'],'sha256':sha256(path)}
    references={}
    for r in csv.DictReader((out/'evaluation/per_origin.csv').open()):
        if r['method'] in models:
            references[r['method'],int(r['record_index']),int(r['origin_index']),int(r['horizon_ms'])]=r
    rows=[];maximum_error_difference=0.
    for method,model in models.items():
        for batch in DataLoader(dataset,batch_size=batch_size,shuffle=False):
            if model is None:p,q=batch['base_p'].numpy(),batch['base_q'].numpy()
            else:p,q=dispatch(model,forward(model,batch,device),batch)
            tp=batch['supervision']['target_p'].numpy();tq=batch['supervision']['target_q'].numpy()
            position=np.linalg.norm(p-tp,axis=-1);rotation=quaternion_error_deg(q,tq)
            for i in range(len(p)):
                ri,oi=int(batch['record_index'][i]),int(batch['origin_index'][i])
                record=dataset.records[ri]
                origin_ns=int(record['epoch_start_timecode_ns'])+oi*40_000_000
                for j,h in enumerate(hs):
                    ref=references[method,ri,oi,int(h)]
                    maximum_error_difference=max(maximum_error_difference,
                        abs(float(position[i,j])-float(ref['translation_error_m'])),
                        abs(float(rotation[i,j])-float(ref['rotation_error_deg'])))
                    rows.append(dict(method=method,participant_id=batch['participant_id'][i],session=batch['session'][i],
                        event_id=batch['event_id'][i],clip_key=record['key'],origin_index=oi,
                        origin_timecode_ns=origin_ns,target_timecode_ns=origin_ns+int(h)*1_000_000,horizon_ms=int(h),
                        **pose_columns('pred',p[i,j],q[i,j]),**pose_columns('gt',tp[i,j],tq[i,j]),
                        position_error_mm=float(position[i,j]*1000),rotation_error_deg=float(rotation[i,j])))
        print(f'Exported fixed {method} pose predictions',flush=True)
    if len(rows)!=len(references) or maximum_error_difference>1e-7:
        raise ValueError(f'Pose export does not reproduce fixed evaluation: max error difference {maximum_error_difference}')
    dest=out/'evaluation';write_csv(dest/'pose_predictions.csv',rows)
    metrics=[]
    for r in csv.DictReader((dest/'summary.csv').open()):
        metrics.append(dict(method=r['method'],horizon_ms=r['horizon_ms'],origins=int(r['unique_origins']),
            position_mean_mm=float(r['translation_mean_m'])*1000,position_p95_mm=float(r['translation_p95_m'])*1000,
            rotation_mean_deg=float(r['rotation_mean_deg']),rotation_p95_deg=float(r['rotation_p95_deg']),
            position_within_20mm_fraction=float(r['translation_accuracy_at_0_02m']),
            rotation_within_5deg_fraction=float(r['rotation_accuracy_at_5deg'])))
    write_csv(dest/'pose_metrics.csv',metrics)
    write_json(dest/'pose_export.json',dict(dataset_id=dataset.manifest['dataset_id'],horizons_ms=hs,
        methods=list(models),rows=len(rows),origins_per_horizon=len(dataset),checkpoints=checkpoints,
        baseline_sha256=digest,export_code_sha256=sha256(__file__),
        pose_predictions_sha256=sha256(dest/'pose_predictions.csv'),pose_metrics_sha256=sha256(dest/'pose_metrics.csv'),
        maximum_difference_from_existing_error_metrics=maximum_error_difference,
        position_metric='Euclidean XYZ distance; millimetres in error columns, metres in coordinate columns',
        rotation_metric='SO(3) quaternion geodesic angle in degrees; not mean Euler-axis error',
        coordinate_frame='Clip-relative canonical world: metres, +X forward, +Z up; fixed initial yaw/translation alignment',
        orientation='WXYZ quaternion; yaw/pitch/roll use Rz(yaw) Ry(-pitch) Rx(roll)',
        gt_precision='Same float32 label tensors as the fixed evaluator; source precision remains preserved in dataset arrays',
        checkpoint_selection='Existing ROI-validation-selected checkpoints; no retraining or pose-based reselection'))
    print('Pose CSVs saved to '+str(dest),flush=True)
