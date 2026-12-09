"""Small selected event cohorts are expanded once; full source recordings stay read-only."""
from pathlib import Path
import json
import numpy as np
import torch
from torch.utils.data import Dataset
from baf_roi.data import Series
from baf_roi.pose import ypr_to_quat
from baf_roi.runtime import observed_weights
from .common import output_path,sha256,write_json
from .features import joint_features
from .prepare import proxy_scene


def freeze(output,baseline,device='cpu'):
    out=output_path(output);dest=out/'dataset';manifest=json.loads((dest/'manifest.json').read_text())
    frozen=dest/'frozen';frozen.mkdir(exist_ok=True)
    for record in manifest['records']:
        path=dest/'segments'/(record['key']+'.npz')
        if sha256(path)!=record['segment_sha256']:raise ValueError('Selected segment changed.')
        with np.load(path,allow_pickle=False) as f:a={k:f[k] for k in f.files}
        s=Series(a['t'],a['pose'],.081);truth=Series(a['t'],a['target_pose'],.081)
        all_ai=s.origin_indices();all_h=np.stack([s.history(int(i)) for i in all_ai])
        chunks=[]
        for i in range(0,len(all_h),64):chunks.append(baseline.confidence(all_h[i:i+64]))
        weights,_=observed_weights(np.concatenate(chunks).reshape(-1),s.t[all_ai],baseline.mu,.081)
        alpha_lookup=dict(zip(all_ai,weights))
        ai=a['origin_indices'];hist=np.stack([s.history(int(i)) for i in ai])
        alpha=np.array([alpha_lookup[int(i)] for i in ai],np.float32)
        forecasts=[]
        for start in range(0,len(hist),64):
            forecasts.append(baseline.forecast_batch(hist[start:start+64],manifest['horizons_ms'],initial_alpha=alpha[start:start+64]))
        base_p=np.concatenate([r['positions_m'] for r in forecasts]);base_q=np.concatenate([r['quaternions_wxyz'] for r in forecasts])
        targets=np.stack([truth.at(s.t[i]+np.array(manifest['horizons_ms'])/1000) for i in ai])
        features=[];masks=[]
        for i in ai:
            sl=slice(i-24,i+1)
            f,m=joint_features(a['body_position_m'][sl],a['body_quat_xyzw'][sl],a['t'][sl],a['body_valid'][sl],
                manifest['joint_indices'],source_timestamps_s=(a['body_source_timecode_ns'][sl]-record['epoch_start_timecode_ns'])/1e9)
            features.append(f);masks.append(m)
        f=np.stack(features);mask=np.stack(masks)
        norm=manifest['normalizer'];f=(f-np.array(norm['mean']))/np.array(norm['std'])
        f=np.where(mask[...,None],np.clip(f,-10,10),0).astype(np.float32)
        target_q=ypr_to_quat(targets[...,3:])
        np.savez_compressed(frozen/(record['key']+'.npz'),history=hist,alpha=alpha,
            joint_features=f,joint_mask=mask,joint_available=mask[:,1:].mean((1,2))>=.8,
            base_p=base_p,base_q=base_q,target_p=targets[...,:3],target_q=target_q,
            target_mask=proxy_scene().mask(targets[...,:3],target_q),event_ids=a['event_ids'],origin_indices=ai)
    manifest['baseline_sha256']=sha256(out/'models/baf/baf_roi.pt')
    manifest['frozen_sha256']={r['key']:sha256(frozen/(r['key']+'.npz')) for r in manifest['records']}
    write_json(dest/'frozen_manifest.json',manifest)
    return manifest


class JointDataset(Dataset):
    def __init__(self,output,split):
        self.root=Path(output)/'dataset';self.manifest=json.loads((self.root/'frozen_manifest.json').read_text())
        self.records=[r for r in self.manifest['records'] if r['split']==split]
        self.values=[];self.index=[]
        for ri,r in enumerate(self.records):
            p=self.root/'frozen'/(r['key']+'.npz')
            if sha256(p)!=self.manifest['frozen_sha256'][r['key']]:raise ValueError('Frozen inputs changed.')
            with np.load(p,allow_pickle=False) as f:self.values.append({k:f[k] for k in f.files})
            self.index.extend((ri,i) for i in range(r['count']))
        if not self.index:raise ValueError(f'Empty {split} dataset.')
        self.scene=proxy_scene()

    def __len__(self):return len(self.index)

    def __getitem__(self,index):
        ri,oi=self.index[index];a=self.values[ri];r=self.records[ri]
        return dict(history=a['history'][oi],inputs=dict(joint_features=a['joint_features'][oi],
            joint_mask=a['joint_mask'][oi],joint_available=a['joint_available'][oi],alpha=a['alpha'][oi],
            horizon_s=np.array(self.manifest['horizons_ms'],np.float32)/1000),
            supervision={k:a[k][oi].astype(np.float32) for k in ('target_p','target_q','target_mask')},
            base_p=a['base_p'][oi],base_q=a['base_q'][oi],record_index=ri,
            participant_id=r['participant_id'],session=r['session'],event_id=str(a['event_ids'][oi]),
            origin_index=int(a['origin_indices'][oi]))
