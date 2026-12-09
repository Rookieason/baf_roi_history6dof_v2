"""Extract event clips, retain provenance, and build the existing BAF cache format."""
from collections import defaultdict, Counter
import json
import numpy as np
from scipy.spatial.transform import Rotation
from baf_roi.config import fingerprint, validate_horizons
from baf_roi.data import Series, Moments
from baf_roi.pose import quat_to_ypr, ypr_to_quat
from baf_roi.supervision import centered_pair,label_code,protocol_metadata
from baf_roi.roi import Scene,grid_centers
from .common import output_path,write_json,write_csv,sequences,load_segment,sha256
from .features import joint_features,FEATURE_NAMES


def proxy_scene():
    centers=np.concatenate([grid_centers([2.,y,1.3],1.,8) for y in (-1.5,0,1.5)])
    return Scene(centers,[f'proxy_{i}' for i in range(len(centers))],
        {'visibility_mode':'legacy_center_cone','fov_deg':110.,'max_distance_m':None,
         'geometry_confirmed':True,'scope':'declared synthetic 3-cube ROI proxy; not real Nymeria object visibility'})


def anchored_head(p,q,translation,yaw):
    rotation=Rotation.from_euler('z',-yaw,degrees=True)
    pos=rotation.apply(p-translation)+[0,0,1.6]
    quat=(rotation*Rotation.from_quat(q)).as_quat()
    return np.column_stack((pos,quat_to_ypr(quat[:,[3,0,1,2]])))


def choose_events(events,cap):
    """Freeze a deterministic, temporally spread sample per viewer, not a test metric search."""
    people=defaultdict(dict)
    for event in events:
        if event['positive'] and event['usable_lead_lower_bound_ms']>=40:
            key=(event['source_path'],event['head_tick'])
            # Prefer conservative lead evidence when multiple joints mark one head event.
            old=people[event['participant_id']].get(key)
            if old is None or event['usable_lead_lower_bound_ms']>old['usable_lead_lower_bound_ms']:
                people[event['participant_id']][key]=event
    chosen=[]
    for person,values in sorted(people.items()):
        rows=sorted(values.values(),key=lambda x:(x['sequence_id'],x['body_timecode_ns']))
        ids=np.unique(np.linspace(0,len(rows)-1,min(cap,len(rows))).astype(int))
        chosen.extend(rows[i] for i in ids)
    return chosen


def prepare(output,events_per_person=24,horizons=tuple(range(50,1001,50))):
    out=output_path(output);dest=out/'dataset'
    if dest.exists():raise ValueError('Dataset destination already exists; use a fresh output.')
    analysis=json.loads((out/'analysis/analysis.json').read_text())
    root,doc=sequences(analysis['source_root'])
    if sha256(root/'dataset.json')!=analysis['dataset_json_sha256']:raise ValueError('Release changed.')
    hs=validate_horizons(horizons)
    joints=[doc['body_segment_names'].index(n) for n in analysis['selected_joints']]
    events=choose_events(analysis['events'],events_per_person)
    if set(e['split'] for e in events)!={'train','val','test'}:raise ValueError('Need positive events in every frozen split.')
    by_source=defaultdict(list)
    for eid,e in enumerate(events):e=dict(e,event_id=f'event_{eid:05d}');by_source[e['source_path']].append(e)
    dest.mkdir();(dest/'segments').mkdir();cache=dest/'baf_cache';cache.mkdir()
    records=[];cache_records=[];moments=Moments();event_rows=[];feature_samples=[]
    for source_path,source_events in sorted(by_source.items()):
        first=source_events[0];a=load_segment(root,{'path':source_path,'sha256':first['source_sha256']})
        # Merge overlapping intervals on the same original continuous source only.
        spans=[]
        for e in sorted(source_events,key=lambda x:x['body_tick']):
            lo=max(0,e['body_tick']-31);hi=min(len(a['timecode_ns']),e['head_tick']+max(26,int(np.ceil(max(hs)/40))+3))
            if spans and lo<=spans[-1][1]:spans[-1]=(spans[-1][0],max(hi,spans[-1][1]),spans[-1][2]+[e])
            else:spans.append((lo,hi,[e]))
        for lo,hi,clip_events in spans:
            required=a['hmd_valid'][lo:hi]&a['target_valid'][lo:hi]&a['body_valid'][lo:hi,0]
            required &= a['body_valid'][lo:hi][:,joints].all(1)
            if not required.all():continue
            key=f'trajectory_{len(records):05d}';epoch=int(a['timecode_ns'][lo]);t=(a['timecode_ns'][lo:hi]-epoch)/1e9
            yaw=float(quat_to_ypr(a['hmd_quat_xyzw'][lo,[3,0,1,2]])[0]);origin=a['hmd_position_m'][lo].copy()
            pose=anchored_head(a['hmd_position_m'][lo:hi],a['hmd_quat_xyzw'][lo:hi],origin,yaw)
            target_pose=anchored_head(a['target_hmd_position_m'][lo:hi],a['target_hmd_quat_xyzw'][lo:hi],origin,yaw)
            series=Series(t,pose,.081);truth=Series(t,target_pose,.081)
            arrays={k:v[lo:hi] for k,v in a.items()}
            arrays.update(t=t,pose=pose,target_pose=target_pose)
            # A single-origin alpha state, not a state updated only on selected events.
            all_origins=series.origin_indices()
            anchors=[];labels=[];next_labels=[];targets=[];scores=[]
            for ai in all_origins[::3]:
                if series.t[ai]+1/30>series.t[-1]:continue
                current,nxt=centered_pair(truth,int(ai))
                anchors.append(int(ai));labels.append(label_code(current));next_labels.append(label_code(nxt))
                targets.append(truth.at([series.t[ai]+1/30])[0]);scores.append(current['explorer_score'] if current else np.nan)
            if not anchors:continue
            origin_rows=[]
            for e in clip_events:
                # Train/evaluate only decisions after confirmed body onset and BEFORE head onset.
                for tick in range(e['decision_tick'],e['head_tick']):
                    ai=tick-lo
                    if ai<25 or t[ai]-29/30<t[0]-1e-8 or t[ai]+max(hs)/1000>t[-1]:continue
                    origin_rows.append((ai,e['event_id'],e['head_tick']-lo))
                event_rows.append(dict(e,clip_key=key,clip_start_tick=lo,clip_stop_tick=hi,
                    clip_start_timecode_ns=int(a['timecode_ns'][lo]),clip_end_timecode_ns=int(a['timecode_ns'][hi-1]),
                    preview_path=str(root.parent/'download'/e['sequence_id']/'preview_rgb.mp4')))
            # Same origin can belong to multiple neighboring events: retain one decision only.
            origin_rows=list({r[0]:r for r in origin_rows}.values())
            if not origin_rows:continue
            croot=cache/key;croot.mkdir()
            for name,values in dict(t=t,pose=pose,unwrapped=series.unwrapped,anchors=np.array(anchors),
                    labels=np.array(labels,np.int8),next_labels=np.array(next_labels,np.int8),
                    targets=np.array(targets),scores=np.array(scores)).items():np.save(croot/(name+'.npy'),values,allow_pickle=False)
            arrays['origin_indices']=np.array([r[0] for r in origin_rows],np.int64)
            arrays['event_ids']=np.array([r[1] for r in origin_rows])
            arrays['head_onset_indices']=np.array([r[2] for r in origin_rows],np.int64)
            path=dest/'segments'/(key+'.npz');np.savez_compressed(path,**arrays)
            split='valid' if first['split']=='val' else first['split']
            row=dict(key=key,session=first['sequence_id'],participant_id=first['participant_id'],
                split=split,source_path=source_path,source_sha256=first['source_sha256'],
                source_start_tick=lo,source_stop_tick=hi,count=len(origin_rows),segment_sha256=sha256(path),
                epoch_start_timecode_ns=epoch)
            records.append(row)
            lab,nlab=np.array(labels),np.array(next_labels)
            counts=dict(input_windows=len(lab),confidence=int((lab>=0).sum()),all_next=len(lab),
                focused_clean=int(((lab==0)&(nlab==0)).sum()),explorer_clean=int(((lab==1)&(nlab==1)).sum()),
                focused=int((lab==0).sum()),explorer=int((lab==1).sum()),unlabeled=int((lab==-1).sum()))
            cache_records.append(dict(row,source=str(path),segment=len(records)-1,source_sha256=sha256(path),
                epoch_start_s=epoch/1e9,raw_rows=len(t),counts=counts))
            if split=='train':
                moments.add(pose[:,:3])
                for ai,_,_ in origin_rows:
                    f,m=joint_features(a['body_position_m'][lo+ai-24:lo+ai+1],a['body_quat_xyzw'][lo+ai-24:lo+ai+1],
                        t[ai-24:ai+1],a['body_valid'][lo+ai-24:lo+ai+1],joints,
                        source_timestamps_s=(a['body_source_timecode_ns'][lo+ai-24:lo+ai+1]-epoch)/1e9)
                    feature_samples.append(f[m])
            print(f'Prepared {key} {split} origins={len(origin_rows)} baseline={len(lab)}',flush=True)
    if set(r['split'] for r in records)!={'train','valid','test'}:raise ValueError('Clipping removed a required split.')
    fit=np.concatenate(feature_samples)
    normalizer=dict(mean=fit.mean(0).tolist(),std=np.maximum(fit.std(0),1e-3).tolist(),fit_scope='train observed joint histories only')
    splits={s:sorted({r['session'] for r in records if r['split']==s}) for s in ('train','valid','test')}
    cfg=dict(data=dict(position_unit='m',rotation_convention='legacy_ypr_xforward',max_gap_ms=81,coordinate_contract_confirmed=True),
             model=dict(sample_rate_hz=30,history_frames=30,temporal_mu=.6),
             training=dict(seed=42,batch_size=64),evaluation=dict(horizons_ms=hs))
    cm=dict(format_version=2,supervision=protocol_metadata(),config=cfg,split=splits,trajectories=cache_records,
            normalization=moments.result(),excluded_segments=[],data_use='causal HMD only; Nymeria target arrays are supervision only')
    cm['cache_id']=fingerprint(cm);write_json(cache/'manifest.json',cm)
    scene=proxy_scene()
    manifest=dict(format='baf_roi_joint_v1',source_root=str(root),source_fingerprint=doc['fingerprint'],
        selected_joints=analysis['selected_joints'],joint_indices=joints,feature_names=FEATURE_NAMES,
        normalizer=normalizer,records=records,horizons_ms=hs,baf_cache=str(cache),scene=scene.snapshot(),
        events_per_person_cap=events_per_person,origin_definition='confirmed body onset through tick before head onset',
        analysis_sha256=sha256(out/'analysis/analysis.json'),
        cohort='retrospective positives with conservative usable lead >=40 ms; no unconditional deployment claim',
        head_resampling='30-frame 30-Hz contract interpolated from past 25-Hz causal grid, not 30-Hz raw measurements',
        split=splits,counts={s:sum(r['count'] for r in records if r['split']==s) for s in splits})
    manifest['dataset_id']=fingerprint(manifest)
    write_json(dest/'manifest.json',manifest);write_csv(dest/'events.csv',event_rows)
    print(json.dumps({'dataset_id':manifest['dataset_id'],'selected_joints':manifest['selected_joints'],'counts':manifest['counts']}),flush=True)
    return manifest
