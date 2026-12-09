"""Screen ALL available joints; choose joints on TRAIN, then apply frozen rules.

Lead evidence uses retrospective interpolated HMD labels, not the delayed causal
HMD estimator. Features later use causal observations only. Selected positive
events are an explicitly retrospective cohort, not a deployable event detector.
"""
from collections import defaultdict
import json
import numpy as np
from scipy.spatial.transform import Rotation
from .common import sequences, load_segment, output_path, write_json, write_csv, sha256


def angular_speed(q):
    safe=np.asarray(q,float).copy()
    valid=np.isfinite(safe).all(-1) & (np.linalg.norm(safe,axis=-1)>.5)
    safe[~valid]=[0,0,0,1]
    flat=safe.reshape(-1,4)
    shape=safe.shape[:-1]
    r=Rotation.from_quat(flat)
    m=r.as_matrix().reshape(*shape,3,3)
    rel=np.swapaxes(m[:-1],-1,-2)@m[1:]
    w=Rotation.from_matrix(rel.reshape(-1,3,3)).magnitude().reshape(shape[0]-1,*shape[1:])*25
    out=np.full(shape,np.nan);out[1:]=w
    out[1:]=np.where(valid[1:]&valid[:-1],out[1:],np.nan)
    return out


def speeds(a):
    p=a['body_position_m'].astype(float)
    q=a['body_quat_xyzw']
    bvalid=a['body_valid']
    root_valid=bvalid[:,0]
    rel=p-p[:,:1]
    # Articulation in a moving pelvis frame removes whole-body translation/turn.
    rq=q[:,0].copy();rq[~root_valid]=[0,0,0,1]
    rotation=Rotation.from_quat(rq).as_matrix()
    rel=np.einsum('tjc,tcd->tjd',rel,rotation)
    linear=np.full(p.shape[:2],np.nan);art=linear.copy()
    dt=np.diff(a['body_source_timecode_ns'])/1e9
    good_dt=(dt>0)&(dt<=.081)
    bv=bvalid[1:]&bvalid[:-1]&good_dt[:,None]
    linear[1:]=np.where(bv,np.linalg.norm(np.diff(p,axis=0),axis=-1)/np.maximum(dt[:,None],1e-9),np.nan)
    art[1:]=np.where(bv&root_valid[1:,None]&root_valid[:-1,None],
                        np.linalg.norm(np.diff(rel,axis=0),axis=-1)/np.maximum(dt[:,None],1e-9),np.nan)
    angular=angular_speed(q)
    angular[1:]*=(.04/np.maximum(dt[:,None],1e-9))
    angular[1:]=np.where(bv,angular[1:],np.nan)
    hp=a['target_hmd_position_m'];hq=a['target_hmd_quat_xyzw']
    head_v=np.r_[np.nan,np.linalg.norm(np.diff(hp.astype(float),axis=0),axis=-1)*25]
    head_w=angular_speed(hq)
    hv=a['target_valid']
    pair=np.r_[False,hv[1:]&hv[:-1]]
    return np.stack((linear,art,angular),-1),np.stack((np.where(pair,head_v,np.nan),np.where(pair,head_w,np.nan)),-1)


def onsets(trace, quiet_ticks=3, confirm_ticks=2, low=.5, cooldown=5):
    """First high tick after quiet; confirmed only confirm_ticks-1 ticks later."""
    x=np.asarray(trace)
    result=[];armed=False;quiet=0;last=-cooldown
    for i,v in enumerate(x):
        if not np.isfinite(v):quiet=0;armed=False;continue
        quiet=quiet+1 if v<=low else 0
        if quiet>=quiet_ticks:armed=True
        if (armed and v>=1 and i+confirm_ticks<=len(x)
                and np.all(x[i:i+confirm_ticks]>=1) and i-last>=cooldown):
            result.append(i);last=i;armed=False
    return np.asarray(result,dtype=int)


def lag_correlation(x,y,lag):
    # Positive lag pairs earlier body activity with LATER head activity.
    if lag>0:x,y=x[:-lag],y[lag:]
    elif lag<0:x,y=x[-lag:],y[:lag]
    good=np.isfinite(x)&np.isfinite(y)
    if good.sum()<50:return None
    x,y=x[good],y[good]
    if np.std(x)<1e-8 or np.std(y)<1e-8:return None
    return float(np.corrcoef(x,y)[0,1])


def following_head_onset(head_onsets,body_tick,min_lead_ms=120,max_lead_ms=600):
    """Never skip an earlier head rise just to find a later qualifying rise."""
    following=np.asarray(head_onsets)[np.asarray(head_onsets)>body_tick+1]
    if not len(following):return None
    tick=int(following[0]);lead=(tick-body_tick)*40
    return tick if min_lead_ms<=lead<=max_lead_ms else None


def analyze(source, output, top_joints=4, min_lead_ms=120,max_lead_ms=600):
    out=output_path(output)
    if (out/'analysis.json').exists():raise ValueError('Use a fresh analysis directory.')
    out.mkdir(parents=True,exist_ok=True)
    root,doc=sequences(source)
    names=doc['body_segment_names'];modes=('world_translation','root_relative_articulation','world_rotation')
    records=[(seq,seg) for seq in doc['sequences'].values() for seg in seq['segments']]
    quant=defaultdict(list);head_quant=defaultdict(list)
    # Per-person percentiles, then equal-person median; no test/VAL normalization.
    for seq,seg in records:
        if seq['split']!='train':continue
        a=load_segment(root,seg);b,h=speeds(a)
        quant[seq['participant_id']].append(b[::5]);head_quant[seq['participant_id']].append(h[::5])
    body_high=np.maximum(np.median([np.nanpercentile(np.concatenate(v),75,axis=0) for v in quant.values()],axis=0),
                         np.array([.08,.06,np.deg2rad(15)]))
    head_high=np.maximum(np.median([np.nanpercentile(np.concatenate(v),75,axis=0) for v in head_quant.values()],axis=0),
                         np.array([.12,np.deg2rad(20)]))
    thresholds={'body_high':body_high.tolist(),'head_high':head_high.tolist(),'modes':modes,
                'fit_scope':'TRAIN only; median of participant p75','quiet_ratio':.5,
                'confirmation_ticks':2,'head_evidence':'offline target HMD; never model input'}
    write_json(out/'thresholds.json',thresholds)
    events=[];corr=[];stats=defaultdict(lambda:defaultdict(int));support=defaultdict(set)
    for rnum,(seq,seg) in enumerate(records):
        a=load_segment(root,seg);b,h=speeds(a);hn=np.max(h/head_high,axis=-1)
        head_on=onsets(hn);t=a['timecode_ns'];pid=seq['participant_id'];split=seq['split']
        for j,name in enumerate(names):
            if name in ('Head','Neck'):continue # Exclude disguised extra head sensors.
            for mi,mode in enumerate(modes):
                trace=b[:,j,mi]/body_high[j,mi]
                key=(split,name,mode)
                for k in onsets(trace):
                    if k<30 or k+max_lead_ms//40+26>=len(t):continue
                    # Head must remain quiet until this body onset is confirmable.
                    if not np.all(hn[k-3:k+2]<=.5):continue
                    stats[key]['quiet_body_onsets']+=1
                    hk=following_head_onset(head_on,k,min_lead_ms,max_lead_ms)
                    if hk is not None:
                        stats[key]['matched_head_onsets']+=1;support[key].add(pid)
                    # Pair can be inspected even when body activity fails to predict a change.
                    candidate_end=(hk if hk is not None else k+max_lead_ms//40)+26
                    causal_ok=(a['hmd_valid'][k-30:candidate_end].all() and
                               a['body_valid'][k-30:candidate_end,j].all() and
                               a['body_valid'][k-30:candidate_end,0].all() and
                               a['target_valid'][k-30:candidate_end].all())
                    if not causal_ok:continue
                    lead=(hk-k)*40 if hk is not None else None
                    head_unc=0 if hk is None else int((a['target_source_end_timecode_ns'][hk]-
                                                      a['target_source_start_timecode_ns'][hk-1])/1e6)
                    events.append(dict(sequence_id=seq['sequence_id'],participant_id=pid,split=split,
                        source_path=seg['path'],source_sha256=seg['sha256'],segment=seg['segment'],joint=name,mode=mode,
                        body_tick=k,decision_tick=k+1,head_tick=hk,lead_ms=lead,
                        usable_lead_lower_bound_ms=None if lead is None else lead-40-max(40,head_unc),
                        head_source_uncertainty_ms=head_unc,body_timecode_ns=int(t[k]),
                        head_timecode_ns=None if hk is None else int(t[hk]),
                        head_estimated_fraction=float(a['hmd_estimated'][k-25:k+2].mean()),
                        positive=hk is not None,head_speed_mps=float(h[k+1,0]),head_speed_radps=float(h[k+1,1])))
                for hm in range(2):
                    for lag in (-10,-5,0,2,3,5,10,15):
                        value=lag_correlation(trace,h[:,hm],lag)
                        if value is not None:corr.append(dict(split=split,participant_id=pid,sequence_id=seq['sequence_id'],
                            joint=name,mode=mode,head_channel=('translation','rotation')[hm],lag_ms=lag*40,correlation=value))
        print(f'Analyzed {rnum+1}/{len(records)} {seq["sequence_id"]} seg{seg["segment"]} events={len(events)}',flush=True)
    summary=[]
    for (split,name,mode),counts in stats.items():
        e=[x for x in events if x['split']==split and x['joint']==name and x['mode']==mode and x['positive']]
        summary.append(dict(split=split,joint=name,mode=mode,**counts,
            matching_fraction=counts.get('matched_head_onsets',0)/counts['quiet_body_onsets'],
            participants=len(support[split,name,mode]),retained_positive_events=len(e),
            median_lead_ms=float(np.median([x['lead_ms'] for x in e])) if e else None))
    candidates=[r for r in summary if r['split']=='train' and r['retained_positive_events']>=8 and r['participants']>=3]
    candidates.sort(key=lambda r:(-r['matching_fraction'],-r['participants'],-r['retained_positive_events']))
    chosen=[]
    for row in candidates:
        if row['joint'] not in chosen:chosen.append(row['joint'])
        if len(chosen)==top_joints:break
    write_csv(out/'joint_summary.csv',summary);write_csv(out/'lag_correlations.csv',corr)
    write_csv(out/'all_events.csv',events)
    if len(chosen)<2:raise ValueError('Insufficient TRAIN-supported joints; inspect thresholds, do not select on test.')
    selected=[e for e in events if e['joint'] in chosen]
    result=dict(format='nymeria_joint_lead_v1',source_root=str(root),source_fingerprint=doc['fingerprint'],
        dataset_json_sha256=sha256(root/'dataset.json'),joint_names=names,selected_joints=chosen,
        joint_selection_split='train',min_lead_ms=min_lead_ms,max_lead_ms=max_lead_ms,
        source_segments=len(records),events=selected,thresholds=thresholds,
        warning='Retrospective event-conditioned cohort, not proof of causation or a deployable future-free selector.')
    write_json(out/'analysis.json',result)
    return result
