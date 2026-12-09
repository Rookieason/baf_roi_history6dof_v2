"""Auditable event clocks, background head-transition rates, and reviewable examples."""
from collections import defaultdict
from pathlib import Path
import csv
import json
import shutil
import subprocess
import numpy as np
from .analysis import onsets,angular_speed,speeds
from .common import output_path,sequences,load_segment,write_csv,write_json,sha256


def head_activity(a,scale):
    p=a['target_hmd_position_m']
    v=np.r_[np.nan,np.linalg.norm(np.diff(p.astype(float),axis=0),axis=-1)*25]
    w=angular_speed(a['target_hmd_quat_xyzw'])
    trace=np.max(np.stack((v,w),-1)/np.array(scale),axis=-1)
    good=np.r_[False,a['target_valid'][1:]&a['target_valid'][:-1]]
    return np.where(good,trace,np.nan)


def generate(output,export_video=False):
    out=output_path(output);folder=out/'review';folder.mkdir(exist_ok=True)
    analysis=json.loads((out/'analysis/analysis.json').read_text())
    dataset=json.loads((out/'dataset/manifest.json').read_text())
    root,release=sequences(analysis['source_root'])
    events=list(csv.DictReader((out/'dataset/events.csv').open()))
    kept={r['key'] for r in dataset['records']};events=[e for e in events if e['clip_key'] in kept]
    by_source=defaultdict(list)
    for e in events:by_source[e['source_path']].append(e)
    base=defaultdict(lambda:[0,0]);violations=[];catalog=[]
    chosen_examples={}
    for joint in analysis['selected_joints']:
        candidates=[e for e in events if e['joint']==joint and e['split'] in ('train','val')]
        candidates.sort(key=lambda e:(-float(e['usable_lead_lower_bound_ms']),e['event_id']))
        chosen_examples.update({e['event_id']:e for e in candidates[:2]})
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for seq in release['sequences'].values():
        for seg in seq['segments']:
            a=load_segment(root,seg);hn=head_activity(a,analysis['thresholds']['head_high']);ons=onsets(hn)
            # Background opportunity grid is fixed every 200 ms, independent of joint activity.
            for k in range(30,len(hn)-41,5):
                if not np.all(hn[k-3:k+2]<=.5):continue
                following=ons[ons>k+1]
                hit=bool(len(following) and 120<=(following[0]-k)*40<=600)
                base[seq['split'],seq['participant_id']][0]+=1
                base[seq['split'],seq['participant_id']][1]+=int(hit)
            source_events=by_source.get(seg['path'],[])
            if not source_events:continue
            body,head=speeds(a)
            for e in source_events:
                k,hk=int(e['body_tick']),int(e['head_tick']);following=ons[ons>k+1]
                if not len(following) or following[0]!=hk:violations.append(e['event_id'])
                cuts=release['replay_cuts'][seq['sequence_id']];cut=cuts[0]
                ratio=(cut['end_video_ns']-cut['start_video_ns'])/(cut['end_timecode_ns']-cut['start_timecode_ns'])
                video_s=(cut['start_video_ns']+(int(e['body_timecode_ns'])-cut['start_timecode_ns'])*ratio)/1e9
                entry=dict(e,approx_explorer_body_s=video_s,
                    video_clock_note='Affine extrapolation from the verified Explorer/hardware cut endpoints; verify against source frames.',
                    physical_scenario='unlabelled; inspect preview rather than infer intent from joint kinematics')
                catalog.append(entry)
                if e['event_id'] not in chosen_examples:continue
                j=analysis['joint_names'].index(e['joint']);mi=analysis['thresholds']['modes'].index(e['mode'])
                ticks=np.arange(max(0,k-25),min(len(hn),hk+26));seconds=(ticks-k)*.04
                fig,axes=plt.subplots(2,1,figsize=(9,6),sharex=True,constrained_layout=True)
                axes[0].plot(seconds,body[ticks,j,mi]/analysis['thresholds']['body_high'][j][mi],label=e['joint']+' '+e['mode'])
                axes[0].plot(seconds,hn[ticks],label='Reference HMD activity (offline)',color='#a44')
                axes[0].axhline(1,color='.5',ls=':',label='TRAIN high threshold')
                axes[0].axhline(.5,color='.7',ls='--',label='Quiet threshold')
                axes[0].set(ylabel='Normalized activity');axes[0].legend(fontsize=8)
                axes[1].plot(seconds,head[ticks,0],label='Head translation (m/s)')
                right=axes[1].twinx();right.plot(seconds,np.rad2deg(head[ticks,1]),color='#a44',label='Head rotation (deg/s)')
                axes[1].set(xlabel='Seconds relative to body threshold crossing',ylabel='Head speed (m/s)')
                right.set_ylabel('Head angular speed (deg/s)',color='#a44')
                for ax in axes:
                    ax.axvline(0,color='#286',label='Body onset')
                    ax.axvline(.04,color='#286',ls=':',label='Body confirmed')
                    ax.axvline((hk-k)*.04,color='#a44',ls='--',label='Head onset')
                    ax.grid(alpha=.15)
                fig.suptitle(f"{e['event_id']} | {seq['sequence_id']}\n{e['joint']} | lead={e['lead_ms']} ms; conservative usable >= {e['usable_lead_lower_bound_ms']} ms")
                fig.savefig(folder/(e['event_id']+'.png'),dpi=130)
                fig.savefig(folder/(e['event_id']+'.pdf'));plt.close(fig)
                if export_video and shutil.which('ffmpeg') and Path(e['preview_path']).is_file() and video_s>=1:
                    target=folder/(e['event_id']+'.mp4')
                    if not target.exists():
                        subprocess.run(['ffmpeg','-nostdin','-v','error','-ss',str(max(0,video_s-1)),
                            '-i',e['preview_path'],'-t','3','-vf','scale=640:-2','-an','-c:v','libx264','-threads','2',
                            '-preset','fast','-crf','24',str(target)],check=True)
    base_rows=[dict(split=s,participant_id=p,quiet_opportunities=v[0],future_head_onsets=v[1],
                    transition_fraction=v[1]/v[0] if v[0] else None) for (s,p),v in base.items()]
    write_csv(folder/'background_head_transitions.csv',base_rows)
    write_csv(folder/'event_catalog.csv',catalog)
    audit=dict(dataset_id=dataset['dataset_id'],selected_events=len(catalog),
        selected_clips=len(dataset['records']),first_following_head_onset_violations=violations,
        participant_split_counts={s:len({r['participant_id'] for r in dataset['records'] if r['split']==s}) for s in ('train','valid','test')},
        origin_counts=dataset['counts'],plot_events=list(chosen_examples),
        joint_selection='TRAIN only; head and neck excluded',
        thresholds=analysis['thresholds'],
        timing='onset thresholds at 25 Hz; subtract 40 ms confirmation and at least 40 ms head reference support uncertainty',
        retrospective_cohort=True,scene_scope=dataset['scene']['config']['scope'])
    if violations:raise ValueError(f'Selected events have earlier head onsets: {violations}; rebuild cohort before interpretation.')
    write_json(folder/'audit.json',audit)
    if (out/'evaluation/per_origin.csv').exists():
        from .train import summary_tables,paired_tables
        rows=[]
        for row in csv.DictReader((out/'evaluation/per_origin.csv').open()):
            for k in ['record_index','origin_index','horizon_ms','tp','fp','fn','tn','mask_changed_vs_baf']:row[k]=int(row[k])
            for k in ['iou','translation_error_m','rotation_error_deg']:row[k]=float(row[k])
            rows.append(row)
        write_csv(out/'evaluation/summary.csv',summary_tables(rows));write_csv(out/'evaluation/paired.csv',paired_tables(rows))
        write_json(out/'evaluation/postprocess.json',dict(
            report_code_sha256=sha256(Path(__file__)),
            aggregation_code_sha256=sha256(Path(__file__).with_name('train.py')),
            participant_pairing='mean decisions/horizons within recording, then equal recordings within participant',
            summary_sha256=sha256(out/'evaluation/summary.csv'),paired_sha256=sha256(out/'evaluation/paired.csv')))
    print(json.dumps(audit,indent=2),flush=True)
