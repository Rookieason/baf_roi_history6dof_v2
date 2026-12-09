"""Scientific horizon comparisons on verified identical origins, without curve interpolation."""
from collections import defaultdict
from pathlib import Path
import csv
import json
import numpy as np
from .common import output_path,write_json,write_csv,sha256

METHODS=('baf','hmd','joint','joint_shuffled')
LABELS={'baf':'Original BAF','hmd':'BAF + HMD residual control',
        'joint':'BAF + joint residual','joint_shuffled':'Joint residual, shuffled joints'}
COLORS={'baf':'#2563a6','hmd':'#ca7b14','joint':'#b73542','joint_shuffled':'#777777'}
STYLES={'baf':('-', 'o'),'hmd':(':','^'),'joint':('--','s'),'joint_shuffled':('-.','x')}


def validate_rows(rows,horizons):
    """Reject unmatched cohorts, duplicates, or a different population at later horizons."""
    if not rows:raise ValueError('No per-origin results to plot.')
    expected=set(map(int,horizons));groups=defaultdict(set)
    seen=set()
    for r in rows:
        h=int(r['horizon_ms']);method=r['method']
        identity=(r['participant_id'],r['session'],int(r['record_index']),int(r['origin_index']),r['event_id'])
        key=(method,h,identity)
        if key in seen:raise ValueError('Duplicate method/origin/horizon result.')
        seen.add(key);groups[method,h].add(identity)
        if not np.isfinite(float(r['iou'])):raise ValueError('Nonfinite ROI result.')
    if {r['method'] for r in rows}!=set(METHODS):raise ValueError('Expected all four fixed comparison arms.')
    reference=None
    for method in METHODS:
        if {h for m,h in groups if m==method}!=expected:raise ValueError('Missing or unexpected horizons.')
        for h in expected:
            cohort=groups[method,h]
            if reference is None:reference=cohort
            if cohort!=reference:raise ValueError('Origins differ across methods or horizons.')
    return dict(origins_per_horizon=len(reference),horizons_ms=sorted(expected),
                methods=list(METHODS),participant_count=len({k[0] for k in reference}),
                recording_count=len({k[1] for k in reference}))


def paired_curve(rows,candidate,reference,horizons):
    """Equal recordings within participant; bootstrap paired participants, not overlapping windows."""
    values={}
    for r in rows:
        if r['method'] in (candidate,reference):
            key=(r['method'],r['participant_id'],r['session'],int(r['horizon_ms']))
            values.setdefault(key,[]).append(float(r['iou']))
    participants=sorted({r['participant_id'] for r in rows})
    estimates=np.zeros((len(participants),len(horizons)))
    for i,pid in enumerate(participants):
        sessions=sorted({r['session'] for r in rows if r['participant_id']==pid})
        for j,h in enumerate(horizons):
            estimates[i,j]=np.mean([np.mean(values[candidate,pid,s,h])-np.mean(values[reference,pid,s,h]) for s in sessions])
    rng=np.random.default_rng(42)
    sample=rng.integers(0,len(participants),size=(2000,len(participants)))
    boot=estimates[sample].mean(1)
    low,high=np.percentile(boot,[2.5,97.5],axis=0)
    return estimates.mean(0),low,high


def plot(output):
    out=output_path(output)
    manifest=json.loads((out/'dataset/frozen_manifest.json').read_text())
    source=out/'evaluation/per_origin.csv'
    rows=list(csv.DictReader(source.open()))
    cohort=validate_rows(rows,manifest['horizons_ms']);hs=cohort['horizons_ms']
    tag=f'{hs[0]}_{hs[-1]}ms'
    summary=list(csv.DictReader((out/'evaluation/summary.csv').open()))
    table={(r['method'],int(r['horizon_ms'])):r for r in summary if r['horizon_ms']!='all'}
    for m in METHODS:
        if {(a,h) for a,h in table if a==m}!={(m,h) for h in hs}:raise ValueError('Summary horizons differ from raw results.')
    folder=out/'plots';folder.mkdir(exist_ok=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    selections={m:json.loads((out/'models'/m/'complete.json').read_text()) for m in ('hmd','joint')}
    def label(m):
        if m in selections and selections[m]['selected_epoch']==0:return LABELS[m]+' (BAF retained)'
        return LABELS[m]
    def draw(ax,metric,scale=1.,methods=('baf','hmd','joint')):
        for m in methods:
            values=[float(table[m,h][metric])*scale for h in hs]
            line,marker=STYLES[m]
            ax.plot(hs,values,color=COLORS[m],linestyle=line,marker=marker,markevery=2,
                    markerfacecolor='white',markersize=4,linewidth=1.8,label=label(m))
        ax.grid(alpha=.18);ax.set_xlabel('Forecast horizon (ms)')
        ax.set_xticks(sorted({hs[0],hs[-1],*(h for h in hs if h%200==0)}))
    subtitle=(f"Same {cohort['origins_per_horizon']} test origins at all {len(hs)} horizons; "
              f"{cohort['participant_count']} viewers, {cohort['recording_count']} recordings\n"
              'Conditional body-before-head cohort; synthetic partition-center ROI proxy; margin 0')
    def save(fig,name):
        fig.savefig(folder/(name+'.png'),dpi=180,bbox_inches='tight')
        fig.savefig(folder/(name+'.pdf'),bbox_inches='tight')
        if name.startswith(('01_','02_','03_')):
            fig.savefig(folder/(name+'.jpg'),dpi=90,bbox_inches='tight',pil_kwargs={'quality':75})
        plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for ax,metric,title in zip(axes.flat,['iou_mean','recording_macro_iou','f1_micro','coverage_micro'],
            ['Mean IoU (pooled origins)','Mean IoU (equal original recordings)','Micro F1','Coverage / recall']):
        draw(ax,metric);ax.set_title(title);ax.set_ylim(0,1.02)
    handles,legend=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,legend,loc='lower center',ncol=1,frameon=False,fontsize=9)
    fig.suptitle('BAF ROI comparison: '+str(hs[0])+'–'+str(hs[-1])+' ms\n'+subtitle,fontsize=11)
    fig.subplots_adjust(top=.83,bottom=.18,hspace=.40,wspace=.22)
    save(fig,'01_roi_metrics_'+tag)

    fig,axes=plt.subplots(1,2,figsize=(12,4.8))
    for ax,metric,scale,title in zip(axes,['translation_mean_m','rotation_mean_deg'],[1000.,1.],
                                   ['Mean position error (mm)','Mean orientation error (degrees)']):
        draw(ax,metric,scale);ax.set_title(title);ax.set_ylim(bottom=0)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=1,frameon=False,fontsize=9)
    fig.suptitle('Future head pose prediction\n'+subtitle,fontsize=10)
    fig.subplots_adjust(top=.75,bottom=.28,wspace=.27)
    save(fig,'02_pose_errors_'+tag)

    fig,axes=plt.subplots(2,2,figsize=(12,8))
    deltas=[]
    for ax,reference in zip(axes[0],('baf','hmd')):
        mean,low,high=paired_curve(rows,'joint',reference,hs)
        ax.plot(hs,mean*100,color=COLORS['joint'],marker='s',markevery=2,markersize=4)
        ax.fill_between(hs,low*100,high*100,color=COLORS['joint'],alpha=.15)
        ax.axhline(0,color='.35',linewidth=.8);ax.grid(alpha=.18)
        ax.set(title='Joint minus '+LABELS[reference],xlabel='Forecast horizon (ms)',ylabel='Participant mean IoU change (pp)')
        for h,v,l,u in zip(hs,mean,low,high):deltas.append(dict(candidate='joint',reference=reference,horizon_ms=h,
            delta_iou_pp=float(v*100),participant_bootstrap_low_pp=float(l*100),participant_bootstrap_high_pp=float(u*100)))
    for metric,color,title in [('fn_mean','#b73542','Missed partitions'),('fp_mean','#2563a6','Redundant partitions')]:
        diff=[float(table['joint',h][metric])-float(table['baf',h][metric]) for h in hs]
        axes[1,0].plot(hs,diff,color=color,label=title)
    axes[1,0].axhline(0,color='.35',linewidth=.8);axes[1,0].grid(alpha=.18)
    axes[1,0].set(title='Joint minus BAF selection errors',xlabel='Forecast horizon (ms)',ylabel='Partitions per origin (negative favors joint)')
    axes[1,0].legend(fontsize=8)
    draw(axes[1,1],'mask_changed_fraction',100.,methods=('hmd','joint','joint_shuffled'))
    axes[1,1].set(title='Predicted ROI masks differing from BAF',ylabel='Origins (%)',ylim=(-1,101))
    axes[1,1].legend(fontsize=7)
    fig.suptitle('Paired effects and changed decisions\nShading: pointwise paired participant-bootstrap 95% intervals; fixed selected checkpoints',fontsize=11)
    fig.subplots_adjust(top=.87,bottom=.09,hspace=.40,wspace=.25)
    save(fig,'03_paired_effects_'+tag)
    write_csv(folder/'paired_horizon_effects.csv',deltas)

    fig,axes=plt.subplots(1,2,figsize=(12,4.8))
    draw(axes[0],'participant_macro_iou',methods=('joint','joint_shuffled'))
    axes[0].set(title='Correct versus shuffled joint histories',ylabel='Participant-macro IoU',ylim=(0,1.02))
    draw(axes[1],'empty_ground_truth_fraction',100.,methods=('baf',))
    axes[1].set(title='Empty ground-truth ROI support',ylabel='Origins (%)',ylim=(-1,101))
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=1,frameon=False,fontsize=9)
    fig.suptitle('Negative control and evaluation support\n'+subtitle,fontsize=10)
    fig.subplots_adjust(top=.75,bottom=.26,wspace=.27)
    save(fig,'04_joint_control_and_support_'+tag)
    fig,axes=plt.subplots(1,2,figsize=(12,4.8))
    for m in ('hmd','joint'):
        training=json.loads((out/'models'/m/'training.json').read_text())
        history=training['history']
        fitted=[r for r in history if r['train_loss'] is not None]
        axes[0].plot([r['epoch'] for r in fitted],[r['train_loss'] for r in fitted],color=COLORS[m],label=LABELS[m])
        axes[1].plot([r['epoch'] for r in history],[r['validation_recording_macro_iou'] for r in history],color=COLORS[m],label=LABELS[m])
        selected=selections[m]['selected_epoch']
        axes[1].plot(selected,history[selected]['validation_recording_macro_iou'],'o',color=COLORS[m],markersize=7)
    axes[1].axhline(selections['joint']['baseline_validation_iou'],color=COLORS['baf'],ls='--',label='Frozen BAF / epoch zero')
    axes[0].set(title='Training objective',xlabel='Epoch',ylabel='Recording-weighted soft IoU loss + regularization')
    axes[1].set(title='Checkpoint selection across all horizons',xlabel='Epoch',ylabel='Validation recording-macro hard IoU')
    for ax in axes:ax.grid(alpha=.18)
    axes[1].legend(fontsize=8)
    fig.suptitle('Training diagnostics: dots mark validation-selected epochs\nTest results do not select epochs',fontsize=11)
    fig.subplots_adjust(top=.80,bottom=.15,wspace=.25)
    save(fig,'05_training_diagnostics_'+tag)
    write_csv(folder/'horizon_metrics.csv',[r for r in summary if r['horizon_ms']!='all'])
    from html import escape
    cards=[]
    for filename,title in [('01_roi_metrics_'+tag,'ROI accuracy'),('02_pose_errors_'+tag,'Head pose errors'),
            ('03_paired_effects_'+tag,'Paired effects and changed decisions'),
            ('04_joint_control_and_support_'+tag,'Joint negative control and ground-truth support'),
            ('05_training_diagnostics_'+tag,'Training and validation checkpoint selection')]:
        cards.append(f'<section><h2>{title}</h2><a href="{filename}.png"><img src="{filename}.png" alt="{title}"></a>'
                     f'<p><a href="{filename}.pdf">PDF</a> · <a href="{filename}.png">PNG</a></p></section>')
    page=('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
          '<title>BAF ROI joint comparison</title><style>body{font:16px system-ui;margin:32px auto;max-width:1200px;padding:0 20px;'
          'color:#172033}img{max-width:100%;height:auto}section{margin:36px 0}a{color:#2563a6}p{line-height:1.6}</style>'
          f'<h1>BAF ROI comparison: {hs[0]}–{hs[-1]} ms</h1><p>{escape(subtitle).replace(chr(10),"<br>")}</p>'
          f'<p>Validation-selected epochs: {escape(str({m:s["selected_epoch"] for m,s in selections.items()}))}.</p>'
          '<p><a href="horizon_metrics.csv">Horizon metrics CSV</a> · '
          '<a href="paired_horizon_effects.csv">Paired horizon effects CSV</a> · <a href="manifest.json">Provenance</a></p>'
          +''.join(cards)+'</html>')
    (folder/'index.html').write_text(page,encoding='utf-8')
    write_json(folder/'manifest.json',dict(**cohort,dataset_id=manifest['dataset_id'],
        per_origin_sha256=sha256(source),summary_sha256=sha256(out/'evaluation/summary.csv'),
        plot_code_sha256=sha256(Path(__file__)),complete_50_to_1000ms=hs==list(range(50,1001,50)),
        selected_epochs={k:v['selected_epoch'] for k,v in selections.items()},
        scope=manifest['scene']['config']['scope'],
        confidence_intervals='Equal recordings within each viewer; paired bootstrap of viewers, 2000 draws, seed 42',
        files={p.name:sha256(p) for p in folder.iterdir() if p.suffix in ('.png','.pdf','.jpg','.csv','.html')}))
    print('Plots saved to '+str(folder),flush=True)
    return folder
