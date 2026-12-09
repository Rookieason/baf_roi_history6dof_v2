"""Run with python -B -m baf_roi_joint; all artifacts stay under Eason."""
import argparse
import os
from pathlib import Path
from .common import DEFAULT_SOURCE, output_path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('analyze','prepare','train','plot','pose','report','all'))
    parser.add_argument('--output',required=True)
    parser.add_argument('--source',default=str(DEFAULT_SOURCE))
    parser.add_argument('--top-joints',type=int,default=4)
    parser.add_argument('--events-per-person',type=int,default=24)
    parser.add_argument('--baseline-epochs',type=int,default=None)
    parser.add_argument('--residual-epochs',type=int,default=20)
    parser.add_argument('--horizons-ms',type=int,nargs='+',default=list(range(50,1001,50)))
    parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--batch-size',type=int,default=32)
    parser.add_argument('--device',choices=('auto','cpu','cuda'),default='auto')
    parser.add_argument('--export-video',action='store_true')
    args=parser.parse_args();out=output_path(args.output);out.mkdir(parents=True,exist_ok=True)
    os.environ['MPLCONFIGDIR']=str(out/'matplotlib')
    os.environ['PYTHONDONTWRITEBYTECODE']='1'
    if args.stage in ('analyze','all'):
        from .analysis import analyze
        analyze(args.source,out/'analysis',args.top_joints)
    if args.stage in ('prepare','all'):
        from .prepare import prepare
        prepare(out,args.events_per_person,args.horizons_ms)
    if args.stage in ('train','all'):
        import torch
        torch.set_num_threads(args.threads)
        from .train import run
        device=('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device
        run(out,device,args.baseline_epochs,args.residual_epochs,args.batch_size)
    if args.stage in ('report','all'):
        from .report import generate
        generate(out,args.export_video)
    if args.stage=='plot':
        from .plot import plot
        plot(out)
    if args.stage=='pose':
        import torch
        torch.set_num_threads(args.threads)
        from .pose_export import export
        device=('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device
        export(out,device,args.batch_size)


if __name__=='__main__':main()
