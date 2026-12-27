"""Run donors before their matched open-loop controls, then create paired result tables."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import subprocess
import sys


def execute(arguments):
    subprocess.run([sys.executable, str(Path(__file__).with_name('replay_mnist.py')), *arguments],check=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--download',action='store_true')
    args=parser.parse_args()
    if args.workers<1: parser.error('workers must be positive')
    args.out.mkdir(parents=True,exist_ok=False)
    common=['--data',str(args.data),'--out',str(args.out)]
    if args.download: common.append('--download')
    arms=['self_replay','donor_replay','donor_gains_own_mask','mean_gain_own_mask','self_no_memory']
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for budget in ('short','full'):
            live=[('full_live',s) for s in range(5)] + [('donor_live',1000+s) for s in range(5)]
            replay=[(a,s) for s in range(5) for a in arms]
            for phase in (live,replay):
                jobs=[common+['--budget',budget,'--arm',a,'--seed',str(s)] for a,s in phase]
                list(executor.map(execute,jobs))
    subprocess.run([sys.executable,str(Path(__file__).with_name('analysis.py')),str(args.out)],check=True)
    subprocess.run([sys.executable,str(Path(__file__).with_name('describe_traces.py')),str(args.out)],check=True)
    subprocess.run([sys.executable,str(Path(__file__).with_name('fgsm_replay.py')),str(args.out)],check=True)
    subprocess.run([sys.executable,str(Path(__file__).with_name('mismatch_stats.py')),str(args.out)],check=True)
