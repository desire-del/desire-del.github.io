"""B/F: same five algorithms, three seeds, explicit interaction budgets."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'implementations'))
from train import parser, train

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--steps',type=int,default=6000)
    p.add_argument('--seeds',type=int,nargs='+',default=[0,1,2])
    opts=p.parse_args()
    for algo in ['reinforce','baseline','td','gae','ppo']:
        for seed in opts.seeds:
            args=parser().parse_args(['--algorithm',algo,'--seed',str(seed),'--steps',str(opts.steps)])
            train(args)
