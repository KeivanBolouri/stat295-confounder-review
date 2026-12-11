#!/usr/bin/env python3
"""Run the project from this directory. See README.md for stages and scope."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ.setdefault(key,'1')
import argparse,json,platform,sys
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['all','synthetic','nhanes','real','report'],default='all')
    parser.add_argument('--synthetic-reps',type=int,default=200)
    parser.add_argument('--nhanes-reps',type=int,default=100)
    parser.add_argument('--n',type=int,default=2000)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--seed',type=int,default=20261114)
    args=parser.parse_args()
    root=Path(__file__).resolve().parent
    for folder in ['results','results/figures','data/raw','data/processed']:(root/folder).mkdir(parents=True,exist_ok=True)
    manifest={'arguments':vars(args),'python':sys.version,'platform':platform.platform(),
              'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__}
    (root/f'results/run_manifest_{args.stage}.json').write_text(json.dumps(manifest,indent=2))
    if args.stage in ['all','synthetic']:
        from src.experiments import run_suite
        run_suite(args.synthetic_reps,args.n,workers=args.workers,seed=args.seed)
    if args.stage in ['all','nhanes']:
        from src.nhanes import download_all,prepare
        from src.experiments import run_suite
        download_all();cohort,pool,xcols=prepare()
        run_suite(args.nhanes_reps,args.n,pool=pool,workers=args.workers,seed=args.seed)
    if args.stage in ['all','real']:
        from src.observed_analysis import run_observed
        run_observed()
    if args.stage in ['all','report']:
        from src.reporting import build_outputs
        build_outputs()


if __name__=='__main__':main()
