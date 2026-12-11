"""Refit four saved policy-learning draws, or every draw with --all."""
import argparse
import os
import sys
from pathlib import Path

for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[name] = '1'

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'policy'))
from src.experiments import one_replicate
from src.synthetic import SCENARIOS


def verify(all_runs):
    scenarios = {s.name:s for s in SCENARIOS}
    for name in ['synthetic','nhanes_semisynthetic']:
        table = pd.read_csv(ROOT / 'policy/results' / f'{name}_replicates.csv',
                            float_precision='round_trip')
        pool = None
        if name == 'nhanes_semisynthetic':
            pool = pd.read_csv(ROOT / 'policy/data/processed/nhanes_complete_covariates.csv',
                               float_precision='round_trip')
        sample = table if all_runs else pd.concat([
            table[table.partial_is_better & ~table.select_partial].head(1),
            table[table.partial_is_better & table.select_partial].head(1)])
        for row in sample.itertuples():
            fit = one_replicate(scenarios[row.scenario], int(row.replicate), pool=pool)
            for key in ['policy_partial', 'policy_complete', 'policy_selected', 'select_partial']:
                if fit[key] != getattr(row,key):
                    raise ValueError(f'{name}: decision differs for seed {row.seed}, {key}')
            for key in ['estimated_difference','difference_se','lower95','true_difference',
                        'partial_true_value','complete_true_value','selected_true_value']:
                np.testing.assert_allclose(fit[key],getattr(row,key),atol=1e-10,rtol=1e-8,
                                           err_msg=f'{name}: seed {row.seed}, {key}')
        print(f'{name}: {len(sample)} complete refits matched.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--all',action='store_true',help='Refit all 1,500 recorded draws.')
    verify(parser.parse_args().all)
