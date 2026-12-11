"""Make a compact, lossless table of matched regrets from each review experiment."""
import argparse
from pathlib import Path

import pandas as pd


def extract(source, target):
    target.mkdir(parents=True, exist_ok=True)
    for experiment, panels in [('batch', ['synthetic', 'plasmode', 'observed']),
                               ('sequential', ['primary', 'stress', 'plasmode', 'observed'])]:
        prefix = source if experiment == 'batch' else source / 'followup_sequential'
        strength = 'lambda' if experiment == 'batch' else 'strength'
        index = ['sid', 'rep']
        if experiment == 'batch':
            index.append('reuse')
        for panel in panels:
            path = prefix / 'results' / panel / 'replicates.csv.gz'
            rows = pd.read_csv(path, usecols=index + ['method', strength, 'regret'],
                               float_precision='round_trip')
            table = rows.loc[rows[strength] == 2].pivot(index=index, columns='method',
                                                        values='regret').sort_index()
            if table.isna().any().any():
                raise ValueError(f'Missing paired regrets in {path}')
            table.to_csv(target / f'{experiment}_{panel}.csv.gz',
                         compression={'method':'gzip', 'mtime':0})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Archive root with full run outputs')
    parser.add_argument('target', type=Path, help='Directory for paired regret tables')
    args = parser.parse_args()
    extract(args.source, args.target)
