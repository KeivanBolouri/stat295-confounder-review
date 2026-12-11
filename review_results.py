"""Verify acquisition results at smoothing strength 2 and rebuild paper tables."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent
REVIEW = ROOT / 'review'
GENERATED = ROOT / 'paper' / 'generated'
TABLES = ROOT / 'output_tables'
LABELS = {
    'uniform': 'Uniform', 'if_neyman': 'IF--Neyman', 'ods': 'Balanced ODS',
    'wang_oe': 'Wang OE', 'wang_cb': 'Wang CB', 'gap_neyman': 'Gap--Neyman',
    'if_all_available': 'IF--Neyman (all records)', 'sequential_if': 'Sequential IF',
    'sequential_if_original': 'Sequential IF (original score)', 'sequential_gap': 'Sequential gap',
    'sequential_contrast': 'Sequential contrast', 'oracle_gap_diagnostic': 'Oracle-gap diagnostic',
}


def paired_average(gaps):
    means = gaps.groupby(level='rep').mean()
    gain = means.mean()
    se = means.std(ddof=1) / np.sqrt(len(means))
    return gain, se


def holm(p_values):
    p = p_values.sort_values()
    adjusted = np.maximum.accumulate(p * np.arange(len(p), 0, -1))
    return adjusted.clip(upper=1).reindex(p_values.index)


def latex_p(p):
    if p >= .001:
        return f'{p:.3f}'
    mantissa, exponent = f'{p:.2e}'.split('e')
    return rf'{mantissa}\times 10^{{{int(exponent)}}}'


def main():
    GENERATED.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(exist_ok=True)
    batch = json.loads((REVIEW / 'results/summary.json').read_text())
    seq = json.loads((REVIEW / 'followup_sequential/results/summary.json').read_text())['kinds']
    summaries = {}
    for path in sorted((REVIEW/'paired').glob('*.csv.gz')):
        study, panel = path.name.split('.')[0].split('_',1)
        data = pd.read_csv(path, float_precision='round_trip')
        if study == 'batch':
            data = data[data.reuse].drop(columns='reuse')
        index = data.set_index(['sid','rep']).sort_index()
        if not index.index.is_unique or index.isna().any().any():
            raise ValueError(f'Incomplete or duplicated pairs in {path.name}')
        archived = batch[panel] if study == 'batch' else seq[panel]
        n_reps = archived['reps'] if study == 'batch' else archived['manifest']['reps']
        n_cells = archived['settings'] if study == 'batch' else archived['manifest']['settings']
        if len(index) != n_reps*n_cells or not index.groupby(level='sid').size().eq(n_reps).all():
            raise ValueError(f'Incomplete panel in {path.name}')
        for row in archived['pooled']:
            np.testing.assert_allclose(index[row['method']].mean(), row['regret'], atol=1e-12)
        summaries[study, panel] = 100 * index.mean()
        if (study,panel) == ('sequential','primary'):
            methods = [m for m in LABELS if m not in ('sequential_contrast','oracle_gap_diagnostic')]
            contrasts = pd.DataFrame(index=methods)
            for m in methods:
                gain, se = paired_average(100*(index[m] - index.sequential_contrast))
                contrasts.loc[m,['gain','se','lo','hi','p']] = [
                    gain, se, gain-1.96*se, gain+1.96*se, 2*norm.sf(abs(gain/se))]
            contrasts['holm'] = holm(contrasts.p)
            contrasts['sim_lo'] = contrasts.gain - norm.ppf(1-.05/(2*len(methods)))*contrasts.se
            contrasts['sim_hi'] = contrasts.gain + norm.ppf(1-.05/(2*len(methods)))*contrasts.se
            for m in methods:
                r = contrasts.loc[m]
                a = seq[panel]['contrasts'][m]
                for k,v in [('gain','gain_pp'),('se','mcse_pp'),('holm','p_mc_holm'),
                            ('lo','lo_pp'),('hi','hi_pp'),('sim_lo','sim_lo_pp'),('sim_hi','sim_hi_pp')]:
                    np.testing.assert_allclose(r[k], a[v], atol=1e-13, rtol=2e-7)
            contrasts.to_csv(TABLES/'sequential_contrasts_pp.csv', index_label='method')
            (GENERATED/'review_contrasts.tex').write_text('\n'.join(
                rf'{LABELS[m]} & \({r.gain:+.5f}\) & \([{r.lo:+.5f}, {r.hi:+.5f}]\) & '
                rf'\({latex_p(r.holm)}\) & \([{r.sim_lo:+.5f}, {r.sim_hi:+.5f}]\) \\'
                for m,r in contrasts.iterrows())+'\n')
        if (study,panel) == ('batch','synthetic'):
            for m,field in batch[panel]['contrasts'].items():
                gain,se = paired_average(index.uniform-index[m])
                np.testing.assert_allclose([gain,se], [field['mean'],field['mcse']], atol=1e-12)
            both = pd.read_csv(path).set_index(['sid','rep','reuse'])
            reuse = both.xs(False, level='reuse').uniform - both.xs(True, level='reuse').uniform
            np.testing.assert_allclose(paired_average(reuse)[0], batch[panel]['reuse_reductions']['uniform']['mean'])
    for study, panels in [('batch', ['synthetic','plasmode','observed']),
                          ('sequential',['primary','stress','plasmode','observed'])]:
        means = pd.DataFrame({p:summaries[study,p] for p in panels})
        means = means.reindex([m for m in LABELS if m in means.index])
        means.to_csv(TABLES/f'{study}_means_pp.csv',index_label='method')
        rows = [LABELS[m]+' & '+' & '.join(f'{x:.5f}' for x in row)+r' \\'
                for m,row in means.iterrows()]
        (GENERATED/f'{study}_means.tex').write_text('\n'.join(rows)+'\n')
    print('All seven review panels and the ten primary sequential contrasts verified.')


if __name__ == '__main__':
    main()
