"""Verify the saved policy decisions and regenerate the selector tables and figure."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'policy' / 'results'
TABLES = ROOT / 'output_tables'
PAPER = ROOT / 'paper' / 'generated'
TOL = 1e-10  # Archived threshold for distinguishing true values
SETTINGS = {
    'high_recording_low_information': 'High recording, low information',
    'high_recording_high_information': 'High recording, high information',
    'low_recording_low_information': 'Low recording, low information',
    'low_recording_high_information': 'Low recording, high information',
    'weak_overlap_high_information': 'Low recording, weak overlap',
}
SOURCES = {'synthetic': 'Synthetic', 'nhanes_semisynthetic': 'NHANES covariates'}


def oracle_gains(cutoffs, source):
    """Expected treatment gain over treat-none for each learned cutoff."""
    cutoffs = np.asarray(cutoffs, dtype=float)
    if source == 'synthetic':
        c = np.clip(cutoffs, -1, 1)
        return .1625 * (1 - c*c) - .025 * (1 - c)
    data_path = ROOT / 'policy/data/processed/nhanes_complete_covariates.csv'
    pool = pd.read_csv(data_path, usecols=['X1', 'weight'], float_precision='round_trip')
    x = pool.X1.to_numpy()
    weights = pool.weight.to_numpy()
    tau = .5*x - .05
    gains = {c: np.average((x > c)*tau, weights=weights) for c in np.unique(cutoffs)}
    return np.asarray([gains[c] for c in cutoffs])


def read_results(source):
    frame = pd.read_csv(RESULTS / f'{source}_replicates.csv', float_precision='round_trip')
    expected = 200 if source == 'synthetic' else 100
    counts = frame.groupby('scenario').size()
    if set(counts.index) != set(SETTINGS) or not counts.eq(expected).all():
        raise ValueError(f'Incomplete scenario set in {source}.')
    if frame.duplicated(['scenario', 'replicate']).any() or not frame.source.eq(source).all():
        raise ValueError(f'Duplicate replicate or incorrect source in {source}.')
    required = ['partial_true_value', 'complete_true_value', 'selected_true_value',
                'estimated_difference', 'difference_se', 'lower95']
    if not np.isfinite(frame[required].to_numpy()).all():
        raise ValueError(f'Nonfinite values in {source}.')
    delta = frame.partial_true_value - frame.complete_true_value
    partial_gain = oracle_gains(frame.cutoff_partial, source)
    complete_gain = oracle_gains(frame.cutoff_complete, source)
    np.testing.assert_allclose(delta, partial_gain - complete_gain, rtol=0, atol=1e-12)
    treat_none = frame.partial_true_value - partial_gain
    np.testing.assert_allclose(treat_none, frame.complete_true_value - complete_gain,
                               rtol=0, atol=1e-12)
    frame['best_gain_over_none'] = frame.best_in_class_value - treat_none
    lower = frame.estimated_difference - norm.ppf(.95) * frame.difference_se
    policy_tie = frame.cutoff_partial == frame.cutoff_complete
    decision = (lower > 0) & ~policy_tie
    np.testing.assert_array_equal(frame.tie, policy_tie)
    np.testing.assert_array_equal(frame.select_partial, decision)
    np.testing.assert_allclose(frame.lower95, lower, atol=1e-12, rtol=0)
    np.testing.assert_allclose(frame.true_difference, delta, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(frame.partial_is_better, delta > TOL)
    np.testing.assert_array_equal(frame.policy_selected,
                                  np.where(decision, frame.policy_partial, frame.policy_complete))
    np.testing.assert_allclose(frame.selected_true_value,
                               np.where(decision, frame.partial_true_value, frame.complete_true_value))
    for method in ['partial', 'complete', 'selected']:
        np.testing.assert_allclose(frame[f'{method}_regret'],
                                   frame.best_in_class_value - frame[f'{method}_true_value'],
                                   rtol=0, atol=1e-12)
    return frame


def ratio_mcse(numerator, denominator, strata):
    """Delta-method MCSE for a ratio, holding the simulated stratum sizes fixed."""
    rate = numerator.mean() / denominator.mean()
    centered = numerator.astype(float) - rate * denominator.astype(float)
    by_setting = centered.groupby(strata)
    variance = (by_setting.size() * by_setting.var(ddof=1)).sum() / len(centered)**2
    return float(np.sqrt(variance) / denominator.mean())


def summarize(frame):
    delta = frame.true_difference
    win = delta > TOL
    lose = delta < -TOL
    missed = win & ~frame.select_partial
    false_adoption = lose & frame.select_partial
    non_tie = ~frame.tie
    strata = frame.scenario
    ones = pd.Series(1., index=frame.index)
    true_gap = float(delta.mean())
    gap_se = ratio_mcse(delta, ones, strata)
    mean_missed_gain = delta[missed].mean()
    mean_benchmark = frame.loc[missed, 'best_gain_over_none'].mean()
    return {
        'runs': len(frame), 'partial_wins': int(win.sum()), 'complete_wins': int(lose.sum()),
        'policy_ties': int(frame.tie.sum()), 'value_ties': int((~win & ~lose).sum()),
        'partial_win_rate': win.mean(), 'missed': int(missed.sum()),
        'miss_rate_given_win': missed.sum() / win.sum(),
        'miss_rate_mcse': ratio_mcse(missed, win, strata),
        'mean_loss_given_miss': mean_missed_gain,
        'mean_best_gain_over_none_given_miss': mean_benchmark,
        'loss_fraction_of_benchmark_given_miss': mean_missed_gain / mean_benchmark,
        'misses_with_positive_estimate': int((missed & (frame.estimated_difference > 0)).sum()),
        'loss_mcse': ratio_mcse(delta * missed, missed, strata),
        'correct_adoptions': int((win & frame.select_partial).sum()),
        'false_adoptions': int(false_adoption.sum()),
        'false_adoption_rate_given_loss': false_adoption.sum() / lose.sum(),
        'all_run_loss_due_to_misses': (missed * delta).mean(),
        'mean_partial_regret': frame.partial_regret.mean(),
        'mean_complete_regret': frame.complete_regret.mean(),
        'mean_selected_regret': frame.selected_regret.mean(),
        'mean_partial_gain': true_gap, 'gain_mcse': gap_se,
        'gain_lo': true_gap - 1.96 * gap_se, 'gain_hi': true_gap + 1.96 * gap_se,
        'coverage_all': frame.lower_bound_covers.mean(),
        'non_ties': int(non_tie.sum()), 'coverage_non_ties': frame.loc[non_tie, 'lower_bound_covers'].mean(),
    }


def make_plot(cells):
    plt.rcParams.update({'font.size': 9, 'font.family': 'DejaVu Sans', 'pdf.fonttype': 42})
    fig, axs = plt.subplots(1, 2, figsize=(6.65, 2.45), sharex=True, sharey=True)
    colors = ['#145266', '#995527']
    for ax, (source, title), color in zip(axs, SOURCES.items(), colors):
        subset = cells.loc[source].reindex(SETTINGS)
        rows = np.arange(len(subset))[::-1]
        ax.axvline(0, color='#555555', lw=.8, ls='--', zorder=1)
        ax.errorbar(subset.mean_partial_gain * 1000, rows, xerr=subset.gain_mcse * 1960,
                    fmt='o', ms=4.7, capsize=2.6, lw=1.35, color=color, zorder=3)
        ax.set_title(title, fontsize=10, fontweight='bold', pad=7)
        ax.set_xticks([-6, -3, 0, 3, 6])
        ax.set_xlim(-7, 7)
        ax.set_ylim(-.45, 4.5)
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#e7e7e7', lw=.7)
        ax.spines[['left','right','top']].set_visible(False)
        ax.spines['bottom'].set_color('#999999')
        ax.tick_params(axis='y', length=0)
        ax.tick_params(axis='x', color='#777777', labelsize=8)
    axs[0].set_yticks(np.arange(5)[::-1], list(SETTINGS.values()), fontsize=8)
    fig.subplots_adjust(left=.30, right=.98, top=.84, bottom=.24, wspace=.13)
    fig.text(.64,.015,'Mean value gain from partial records (thousandths of an outcome unit)',
             ha='center', fontsize=8)
    fig.savefig(PAPER / 'policy_gain.pdf', bbox_inches='tight', pad_inches=.045,
                metadata={'CreationDate': None, 'ModDate': None})
    plt.close(fig)


def write_table_rows(pooled, cells):
    table = []
    detail = []
    for source, name in SOURCES.items():
        s = pooled.loc[source]
        table.append(
            f"{name} & {int(s.runs):,} & {int(s.partial_wins)} ({s.partial_win_rate:.1%})"
            f" & {int(s.missed)}/{int(s.partial_wins)} ({s.miss_rate_given_win:.1%})"
            f" & {s.mean_loss_given_miss:.4f} ({s.loss_mcse:.4f})"
        )
        for index, setting in enumerate(SETTINGS, 1):
            c = cells.loc[source, setting]
            detail.append(
                f"{name if index == 1 else ''} & S{index} & {int(c.runs)} & {int(c.policy_ties)}"
                f" & {int(c.partial_wins)} & {int(c.missed)}/{int(c.partial_wins)}"
                f" & {c.mean_loss_given_miss:.4f} & {c.mean_partial_regret:.4f}"
                f" & {c.mean_complete_regret:.4f} & {c.mean_selected_regret:.4f}"
            )
        if source == 'synthetic':
            detail[-1] += r' \\ \midrule'
    for filename, rows in [('policy_main_rows.tex', table), ('policy_detail_rows.tex', detail)]:
        formatted = [r.replace('%',r'\%') if r.endswith(r'\midrule')
                     else r.replace('%',r'\%') + r' \\' for r in rows]
        (PAPER / filename).write_text('\n'.join(formatted) + '\n')


def main():
    TABLES.mkdir(exist_ok=True)
    PAPER.mkdir(parents=True, exist_ok=True)
    aggregates = {}
    settings = {}
    for source in SOURCES:
        frame = read_results(source)
        aggregates[source] = summarize(frame)
        for key, group in frame.groupby('scenario', sort=False):
            settings[(source, key)] = summarize(group)
    pooled = pd.DataFrame.from_dict(aggregates, orient='index').rename_axis('experiment')
    cells = pd.DataFrame.from_dict(settings, orient='index')
    cells.index = pd.MultiIndex.from_tuples(cells.index, names=['experiment', 'scenario'])
    pooled.to_csv(TABLES / 'selector_pooled.csv')
    cells.to_csv(TABLES / 'selector_by_scenario.csv')
    flow = pd.read_csv(RESULTS / 'nhanes_cohort_flow.csv')
    rows = []
    for row in flow.itertuples():
        rows.append(f"{row.cycle}--{row.cycle+1} & {row.age40_79:,} & {row.analysis_records:,}"
                    f" & {row.statin_users:,} & {row.deaths_within10years:,}" + r" \\")
    (PAPER/'cohort_rows.tex').write_text('\n'.join(rows)+'\n')
    write_table_rows(pooled, cells)
    make_plot(cells)
    print(pooled[['runs', 'partial_wins', 'missed', 'miss_rate_given_win',
                  'mean_loss_given_miss', 'loss_mcse', 'mean_partial_gain', 'gain_mcse']].to_string())


if __name__ == '__main__':
    main()
