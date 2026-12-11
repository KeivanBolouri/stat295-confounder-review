"""Recreate the continuous-outcome acquisition sensitivity figure from matched runs."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def main():
    plt.rcParams['pdf.fonttype'] = 42
    path = ROOT / 'review/results/legacy_stability/replicates.csv.gz'
    rows = pd.read_csv(path, usecols=['n','sid','budget','rep','scoring','method','regret'])
    scores = rows.pivot(index=['n','sid','budget','rep','scoring'], columns='method', values='regret')
    gain = scores.uniform - scores.gap_full
    rep = gain.groupby(level=['n','scoring','rep']).mean()
    statistics = rep.groupby(level=['n','scoring']).agg(['mean','std','count'])
    statistics['mcse'] = statistics['std']/np.sqrt(statistics['count'])
    statistics.to_csv(ROOT/'output_tables/stability_contrasts.csv')
    styles = [('original', 'Original score', '#145266','o'),
              ('clip10', 'Weight cap of 10', '#995527','s'),
              ('regression_only', 'Regression only', '#585267','D')]
    fig,ax = plt.subplots(figsize=(5.5,2.5))
    ax.axhline(0,color='#555555',ls='--',lw=.9)
    for i,(score,label,color,marker) in enumerate(styles):
        group = statistics.xs(score,level='scoring').sort_index()
        ax.errorbar(np.arange(len(group))+(i-1)*.14,1000*group['mean'],
                    yerr=1960*group.mcse,fmt=marker,color=color,ms=5,
                    capsize=3,lw=1.3,label=label)
    ax.set_xticks([0,1],['1,500','6,000'])
    ax.set_xlim(-.48,1.48)
    ax.set_xlabel('Cohort size')
    ax.set_ylabel('Uniform minus Gap-full regret\n(thousandths of an outcome unit)',fontsize=8)
    ax.legend(loc='lower right',fontsize=8,frameon=False)
    ax.spines[['top','right']].set_visible(False)
    fig.tight_layout()
    fig.savefig(ROOT/'paper/review_stability.pdf',bbox_inches='tight',
                metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)


if __name__ == '__main__':
    main()
