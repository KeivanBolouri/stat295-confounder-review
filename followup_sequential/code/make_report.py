"""Generate a concise technical PDF and README directly from validation output."""
from pathlib import Path
import json,html
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,PageBreak,Image
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

ROOT=Path(__file__).resolve().parents[1]
LABEL={
 'uniform':'Uniform','if_neyman':'Original IF-Neyman','ods':'Balanced ODS',
 'wang_oe':'Wang OE','wang_cb':'Wang CB','gap_neyman':'Original gap-Neyman',
 'if_all_available':'IF: all available information',
 'sequential_if':'Sequential IF: full score',
 'sequential_if_original':'Sequential IF: original score',
 'sequential_gap':'Sequential gap: full score',
 'sequential_contrast':'NEW: sequential contrast',
 'oracle_gap_diagnostic':'Oracle-gap diagnostic',
}
CANDIDATE='sequential_contrast'

def main():
    summary=json.loads((ROOT/'results/summary.json').read_text())
    primary=summary['kinds']['primary']
    tables={k:{r['method']:r for r in v['pooled']} for k,v in summary['kinds'].items()}
    competitors=[m for m in tables['primary'] if m not in [CANDIDATE,'oracle_gap_diagnostic']]
    candidate=tables['primary'][CANDIDATE]
    best=min(competitors,key=lambda m:tables['primary'][m]['regret'])
    favorable=summary['primary_significant_favorable_comparators']
    unfavorable=summary['primary_significant_unfavorable_comparators']
    total=sum(v['manifest']['datasets'] for v in summary['kinds'].values())
    passed=summary['candidate_beats_all_primary_competitors']
    verdict=('The candidate meets the prespecified primary-grid criterion against all ten practical comparators.'
             if passed else 'The candidate does not meet the prespecified requirement to outperform all ten practical comparators.')
    result_text=(f"Primary-grid mean regret is {candidate['regret_pp']:.5f} percentage points for the candidate. "
                 f"The lowest comparator mean is {tables['primary'][best]['regret_pp']:.5f} for {LABEL[best]}. "
                 f"After Holm adjustment, {len(favorable)} comparisons favor the candidate and "
                 f"{len(unfavorable)} favor a comparator. These are Monte Carlo comparisons within this simulation grid.")
    result_text += (' The more elaborate criterion has no established advantage over the simpler '
                    'sequential gap control. The NHANES-based checks do not establish a consistent advantage.')
    lines=['# Sequential contrast acquisition: implemented research candidate','',
           verdict,'',result_text,'',
           '## What is supplied','',
           'The candidate algorithm, all twelve evaluated strategies, eighteen computational tests, '
           'the frozen protocol and source hashes, derived public NHANES data, all paired replicates, '
           'per-wave traces, summaries, and a four-page results note are included.',
           'The earlier final-project report and its results remain a separate study.','',
           '## Run','',
           'From this directory with Python 3.12:','',
           '    python -m pip install -r requirements.txt',
           '    python -m unittest discover -s tests -v',
           '    python code/demo.py','',
           'To regenerate analyses and the report from the saved validation files:','',
           '    python code/analyze.py',
           '    python code/make_report.py','',
           'To repeat the numerical validation, use a fresh copy without the existing validation result directories. '
           'The runner protects existing outputs against accidental overwrite:','',
           '    python code/experiment.py --kind primary --reps 200 --jobs 6',
           '    python code/experiment.py --kind stress --reps 100 --jobs 6',
           '    python code/experiment.py --kind plasmode --reps 100 --jobs 6',
           '    python code/experiment.py --kind observed --reps 100 --jobs 6','',
           'Opening multiprocessing as a script is required. The technical option --technical uses a '
           'separate seed and the first and last settings only. Technical runs are excluded from validation.',
           '','## Interpretation','',
           '- Positive comparator-minus-candidate regret gains favor the new algorithm.',
           '- The primary family includes all ten practical comparators; the oracle diagnostic is excluded.',
           '- Reported intervals describe simulation error, not clinical confidence or estimator coverage.',
           '- The observed NHANES experiment measures agreement with one fitted reference, not causal benefit.',
           '- Empirical-Bayes ensembles guide acquisition; they are not calibrated confidence sequences.',
           '- Fixed recording-pattern quotas and full completions define this experiment; L1-only actions are not tested.',
           '- No source or hyperparameter was changed in response to validation outcomes.',
           '- Sequential IF controls share the information, update schedule and final estimator with the candidate.',
           '- The oracle diagnostic provides true gaps only; it is not a globally optimal acquisition oracle.',
           '- Per-method timing records the acquisition loop and excludes precomputed static priorities; '
           'it is not a fair end-to-end speed benchmark.',
           '','## Files','',
           '- code/algorithm.py: visible sufficient statistics, planning ensemble, pairwise information and batching.',
           '- code/experiment.py: paired simulator and all controls.',
           '- code/baseline.py: unchanged source from the prior comparison.',
           '- code/analyze.py and code/make_report.py: reporting utilities.',
           '- tests/: eight new algorithm checks and ten inherited comparator checks.',
           '- protocol.md: fixed design and primary decision criterion.',
           '- METHOD.md: formulas, finite-ensemble identity and limitations.',
           '- results/: all validation outputs, traces, secondary sensitivities and technical runs.',
           '- provenance/freeze.json: source hashes fixed before validation.',
           '- provenance/verification.json: final package checks.',
           '- data/: derived public cohort and calibration arrays.',
           '',
           'The data are derived from the same public NHANES cohort as the previous study. '
           'Raw downloads are not bundled. Full metadata and implementation boundaries are retained.',
           '',
           'reportlab is needed only to regenerate the PDF; the numerical experiment does not depend on it. '
           'The report and analysis utilities were added after numerical freezing and do not change experiments.',
           '','## References','',
           'See METHOD.md for primary sources. Sequential experimental design and decision-theoretic acquisition '
           'are established ideas. Novelty and a regret guarantee for this specific candidate are unestablished.']
    (ROOT/'README.md').write_text('\n'.join(lines)+'\n')

    # Primary forest plot, using simultaneous rather than selected intervals.
    rows=[(m,primary['contrasts'][m]) for m in competitors]
    rows.sort(key=lambda x:x[1]['gain_pp'])
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42})
    fig,ax=plt.subplots(figsize=(7,4.1))
    for i,(m,v) in enumerate(rows):
        c='#2a7b65' if v['sim_lo_pp']>0 else '#a44d45' if v['sim_hi_pp']<0 else '#44647f'
        ax.errorbar(v['gain_pp'],i,xerr=[[v['gain_pp']-v['sim_lo_pp']],
                    [v['sim_hi_pp']-v['gain_pp']]],fmt='o',c=c,capsize=3,ms=4)
    ax.set_yticks(range(len(rows)),[LABEL[m] for m,_ in rows]);ax.axvline(0,c='#444444',lw=.8)
    ax.set_xlabel('Comparator regret minus candidate regret (percentage points)')
    ax.set_title('Primary-grid paired gains; simultaneous 95% Monte Carlo intervals')
    ax.grid(axis='x',alpha=.15);ax.spines[['top','right']].set_visible(False)
    fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(ROOT/'report'/f'primary_gains.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)

    fonts=Path('/usr/share/fonts/truetype/dejavu')
    for name,file in [('DV','DejaVuSans.ttf'),('DV-Bold','DejaVuSans-Bold.ttf'),('DV-Italic','DejaVuSans-Oblique.ttf')]:
        pdfmetrics.registerFont(TTFont(name,str(fonts/file)))
    # Table flowables may select the default font between embedded paragraphs.
    pdfmetrics.registerFont(TTFont('Helvetica',str(fonts/'DejaVuSans.ttf')))
    pdfmetrics.registerFontFamily('DV',normal='DV',bold='DV-Bold',italic='DV-Italic',boldItalic='DV-Bold')
    styles=getSampleStyleSheet()
    styles.add(ParagraphStyle(name='Body',fontName='DV',fontSize=9,leading=13,spaceAfter=7))
    styles.add(ParagraphStyle(name='SmallNote',fontName='DV',fontSize=8,leading=11,spaceAfter=5))
    styles.add(ParagraphStyle(name='ReportTitle',fontName='DV-Bold',fontSize=20,leading=25,spaceAfter=14))
    styles.add(ParagraphStyle(name='SectionTitle',fontName='DV-Bold',fontSize=12,leading=16,spaceBefore=8,spaceAfter=8))
    styles.add(ParagraphStyle(name='Cell',fontName='DV',fontSize=7.6,leading=10))
    def P(s,style='Body'):return Paragraph(s,styles[style])
    def table(data,widths,highlight=None):
        arr=[[P(html.escape(str(x)),'Cell') for x in row] for row in data]
        t=Table(arr,colWidths=widths,repeatRows=1,hAlign='LEFT')
        commands=[('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e7edf2')),
          ('LINEBELOW',(0,0),(-1,0),.6,colors.HexColor('#718599')),
          ('VALIGN',(0,0),(-1,-1),'TOP'),('TOPPADDING',(0,0),(-1,-1),6),
          ('BOTTOMPADDING',(0,0),(-1,-1),6),('LEFTPADDING',(0,0),(-1,-1),7),
          ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#f7f9fa')])]
        if highlight is not None:commands.append(('BACKGROUND',(0,highlight),(-1,highlight),colors.HexColor('#dcecf4')))
        t.setStyle(TableStyle(commands));return t
    story=[]
    story += [P('Sequential contrast acquisition','ReportTitle'),
              P('Algorithm implementation and fresh validation | 15 November 2026','SmallNote'),
              P('Prepared for Keivan Bolouri, STAT 295. Unsubmitted development study.','SmallNote'),
              P('1. Main result','SectionTitle'),P('<b>'+verdict+'</b>'),P(result_text),
              P(f'The frozen run evaluated {total:,} paired cohorts or masks. The primary experiment '
                'contains 48 settings with 200 replications each. All comparisons use equal paid '
                'review costs, equal completed-record counts and the same final estimator.')]
    data=[['Method','Mean regret (pp)','Nonoptimal (%)','Mean updates']]
    for m,r in tables['primary'].items():
        data.append([LABEL[m],f"{r['regret_pp']:.5f}",f"{100*r['wrong']:.2f}",f"{r['waves']:.1f}"])
    highlight=1+list(tables['primary']).index(CANDIDATE)
    story.append(table(data,[222,84,90,104],highlight))
    story += [Spacer(1,9),P('Lower regret is preferable. The oracle-gap row is diagnostic and cannot be used '
                'in practice. “Original” methods preserve the previous study’s disclosed adaptations. '
                'The smallest observed mean does not by itself establish a statistically better method.','SmallNote'),
              PageBreak(),P('2. Comparisons with all practical baselines','SectionTitle'),
              Image(str(ROOT/'report/primary_gains.png'),width=500,height=293),
              P('Positive gains favor the candidate. Intervals simultaneously cover the ten primary '
                'paired Monte Carlo contrasts using a Bonferroni correction. Decisions also use '
                'two-sided Holm-adjusted tests. These quantify simulation error for the fixed grid.','SmallNote')]
    data=[['Comparator','Gain (pp)','95% MC interval','Holm p']]
    for m in competitors:
        v=primary['contrasts'][m]
        data.append([LABEL[m],f"{v['gain_pp']:+.5f}",f"[{v['lo_pp']:+.5f}, {v['hi_pp']:+.5f}]",
                     f"{v['p_mc_holm']:.3g}"])
    story.append(table(data,[212,70,142,76]))
    story += [P('The table intervals are ordinary 95% Monte Carlo intervals; the plot uses simultaneous '
                'intervals. Oracle gaps are excluded from both the ten-test family and the success criterion.',
                'SmallNote'),PageBreak(),P('3. Held-out stress and NHANES-based checks','SectionTitle')]
    data=[['Experiment','Candidate','Original IF','Sequential IF','Uniform']]
    for kind,name in [('primary','Primary synthetic'),('stress','Near ties / heterogeneous effects'),
                      ('plasmode','NHANES-calibrated simulation'),('observed','NHANES observed reference')]:
        t=tables[kind]
        data.append([name,*[f"{t[m]['regret_pp']:.5f}" for m in [CANDIDATE,'if_neyman','sequential_if','uniform']]])
    story += [table(data,[216,71,71,71,71]),Spacer(1,9),
              P('Values are mean regret or reference loss in percentage points. Secondary results are '
                'descriptive; the primary Holm family does not establish significance for these experiments.'),
              P('The stress panel adds small mean effects, confounder-dependent treatment effects and exact '
                'ties. The calibrated NHANES simulation uses imposed effects and known simulator truth. '
                'The observed masking experiment retains real treatment and outcome but compares with one '
                'fitted full-data functional. It provides no established clinical treatment benefit.'),
              P('Estimator sensitivity','SectionTitle')]
    data=[['Final smoothing','Primary: candidate','Primary: seq. IF','Plasmode: candidate','Plasmode: seq. IF']]
    for strength in [.5,2.,8.]:
        entries=[]
        for kind in ['primary','plasmode']:
            sens=pd.DataFrame(summary['kinds'][kind]['sensitivity'])
            for m in [CANDIDATE,'sequential_if']:
                entries.append(f"{100*sens[(sens.strength==strength)&(sens.method==m)].regret.iloc[0]:.5f}")
        data.append([strength,*entries])
    story += [table(data,[84,104,104,104,104]),Spacer(1,9),
              P('Only the final estimator smoothing changes in this table. Acquisition and planning use the '
                'same fixed strength 2. This is not a sensitivity analysis of every planning hyperparameter.'),
              P('Computation and verification','SectionTitle'),
              P('All eighteen computational tests passed: eight candidate-specific checks and ten inherited '
                'comparator checks. They cover hidden-data masking, sufficient-statistic updates, equality '
                'to the original point estimator, a total-variance identity, conditional reveal likelihoods, '
                'type-score agreement, budgets and deterministic replay. Source hashes were fixed before '
                'the fresh validation seed and checked again during analysis.'),
              P('Per-method loop times in the data exclude precomputed static priorities. They must not be '
                'interpreted as an end-to-end speed comparison.','SmallNote'),PageBreak(),
              P('4. Algorithm and limits of the evidence','SectionTitle')]
    for text in [
      '<b>Fit from visible information.</b> Use the shared paid pilot and all already observed fields to '
      'estimate the bounded conditional joint model.',
      '<b>Represent competing decisions.</b> Draw 128 conditional-probability ensembles and compute all '
      'six policy values jointly. Soft winner frequencies retain several plausible rules.',
      '<b>Score possible reviews.</b> Measure how each observable reveal could reduce the ensemble '
      'variance of each policy-value difference. Weight pairs by decision-boundary curvature and relevance.',
      '<b>Review and update.</b> Complete at most 64 charts, with a 10% random component within each '
      'recording pattern. Refit after actual reveals; retain the matched cost and completion quotas.',
      '<b>Make the final decision.</b> Select the rule using the same point estimator used by every comparator.']:
        story.append(P(text))
    story += [P('What is mathematically established','SectionTitle'),
              P('For an ensemble difference D and reveal likelihood L(z), the information term is '
                'sum_z Cov(D,L(z)) squared divided by E[L(z)]. By total variance, it equals the current '
                'ensemble variance minus its expected value after the reveal. This identity is exact '
                'for the empirical planning ensemble and is checked numerically.'),
              P('What is not established','SectionTitle'),
              P('The ensemble uses an estimated pooled prior and omits uncertainty in the cheap empirical '
                'law. Its probabilities are not calibrated frequentist confidence bounds. The multi-policy '
                'weight, greedy batching and point-estimator link are approximate. No general regret bound, '
                'optimality claim, coverage guarantee or publication novelty is established. Fixed pattern '
                'quotas and full completions also limit the action space.'),
              P('Primary references','SectionTitle'),
              P('Wang et al. (2020). Confounding Feature Acquisition for Causal Effect Estimation. '
                'PMLR 136:379-396. https://proceedings.mlr.press/v136/wang20a.html','SmallNote'),
              P('Chen and Lumley (2020). Optimal multiwave sampling for regression modeling in two-phase '
                'designs. Statistics in Medicine 39:4912-4921. doi:10.1002/sim.8760.','SmallNote'),
              P('Fiez et al. (2019). Sequential Experimental Design for Transductive Linear Bandits. '
                'NeurIPS 32. The cited methods provide related prior principles; their theorems are not '
                'claimed for this implementation.','SmallNote'),
              P('AI assistance was used in implementation, analysis and drafting. Independent methodological '
                'review is needed before a journal or conference submission.','SmallNote')]
    target=ROOT/'report/STAT295_Sequential_Acquisition_Results.pdf'
    def footer(canvas,doc):
        canvas.saveState();canvas.setStrokeColor(colors.HexColor('#b5c2cc'))
        canvas.line(44,39,568,39);canvas.setFont('DV',7)
        canvas.drawString(44,27,'STAT 295 | Research candidate | 15 November 2026')
        canvas.drawRightString(568,27,str(doc.page));canvas.restoreState()
    doc=SimpleDocTemplate(str(target),pagesize=(612,792),rightMargin=56,leftMargin=56,
        topMargin=43,bottomMargin=53,initialFontName='DV',
        title='Sequential contrast acquisition: implementation and validation',
        author='Prepared for Keivan Bolouri',subject='Unsubmitted algorithm development study')
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    print(target)

if __name__=='__main__':
    main()
