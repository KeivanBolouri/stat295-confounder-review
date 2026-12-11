"""Generate reproducible scientific figures, a report, and an executed notebook."""
from pathlib import Path
import base64,contextlib,io,json,os,sys,textwrap
from xml.sax.saxutils import escape
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
FIG=ROOT/'results/figures'
NAVY='#17354D';TEAL='#087F8C';ORANGE='#CF762C';PURPLE='#766496';GRAY='#64748B'
LABELS=['High recording\nLow information','High recording\nHigh information',
        'Low recording\nLow information','Low recording\nHigh information','Weak overlap\nHigh information']


def style():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,
        'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':NAVY,
        'axes.edgecolor':'#94A3B8','text.color':NAVY,'xtick.color':GRAY,'ytick.color':GRAY,
        'figure.facecolor':'white','savefig.facecolor':'white','axes.titleweight':'bold'})


def savefig(fig,name):
    fig.savefig(FIG/f'{name}.png',dpi=210,bbox_inches='tight')
    fig.savefig(FIG/f'{name}.pdf',bbox_inches='tight')
    plt.close(fig)


def wilson(p,n,z=1.959964):
    if n==0:return np.nan,np.nan
    den=1+z*z/n
    center=(p+z*z/(2*n))/den
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return center-half,center+half


def benchmark_figure(summary,name):
    style();fig,(a,b)=plt.subplots(1,2,figsize=(12,4.2),gridspec_kw={'width_ratios':[1.65,1.]})
    xx=np.arange(len(summary));width=.19
    methods=[('partial_regret','Partial records',TEAL),('complete_regret','Weighted complete case',ORANGE),
             ('selected_regret','Selected policy',NAVY),('full_reference_regret','Fully observed reference',PURPLE)]
    for j,(key,label,color) in enumerate(methods):
        a.bar(xx+(j-1.5)*width,summary[f'mean_{key}'],width,
            yerr=1.96*summary[f'mcse_{key}'],capsize=2,color=color,label=label,alpha=.95)
    a.set_xticks(xx,LABELS,fontsize=8)
    a.set_ylabel('Mean regret (lower is better)')
    a.set_title('Policy quality',loc='left',pad=12)
    a.grid(axis='y',alpha=.18);a.set_axisbelow(True)
    a.legend(frameon=False,fontsize=7.7,ncol=2,loc='upper left')
    top=max(summary[[f'mean_{m[0]}' for m in methods]].max())
    a.set_ylim(0,max(.01,top*1.45))
    pp=summary.coverage_non_ties.to_numpy();nn=summary.non_tie_replicates.to_numpy()
    limits=[wilson(p,n) for p,n in zip(pp,nn)]
    yy=np.arange(len(pp))
    errors=np.maximum(0.,np.array([[p-l[0] for p,l in zip(pp,limits)],
        [l[1]-p for p,l in zip(pp,limits)]]))
    b.errorbar(pp,yy,xerr=errors,fmt='o',color=TEAL,capsize=3)
    b.axvline(.95,color=ORANGE,ls='--',lw=1.2,label='95% target')
    b.set_yticks(yy,[f'S{i+1} (n={n})' for i,n in enumerate(nn)])
    b.set_xlim(.65,1.015);b.set_ylim(-.6,len(pp)-.4);b.invert_yaxis()
    b.set_xlabel('Lower-bound coverage, excluding policy ties')
    b.set_title('Inference calibration',loc='left',pad=12)
    b.grid(axis='x',alpha=.18);b.legend(frameon=False,fontsize=8,loc='lower left')
    fig.tight_layout(w_pad=2.5)
    savefig(fig,name)


def observed_figure(values):
    style();fig,a=plt.subplots(figsize=(8,3.1))
    dd=values.copy();xx=np.arange(len(dd))
    a.errorbar(dd.estimated_value,xx,xerr=np.array([
               dd.estimated_value-dd.approx_lower95,dd.approx_upper95-dd.estimated_value]),
               fmt='o',color=TEAL,capsize=4)
    a.set_yticks(xx,['Partial-record policy','Complete-case policy','Selected policy','Treat none','Treat all'])
    a.invert_yaxis();a.set_xlabel('Estimated 10-year survival score (exploratory)')
    a.set_title('Observed NHANES: held-out PSU evaluation',loc='left')
    a.grid(axis='x',alpha=.2);fig.tight_layout()
    savefig(fig,'nhanes_observed_values')


def diagnostic_figure(synthetic,semi,patterns):
    style();fig,(a,b)=plt.subplots(1,2,figsize=(10,3.3))
    for ss,label,color in [(synthetic,'Synthetic',TEAL),(semi,'NHANES covariates',ORANGE)]:
        a.plot(range(1,6),ss.mean_complete_weight_ess,'o-',label=label,color=color)
    a.set_xticks(range(1,6),['S1','S2','S3','S4','S5']);a.set_ylabel('Mean training response-weight ESS')
    a.set_title('Effective complete-record information',loc='left');a.legend(frameon=False,fontsize=8)
    a.grid(axis='y',alpha=.2)
    b.bar(['Neither','BMI only','Both'],patterns.n,color=[GRAY,ORANGE,TEAL])
    for j,n in enumerate(patterns.n):b.text(j,n+100,f'{n:,}',ha='center',fontsize=9)
    b.set_ylim(0,patterns.n.max()*1.2);b.set_ylabel('Observed cohort records')
    b.set_title('NHANES recording patterns after coarsening',loc='left')
    fig.tight_layout(w_pad=3)
    savefig(fig,'diagnostics')


def math_image(expression,name,fontsize=15):
    fig=plt.figure(figsize=(9,.7))
    fig.text(.01,.45,'$'+expression+'$',fontsize=fontsize,ha='left',va='center',color=NAVY)
    fig.savefig(FIG/f'{name}.png',dpi=230,bbox_inches='tight',pad_inches=.08)
    plt.close(fig)


def fmt(x,d=4):
    return '-' if pd.isna(x) else f'{x:.{d}f}'


def pct(x):return '-' if pd.isna(x) else f'{100*x:.1f}%'


def markdown_table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+
                     ['| '+' | '.join(map(str,row))+' |' for row in rows])


def write_result_summary(syn,semi,real,meta,selection):
    out=['# Computed results','',
         'These results were generated by the supplied code. Fixed-policy values and regret are known only in the controlled experiments.','',
         '## Fully synthetic data','']
    out.append(markdown_table(['Scenario','Runs','Partial regret','CC regret','Selected regret','Coverage without ties','Non-ties'],[
        [f'S{i+1}',int(r.replicates),fmt(r.mean_partial_regret),fmt(r.mean_complete_regret),fmt(r.mean_selected_regret),pct(r.coverage_non_ties),int(r.non_tie_replicates)]
        for i,r in syn.iterrows()]))
    out+=['','S1/S2: high recording, low/high prognostic information. S3/S4: low recording, low/high information. S5: weak overlap with high information.','',
          '## Real NHANES covariates, simulated treatment/outcome/missingness','']
    out.append(markdown_table(['Scenario','Runs','Partial regret','CC regret','Selected regret','Coverage without ties','Non-ties'],[
        [f'S{i+1}',int(r.replicates),fmt(r.mean_partial_regret),fmt(r.mean_complete_regret),fmt(r.mean_selected_regret),pct(r.coverage_non_ties),int(r.non_tie_replicates)]
        for i,r in semi.iterrows()]))
    out+=['','## Observed NHANES treatment and outcome','',f'The cohort has {meta["n"]:,} records; {meta["n_covariate_complete"]:,} have complete BMI and income measurements.','']
    out.append(markdown_table(['Method','Estimated survival score','Approximate PSU SE','Experimental cutoff age'],[
        [r.method,fmt(r.estimated_value),fmt(r.approx_cluster_se),('treat none' if r.cutoff_age==np.inf else 'treat all' if r.cutoff_age==-np.inf else fmt(r.cutoff_age,1))]
        for _,r in real.iterrows()]))
    out+=['',f'Paired partial-minus-CC estimate: {fmt(selection["difference"])}; approximate one-sided lower bound: {fmt(selection["lower95"])}.','',
        'Observed-data interpretation is exploratory: treatment is prevalent statin use; pretreatment covariate timing, exchangeability, and sequential MAR are unverified. True value and regret are unknown. No clinical recommendation follows from these estimates.','',
        'The complete-case comparator uses staged response weights and retains required partial-record information for fitting those weights. It is not the pure CCMAR-coarsened estimator from the earlier paper.','',
        'See the report and METHODS.md for Monte Carlo uncertainty, non-tie coverage, assumptions, and limitations.']
    (ROOT/'RESULTS.md').write_text('\n'.join(out))


def build_pdf(syn,semi,real,meta,selection):
    from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Image,PageBreak,KeepTogether
    from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.lib.utils import ImageReader
    fonts=Path('/usr/share/fonts/truetype/dejavu')
    if fonts.exists():
        for name,file in [('Body','DejaVuSans.ttf'),('BodyBold','DejaVuSans-Bold.ttf'),('Serif','DejaVuSerif.ttf')]:
            pdfmetrics.registerFont(TTFont(name,str(fonts/file)))
        pdfmetrics.registerFontFamily('Body',normal='Body',bold='BodyBold')
    else:
        # Portable fallback; the report uses ASCII prose and rendered equations.
        from reportlab.pdfbase.pdfmetrics import registerFont,Font
        registerFont(Font('Body','Helvetica','WinAnsiEncoding'))
        registerFont(Font('BodyBold','Helvetica-Bold','WinAnsiEncoding'))
        registerFont(Font('Serif','Times-Roman','WinAnsiEncoding'))
        pdfmetrics.registerFontFamily('Body',normal='Body',bold='BodyBold')
    styles=getSampleStyleSheet()
    body=ParagraphStyle('ResearchBody',fontName='Body',fontSize=9.2,leading=13.4,textColor=colors.HexColor(NAVY),spaceAfter=7)
    small=ParagraphStyle('ResearchSmall',parent=body,fontSize=7.7,leading=10.7,spaceAfter=5)
    caption=ParagraphStyle('Caption',parent=small,textColor=colors.HexColor(GRAY),spaceAfter=8)
    h1=ParagraphStyle('ResearchHeading',fontName='BodyBold',fontSize=18,leading=23,spaceAfter=12,textColor=colors.HexColor(NAVY))
    h2=ParagraphStyle('ResearchSubheading',fontName='BodyBold',fontSize=10.2,leading=14,spaceBefore=6,spaceAfter=6,textColor=colors.HexColor(TEAL))
    title=ParagraphStyle('ResearchTitle',fontName='BodyBold',fontSize=25,leading=31,textColor=colors.HexColor(NAVY),spaceAfter=14)
    cell=ParagraphStyle('TableCell',parent=small,fontSize=7.4,leading=10.2,spaceAfter=0)
    headcell=ParagraphStyle('TableHead',parent=cell,fontName='BodyBold',textColor=colors.white)
    story=[];width=525.6
    P=lambda text,sty=body:Paragraph(text,sty)
    def add(text,sty=body):story.append(P(text,sty))
    def heading(text):add(text,h1)
    def sub(text):add(text,h2)
    def table(headers,rows,widths=None):
        content=[[P(escape(str(c)),headcell) for c in headers]]+[[P(escape(str(c)),cell) for c in row] for row in rows]
        t=Table(content,colWidths=widths or [width/len(headers)]*len(headers),repeatRows=1,hAlign='LEFT')
        t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor(NAVY)),
            ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#F2F7FA'),colors.white]),
            ('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),7),
            ('RIGHTPADDING',(0,0),(-1,-1),7),('TOPPADDING',(0,0),(-1,-1),6),
            ('BOTTOMPADDING',(0,0),(-1,-1),6),('LINEBELOW',(0,0),(-1,0),.5,colors.HexColor(TEAL))]))
        story.append(t);story.append(Spacer(1,9))
    def image(name,w=width):
        path=FIG/f'{name}.png';iw,ih=ImageReader(str(path)).getSize()
        story.append(Image(str(path),width=w,height=w*ih/iw,hAlign='LEFT'))
        story.append(Spacer(1,6))
    def page():story.append(PageBreak())
    def summary_rows(ss):
        return [[f'S{i+1}',int(r.replicates),fmt(r.mean_partial_regret),fmt(r.mean_complete_regret),
            fmt(r.mean_selected_regret),pct(r.coverage_non_ties),int(r.non_tie_replicates)] for i,r in ss.iterrows()]

    # Page 1: actual results and scope.
    add('STAT 295  /  WORKING ANALYSIS',h2)
    story.append(Spacer(1,11))
    add('When Partial Records<br/>Improve Treatment Decisions',title)
    add('A reproducible study with synthetic data, NHANES covariates, and an exploratory observed-data application.',body)
    add('Keivan Bolouri  |  Fall 2026  |  Prepared November 14, 2026',small)
    story.append(Spacer(1,12))
    sub('Research question')
    add('When do partially recorded confounders help us learn a treatment rule with higher value, and can independent evaluation tell us when to use that rule?')
    table(['Part','Computed analysis','Known policy truth?'],[
        ['1. Synthetic',f'{int(syn.replicates.sum()):,} runs; five prespecified scenarios; n=2,000 per run','Yes'],
        ['2. NHANES covariates',f'{int(semi.replicates.sum()):,} runs using {meta["n_covariate_complete"]:,} real covariate-complete records','Yes, for simulated outcomes'],
        ['3. Observed NHANES',f'{meta["n"]:,} cohort records; actual past-month statin use and 10-year survival','No']],[105,315,105.6])
    sub('What the runs show')
    wins=int((syn.mean_partial_regret<syn.mean_complete_regret).sum())
    add(f'Partial-record learning had lower mean regret than response-weighted complete-case learning in {wins} of the five fully synthetic scenarios. The estimated advantage is a finite-sample result for these specified learners, not a universal efficiency ordering.')
    wins2=int((semi.mean_partial_regret<semi.mean_complete_regret).sum())
    add(f'The NHANES-covariate benchmark favored partial-record learning in {wins2} of five scenarios. This benchmark retains real covariate structure while simulating treatment, outcome, and recording, so its policy values are known.')
    add('Confidence-bound calibration varies across scenarios. Coverage is also reported after removing exact policy ties, which otherwise make coverage look better. The conservative selector often keeps the complete-case policy because improvement is uncertain.')
    sub('Boundary of the real-data interpretation')
    add('The observed NHANES analysis is exploratory. Prevalent statin use, uncertain pretreatment covariate timing, unverified sequential MAR, and residual confounding prevent a validated interpretation as the effect of starting statins. No clinical treatment recommendation follows from the fitted age rules.')
    add('The archive contains code, raw public data, processed data, all replicate results, figures, checksums, tests, and an executed walkthrough notebook.',caption)
    page()

    # Page 2: method, with equations rendered as figures.
    heading('1. Policy value and missing records')
    add('A policy d(X) assigns a binary treatment using fully observed baseline features. Its value is the expected outcome under that rule; higher outcomes are better. The two additional confounders L1 and L2 help adjustment during learning but are not inputs required by the final policy.')
    image('equation_value',w=width*.74)
    add('Recording is ordered: R1 indicates L1 is available and R2 indicates both variables are available. The only patterns are (0,0), (1,0), and (1,1). Z0=(X,A,Y) is fully observed and Z1=(Z0,L1). Recording may depend on observed A and Y.',small)
    sub('An action-specific causal score')
    image('equation_g',w=width*.92)
    add('Here mu_a is the conditional outcome mean and p_a is the probability of action a given all confounders. Under the causal assumptions, averaging G_a identifies the mean potential outcome. The conditional projections Q1a and Q0a are E(G_a | Z1) and E(G_a | Z0). They are missing-data regressions, not multi-step RL action values.',small)
    sub('Retain the intermediate recording pattern')
    image('equation_h',w=width)
    add('The first term uses every record, the second uses records with L1, and the final term uses complete records. For a fixed policy, combine H0 and H1 according to d(X). This extends the ATE score transformation by linearity in policy weights [1].')
    sub('The exact comparator used in this project')
    image('equation_cc',w=width*.55)
    add('The comparator is response-weighted complete-case causal AIPW. Only complete records contribute final score terms, but the staged recording models use all information needed to estimate pi1 and pi2. Both policy learners share causal nuisance fits. This is not the pure CCMAR-coarsened augmented estimator from [1]; that paper\'s bound identity is not asserted for this practical comparison.')
    sub('Assumptions and fitting')
    add('Identification requires consistency, no unmeasured treatment confounding given (X,L1,L2), sequential MAR, and positive treatment and recording probabilities. Three-fold cross-fitting separates nuisance training from score evaluation. Treatment probabilities are clipped to [0.025,0.975]; recording probabilities have a lower clip of 0.05. Clipping stabilizes weights but may introduce bias.')
    page()

    # Page 3: synthetic design and actual summary.
    heading('2. Fully synthetic study')
    add('Each replicate has 2,000 records: 1,000 learn policies and 1,000 independently compare them. The common candidate class has 20 training-quantile cutoff rules, treat-all, and treat-none. A fully observed reference is evaluated separately and never supplies hidden information to the incomplete-data learners.')
    add('The four core settings cross high/low recording with low/high direct prognostic information in L1. A fifth stresses treatment overlap. Treatment depends on X, L1, and L2; the outcome has Gaussian noise and a treatment benefit that increases with X1. Recording depends on observed X, A, and Y. The main grid holds stage-two L1 dependence at zero to isolate a common-validity setting.',small)
    image('synthetic_results')
    add('Figure 1. Left: mean within-class regret; error bars are 1.96 Monte Carlo SEs. Right: one-sided lower-bound coverage among non-tied learned policies; intervals are Wilson Monte Carlo intervals. S1-S5 correspond to the left-panel order.',caption)
    table(['Case','Runs','Partial regret','CC regret','Selected regret','Coverage*','Non-ties'],summary_rows(syn),[48,42,82,82,82,83,106.6])
    add('* Coverage targets 95% for the lower bound on the value difference of two independently trained policies. Overall coverage including ties and two-sided 90% coverage are in the CSV files. Non-tie denominators are much smaller than the full replicate counts.',caption)
    add('Exact policy ties produce zero difference and zero standard error. Choose the partial-record policy only when its one-sided 95% lower bound is positive. This asymmetric evidence rule does not guarantee a 95% probability of choosing the better policy.')
    add('True policy differences are integrated analytically over X1, avoiding noise from a finite test sample. The smooth baseline is integrated by Gaussian quadrature. All replicate seeds and Monte Carlo SEs are saved.',small)
    add('Increasing the direct L1 outcome coefficient did not uniformly enlarge the policy-value gain. These runs do not establish a simple prognostic-information threshold for deciding when partial records help.',small)
    page()

    # Page 4: real covariates with controlled truth.
    heading('3. Benchmark with real NHANES covariates')
    add(f'The covariate pool contains {meta["n_covariate_complete"]:,} cohort records with age, sex, BMI, and income available. Survey weights define the empirical covariate distribution used for resampling. Treatment, outcome, and ordered MAR masks are then generated independently under prespecified laws.')
    add('The outcome is simulated utility, not observed survival and not an estimated statin effect. Policy values are evaluated over the entire weighted covariate pool. Results are conditional on that pool; they do not include uncertainty from drawing the original survey sample or claim representativeness after the complete-covariate restriction.',small)
    image('nhanes_semisynthetic_results')
    add('Figure 2. The same learner, selector, and five-scenario design applied to a weighted empirical population of real NHANES covariates. Error bars and coverage definitions match Figure 1.',caption)
    table(['Case','Runs','Partial regret','CC regret','Selected regret','Coverage*','Non-ties'],summary_rows(semi),[48,42,82,82,82,83,106.6])
    add('Coincident age quantiles are deduplicated, so the candidate class can contain fewer than 22 distinct cutoff policies. Both learners always receive exactly the same class within a replicate.',small)
    add('This stage assesses whether findings persist with realistic covariate dependence. It does not validate the treatment-effect law for real patients. Differences from the fully synthetic study reflect the covariate distribution as well as the stated semisynthetic treatment/outcome law.',small)
    page()

    # Page 5: provenance and feasibility.
    heading('4. NHANES observed-data feasibility audit')
    add('Public files for 1999-2000 through 2007-2008 were downloaded directly from CDC, joined by SEQN, and linked to the 2019 public-use mortality files. The official CDC fixed-width layout was used and validated. The archive retains exact URLs and SHA-256 checksums [3-5].')
    flow=pd.read_csv(ROOT/'results/nhanes_cohort_flow.csv')
    table(['Survey cycle','Age 40-79','Analysis n','Statin users','10-year deaths'],[
        [f'{int(r.cycle)}-{int(r.cycle)+1}',f'{int(r.age40_79):,}',f'{int(r.analysis_records):,}',f'{int(r.statin_users):,}',f'{int(r.deaths_within10years):,}']
        for _,r in flow.iterrows()],[100,100,105,110,110.6])
    add('Eligibility requires known treatment, known 10-year status, specified fully observed baseline features, and positive MEC weights. Unknown medication status is not recoded as untreated; structurally skipped smoking questions are handled explicitly. Early medication names RXD030/RXD240B are harmonized to the later RXDUSE/RXDDRUG names.',small)
    sub('Treatment, outcome, and covariates')
    table(['Role','Definition'],[
        ['Treatment A','Any recognized statin ingredient reported for prescription use in the past month.'],
        ['Outcome Y','Survival beyond 120 months from MEC examination; death at or before 120 months is Y=0.'],
        ['Fully observed X','Age, sex, smoking, diagnosed diabetes, CVD history, hypertension, race indicators, and survey-cycle indicators. The rule uses age only.'],
        ['Partially recorded L1/L2','Standardized BMI and income-to-poverty ratio. Income is hidden when BMI is unavailable.'],
        ['Weights','2/5 of WTMEC4YR for 1999-2002 and 1/5 of WTMEC2YR for 2003-2008 [6].']],[105,420.6])
    patterns=pd.read_csv(ROOT/'results/nhanes_native_patterns.csv')
    add(f'After monotone coarsening: {int(patterns.iloc[0].n):,} records have neither variable, {int(patterns.iloc[1].n):,} have BMI only, and {int(patterns.iloc[2].n):,} have both. Enforcing this structure hides {meta["income_values_hidden_to_enforce_monotonicity"]:,} originally observed income values. This is an analysis-induced order, not a verified clinical measurement protocol.')
    add('Current LDL is excluded as a pretreatment confounder because it can already reflect statin use. BMI, income, and other contemporary measurements also lack established timing before statin initiation. Public-use follow-up times can be perturbed, affecting threshold-based survival for some records. Linkage eligibility and analytic exclusions can change the target population.',small)
    page()

    # Page 6: observed results, clearly separated from known-truth claims.
    heading('5. Exploratory observed treatment and outcome')
    add(f'Training uses {selection["training_n"]:,} records in {selection["training_psus"]} PSUs; independent selection uses {selection["selection_n"]:,} records in {selection["selection_psus"]} disjoint PSUs. Nuisance cross-fitting is also grouped by PSU. Estimated values use the same sequential evaluator and survey weights.')
    image('nhanes_observed_values',w=width*.94)
    add('Figure 3. Exploratory held-out survival scores and approximate 95% PSU-clustered intervals. These are not validated clinical causal effects. Fully stratified survey-design and learned-policy uncertainty are not incorporated.',caption)
    table(['Policy learner','Experimental rule','Estimated value','Approx. SE'],[
        [r.method.replace('_',' '),('Treat none' if r.cutoff_age==np.inf else 'Treat all' if r.cutoff_age==-np.inf else f'Age > {r.cutoff_age:.1f}'),fmt(r.estimated_value),fmt(r.approx_cluster_se)]
        for _,r in real.iterrows()],[140,145,125,115.6])
    add(f'Paired partial-minus-complete-case difference: {selection["difference"]:.4f}; approximate SE: {selection["se"]:.4f}; one-sided lower bound: {selection["lower95"]:.4f}. The evidence rule selects <b>{escape(selection["selected_policy"])}</b>. This decision is conditional on the unverified identifying assumptions.')
    if selection['tie']:
        add('Both learners chose the same experimental rule. Their paired score difference is identically zero, so this observed comparison supplies no evidence of an advantage from retaining partial records.',small)
    sub('What can be concluded')
    add('The code can harmonize observed treatment, outcome, and partially recorded covariates, learn rules without requiring unavailable deployment features, and evaluate them on disjoint PSUs. True counterfactual policy values, regret, and interval coverage cannot be observed here and are deliberately left blank in the real-data tables.')
    add('The dataset does not establish exchangeability, MAR, or pretreatment covariate timing for a statin-initiation question. Prevalent-user selection, treatment changes after baseline, unmeasured clinical indications, and survey-design uncertainty remain material. The observed analysis is a reproducible illustration; the controlled experiments carry the known-truth methodological conclusions.')
    overlap=pd.read_csv(ROOT/'results/nhanes_overlap_summary.csv').query("phase == 'selection'").iloc[0]
    add(f'Estimated treatment probabilities are clipped in {pct(overlap.e_clipped_fraction)} of held-out complete records. The sensitivity table fixes policies and varies clips (0.01, 0.025, 0.05). Identical rules have zero paired differences at every clip; evaluate their value sensitivity separately.',small)
    page()

    # Page 7: code and checks.
    heading('6. Reproducibility and verification')
    add('All results are generated by the supplied Python source. The report and notebook read the saved result tables; the figures are standard Matplotlib scientific figures. No real-data treatment effect or missing result is replaced by an invented value.')
    sub('Core verification')
    add('The test suite verifies monotone masks and hidden-value removal; the oracle augmentation identity and known-value agreement; reduction to ordinary causal AIPW when all covariates are observed; exact-tie behavior; exclusion of hidden truth columns from nuisance features; and statin matching that does not mistake nystatin for a statin.')
    add('An exploratory quartile table relates training response-weight effective sample size to selection errors and true policy-value differences. It is descriptive, pooled across scenarios, and is not an independently validated screening rule (results/diagnostics_binned.csv).',small)
    validation=ROOT/'results/validation.json'
    if validation.exists():
        vv=json.loads(validation.read_text());add(f'Latest recorded validation: {vv.get("tests_run","-")} tests run; {vv.get("failures","-")} failures; {vv.get("errors","-")} errors.',small)
    table(['Module','Responsibility'],[
        ['src/estimators.py','Observed-data nuisance fitting and cross-fitted action scores'],
        ['src/synthetic.py / experiments.py','Synthetic law, oracle checks, Monte Carlo experiments, true policy values'],
        ['src/policies.py','Common policy class and paired independent selection'],
        ['src/nhanes.py / observed_analysis.py','Official downloads, harmonization, audit, observed-data illustration']],[205,320.6])
    sub('Reproduce the supplied analyses')
    for line in ['python -m pip install -r requirements.txt',
        'python -m unittest discover -s tests -v',
        'python run_project.py --stage synthetic --synthetic-reps 200',
        'python run_project.py --stage nhanes --nhanes-reps 100',
        'python run_project.py --stage real',
        'python run_project.py --stage report']:
        add(escape(line),ParagraphStyle('Command',parent=small,fontName='Courier',fontSize=8,leading=11,spaceAfter=4))
    add('Run from the project root. Python 3.12 was used. Four workers are the default; use --workers 1 on a smaller machine. Raw downloads are cached. Each scenario checkpoints the result tables, and failed replicates are recorded rather than silently retried.',small)
    sub('Remaining scientific work')
    add('A larger Monte Carlo study, additional sample sizes, model misspecification, and a compatible multiple-imputation comparator would strengthen the methodological analysis. A genuine treatment-initiation analysis needs a defensible time-zero, pretreatment covariates, an exposure strategy, and a fuller design-based uncertainty procedure. The present results do not establish these extensions.')
    page()

    # Page 8: references and interpretation checklist.
    heading('References and interpretation')
    refs=[
        '[1] Bolouri K. Efficient estimation and the cost of complete-case coarsening under monotone sequential MAR. arXiv:2609.17778 (2026). https://arxiv.org/abs/2609.17778',
        '[2] Athey S, Wager S. Policy Learning With Observational Data. Econometrica 89(1), 133-161 (2021). DOI: 10.3982/ECTA15732.',
        '[3] CDC/NCHS. Continuous NHANES public data files and codebooks, 1999-2008. Exact source URLs and SHA-256 hashes are in data/download_manifest.json.',
        '[4] CDC/NCHS. Codebook for the NCHS 2019 Public-Use Linked Mortality Files (April 28, 2022). https://www.cdc.gov/nchs/data/datalinkage/public-use-linked-mortality-files-data-dictionary.pdf',
        '[5] CDC/NCHS. Official R read-in program and 2019 public-use mortality files. https://ftp.cdc.gov/pub/Health_Statistics/NCHS/datalinkage/linked_mortality/',
        '[6] CDC/NCHS. NHANES Tutorials: Weighting Module. https://wwwn.cdc.gov/nchs/nhanes/tutorials/weighting.aspx']
    for ref in refs:add(escape(ref),small)
    sub('How to read the result files')
    add('<b>Regret</b> is the best true value within the shared candidate class minus a learned policy\'s true value. It is available only in controlled experiments. <b>Monte Carlo SE</b> quantifies simulation-run uncertainty. It is different from the sampling SE of a policy-value estimate.')
    add('<b>Non-tie coverage</b> excludes replicates where both learners choose the same rule. Ties otherwise contribute automatic coverage. <b>Selection error</b> counts choosing the worse of the two trained policies; it differs from falsely claiming a positive benefit for partial-record learning.')
    add('<b>Fully observed reference</b> uses hidden simulated confounders and is not available in practice. It never supplies nuisance predictions to the incomplete-data methods. <b>NHANES-covariate truth</b> is truth under a constructed treatment/outcome law, not observed clinical truth.')
    add('<b>Observed-data value</b> is an estimate under explicit, unverified causal and recording assumptions. It is not an observed counterfactual outcome. A long follow-up outcome does not turn this one-time treatment decision into a multi-step reinforcement-learning problem.')
    sub('Files for review')
    add('METHODS.md gives equations and exact design choices. RESULTS.md gives readable computed tables. The notebook explains the workflow in plain language. Raw public files, processed cohorts, overlap and truncation diagnostics, all replicate rows, and the source are included in the project archive.')
    add('Working analysis prepared November 14, 2026. Results should be discussed as evidence from the stated experiments, with the observed application kept separate from known-truth simulation claims.',caption)

    def footer(canvas,doc):
        canvas.saveState();canvas.setStrokeColor(colors.HexColor('#D6E1E8'));canvas.setLineWidth(.5)
        canvas.line(43.2,39,568.8,39)
        canvas.setFont('Body',7);canvas.setFillColor(colors.HexColor(GRAY))
        canvas.drawString(43.2,27,'Keivan Bolouri | STAT 295 | Reproducible working analysis')
        canvas.drawRightString(568.8,27,str(doc.page));canvas.restoreState()
    doc=SimpleDocTemplate(str(ROOT/'results/STAT295_Report.pdf'),pagesize=(612,792),
        leftMargin=43.2,rightMargin=43.2,topMargin=40,bottomMargin=49,
        title='When Partial Records Improve Treatment Decisions',author='Keivan Bolouri')
    doc.build(story,onFirstPage=footer,onLaterPages=footer)


def build_notebook():
    """Execute plain Python code cells and retain their real stdout/figures."""
    def md(s):return {'cell_type':'markdown','metadata':{},'source':s.splitlines(True)}
    def code(s):return {'cell_type':'code','metadata':{},'source':s.splitlines(True),'execution_count':None,'outputs':[]}
    cells=[
        md('# STAT 295: When Partial Records Improve Treatment Decisions\n\nKeivan Bolouri. This notebook walks through the supplied working analysis. Extract the full project archive before running it.\n\nThe project has one treatment decision. We compare learning from partial records with response-weighted complete-case learning. **A policy is a treatment rule; value is its expected outcome; regret is the value lost relative to the best rule in the same candidate class.**'),
        code("""from pathlib import Path
import os, sys
for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ.setdefault(key, '1')
ROOT = Path.cwd()
if not (ROOT / 'src').exists():
    ROOT = ROOT.parent
if not (ROOT / 'src').exists():
    raise RuntimeError('Run this notebook from the extracted project or notebooks folder.')
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from src.synthetic import SCENARIOS, make_synthetic
from src.experiments import one_replicate
print('Project folder:', ROOT.name)
"""),
        md('## 1. See the synthetic data\n\n`X1` and `X2` are fully observed baseline features. `A` is treatment and `Y` is outcome. `L1` and `L2` are confounders that may be missing. `R1=1` means L1 is recorded; `R2=1` means both are recorded. Missing values are actually removed before fitting the learners.\n\nThe separate `truth` object is used only to evaluate simulations and the fully observed reference.'),
        code("""observed, truth = make_synthetic(2000, SCENARIOS[3], seed=295)
print(observed.head(12).to_string(index=False))
print(); print('Recording patterns:')
print(observed.groupby(['R1', 'R2']).size().to_string())
print(); print('The learning table contains no mu0, mu1, or true propensity columns.')
"""),
        md('## 2. What the two learners do\n\nBoth choose among the same training-defined cutoff rules, treat-all, and treat-none. A cutoff rule treats if X1 exceeds its threshold.\n\nThe partial-record learner uses the sequential score\n\n$$H_a=Q_{0a}+\\frac{R_1}{\\pi_1}(Q_{1a}-Q_{0a})+\\frac{R_2}{\\pi_1\\pi_2}(G_a-Q_{1a}).$$\n\nThe comparator uses $H^{CC}_a=R_2G_a/(\\pi_1\\pi_2)$. Its final terms use only complete records; both methods retain the data needed to fit recording models. This is not a pure CCMAR-coarsened comparison.\n\nThe Q functions here are projection regressions for missing data, not multi-step RL Q-values.'),
        code("""# One additional illustrative run; it is not used in the main summary.
example = one_replicate(SCENARIOS[3], rep=99999, n=2000)
keys = ['policy_partial', 'policy_complete', 'policy_selected',
        'partial_true_value', 'complete_true_value', 'selected_true_value',
        'partial_regret', 'complete_regret', 'estimated_difference', 'lower95', 'tie']
print(pd.Series({k: example[k] for k in keys}).to_string())
"""),
        md('## 3. Read all synthetic runs\n\nEach scenario has 200 independent replicates. Every replicate uses 1,000 training records and 1,000 independent selection records. Both policies are evaluated with the same held-out sequential score. The partial-record policy is adopted only if the one-sided 95% lower bound on its advantage is positive.\n\nS1/S2: high recording and low/high information. S3/S4: low recording and low/high information. S5: weak overlap. Lower regret is better. A confidence-bound coverage target of 95% is distinct from a probability of selecting the better policy.'),
        code("""synthetic = pd.read_csv(ROOT / 'results/synthetic_summary.csv')
cols = ['scenario', 'replicates', 'mean_partial_regret', 'mean_complete_regret',
        'mean_selected_regret', 'coverage_non_ties', 'non_tie_replicates', 'rate_tie']
print(synthetic[cols].to_string(index=False))
"""),
        code("""fig, ax = plt.subplots(figsize=(12, 4.4))
ax.imshow(plt.imread(ROOT / 'results/figures/synthetic_results.png'))
ax.axis('off')
plt.tight_layout()
plt.show()
"""),
        md('## 4. Real NHANES covariates with known simulated outcomes\n\nThe second experiment samples real age, sex, BMI, and income values. Survey weights define a weighted empirical covariate population. Treatment, outcome, and ordered MAR masks are simulated. We therefore know each policy value under the constructed law. **These values are not estimated clinical statin effects.**'),
        code("""cohort = pd.read_csv(ROOT / 'data/processed/nhanes_observed_cohort.csv')
pool = pd.read_csv(ROOT / 'data/processed/nhanes_complete_covariates.csv')
print('Observed-data cohort:', len(cohort))
print('Complete covariate pool:', len(pool))
semi = pd.read_csv(ROOT / 'results/nhanes_semisynthetic_summary.csv')
print(semi[cols].to_string(index=False))
"""),
        code("""fig, ax = plt.subplots(figsize=(12, 4.4))
ax.imshow(plt.imread(ROOT / 'results/figures/nhanes_semisynthetic_results.png'))
ax.axis('off')
plt.tight_layout()
plt.show()
"""),
        md('## 5. Observed treatment and outcome\n\nThis separate illustration uses actual past-month statin use and 10-year survival from the public 2019 mortality linkage. Training and selection PSUs do not overlap. BMI and income availability are naturally incomplete; income is additionally hidden when BMI is unavailable to enforce the ordered model.\n\n**This is exploratory.** Prevalent use is not treatment initiation; pretreatment covariate timing, MAR, and no unmeasured confounding are unverified. Approximate cluster uncertainty is not a complete stratified survey analysis. True policy values and regret are unknown and remain blank.'),
        code("""flow = pd.read_csv(ROOT / 'results/nhanes_cohort_flow.csv')
patterns = pd.read_csv(ROOT / 'results/nhanes_native_patterns.csv')
print(flow.to_string(index=False))
print(); print('Recording patterns after explicit monotone coarsening:')
print(patterns.to_string(index=False))
"""),
        code("""real = pd.read_csv(ROOT / 'results/nhanes_observed_policy_values.csv')
print(real[['method', 'cutoff_age', 'estimated_value', 'approx_cluster_se',
            'true_value', 'true_regret']].to_string(index=False))
print(); print('Infinity means treat none; negative infinity means treat all.')
print('The age cutoffs are experimental rules, not clinical recommendations.')
"""),
        md('## 6. Inspect overlap and evaluator sensitivity\n\nVery small treatment or recording probabilities can make scores unstable. The real-data sensitivity table keeps the learned policies fixed and changes the evaluator\'s treatment-probability clipping threshold.'),
        code("""print(pd.read_csv(ROOT / 'results/nhanes_overlap_summary.csv').to_string(index=False))
print(); print('Evaluator clipping sensitivity:')
print(pd.read_csv(ROOT / 'results/nhanes_truncation_sensitivity.csv').to_string(index=False))
"""),
        md('## 7. Reproduce or extend\n\nFrom the project root, run:\n\n```bash\npython -m unittest discover -s tests -v\npython run_project.py --stage synthetic --synthetic-reps 200\npython run_project.py --stage nhanes --nhanes-reps 100\npython run_project.py --stage real\npython run_project.py --stage report\n```\n\n`METHODS.md` gives the exact data-generating laws and scores. `RESULTS.md` gives computed tables. The replicate CSVs include seeds, ties, selection errors, coverage, clipping, and effective sample sizes. Larger simulation runs, misspecification tests, and a compatible multiple-imputation comparator are useful extensions. A real causal statin-initiation analysis needs additional design work.')
    ]
    namespace={'__name__':'__main__'}
    count=0;old=Path.cwd()
    os.chdir(ROOT)
    try:
        for cell in cells:
            if cell['cell_type']!='code':continue
            count+=1;cell['execution_count']=count
            stream=io.StringIO()
            with contextlib.redirect_stdout(stream):exec(''.join(cell['source']),namespace)
            if stream.getvalue():cell['outputs'].append({'output_type':'stream','name':'stdout','text':stream.getvalue().splitlines(True)})
            for fignum in plt.get_fignums():
                fig=plt.figure(fignum);buf=io.BytesIO();fig.savefig(buf,format='png',dpi=140,bbox_inches='tight')
                cell['outputs'].append({'output_type':'display_data','data':{'image/png':base64.b64encode(buf.getvalue()).decode('ascii')},'metadata':{}})
            plt.close('all')
    finally:os.chdir(old)
    notebook={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
        'language_info':{'name':'python','version':sys.version.split()[0]},
        'project_note':'Code cells executed in Python against the supplied data and results.'},'nbformat':4,'nbformat_minor':5}
    for j,cell in enumerate(notebook['cells']):cell['id']=f'stat295-{j:03d}'
    path=ROOT/'notebooks/STAT295_Walkthrough.ipynb'
    path.write_text(json.dumps(notebook,indent=1))
    # Verify actual schema essentials and that execution did not emit error cells.
    checked=json.loads(path.read_text())
    assert all(c.get('execution_count') is not None for c in checked['cells'] if c['cell_type']=='code')
    assert not any(o.get('output_type')=='error' for c in checked['cells'] if c['cell_type']=='code' for o in c['outputs'])


def build_outputs():
    from .experiments import summarize
    from .synthetic import make_synthetic,SCENARIOS
    FIG.mkdir(parents=True,exist_ok=True)
    for source in ['synthetic','nhanes_semisynthetic']:
        rr=pd.read_csv(ROOT/f'results/{source}_replicates.csv')
        summarize(rr).to_csv(ROOT/f'results/{source}_summary.csv',index=False)
        failures=json.loads((ROOT/f'results/{source}_failures.json').read_text())
        if failures:raise RuntimeError(f'{source} contains failed replicates; review before reporting.')
    diagnostic_rows=[]
    for source in ['synthetic','nhanes_semisynthetic']:
        rr=pd.read_csv(ROOT/f'results/{source}_replicates.csv')
        rr['ess_quartile']=pd.qcut(rr.complete_weight_ess,4,labels=['Q1 lowest','Q2','Q3','Q4 highest'])
        for label,g in rr.groupby('ess_quartile',observed=True):
            diagnostic_rows.append({'source':source,'response_weight_ess_quartile':str(label),
                'replicates':len(g),'ess_min':g.complete_weight_ess.min(),'ess_max':g.complete_weight_ess.max(),
                'mean_ess':g.complete_weight_ess.mean(),'mean_true_partial_advantage':g.true_difference.mean(),
                'partial_better_rate':g.partial_is_better.mean(),'selected_worse_rate':g.selected_worse.mean(),
                'tie_rate':g.tie.mean(),'scope':'Descriptive pooled association; not a validated decision rule'})
    pd.DataFrame(diagnostic_rows).to_csv(ROOT/'results/diagnostics_binned.csv',index=False)
    syn=pd.read_csv(ROOT/'results/synthetic_summary.csv')
    semi=pd.read_csv(ROOT/'results/nhanes_semisynthetic_summary.csv')
    real=pd.read_csv(ROOT/'results/nhanes_observed_policy_values.csv')
    meta=json.loads((ROOT/'results/nhanes_metadata.json').read_text())
    selection=json.loads((ROOT/'results/nhanes_observed_selection.json').read_text())
    patterns=pd.read_csv(ROOT/'results/nhanes_native_patterns.csv')
    benchmark_figure(syn,'synthetic_results')
    benchmark_figure(semi,'nhanes_semisynthetic_results')
    observed_figure(real)
    diagnostic_figure(syn,semi,patterns)
    math_image(r'V(d)=\mathbb{E}\{Y(d(X))\},\qquad \mathrm{Reg}(d)=\max_{g\in\mathcal{D}}V(g)-V(d)','equation_value')
    math_image(r'G_a=\mu_a(V)+\frac{\mathbf{1}(A=a)}{p_a(V)}\{Y-\mu_a(V)\}','equation_g')
    math_image(r'H_a=Q_{0a}+\frac{R_1}{\pi_1}(Q_{1a}-Q_{0a})+\frac{R_2}{\pi_1\pi_2}(G_a-Q_{1a})','equation_h')
    math_image(r'H^{CC}_a=\frac{R_2}{\pi_1\pi_2}G_a','equation_cc')
    example,truth=make_synthetic(2000,SCENARIOS[3],295)
    example.to_csv(ROOT/'data/processed/synthetic_example_observed.csv',index=False)
    pd.DataFrame({'L1_full':truth['L1'],'L2_full':truth['L2'],
        'mu0':truth['mu0'],'mu1':truth['mu1'],'e_true':truth['e']}).to_csv(ROOT/'data/processed/synthetic_example_truth_DO_NOT_TRAIN_ON.csv',index=False)
    write_result_summary(syn,semi,real,meta,selection)
    build_pdf(syn,semi,real,meta,selection)
    build_notebook()
    print('Generated report, scientific figures, readable results, and executed notebook.',flush=True)
