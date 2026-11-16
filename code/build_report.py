from pathlib import Path
import json
import shutil
import numpy as np
import pandas as pd
from study import ROOT,METHODS
LABEL={'uniform':'Uniform','if_neyman':'IF--Neyman','ods':'Balanced ODS','wang_oe':'Wang OE','wang_cb':'Wang CB','gap_neyman':'Gap--Neyman'}

def interval(v):
    lo,hi=v['lo']*100,v['hi']*100
    return f"[{lo:.5f}, {hi:.5f}]"

def scientific_math(value):
    mantissa,exponent=f"{value:.2e}".split('e')
    return "$"+mantissa+r"\times10^{"+str(int(exponent))+"}$"

def main():
    s=json.loads((ROOT/'results/summary.json').read_text())
    p={r['method']:r for r in s['synthetic']['pooled']}
    gain=s['synthetic']['contrasts']['if_neyman']
    tokens={'UNIFORM_PP':f"{p['uniform']['regret']*100:.5f}",'IF_PP':f"{p['if_neyman']['regret']*100:.5f}",
            'IF_GAIN_PP':f"{gain['mean']*100:.5f}",
            'IF_REL':f"{100*gain['mean']/p['uniform']['regret']:.2f}",
            'OE_GAIN_PP':f"{s['synthetic']['contrasts']['wang_oe']['mean']*100:.5f}",
            'CB_GAIN_PP':f"{s['synthetic']['contrasts']['wang_cb']['mean']*100:.5f}",
            'NEW_ROWS':f"{sum(s[k]['rows'] for k in ['synthetic','plasmode','observed']):,}"}
    tokens['IF_CI_TEXT']=interval(gain)
    tokens['IF_P']=scientific_math(gain['p_mc_holm'])
    # The exploratory gap-versus-IF comparison retains within-draw pairing.
    d=pd.read_csv(ROOT/'results/synthetic/replicates.csv.gz',
                  usecols=['sid','rep','lambda','reuse','method','regret'])
    d=d[(d['lambda']==2)&d.reuse]
    q=d.pivot(index=['sid','rep'],columns='method',values='regret')
    delta=(q.if_neyman-q.gap_neyman).groupby(level='rep').mean()
    se=delta.std(ddof=1)/np.sqrt(len(delta))
    gap=dict(mean=float(delta.mean()),lo=float(delta.mean()-1.96*se),
             hi=float(delta.mean()+1.96*se))
    tokens['GAP_IF_PP']=f"{gap['mean']*100:.5f}"
    tokens['GAP_IF_CI']=interval(gap)
    reuse=s['synthetic']['reuse_reductions']['uniform']
    tokens['REUSE_PP']=f"{reuse['mean']*100:.5f}"
    tokens['REUSE_CI']=interval(reuse)
    pl=s['plasmode']['contrasts']['if_neyman']
    tokens['PLASMODE_GAIN_PP']=f"{pl['mean']*100:.5f}"
    tokens['PLASMODE_CI']=interval(pl)
    for kind,prefix in [('synthetic','SYN'),('plasmode','PL')]:
        robust=pd.read_csv(ROOT/f'results/{kind}/smoothing_sensitivity.csv')
        robust=robust.pivot(index='lambda',columns='method',values='regret')
        for strength,suffix in [(.5,'HALF'),(8.,'EIGHT')]:
            value=100*(robust.loc[strength,'uniform']-robust.loc[strength,'if_neyman'])
            tokens[f'{prefix}_IF_{suffix}_PP']=f'{value:.5f}'
    tokens['PRIMARY_ROWS']='\n'.join(f"{LABEL[m]} & {p[m]['regret']*100:.5f} & {p[m]['regret_mcse']*100:.5f} & {p[m]['wrong']*100:.2f} & {np.sqrt(p[m]['tau_mse']):.4f} & {p[m]['tau_bias']*100:.3f} \\\\" for m in METHODS)
    t=pd.read_csv(ROOT/'results/legacy_stability/summary.csv')
    r=[]
    for m in ['uniform','ate_full','disagreement','gap_full']:
        v=[t[(t.n==n)&(t.method==m)&(t.scoring==sc)].regret.iloc[0] for n in [1500,6000] for sc in ['original','clip10']]
        r.append(('ATE-full' if m=='ate_full' else m.replace('_','-').capitalize())+' & '+' & '.join(f'{x:.6f}' for x in v)+r' \\')
    tokens['LEGACY_ROWS']='\n'.join(r)
    a={r['method']:r for r in s['plasmode']['pooled']};b={r['method']:r for r in s['observed']['pooled']}
    tokens['OBS_UNIFORM_PP']=f"{b['uniform']['regret']*100:.5f}"
    tokens['OBS_OE_PP']=f"{b['wang_oe']['regret']*100:.5f}"
    tokens['REAL_ROWS']='\n'.join(f"{LABEL[m]} & {a[m]['regret']*100:.5f} & {a[m]['wrong']*100:.2f} & {b[m]['regret']*100:.5f} & {b[m]['wrong']*100:.2f} \\\\" for m in METHODS)
    fu=json.loads((ROOT/'followup_sequential/results/summary.json').read_text())
    kinds=fu['kinds']
    primary=kinds['primary']
    means={kind:{r['method']:r['regret_pp'] for r in value['pooled']}
           for kind,value in kinds.items()}
    candidate='sequential_contrast'
    methods=primary['manifest']['methods']
    comparators=[m for m in methods if m not in [candidate,'oracle_gap_diagnostic']]
    assert len(comparators)==10 and fu['primary_family_size']==10
    assert len(fu['primary_significant_favorable_comparators'])==9
    labels={
        'uniform':'Uniform','if_neyman':'Original IF--Neyman','ods':'Balanced ODS',
        'wang_oe':'Wang OE','wang_cb':'Wang CB','gap_neyman':'Original gap--Neyman',
        'if_all_available':'IF, all available information',
        'sequential_if':'Sequential IF, full score',
        'sequential_if_original':'Sequential IF, original score',
        'sequential_gap':'Sequential gap, full score',
        candidate:'Sequential contrast','oracle_gap_diagnostic':'Oracle-gap diagnostic'}
    selected=['uniform','wang_oe','if_neyman','gap_neyman','oracle_gap_diagnostic',
              'sequential_if','sequential_gap',candidate]
    short=dict(labels,if_neyman='IF--Neyman',gap_neyman='Gap--Neyman',
               sequential_if='Sequential IF',sequential_gap='Sequential gap')
    def rows(order,names,digits):
        return '\n'.join(names[m]+' & '+' & '.join(
            format(means[kind][m],f'.{digits}f')
            for kind in ['primary','stress','plasmode','observed'])+r' \\'
            for m in order)
    tokens['FU_SELECTED_ROWS']=rows(selected,short,4)
    tokens['FU_ALL_ROWS']=rows(methods,labels,5)
    def mc_interval(value,precision):
        return f"[{value['lo_pp']:.{precision}f}, {value['hi_pp']:.{precision}f}]"
    gap_gain=primary['contrasts']['gap_neyman']
    uniform_gain=primary['contrasts']['uniform']
    seq_difference=primary['contrasts']['sequential_gap']
    assert seq_difference['lo_pp']<0<seq_difference['hi_pp']
    assert seq_difference['p_mc_holm']>.05
    tokens.update(
        FU_GAP_GAIN=f"{gap_gain['gain_pp']:.4f}",
        FU_GAP_CI=mc_interval(gap_gain,4),
        FU_GAP_REL=f"{100*gap_gain['gain_pp']/means['primary']['gap_neyman']:.1f}",
        FU_UNIFORM_GAIN=f"{uniform_gain['gain_pp']:.4f}",
        FU_UNIFORM_REL=f"{100*uniform_gain['gain_pp']/means['primary']['uniform']:.1f}",
        FU_SEQ_DIFF=f"{seq_difference['gain_pp']:.4f}",
        FU_SEQ_CI=mc_interval(seq_difference,4),
        FU_SEQ_GAP_REL_ABSTRACT=f"{100*(means['primary']['gap_neyman']-means['primary']['sequential_gap'])/means['primary']['gap_neyman']:.0f}")
    contrasts=[]
    dollar=chr(36)
    for method in comparators:
        value=primary['contrasts'][method]
        adjusted=value['p_mc_holm']
        ptext=scientific_math(adjusted) if adjusted<.001 else dollar+f"{adjusted:.3g}"+dollar
        contrasts.append(
            labels[method]+" & "+dollar+f"{value['gain_pp']:+.5f}"+dollar+" & "
            +dollar+f"[{value['lo_pp']:+.5f}, {value['hi_pp']:+.5f}]"+dollar+f" & {ptext} & "
            +dollar+f"[{value['sim_lo_pp']:+.5f}, {value['sim_hi_pp']:+.5f}]"+dollar+r' \\')
    tokens['FU_CONTRAST_ROWS']='\n'.join(contrasts)
    for stem in ['manuscript','followup','followup_appendix']:
        tex=(ROOT/f'report/{stem}.tex.in').read_text()
        for k,v in tokens.items():tex=tex.replace('@@'+k+'@@',v)
        assert '@@' not in tex,stem
        (ROOT/f'report/{stem}.tex').write_text(tex)
    for source,target in [('synthetic_size','fig1'),('legacy_bridge','fig2'),
                          ('reference_uncertainty','fig3'),('smoothing_sensitivity','fig4')]:
        shutil.copy2(ROOT/'figures'/f'{source}.pdf',ROOT/'report'/f'{target}.pdf')
    numbers={'source':'archived replicate files and results/summary.json',
             'primary_if_gain':gain,'gap_versus_if_exploratory':gap,
             'pilot_reuse_uniform':reuse,'plasmode_if_gain':pl,
             'report_tokens':tokens}
    (ROOT/'provenance/submission_manuscript_numbers.json').write_text(json.dumps(numbers,indent=2)+'\n')
    (ROOT/'provenance/integrated_followup_numbers.json').write_text(json.dumps(
        {'source':'followup_sequential/results/summary.json',
         'methods':methods,'comparator_family':comparators,
         'tokens':{k:v for k,v in tokens.items() if k.startswith('FU_')}},
        indent=2)+'\n')
    print('Manuscript source generated from result summaries.')

if __name__=='__main__':main()
