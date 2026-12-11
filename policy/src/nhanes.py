"""Download and audit public NHANES records; never invent unavailable data.

Observed statin use and linked 10-year survival form an exploratory application.
The causal interpretation is explicitly limited by prevalent treatment and
unverified pretreatment timing/MAR. The controlled benchmark uses real NHANES
covariates but simulated A, Y, and recording indicators.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib,json,re,urllib.request,time
import numpy as np
import pandas as pd


ROOT=Path(__file__).resolve().parents[1]
CYCLES=[(1999,''),(2001,'_B'),(2003,'_C'),(2005,'_D'),(2007,'_E')]
COMPONENTS=['DEMO','BMX','RXQ_RX','SMQ','DIQ','MCQ','BPQ']
STATINS=('ATORVASTATIN','CERIVASTATIN','FLUVASTATIN','LOVASTATIN',
         'PITAVASTATIN','PRAVASTATIN','ROSUVASTATIN','SIMVASTATIN')
STATIN_RE=re.compile(r'\b(?:'+ '|'.join(STATINS)+r')\b',re.I)


def fetch_one(url,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    last=None
    for attempt in range(3):
        try:
            if path.exists() and path.stat().st_size>100:
                data=path.read_bytes()
            else:
                req=urllib.request.Request(url,headers={'User-Agent':'STAT295-reproducible-research/1.0'})
                with urllib.request.urlopen(req,timeout=45) as r:
                    data=r.read()
                if path.suffix.lower()=='.xpt' and not data.startswith(b'HEADER RECORD'):
                    raise ValueError('Download is not a SAS transport file.')
                if path.suffix.lower()=='.dat' and b'<html' in data[:1000].lower():
                    raise ValueError('Download is an HTML error page.')
                path.write_bytes(data)
            return {'url':url,'file':str(path.relative_to(ROOT)),
                    'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest(),'status':'ok'}
        except Exception as e:
            last=f'{type(e).__name__}: {e}'
            time.sleep(.3*(attempt+1))
    return {'url':url,'file':str(path.relative_to(ROOT)),'status':'failed','error':last}


def download_all():
    tasks=[]
    for year,suffix in CYCLES:
        for prefix in COMPONENTS:
            name=f'{prefix}{suffix}.xpt'
            tasks.append((f'https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{name}',ROOT/'data/raw'/name))
        name=f'NHANES_{year}_{year+1}_MORT_2019_PUBLIC.dat'
        tasks.append((f'https://ftp.cdc.gov/pub/Health_Statistics/NCHS/datalinkage/linked_mortality/{name}',ROOT/'data/raw'/name))
    tasks.append(('https://ftp.cdc.gov/pub/Health_Statistics/NCHS/datalinkage/linked_mortality/R_ReadInProgramAllSurveys.R',ROOT/'references/CDC_mortality_readin.R'))
    results=[]
    with ThreadPoolExecutor(max_workers=6) as pool:
        fs=[pool.submit(fetch_one,*t) for t in tasks]
        for f in as_completed(fs):
            r=f.result();results.append(r)
            print(r['status'],r['file'],flush=True)
    results=sorted(results,key=lambda x:x['file'])
    (ROOT/'data/download_manifest.json').write_text(json.dumps(results,indent=2))
    failures=[r for r in results if r['status']!='ok']
    if failures:
        raise RuntimeError('Some official files failed. Inspect data/download_manifest.json; no synthetic replacement was made.')
    return results


def sas(name):
    d=pd.read_sas(ROOT/'data/raw'/name,format='xport',encoding='utf-8')
    d['SEQN']=d.SEQN.astype(int)
    return d


def medications(d):
    # CDC changed medication variable names after 2001-2002.
    d=d.rename(columns={'RXD030':'RXDUSE','RXD240B':'RXDDRUG'})
    def summarize(g):
        names=g.RXDDRUG.fillna('').astype(str).str.upper()
        recognized=names.str.contains(STATIN_RE)
        if recognized.any():
            return 1.
        if (g.RXDUSE==2).any():
            return 0.
        unknown=names.str.fullmatch(r'\s*(?:55555|77777|99999)?\s*')
        if (g.RXDUSE==1).any() and not unknown.any():
            return 0.
        return np.nan
    a=d.groupby('SEQN',sort=False).apply(summarize,include_groups=False).rename('statin')
    return a


def mortality(year):
    # CDC's official fixed-width layout (R_ReadInProgramAllSurveys.R).
    cols=[(0,6),(14,15),(15,16),(16,19),(19,20),(20,21),(42,45),(45,48)]
    names=['SEQN','ELIGSTAT','MORTSTAT','UCOD_LEADING','DIABETES_DEATH','HYPERTEN_DEATH','PERMTH_INT','PERMTH_EXM']
    d=pd.read_fwf(ROOT/f'data/raw/NHANES_{year}_{year+1}_MORT_2019_PUBLIC.dat',colspecs=cols,names=names,na_values=['.'])
    for col in names:
        d[col]=pd.to_numeric(d[col],errors='coerce')
    if not d.ELIGSTAT.dropna().isin([1,2,3]).all() or not d.MORTSTAT.dropna().isin([0,1]).all():
        raise ValueError('Mortality parsing failed categorical validation.')
    d['SEQN']=d.SEQN.astype(int)
    return d


def valid_yes(s):
    return s.map({1:1.,2:0.,3:0.})


def prepare():
    frames=[];audit=[]
    for year,suffix in CYCLES:
        demo=sas(f'DEMO{suffix}.xpt')
        needed=['SEQN','RIDAGEYR','RIAGENDR','RIDRETH1','INDFMPIR','WTMEC2YR','SDMVPSU','SDMVSTRA']
        if 'WTMEC4YR' in demo:
            needed+=['WTMEC4YR']
        d=demo[needed].copy()
        d['cycle']=year
        b=sas(f'BMX{suffix}.xpt')[['SEQN','BMXBMI']]
        sm=sas(f'SMQ{suffix}.xpt')
        sm['smoker']=np.where(sm.SMQ020==2,0,np.where(sm.SMQ020.eq(1)&sm.SMQ040.isin([1,2]),1,np.where(sm.SMQ020.eq(1)&sm.SMQ040.eq(3),0,np.nan)))
        di=sas(f'DIQ{suffix}.xpt')
        di['diabetes']=valid_yes(di.DIQ010)
        mq=sas(f'MCQ{suffix}.xpt')
        cvcols=[c for c in ['MCQ160B','MCQ160C','MCQ160D','MCQ160E','MCQ160F'] if c in mq]
        if len(cvcols)<3:
            raise ValueError(f'Unexpected CVD fields in {year}.')
        yes=mq[cvcols].eq(1).any(axis=1)
        known=mq[cvcols].isin([1,2]).all(axis=1)
        mq['cvd']=np.where(yes,1,np.where(known,0,np.nan))
        bp=sas(f'BPQ{suffix}.xpt')
        bp['hypertension']=valid_yes(bp.BPQ020)
        rx=sas(f'RXQ_RX{suffix}.xpt')
        for add in [b,sm[['SEQN','smoker']],di[['SEQN','diabetes']],mq[['SEQN','cvd']],bp[['SEQN','hypertension']],medications(rx).reset_index(),mortality(year)]:
            d=d.merge(add,on='SEQN',how='left',validate='one_to_one')
        d['weight10']=d.WTMEC4YR*.4 if year<=2001 and 'WTMEC4YR' in d else d.WTMEC2YR*.2
        d['survival10']=np.where(d.ELIGSTAT.ne(1),np.nan,
            np.where(d.MORTSTAT.eq(1)&d.PERMTH_EXM.le(120),0,
            np.where(d.PERMTH_EXM.ge(120),1,np.nan)))
        adult=d.RIDAGEYR.between(40,79)
        required=['RIAGENDR','RIDRETH1','smoker','diabetes','cvd','hypertension','statin','survival10','weight10','SDMVPSU','SDMVSTRA']
        eligible=adult&d[required].notna().all(axis=1)&d.weight10.gt(0)
        audit.append({'cycle':year,'survey_records':len(d),'age40_79':int(adult.sum()),
            'linkage_eligible_age40_79':int((adult&d.ELIGSTAT.eq(1)).sum()),
            'known_10year_outcome_age40_79':int((adult&d.survival10.notna()).sum()),
            'analysis_records':int(eligible.sum()),
            'statin_users':int(d.loc[eligible,'statin'].sum()),
            'deaths_within10years':int((d.loc[eligible,'survival10']==0).sum())})
        frames.append(d.loc[eligible])
    cohort=pd.concat(frames,ignore_index=True)
    cohort['R1']=cohort.BMXBMI.notna().astype(int)
    cohort['R2']=(cohort.BMXBMI.notna()&cohort.INDFMPIR.notna()).astype(int)
    cohort['L1']=(cohort.BMXBMI-28.)/7.
    cohort['L2']=(cohort.INDFMPIR-2.5)/1.5
    discarded=int((cohort.BMXBMI.isna()&cohort.INDFMPIR.notna()).sum())
    cohort.loc[cohort.R2==0,'L2']=np.nan
    cohort['X1']=(cohort.RIDAGEYR-60.)/15.
    cohort['X2']=(cohort.RIAGENDR==1).astype(float)
    xcols=['X1','X2','smoker','diabetes','cvd','hypertension']
    for r in [2,3,4,5]:
        col=f'race_{r}';cohort[col]=(cohort.RIDRETH1==r).astype(float);xcols.append(col)
    for yr in [2001,2003,2005,2007]:
        col=f'cycle_{yr}';cohort[col]=(cohort.cycle==yr).astype(float);xcols.append(col)
    cohort['A']=cohort.statin.astype(int);cohort['Y']=cohort.survival10.astype(int)
    cohort['weight']=cohort.weight10
    cohort['stratum']=cohort.cycle.astype(str)+'_'+cohort.SDMVSTRA.astype(int).astype(str)
    cohort['psu']=cohort.stratum+'_'+cohort.SDMVPSU.astype(int).astype(str)
    cohort.to_csv(ROOT/'data/processed/nhanes_observed_cohort.csv',index=False)
    pd.DataFrame(audit).to_csv(ROOT/'results/nhanes_cohort_flow.csv',index=False)
    patterns=cohort.groupby(['R1','R2']).agg(n=('SEQN','size'),statin_users=('A','sum'),survival=('Y','mean')).reset_index()
    patterns.to_csv(ROOT/'results/nhanes_native_patterns.csv',index=False)
    complete=cohort.loc[(cohort.R1==1)&(cohort.R2==1)].copy()
    complete.to_csv(ROOT/'data/processed/nhanes_complete_covariates.csv',index=False)
    meta={'xcols':xcols,'n':len(cohort),'n_covariate_complete':len(complete),
        'income_values_hidden_to_enforce_monotonicity':discarded,
        'treatment':'Any recognized statin in prescription use during the past month',
        'outcome':'Survival beyond 120 months after MEC examination, public-use 2019 linkage',
        'scope':'Exploratory observed-data illustration; prevalent use and covariate timing do not establish a treatment-initiation effect',
        'recording':'Native BMI/PIR availability, with PIR hidden when BMI missing; sequential MAR is an unverified assumption',
        'national_inference':'Weights retained; exclusions, linkage eligibility, and missingness limit population representativeness'}
    (ROOT/'results/nhanes_metadata.json').write_text(json.dumps(meta,indent=2))
    print(json.dumps(meta,indent=2),flush=True)
    return cohort,complete,xcols


if __name__=='__main__':
    download_all()
    prepare()
