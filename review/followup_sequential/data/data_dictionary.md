# Derived NHANES file

All fields are observed or deterministic recodings of public NHANES/LMF data.
There is no participant identifier. Missing expensive values are created only
inside acquisition experiments; the delivered cohort has both indicators.

| Column | Meaning |
|---|---|
| age_group |0:40–49;1:50–54;2:55–59;3:60–64;4:65–79|
| male |1 if RIAGENDR=1;0 otherwise|
| diabetes |Inherited DIQ010 yes/no recoding; borderline/unknown excluded|
| cvd |Any recorded congestive heart failure, coronary heart disease, angina, heart attack or stroke; known no otherwise|
| obesity |BMI>=30|
| low_pir |Family income/poverty ratio<1.3|
| statin |Any recognized statin reported in past-month prescription use|
| survival10 |Survival beyond120 months after MEC from public2019 LMF; follow-up time can be perturbed for confidentiality|
| psu |Recoded cycle/stratum/PSU cluster; used only for empirical cluster bootstrap|

Cheap stratum index: (((age_group*2+male)*2+diabetes)*2+cvd),0–39.
Latent state index:2*obesity+low_pir,0–3. The NPZ provides original cohort
arrays h,a,y,l and the fitted/calibrated known-truth environment separately.
Its prop/mu0/tau arrays are simulation parameters; they are not clinical truth.
The experimental target is unweighted; survey weights are not used.
