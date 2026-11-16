"""Optional official raw-data recreation, with archived-source checksum guards."""
import importlib.util,json,shutil
from study import ROOT
from prepare_nhanes import prepare

if __name__=='__main__':
    spec=importlib.util.spec_from_file_location('original_nhanes',ROOT/'provenance/original_nhanes_pipeline.py')
    old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    old.ROOT=ROOT/'raw_rebuild'
    for p in ['data/raw','data/processed','references','results']:
        (old.ROOT/p).mkdir(parents=True,exist_ok=True)
    shutil.copy2(ROOT/'provenance/references/CDC_mortality_readin.R',old.ROOT/'references/CDC_mortality_readin.R')
    got=old.download_all()
    expected={r['file']:r['sha256'] for r in json.loads((ROOT/'provenance/nhanes_download_manifest.json').read_text())}
    changed=[r['file'] for r in got if r['sha256']!=expected.get(r['file'])]
    if changed:raise RuntimeError('Official sources differ from archived hashes: '+str(changed))
    old.prepare()
    prepare(old.ROOT/'data/processed/nhanes_complete_covariates.csv')
