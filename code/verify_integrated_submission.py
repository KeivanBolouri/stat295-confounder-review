"""Verify the combined artifact using archived data only; no simulation run."""
from pathlib import Path
import hashlib,json

ROOT=Path(__file__).resolve().parents[1]

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    output={}
    records=[
        ('original',ROOT,'provenance/protocol_freeze.json'),
        ('followup',ROOT/'followup_sequential','provenance/freeze.json'),
    ]
    for name,base,record in records:
        frozen=json.loads((base/record).read_text())
        checks={p:digest(base/p)==h for p,h in frozen['files'].items()}
        assert all(checks.values()),(name,'frozen source changed')
        output[name]={'frozen_sources_match':True,'frozen_files':len(checks)}
    original=json.loads((ROOT/'provenance/validation_audit.json').read_text())
    for kind in ['synthetic','plasmode','observed']:
        p=ROOT/f'results/{kind}/replicates.csv.gz'
        assert digest(p)==original['experiments'][kind]['data_sha256']
    old_tests=(ROOT/'provenance/submission_test_results.txt').read_text()
    assert 'Ran 10 tests' in old_tests and '\nOK\n' in old_tests
    base=ROOT/'followup_sequential'
    for p in ['README.md','METHOD.md','protocol.md','requirements.txt','code/algorithm.py',
              'code/experiment.py','code/analyze.py','tests/test_algorithm.py',
              'tests/test_baseline.py','data/nhanes_analysis.npz','results/summary.json',
              'provenance/freeze.json','provenance/test_results.txt',
              'provenance/verification.json']:
        assert (base/p).is_file(),p
    verified=json.loads((base/'provenance/verification.json').read_text())
    for kind,v in verified['experiments'].items():
        assert digest(base/f'results/{kind}/replicates.csv.gz')==v['replicates_sha256']
        assert digest(base/f'results/{kind}/trace.csv.gz')==v['trace_sha256']
    new_tests=(base/'provenance/test_results.txt').read_text()
    assert 'Ran 18 tests' in new_tests and '\nOK\n' in new_tests
    summary=json.loads((base/'results/summary.json').read_text())
    methods=summary['kinds']['primary']['manifest']['methods']
    family=[m for m in methods if m not in ['sequential_contrast','oracle_gap_diagnostic']]
    assert len(methods)==12 and len(family)==10
    assert len(summary['primary_significant_favorable_comparators'])==9
    for method in family:
        assert 'p_mc_holm' in summary['kinds']['primary']['contrasts'][method]
    output.update(original_saved_replicate_hashes_match=True,
                  followup_saved_replicate_and_trace_hashes_match=True,
                  archived_test_counts={'original':10,'followup':18,
                    'followup_composition':'10 inherited comparator checks plus 8 additional algorithm checks'},
                  followup_methods=12,followup_primary_family=family,
                  no_simulations_or_model_fits_run=True)
    manifest=ROOT/'provenance/package_files_sha256.json'
    if manifest.exists():
        files=json.loads(manifest.read_text())
        assert all((ROOT/p).is_file() and digest(ROOT/p)==h for p,h in files.items())
        output['delivered_file_checksums_match']=len(files)
    print(json.dumps(output,indent=2))

if __name__=='__main__':
    main()
