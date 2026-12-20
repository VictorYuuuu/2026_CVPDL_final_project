"""Post-hoc descriptive AUROCs of M3 verifier signals on val (see specs/spec_posthoc_gray_val.md).
Reuses rd_hallucination.m3_analyze helpers unchanged; fits nothing."""
import json, sys
from pathlib import Path
from rd_hallucination.m3_analyze import join_runs, auc_report
from rd_hallucination.m3_common import groups_for, read_json

V = Path(sys.argv[1]); P = V / 'posthoc_20261220'
runs = {k: str(P / f'verify_{k}') for k in ('orig', 'blur', 'gray', 'sham')}
samples = read_json(V / 'claims/samples.json')
claims, _ = join_runs(V / 'claims/manifest.json', samples, runs, P / 'ablations/m3_inventory.json')
groups = groups_for(samples, V / 'images.csv')
rep = auc_report(claims, groups, 2000)
out = P / 'analysis'
out.mkdir()
(out / 'report.json').write_text(json.dumps(dict(status='post-hoc descriptive, val', n_claims=len(claims),
                                                AUROCs=rep), indent=1, default=str))
print(json.dumps(rep.get('pooled', rep), indent=1, default=str)[:3000])
