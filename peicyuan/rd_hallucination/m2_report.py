"""M2 diversity report: verdict disagreement + mean pairwise artifact-set Jaccard, by modality.

Definitions (also written into the report):
  * verdict_disagreement_rate: among records with >= 2 valid verdicts, share whose valid
    verdicts are not all equal.
  * mean_pairwise_jaccard: per record, mean Jaccard over all pairs of ELIGIBLE samples
    (verdict Manipulated and mapper valid/valid-equivalent); both-empty pair = 1.0;
    records with < 2 eligible samples are skipped. Reported value = mean over records.
Usage: python -B -m rd_hallucination.m2_report --diagnostics <out>/m2_diagnostics.csv [--output x.json]
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def _num(v):
    return None if v in ('', None) else float(v)


def _summarize(rows):
    dis = [int(r['verdict_disagreement']) for r in rows if r['verdict_disagreement'] not in ('', None)]
    jac = [_num(r['mean_jaccard']) for r in rows if _num(r['mean_jaccard']) is not None]
    voted_fake = [r for r in rows if r['voted_verdict'] == 'Likely Manipulated']
    return dict(
        n_records=len(rows),
        n_invalid_voted=sum(r['voted_verdict'] == 'invalid' for r in rows),
        n_with_2plus_valid_verdicts=len(dis),
        verdict_disagreement_rate=sum(dis) / len(dis) if dis else None,
        n_with_2plus_eligible=len(jac),
        mean_pairwise_jaccard=sum(jac) / len(jac) if jac else None,
        n_voted_manipulated=len(voted_fake),
        mean_kept_count_voted_manipulated=(sum(int(r['kept_count']) for r in voted_fake) / len(voted_fake)
                                           if voted_fake else None),
        empty_kept_rate_voted_manipulated=(sum(int(r['kept_count']) == 0 for r in voted_fake) / len(voted_fake)
                                           if voted_fake else None),
        mapper_excluded_samples=sum(int(r['n_mapper_excluded']) for r in rows),
        eligible_samples=sum(int(r['n_eligible']) for r in rows))


def build_report(diag_rows, n, k, problems=()):
    groups = defaultdict(list)
    for r in diag_rows:
        groups[('modality', r['modality'])].append(r)
        groups[('batch', r['batch'])].append(r)
        groups[('batch_modality', f"{r['batch']}/{r['modality']}")].append(r)
    report = dict(N=n, k=k, overall=_summarize(diag_rows),
                  by_modality={g: _summarize(v) for (kind, g), v in groups.items() if kind == 'modality'},
                  by_batch={g: _summarize(v) for (kind, g), v in groups.items() if kind == 'batch'},
                  by_batch_modality={g: _summarize(v) for (kind, g), v in groups.items() if kind == 'batch_modality'},
                  missing_records=list(problems),
                  definitions=__doc__.split('Usage:')[0].strip())
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--diagnostics', required=True)
    p.add_argument('--n', type=int, default=0, help='informational')
    p.add_argument('--k', type=int, default=0, help='informational')
    p.add_argument('--output')
    a = p.parse_args(argv)
    with Path(a.diagnostics).open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    report = build_report(rows, a.n, a.k)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if a.output:
        with Path(a.output).open('x', encoding='utf-8') as f:
            f.write(text + '\n')
    print(text)


if __name__ == '__main__':
    main()
