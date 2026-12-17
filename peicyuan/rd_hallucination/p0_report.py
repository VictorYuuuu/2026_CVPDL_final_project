"""Descriptive P0 reports only: no threshold selection or filtered mapper output."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean
from .common import MAPPER_DESCRIPTION, write_json
from .metrics import sample_scores
from .p0 import digest
from .validate import ACCEPTABLE


def report_variant(rows, default='official'):
    variants = {r.get('question_variant', 'official') for r in rows} or {default}
    if len(variants) != 1 or not variants <= {'official', 'definition'}:
        raise ValueError('Mixed or invalid question variants in report')
    return variants.pop()


def auc(labels, scores):
    positive = [s for y, s in zip(labels, scores) if y]
    negative = [s for y, s in zip(labels, scores) if not y]
    if not positive or not negative:
        return None
    return sum((p > n) + .5 * (p == n) for p in positive for n in negative) / (len(positive) * len(negative))


def distribution(values):
    values = sorted(values)
    if not values:
        return dict(N=0, mean=None, min=None, p25=None, median=None, p75=None, max=None)
    def quantile(p):
        pos = (len(values) - 1) * p
        low = int(pos)
        high = min(low + 1, len(values) - 1)
        return values[low] + (values[high] - values[low]) * (pos - low)
    return dict(N=len(values), mean=mean(values), min=values[0], p25=quantile(.25),
                median=quantile(.5), p75=quantile(.75), max=values[-1])


def tf_metrics(rows):
    yes = [r for r in rows if r['item']['gt_answer']]
    no = [r for r in rows if not r['item']['gt_answer']]
    # Exact lowercase decoded answer, after the official wrapper's strip().
    recall = mean(r['answer'] == 'yes' for r in yes) if yes else None
    specificity = mean(r['answer'] == 'no' for r in no) if no else None
    return dict(N=len(rows), yes_N=len(yes), no_N=len(no), yes_recall=recall, no_specificity=specificity,
                balanced_accuracy=(recall + specificity) / 2 if yes and no else None,
                invalid_answer_rate=mean(r['answer'] not in ('yes', 'no') for r in rows) if rows else None,
                AUROC=auc([r['item']['gt_answer'] for r in rows], [r['q'] for r in rows]),
                mean_mass=mean(r['mass'] for r in rows) if rows else None)


def tf_report(rows, strata=()):
    groups = defaultdict(list)
    population_counts = {}
    for stratum in strata:
        answer = stratum['gt_answer']
        if isinstance(answer, str):
            answer = {'True': True, 'False': False}[answer]
        key = (stratum['modality'], stratum['artifact'], answer)
        groups[key] = []
        population_counts[key] = stratum['population_N']
    for row in rows:
        item = row['item']
        groups[(item['modality'], item['artifact'], item['gt_answer'])].append(row)
    return dict(question_variant=report_variant(rows), overall=tf_metrics(rows), by_modality={m: tf_metrics([r for r in rows if r['item']['modality'] == m])
                                                      for m in ('image', 'video')},
                strata=[dict(modality=m, artifact=a, gt_answer=y,
                             population_N=population_counts.get((m, a, y)), **tf_metrics(rs))
                        for (m, a, y), rs in sorted(groups.items())],
                interpretation='Invalid text counts as incorrect. q AUROC uses all rows; undefined metrics are null.')


def claimed_report(samples, rows, include_handled=False):
    claims = defaultdict(dict)
    for row in rows:
        item = row['item']
        key = tuple(item['sample_key'])
        if item['artifact'] in claims[key]:
            raise ValueError('Duplicate claim result')
        claims[key][item['artifact']] = row['q']
    eligible, excluded = [], []
    for sample in samples:
        key = (sample['batch'], sample['task'], sample['runner_sample_id'])
        if set(claims[key]) != set(sample['mapped_artifacts']):
            raise ValueError(f'Missing/extra claim scores: {key}')
        if sample['validation_status'] in ACCEPTABLE or (include_handled and sample['handled']):
            eligible.append(sample)
        else:
            excluded.append(sample)
    def summarize(subset):
        gt_yes, gt_no, real = [], [], []
        for sample in subset:
            key = (sample['batch'], sample['task'], sample['runner_sample_id'])
            for artifact, q in claims[key].items():
                if sample['label'] == 'real':
                    real.append(q)
                elif sample['gt_status'] == 'matched':
                    (gt_yes if artifact in sample['gt_artifacts'] else gt_no).append(q)
        thresholds = []
        for tau in (None, .3, .4, .5, .6, .7):
            scores, deleted, total = [], 0, 0
            for sample in subset:
                key = (sample['batch'], sample['task'], sample['runner_sample_id'])
                original = claims[key]
                kept = {a for a, q in original.items() if tau is None or q >= tau}
                deleted += len(original) - len(kept)
                total += len(original)
                if sample['label'] == 'fake' and sample['gt_status'] == 'matched':
                    # Same shared vocabulary and detection/empty penalties as cal_score.
                    shared = kept & set(sample['evaluation_artifacts'])
                    scores.append(sample_scores(shared, set(sample['gt_artifacts']),
                                                sample['prediction'] == 'Likely Authentic'))
            thresholds.append(dict(tau=tau, label='baseline' if tau is None else 'descriptive only',
                                   deleted_N=deleted, claims_N=total, deletion_rate=deleted / total if total else None,
                                   scored_fake_N=len(scores),
                                   **{m: mean(s[m] for s in scores) if scores else None for m in ('CHAIR', 'Cover')}))
        return dict(samples_N=len(subset), claimed_with_GT=distribution(gt_yes), claimed_without_GT=distribution(gt_no),
                    invalid_detection_N=sum(s['prediction'] is None for s in subset),
                    claimed_AUROC=auc([True] * len(gt_yes) + [False] * len(gt_no), gt_yes + gt_no),
                    real_claims=distribution(real),
                    claims_per_sample=distribution([len(s['mapped_artifacts']) for s in subset]),
                    zero_claim_samples_N=sum(not s['mapped_artifacts'] for s in subset),
                    fake_gt_unmatched_N=sum(s['label'] == 'fake' and s['gt_status'] == 'unmatched' for s in subset),
                    fake_gt_zero_N=sum(s['label'] == 'fake' and s['gt_status'] == 'zero' for s in subset),
                    thresholds=thresholds)
    return dict(question_variant=report_variant(rows),
                scope='official_parse_all' if include_handled else 'valid_or_equivalent',
                mapper_configuration=MAPPER_DESCRIPTION, population_N=len(samples),
                valid_equivalent_N=sum(s['validation_status'] == 'valid-equivalent' for s in samples),
                handled_excluded_N=len(excluded), excluded=[dict(sample_path=s['sample_path'],
                    validation_status=s['validation_status'], handled=s['handled']) for s in excluded],
                overall=summarize(eligible), by_modality={m: summarize([s for s in eligible if s['modality'] == m])
                                                         for m in ('image', 'video')},
                caveats=['Not mentioned is not GT no.', 'Real media can contain genuine blur/noise.',
                         'Threshold grid is descriptive, not threshold selection.',
                         'CHAIR/Cover are sample-macro, fake nonempty matched GT only; classification fixed.'])


def load_run(run, manifest):
    expected = json.loads(Path(manifest).read_text(encoding='utf-8'))
    binding = json.loads((Path(run) / 'config.json').read_text(encoding='utf-8'))
    if binding['manifest_sha256'] != digest(expected):
        raise ValueError('Report manifest differs from run')
    rows = [json.loads(p.read_text(encoding='utf-8')) for p in sorted((Path(run) / 'records').glob('*.json'))]
    variant = binding.get('question_variant', 'official')
    if report_variant(rows, variant) != variant:
        raise ValueError('Report question variant differs from run')
    if len(rows) != len(expected) or {digest(r['item']) for r in rows} != {digest(r) for r in expected}:
        raise ValueError('Incomplete or mismatched run; final report refused')
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('run', 'manifest', 'output'):
        p.add_argument('--' + name, required=True)
    p.add_argument('--samples', help='P0b samples.json from prepare-claims')
    p.add_argument('--include-handled-official-parse', action='store_true')
    a = p.parse_args()
    rows = load_run(a.run, a.manifest)
    if a.samples:
        report = claimed_report(json.loads(Path(a.samples).read_text(encoding='utf-8')), rows,
                                a.include_handled_official_parse)
    else:
        selection = json.loads(Path(a.manifest).with_name('selection.json').read_text(encoding='utf-8'))
        report = tf_report(rows, selection['strata'])
    out = Path(a.output)
    binding = json.loads((Path(a.run) / 'config.json').read_text(encoding='utf-8'))
    report['question_variant'] = binding.get('question_variant', 'official')
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / 'report.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
