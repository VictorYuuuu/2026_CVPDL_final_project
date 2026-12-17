"""E1/E2/E3 are sample-macro metrics; official scores stay with cal_score."""
import argparse
import json
from pathlib import Path
from statistics import mean
from .common import (MAPPER_DESCRIPTION, assert_same_sets, batch_of, crosswalk_identity, index_records,
                     input_records, record_path, read_csv, write_csv, write_json)
from .official import ARTIFACTS, get_prediction
from .validate import ACCEPTABLE, classify, validate

METRICS = ('Cover', 'CHAIR', 'Hal', 'F0.5')


def sample_scores(predicted, gt, classification_penalty=False):
    """Official arithmetic on the GT/prediction shared artifact vocabulary."""
    if not gt:
        return {k: None for k in METRICS}
    match = len(set(predicted) & set(gt))
    cover = match / len(gt)
    chair = 1.0 if classification_penalty or not predicted else 1 - match / len(predicted)
    precision = 1 - chair
    denom = .25 * precision + cover
    return dict(Cover=cover, CHAIR=chair, Hal=float(chair > 0),
                **{'F0.5': 1.25 * precision * cover / denom if denom else 0.0})


def summarize(rows, kind, include_handled_official_parse=False):
    primary = _summarize(rows, kind, False)
    if include_handled_official_parse:
        primary += [r for r in _summarize(rows, kind, True) if r['metric'] != 'Acc']
    return primary


def _summarize(rows, kind, include_handled):
    """Rows include every expected sample, including invalid/missing GT rows."""
    def accepted(row):
        return row['validation_status'] in ACCEPTABLE or (include_handled and row.get('handled', False))

    def counts(subset):
        return dict(valid_equivalent_N=sum(r['validation_status'] == 'valid-equivalent' for r in subset),
                    handled_excluded_N=sum(r['validation_status'] not in ACCEPTABLE and r.get('handled', False)
                                           and not include_handled for r in subset))

    groups = [('all', 'all', rows)]
    groups += [('modality', m, [r for r in rows if r['modality'] == m]) for m in ('image', 'video')]
    groups += [('task', t, [r for r in rows if r['task'] == t]) for t in sorted({r['task'] for r in rows})]
    groups += [('batch', b, [r for r in rows if batch_of(r) == b]) for b in ('main', 'realvideo')]
    result = []
    accuracy = []
    for scope, group, subset in groups:
        base = dict(mapper_configuration=MAPPER_DESCRIPTION,
                    scope='official_parse_all' if include_handled else 'valid_or_equivalent',
                    grouping=scope, group=group, population_N=len(subset),
                    invalid_mapping_N=sum(r['validation_status'] not in ACCEPTABLE for r in subset),
                    gt_unmatched_N=sum(r['gt_status'] == 'unmatched' for r in subset),
                    gt_zero_excluded_N=sum(r['gt_status'] == 'zero' for r in subset),
                    video_task_real_image_N=sum(r['label'] == 'real' and r['modality'] == 'video'
                        and Path(r['sample_path']).suffix.lower() in ('.jpg', '.jpeg', '.png') for r in subset))
        if kind == 'B':
            acc = mean(r['detection_correct'] for r in subset) if subset else None
            main = [r for r in subset if batch_of(r) == 'main']
            official_acc = mean(r['detection_correct'] for r in main) if main else None
            for view, population in [('official-view (main only)', main), ('team-split view (main + realvideo)', subset)]:
                accuracy_base = {k: v for k, v in base.items() if k != 'grouping'}
                accuracy_base['scope'] = scope
                accuracy.append(dict(accuracy_base, metric='Acc', view=view, N=len(population),
                                     Acc=mean(r['detection_correct'] for r in population) if population else None,
                                     invalid_prediction_N=sum(r['prediction'] is None for r in population)))
            eligible = [r for r in subset if r['label'] == 'fake' and r['prediction'] == 'Likely Manipulated']
            scored = [r for r in eligible if accepted(r) and r['CHAIR'] is not None]
            result.append(dict(base, **counts(eligible), metric='E1', subset_N=len(eligible), N=len(scored), detection_Acc=acc,
                               detection_Acc_view='team-split view (main + realvideo)',
                               official_view_Acc=official_acc, official_view_N=len(main), team_split_view_N=len(subset),
                               **{k: mean(r[k] for r in scored) if scored else None for k in METRICS}))
            real = [r for r in subset if r['label'] == 'real' and str(r['eval_real']) == '1']
            for prediction in ('all', 'Likely Authentic', 'Likely Manipulated', 'invalid'):
                selected = [r for r in real if prediction == 'all' or
                            (r['prediction'] or 'invalid') == prediction]
                valid = [r for r in selected if accepted(r)]
                result.append(dict(base, **counts(selected), metric='E2', prediction=prediction, subset_N=len(selected), N=len(valid),
                                   claim_rate=mean(bool(r['mapped_artifacts']) for r in valid) if valid else None,
                                   mean_distinct_categories=mean(len(r['mapped_artifacts']) for r in valid) if valid else None))
        else:
            scored = [r for r in subset if accepted(r) and r['CHAIR'] is not None]
            result.append(dict(base, **counts(subset), metric='E3', name='CHAIR/Hal without classification penalty',
                               subset_N=len(subset), N=len(scored),
                               CHAIR=mean(r['CHAIR'] for r in scored) if scored else None,
                               Hal=mean(r['Hal'] for r in scored) if scored else None))
    return result + accuracy


def assemble(crosswalk, predictions, mappings, gt_root, kind='B', handled=(), include_handled_official_parse=False):
    from inference.cal_score import GroundTruthStore
    expected = [r for r in crosswalk if kind == 'B' or r['label'] == 'fake']
    pred_index, map_index = index_records(predictions), index_records(mappings)
    keys = {crosswalk_identity(r) for r in expected}
    if len(keys) != len(expected):
        raise ValueError('Duplicate crosswalk identities')
    if set(pred_index) != keys or set(map_index) != keys:
        raise ValueError('A1: prediction/mapping identity sets differ from crosswalk')
    report = validate(mappings, handled)
    if any(r['status'] not in ACCEPTABLE and not r['handled'] for r in report):
        raise ValueError('Unresolved invalid mapping records; final metrics refused')
    validation = {crosswalk_identity(r): r for r in report}
    # Identity alone is insufficient: verify canonical source paths too.
    assert_same_sets(crosswalk=[(batch_of(r), r['sample_path']) for r in expected],
                     predictions=[(batch_of(r), record_path(r)) for r in predictions],
                     mappings=[(batch_of(r), record_path(r)) for r in mappings])
    store = GroundTruthStore(Path(gt_root))
    output = []
    for r in expected:
        key = crosswalk_identity(r)
        pred, mapping = pred_index[key], map_index[key]
        pred_path = record_path(pred)
        mapping_path = record_path(mapping)
        if pred_path != r['sample_path'] or mapping_path != r['sample_path']:
            raise ValueError(f'Path/identity crosswalk mismatch: {key}')
        status, parsed, _ = classify(mapping.get('response'))
        prediction = get_prediction(pred)
        truth = store.get(r['task']) if r['label'] == 'fake' else None
        gt_row = None if truth is None else truth.by_sample.get(r['sample_path'])
        if gt_row is None and truth is not None:
            gt_row = truth.by_qid.get(r['runner_sample_id'])
        gt = {k for k, v in (gt_row or {}).items() if v and k in ARTIFACTS}
        mapped = {k for k, v in parsed.items() if v}
        shared_mapped = mapped & set(truth.artifacts) if truth else mapped
        scores = sample_scores(shared_mapped, gt, kind == 'B' and r['label'] == 'fake' and prediction == 'Likely Authentic')
        if status not in ACCEPTABLE and not include_handled_official_parse:
            scores = {k: None for k in METRICS}
        output.append(dict(r, mapper_configuration=MAPPER_DESCRIPTION, batch=batch_of(r), prediction=prediction, response=pred.get('response', ''),
                           validation_status=status, handled=validation[key]['handled'],
                           mapped_artifacts=sorted(mapped), gt_artifacts=sorted(gt),
                           gt_status=('not-applicable' if r['label'] == 'real' else
                                      'unmatched' if gt_row is None else 'zero' if not gt else 'matched'),
                           detection_correct=prediction == ('Likely Authentic' if r['label'] == 'real' else 'Likely Manipulated'),
                           **scores))
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('crosswalk', 'gt-root', 'output'):
        p.add_argument('--' + name, required=True)
    for name in ('predictions', 'mapping'):
        p.add_argument('--' + name, required=True, action='append', help='Repeat BATCH=PATH for each run')
    p.add_argument('--type', choices=('A', 'B'), required=True)
    p.add_argument('--handled-list')
    p.add_argument('--include-handled-official-parse', action='store_true',
                   help='Also emit official_parse_all sensitivity rows for handled invalid mappings')
    a = p.parse_args()
    _, crosswalk = read_csv(a.crosswalk)
    handled = json.loads(Path(a.handled_list).read_text(encoding='utf-8')) if a.handled_list else []
    rows = assemble(crosswalk, input_records(a.predictions), input_records(a.mapping), a.gt_root, a.type, handled,
                    a.include_handled_official_parse)
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=False)
    summary = summarize(rows, a.type, a.include_handled_official_parse)
    write_json(out / 'per_sample.json', rows)
    csv_rows = [dict(r, mapped_artifacts=json.dumps(r['mapped_artifacts']), gt_artifacts=json.dumps(r['gt_artifacts'])) for r in rows]
    write_csv(out / 'per_sample.csv', csv_rows, list(csv_rows[0]))
    write_json(out / 'extra_metrics.json', summary)
    if a.type == 'B':
        write_json(out / 'accuracy_views.json', [r for r in summary if r['metric'] == 'Acc'])
    fields = list(dict.fromkeys(k for r in summary for k in r))
    write_csv(out / 'extra_metrics.csv', [{k: ('N/A' if r.get(k) is None else r[k]) for k in fields} for r in summary], fields)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
