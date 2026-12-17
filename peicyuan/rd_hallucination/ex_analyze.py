"""EX smoke timing, paired DEV region agreement, and unscored val examples."""
import argparse
import csv
from pathlib import Path

import numpy as np

from .common import write_json
from .m3_common import sha256
from .ex_region import CONDITIONS, REGIONS, load_bundle, seal
from .ex_write import load_records, record_key

CAUTIONS = (
    'Claims are conditional on a correct, region-annotated listed artifact. '
    'Region agreement is not evidence that the described defect is correct. '
    'W2/W3 were given regions: agreement can show compliance, not seeing. '
    'W1 > W1-gray supports sensitivity to image content (possibly anatomy or layout), '
    'not perception of the defect. A useful-localization claim requires W1 to beat '
    'both the prior and all-12. No val scores or within-cell AUROC are computed.')


def metrics(prediction, truth):
    p, t = set(prediction), set(truth)
    overlap = len(p & t)
    return [overlap/len(p | t) if p | t else 1.,
            overlap/max(len(p), 1), overlap/max(len(t), 1)]


def bootstrap_weights(groups, n=2000, seed=0):
    if not groups or n < 1:
        raise ValueError('Nonempty groups/positive bootstrap count required')
    names, inverse = np.unique(np.asarray(groups, str), return_inverse=True)
    rng = np.random.default_rng(seed)
    draws = rng.integers(len(names), size=(n, len(names)))
    return np.stack([np.bincount(d, minlength=len(names))[inverse] for d in draws]).astype(float)


def interval(values, weights, mask=None):
    v = np.asarray(values, float)
    mask = np.ones(len(v), bool) if mask is None else np.asarray(mask, bool)
    if not mask.any():
        return dict(mean=None, ci95=[None, None], N=0, valid_replicates=0)
    w, v = weights[:, mask], v[mask]
    denom = w.sum(1)
    valid = denom > 0
    draws = (w[valid] @ v)/denom[valid]
    return dict(mean=float(v.mean()), ci95=np.percentile(draws, [2.5, 97.5]).tolist(),
                N=len(v), valid_replicates=int(valid.sum()))


def complete(items_path, writer, mapper, *, bundle_loader=load_bundle):
    manifest, _ = bundle_loader(items_path)
    wc, wr = load_records(writer)
    mc, mr = load_records(mapper)
    if (wc['mode'] != 'write' or mc['mode'] != 'map' or
            wc['items_file_sha256'] != sha256(items_path) or
            mc['items_file_sha256'] != sha256(items_path) or
            set(wr) != set(wc['record_keys']) or set(mr) != set(mc['record_keys']) or
            set(wr) != set(mr) or
            mc['writer_records_sha256'] != {k: r['sha256'] for k, r in wr.items()}):
        raise ValueError('Incomplete/unbound writer/mapper outputs')
    return manifest, wc, mc, wr, mr


def diagnostics(rows, wr, mr, conditions=CONDITIONS, hint_keys=None):
    hint_keys = {'W2': 'head', 'W3': 'prior'} if hint_keys is None else hint_keys
    result = {}
    for c in conditions:
        ww = [wr[record_key(r['item_id'], c)] for r in rows]
        mm = [mr[record_key(r['item_id'], c)] for r in rows]
        d = dict(N=len(rows), line_parse_failures=sum(w['parsed']['parse_failure'] for w in ww),
                 prose_parse_failures=sum(m['parsed']['parse_failure'] for m in mm),
                 line_abstentions=sum(w['parsed']['abstention'] for w in ww),
                 prose_abstentions=sum(m['parsed']['abstention'] for m in mm),
                 line_dropped_names=sum(w['parsed']['dropped_names'] for w in ww),
                 prose_dropped_names=sum(m['parsed']['dropped_names'] for m in mm),
                 writer_truncations=sum(w['truncated'] for w in ww),
                 mapper_truncations=sum(m['truncated'] for m in mm))
        d['line_parse_failure_rate'] = d['line_parse_failures']/len(rows)
        d['prose_parse_failure_rate'] = d['prose_parse_failures']/len(rows)
        d['multiple_regions_rate'] = sum(w['parsed']['regions_lines'] > 1 for w in ww)/len(rows)
        d['conflict_rate'] = sum(w['parsed']['conflict'] for w in ww)/len(rows)
        d['bracketless_rate'] = sum(w['parsed']['bracketless'] for w in ww)/len(rows)
        # Frozen diagnostic phrase list, separate from explicit [] abstention.
        import re
        d['cannot_see_rate'] = float(np.mean([bool(re.search(
            r"\b(cannot see|can't see|not visible|unable to see|cannot identify|can't identify)\b",
            w['parsed']['prose'], re.I)) for w in ww]))
        d['prose_line_jaccard'] = float(np.mean([
            metrics(w['parsed']['regions'], m['parsed']['regions'])[0] for w, m in zip(ww, mm)]))
        if c in hint_keys:
            hints = [r[hint_keys[c]] for r in rows]
            d['mean_hint_size'] = float(np.mean([len(h) for h in hints]))
            d['hint_cardinalities'] = {str(size): sum(len(h) == size for h in hints) for size in range(1, 13)}
            wrong = [i for i, (r, h) in enumerate(zip(rows, hints)) if metrics(h, r['gt_regions'])[0] < .5]
            d['wrong_hint_N'] = len(wrong)
            for kind, records in [('line', ww), ('prose', mm)]:
                d[kind+'_hint_compliance'] = float(np.mean([
                    metrics(rec['parsed']['regions'], h)[0] for rec, h in zip(records, hints)]))
                d[kind+'_closer_to_gt_than_wrong_hint'] = (float(np.mean([
                    metrics(records[i]['parsed']['regions'], rows[i]['gt_regions'])[0] >
                    metrics(hints[i], rows[i]['gt_regions'])[0] for i in wrong])) if wrong else None)
        result[c] = d
    return result


def dev_report(rows, wr, mr, n=2000):
    if not rows or any(r['split'] != 'DEV' or not r['gt_regions'] for r in rows):
        raise ValueError('DEV scoring requires nonempty region-annotated DEV items')
    predictions = {name: [r[key] for r in rows] for name, key in [('head', 'head'), ('prior', 'prior')]}
    predictions['all-12'] = [REGIONS for _ in rows]
    for c in CONDITIONS:
        for stream, records in [('line', wr), ('prose', mr)]:
            predictions[c+'/'+stream] = [records[record_key(r['item_id'], c)]['parsed']['regions'] for r in rows]
    scores = {name: np.array([metrics(p, r['gt_regions']) for p, r in zip(pred, rows)])
              for name, pred in predictions.items()}
    weights = bootstrap_weights([r['group_id'] for r in rows], n)
    sizes = np.array([len(r['gt_regions']) for r in rows])
    masks = {'all': np.ones(len(rows), bool), 'GT 1': sizes == 1,
             'GT 2-5': (sizes >= 2) & (sizes <= 5), 'GT 6-12': sizes >= 6}
    table, contrasts = {}, {}
    for cell, mask in masks.items():
        table[cell] = {}
        for name, score in scores.items():
            table[cell][name] = {metric: interval(score[:, j], weights, mask)
                                 for j, metric in enumerate(('jaccard', 'precision', 'recall'))}
            table[cell][name]['mean_predicted_size'] = interval([len(p) for p in predictions[name]], weights, mask)
            table[cell][name]['mean_GT_size'] = interval(sizes, weights, mask)
        pairs = [('head', 'prior')]
        for s in ('line', 'prose'):
            pairs.extend([(f'W1/{s}', 'prior'), (f'W1/{s}', 'all-12'),
                          (f'W1/{s}', f'W1-gray/{s}'), (f'W2/{s}', f'W1/{s}'),
                          (f'W2/{s}', f'W3/{s}')])
        contrasts[cell] = {a+' - '+b: {metric: interval(scores[a][:, j]-scores[b][:, j], weights, mask)
                                      for j, metric in enumerate(('jaccard', 'precision', 'recall'))}
                           for a, b in pairs}
    return dict(N=len(rows), images=len({r['sample_path'] for r in rows}),
                groups=len(set(r['group_id'] for r in rows)), bootstrap=n, seed=0,
                bootstrap_method='group_id resampling with multiplicity; shared draws; item means',
                metrics=table, contrasts=contrasts, diagnostics=diagnostics(rows, wr, mr), cautions=CAUTIONS)


def audit_sheet(output, rows, wr, mr, seed=0, conditions=CONDITIONS):
    rng = np.random.default_rng(seed)
    selected, key = [], {}
    for c in conditions:
        pool = [record_key(r['item_id'], c) for r in rows]
        if len(pool) < 10:
            raise ValueError('Infeasible: mapper audit requires at least 10 outputs per condition')
        rng.shuffle(pool)
        abstentions = [k for k in pool if wr[k]['parsed']['abstention'] or mr[k]['parsed']['abstention']]
        chosen = ([abstentions[0]] if abstentions else [])
        chosen += [k for k in pool if k not in chosen][:10-len(chosen)]
        for k in chosen:
            audit_id = digest_for_audit(k)
            selected.append(dict(audit_id=audit_id, artifact=next(r['artifact'] for r in rows if r['item_id'] == wr[k]['item_id']),
                                 prose=wr[k]['parsed']['prose'], mapper_regions='; '.join(mr[k]['parsed']['regions']),
                                 human_regions='', human_parse_correct='', human_notes=''))
            key[audit_id] = dict(record_key=k, condition=c)
    rng.shuffle(selected)
    with (Path(output)/'mapper_audit.csv').open('x', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(selected[0]))
        w.writeheader()
        w.writerows(selected)
    write_json(Path(output)/'mapper_audit_key.json', key)


def digest_for_audit(key):
    from .ex_region import digest
    return digest(['EX mapper audit', key])[:20]


def markdown_report(report):
    lines = ['# EX DEV region agreement', '', CAUTIONS, '',
             f'Items: {report["N"]}; images: {report["images"]}; groups: {report["groups"]}.',
             'Paired group bootstrap: 2000 draws, seed 0; item means. Jaccard is primary.', '',
             'Population counts: '+str(report.get('population_counts', {})), '']
    def fmt(v):
        if v['mean'] is None:
            return 'NA'
        return f'{v["mean"]:.4f} [{v["ci95"][0]:.4f}, {v["ci95"][1]:.4f}]'
    for cell, table in report['metrics'].items():
        lines += ['## '+cell, '', '| Method | Jaccard [95% CI] | Precision | Recall | Pred size | GT size |',
                  '| --- | --- | --- | --- | --- | --- |']
        for name, values in table.items():
            lines.append('| '+name+' | '+' | '.join(fmt(values[k]) for k in
                         ('jaccard', 'precision', 'recall', 'mean_predicted_size', 'mean_GT_size'))+' |')
        lines += ['', '| Contrast | Jaccard difference | Precision difference | Recall difference |',
                  '| --- | --- | --- | --- |']
        for name, values in report['contrasts'][cell].items():
            lines.append('| '+name+' | '+' | '.join(fmt(values[k]) for k in ('jaccard', 'precision', 'recall'))+' |')
        lines += ['']
    lines += ['## Diagnostics', '']
    for c, d in report['diagnostics'].items():
        lines += ['### '+c, '']+[f'- {k}: {v}' for k, v in d.items()]+['']
    lines += ['Mapper audit: `mapper_audit.csv` has 40 outputs, 10 per condition, seed 0; '
              'condition and GT are hidden. Keep `mapper_audit_key.json` away from the auditor.', '']
    return '\n'.join(lines)


def examples_page(manifest, wr, mr, media_root):
    if manifest['split'] != 'val' or not manifest['examples']:
        raise ValueError('Examples page requires the unscored val selection')
    paths = manifest['selected_examples']['paths']
    if len(paths) != 12 or len(set(paths)) != 12:
        raise ValueError('Show all 12 selected examples')
    lines = ['# EX val examples — unscored', '',
             'All 12 fixed-seed, task-stratified A5-called fakes. No cherry-picking. '
             'Selection did not read GT. These are examples for manual inspection.', '', CAUTIONS, '']
    for i, sid in enumerate(paths, 1):
        path = str(Path(media_root)/sid)
        lines += [f'## Example {i}: {sid}', '', f'Image path: `{path}`', '',
                  f'![Example {i}](<{path}>)', '']
        items = [r for r in manifest['items'] if r['sample_path'] == sid]
        if not items:
            lines += ['A5 listed no quality artifacts; no writer calls for this image.', '']
        for row in items:
            lines += ['### Artifact: '+row['artifact'], '', 'Head regions: '+', '.join(row['head']), '',
                      'GT regions (if present): '+(', '.join(row['gt_regions']) or 'not present / not region-annotated'), '']
            for c in ('W1', 'W2'):
                k = record_key(row['item_id'], c)
                w, m = wr[k], mr[k]
                # Blockquote prevents generated model text from becoming page markup.
                lines += ['#### '+c, '']+['> '+l for l in w['raw_text'].splitlines()]+['',
                          'Parsed Regions line: '+str(w['parsed']['regions']), '',
                          'Prose mapped regions: '+str(m['parsed']['regions']), '']
    return '\n'.join(lines)


def run(mode, items_path, writer, mapper, output, media_root=None):
    manifest, wc, mc, wr, mr = complete(items_path, writer, mapper)
    rows = manifest['items']
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    if mode == 'smoke-report':
        if manifest['split'] != 'DEV' or wc['limit_images'] != 5 or set(wc['conditions']) != set(CONDITIONS):
            raise ValueError('Smoke needs 5 DEV images, all four conditions')
        ids = {w['item_id'] for w in wr.values()}
        smoke_rows = [r for r in rows if r['item_id'] in ids]
        if len({r['sample_path'] for r in smoke_rows}) != 5:
            raise ValueError('Smoke requires five unique images')
        timing = {}
        for c in CONDITIONS:
            ww = [w for w in wr.values() if w['condition'] == c]
            mm = [m for m in mr.values() if m['condition'] == c]
            rate = sum(w['parsed']['parse_failure'] for w in ww)/len(ww)
            timing[c] = dict(calls=len(ww), writer_seconds_per_item=float(np.mean([w['seconds'] for w in ww])),
                             mapper_seconds_per_item=float(np.mean([m['seconds'] for m in mm])),
                             line_parse_failure_rate=rate,
                             multiple_regions_rate=sum(w['parsed']['regions_lines'] > 1 for w in ww)/len(ww),
                             conflict_rate=sum(w['parsed']['conflict'] for w in ww)/len(ww),
                             bracketless_rate=sum(w['parsed']['bracketless'] for w in ww)/len(ww))
        report = dict(schema='EX-smoke-r1', images=5, items=len(smoke_rows), dev_items=len(rows), timing=timing,
                      projected_seconds=sum(v['writer_seconds_per_item']+v['mapper_seconds_per_item'] for v in timing.values())*len(rows),
                      format_failure_over_10_percent=any(v['line_parse_failure_rate'] > .1 for v in timing.values()),
                      policy='No scores used to change prompts. Only >10% unparseable Regions lines permits a logged prompt amendment.',
                      timing_scope='Model calls only; excludes process startup/model load and file IO')
        text = '# EX smoke (5 DEV images)\n\n'+report['policy']+'\n\n'+report['timing_scope']+'\n\n'
        text += '| Condition | Writer s/item | Mapper s/item | Regions parse failure | Multiple Regions spans | Conflicting sets | Bracketless |\n| --- | --- | --- | --- | --- | --- | --- |\n'
        for c, t in timing.items():
            text += f'| {c} | {t["writer_seconds_per_item"]:.3f} | {t["mapper_seconds_per_item"]:.3f} | {t["line_parse_failure_rate"]:.1%} | {t["multiple_regions_rate"]:.1%} | {t["conflict_rate"]:.1%} | {t["bracketless_rate"]:.1%} |\n'
        text += f'\nProjected full DEV total: {report["projected_seconds"]:.1f} seconds.\n\n'
        text += 'Format amendment review required: '+str(report['format_failure_over_10_percent'])+'\n'
    elif mode == 'dev':
        if manifest['split'] != 'DEV':
            raise ValueError('DEV scoring only; val is examples only')
        if wc['limit_images'] is not None or set(wc['conditions']) != set(CONDITIONS):
            raise ValueError('DEV report requires all items and four conditions')
        report = dev_report(rows, wr, mr)
        if len(rows) < 10:
            raise ValueError('Infeasible: 40-output mapper audit needs 10 items per condition')
        report['population_counts'] = manifest['counts']
        text = markdown_report(report)
    else:
        if wc['limit_images'] is not None or set(wc['conditions']) != {'W1', 'W2'} or not media_root:
            raise ValueError('Examples require W1/W2 and media root')
        text = examples_page(manifest, wr, mr, media_root)
        report = dict(examples=True, scored=False, images=12, selection=manifest['selected_examples'])
    output.mkdir(parents=True, exist_ok=False)
    report.update(items_file_sha256=sha256(items_path), writer_config_sha256=wc['sha256'],
                  mapper_config_sha256=mc['sha256'], writer_snapshot=wc['snapshot'], mapper_snapshot=mc['snapshot'])
    write_json(output/'report.json', seal(report))
    with (output/'report.md').open('x', encoding='utf-8', newline='\n') as f:
        f.write(text+'\n')
    if mode == 'dev':
        audit_sheet(output, rows, wr, mr)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    for mode in ('smoke-report', 'dev', 'examples'):
        cmd = sub.add_parser(mode)
        for name in ('items', 'writer', 'mapper', 'output'):
            cmd.add_argument('--'+name, required=True)
        cmd.add_argument('--media-root', required=mode == 'examples')
    a = p.parse_args()
    run(a.command, a.items, a.writer, a.mapper, a.output, a.media_root)


if __name__ == '__main__':
    main()
