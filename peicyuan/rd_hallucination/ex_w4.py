"""EX r4: W4 / W4-gray region-by-region prompt on the r3 DEV items (exploratory)."""
import argparse
from pathlib import Path

import numpy as np

from .common import write_json
from .m3_common import sha256
from .ex_region import REGIONS, ABSTAIN, WRITER_SYSTEM, checked, digest, first_line, load_bundle, seal
from . import ex_analyze as A
from . import ex_write as W

CONDITIONS = ('W4', 'W4-gray')
PROFILE = dict(name='EX-r4', conditions=list(CONDITIONS), gray_conditions=['W4-gray'], max_new_tokens=512)
HINTS = {'W3': 'prior', 'W4': 'prior', 'W4-gray': 'prior'}
SHOWN = ('W1', 'W3', 'W4', 'W4-gray')
CAUTIONS = (A.CAUTIONS+' r4 is exploratory: r3 DEV scores were seen before this prompt was written, one '
            'revision only. The W4 hint is the region prior, so Jaccard gains alone are compliance; only '
            'the keep-rate difference (hinted regions in GT minus not in GT) speaks to seeing.')


def w4_prompt(artifact, prior):
    return (first_line(artifact)+'Check these regions one by one: '+', '.join(prior)+'.\n'
            'For each region, write one short sentence that names the region and says what looks wrong there. '
            'Describe only what you can see. If a region looks normal, or is not in the image, say so.\n'
            'After the description, write exactly one final line: Regions: [only the regions where you can see '
            'the artifact, chosen from: '+', '.join(REGIONS)+']. '+ABSTAIN)


def make_items(source, output):
    source, output = Path(source), Path(output)
    m, _ = load_bundle(source)
    if m['split'] != 'DEV' or m['examples']:
        raise ValueError('r4 items come from the DEV bundle only')
    if output.resolve() == source.parent.parent.resolve() or source.parent.parent.resolve() in output.resolve().parents:
        raise ValueError('Output must be a new directory outside the source bundle')
    dest = output/'DEV'
    dest.mkdir(parents=True, exist_ok=False)
    prompts = dict(schema='EX-prompts-r4', writer_system=WRITER_SYSTEM, prompts={
        r['item_id']: {c: w4_prompt(r['artifact'], r['prior']) for c in CONDITIONS} for r in m['items']})
    write_json(dest/'prompts.json', seal(prompts))
    manifest = dict(schema='EX-items-r4', split='DEV', examples=False, items=m['items'], counts=m['counts'],
                    source_items_sha256=sha256(source), region_file_sha256=m['region_file_sha256'],
                    prompts_file_sha256=sha256(dest/'prompts.json'), profile=PROFILE, code_sha256=sha256(__file__))
    write_json(dest/'items.json', seal(manifest))
    return manifest


def load_w4_bundle(path):
    path = Path(path)
    m, prompts = checked(path), checked(path.parent/'prompts.json')
    if m.get('schema') != 'EX-items-r4' or m['profile'] != PROFILE:
        raise ValueError('Not an r4 items bundle')
    if sha256(path.parent/'prompts.json') != m['prompts_file_sha256']:
        raise ValueError('Frozen prompts file changed')
    if prompts['prompts'] != {r['item_id']: {c: w4_prompt(r['artifact'], r['prior']) for c in CONDITIONS}
                              for r in m['items']}:
        raise ValueError('r4 prompts differ from the frozen W4 text')
    return m, prompts


def bound(items_path, source, r3_writer=None, r3_mapper=None):
    """Return the r3 records after checking source binding."""
    m, _ = load_w4_bundle(items_path)
    if m['source_items_sha256'] != sha256(source):
        raise ValueError('r4 items are not bound to the given source items')
    if r3_writer is None:
        return m, None
    manifest, wc, mc, wr, mr = A.complete(source, r3_writer, r3_mapper)
    if (wc['limit_images'] is not None or set(wc['conditions']) != set(A.CONDITIONS) or
            set(mc['conditions']) != set(A.CONDITIONS)):
        raise ValueError('r3 outputs must be the full four-condition DEV run')
    if [r['item_id'] for r in manifest['items']] != [r['item_id'] for r in m['items']]:
        raise ValueError('r3 items differ from r4 items')
    return m, (wc, mc, wr, mr)


def check_profile(wc, mc, limit):
    if wc.get('profile') != PROFILE or mc.get('profile') != PROFILE or wc['max_new_tokens'] != 512:
        raise ValueError('r4 outputs must carry the r4 profile (512 writer tokens)')
    if set(wc['conditions']) != set(CONDITIONS) or set(mc['conditions']) != set(CONDITIONS) or wc['limit_images'] != limit:
        raise ValueError('Unexpected r4 conditions or image limit')


def pooled(w, values, mask):
    """Pair-pooled rate per bootstrap draw; w is draws x pairs."""
    den = w[:, mask].sum(1)
    ok = den > 0
    return (w[ok][:, mask] @ values[mask])/den[ok], ok, den


def pair_stat(w, kept, ingt, which):
    n = len(kept)
    if which == 'diff':
        if not ingt.any() or ingt.all():
            return dict(mean=None, ci95=[None, None], N=n, valid_replicates=0)
        _, _, da = pooled(w, kept, ingt)
        _, _, db = pooled(w, kept, ~ingt)
        ok = (da > 0) & (db > 0)
        d = (w[ok][:, ingt] @ kept[ingt])/da[ok]-(w[ok][:, ~ingt] @ kept[~ingt])/db[ok]
        return dict(mean=float(kept[ingt].mean()-kept[~ingt].mean()), ci95=np.percentile(d, [2.5, 97.5]).tolist(),
                    N=n, valid_replicates=int(ok.sum()))
    mask = np.ones(n, bool) if which == 'all' else ingt if which == 'in_gt' else ~ingt
    if not mask.any():
        return dict(mean=None, ci95=[None, None], N=0, valid_replicates=0)
    d, ok, _ = pooled(w, kept, mask)
    return dict(mean=float(kept[mask].mean()), ci95=np.percentile(d, [2.5, 97.5]).tolist(),
                N=int(mask.sum()), valid_replicates=int(ok.sum()))


def keep_rates(rows, predictions, weights):
    """R4.4: of (item, hinted region) pairs, how many hinted regions the answer keeps."""
    idx, kept, ingt = [], [], []
    for i, (row, pred) in enumerate(zip(rows, predictions)):
        for region in row['prior']:
            idx.append(i)
            kept.append(region in pred)
            ingt.append(region in row['gt_regions'])
    idx, kept, ingt = np.array(idx), np.array(kept, float), np.array(ingt, bool)
    w = weights[:, idx]
    out = {k: pair_stat(w, kept, ingt, k) for k in ('all', 'in_gt', 'not_in_gt', 'diff')}
    return dict(pairs=len(idx), share_kept=out['all'], keep_rate_hinted_in_GT=out['in_gt'],
                keep_rate_hinted_not_in_GT=out['not_in_gt'], keep_rate_difference_in_minus_not=out['diff'])


def dev_report(rows, records, n=2000):
    wr, mr = records
    if not rows or any(r['split'] != 'DEV' or not r['gt_regions'] for r in rows):
        raise ValueError('DEV scoring requires nonempty region-annotated DEV items')
    predictions = dict(prior=[r['prior'] for r in rows])
    predictions['all-12'] = [REGIONS for _ in rows]
    for c in SHOWN:
        for stream, rec in (('line', wr), ('prose', mr)):
            predictions[c+'/'+stream] = [rec[W.record_key(r['item_id'], c)]['parsed']['regions'] for r in rows]
    scores = {k: np.array([A.metrics(p, r['gt_regions']) for p, r in zip(v, rows)]) for k, v in predictions.items()}
    weights = A.bootstrap_weights([r['group_id'] for r in rows], n)
    sizes = np.array([len(r['gt_regions']) for r in rows])
    masks = {'all': np.ones(len(rows), bool), 'GT 1': sizes == 1,
             'GT 2-5': (sizes >= 2) & (sizes <= 5), 'GT 6-12': sizes >= 6}
    pairs = []
    for s in ('line', 'prose'):
        pairs += [(f'W4/{s}', f'W3/{s}'), (f'W4/{s}', 'prior'), (f'W4/{s}', f'W4-gray/{s}')]
    table, contrasts = {}, {}
    for cell, mask in masks.items():
        table[cell] = {}
        for name, score in scores.items():
            table[cell][name] = {m: A.interval(score[:, j], weights, mask) for j, m in enumerate(('jaccard', 'precision', 'recall'))}
            table[cell][name]['mean_predicted_size'] = A.interval([len(p) for p in predictions[name]], weights, mask)
            table[cell][name]['mean_GT_size'] = A.interval(sizes, weights, mask)
        contrasts[cell] = {a+' - '+b: {m: A.interval(scores[a][:, j]-scores[b][:, j], weights, mask)
                                      for j, m in enumerate(('jaccard', 'precision', 'recall'))} for a, b in pairs}
    keep = {c+'/'+s: keep_rates(rows, predictions[c+'/'+s], weights) for c in CONDITIONS for s in ('line', 'prose')}
    return dict(N=len(rows), images=len({r['sample_path'] for r in rows}), groups=len({r['group_id'] for r in rows}),
                bootstrap=n, seed=0,
                bootstrap_method='group_id resampling with multiplicity; shared draws; item means '
                                 '(keep rates pooled over item-region pairs, same draws)',
                metrics=table, contrasts=contrasts, keep_rates=keep,
                diagnostics=A.diagnostics(rows, wr, mr, SHOWN, HINTS), cautions=CAUTIONS)


def markdown_report(report):
    def fmt(v):
        return 'NA' if v['mean'] is None else f'{v["mean"]:.4f} [{v["ci95"][0]:.4f}, {v["ci95"][1]:.4f}]'
    lines = ['# EX r4 DEV region agreement (W4)', '', CAUTIONS, '',
             f'Items: {report["N"]}; images: {report["images"]}; groups: {report["groups"]}.',
             'Paired group bootstrap: 2000 draws, seed 0. Jaccard is primary.', '',
             'Population counts: '+str(report.get('population_counts', {})), '']
    for cell, table in report['metrics'].items():
        lines += ['## '+cell, '', '| Method | Jaccard [95% CI] | Precision | Recall | Pred size | GT size |',
                  '| --- | --- | --- | --- | --- | --- |']
        for name, v in table.items():
            lines.append('| '+name+' | '+' | '.join(fmt(v[k]) for k in
                         ('jaccard', 'precision', 'recall', 'mean_predicted_size', 'mean_GT_size'))+' |')
        lines += ['', '| Contrast | Jaccard difference | Precision difference | Recall difference |',
                  '| --- | --- | --- | --- |']
        for name, v in report['contrasts'][cell].items():
            lines.append('| '+name+' | '+' | '.join(fmt(v[k]) for k in ('jaccard', 'precision', 'recall'))+' |')
        lines.append('')
    lines += ['## Keep rate of hinted regions (R4.4)', '',
              '| Answer | Pairs | Share kept | Keep rate, hinted in GT (N) | Keep rate, hinted not in GT (N) | Difference in - not |',
              '| --- | --- | --- | --- | --- | --- |']
    for name, k in report['keep_rates'].items():
        lines.append(f'| {name} | {k["pairs"]} | {fmt(k["share_kept"])} | {fmt(k["keep_rate_hinted_in_GT"])} '
                     f'({k["keep_rate_hinted_in_GT"]["N"]}) | {fmt(k["keep_rate_hinted_not_in_GT"])} '
                     f'({k["keep_rate_hinted_not_in_GT"]["N"]}) | {fmt(k["keep_rate_difference_in_minus_not"])} |')
    lines += ['', '## Diagnostics', '']
    for c, d in report['diagnostics'].items():
        lines += ['### '+c, '']+[f'- {k}: {v}' for k, v in d.items()]+['']
    lines += ['Mapper audit: `mapper_audit.csv` has 20 W4/W4-gray outputs, 10 per condition, seed 0; '
              'condition and GT are hidden. Keep `mapper_audit_key.json` away from the auditor.', '']
    return '\n'.join(lines)


def run(mode, items_path, writer, mapper, output, source=None, r3_writer=None, r3_mapper=None):
    manifest, wc, mc, wr, mr = A.complete(items_path, writer, mapper, bundle_loader=load_w4_bundle)
    rows = manifest['items']
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    if mode == 'smoke-report':
        check_profile(wc, mc, 5)
        ids = {w['item_id'] for w in wr.values()}
        smoke_rows = [r for r in rows if r['item_id'] in ids]
        if len({r['sample_path'] for r in smoke_rows}) != 5:
            raise ValueError('Smoke requires five unique images')
        timing = {}
        for c in CONDITIONS:
            ww = [w for w in wr.values() if w['condition'] == c]
            mm = [m for m in mr.values() if m['condition'] == c]
            timing[c] = dict(calls=len(ww), writer_seconds_per_item=float(np.mean([w['seconds'] for w in ww])),
                             mapper_seconds_per_item=float(np.mean([m['seconds'] for m in mm])),
                             line_parse_failure_rate=sum(w['parsed']['parse_failure'] for w in ww)/len(ww),
                             multiple_regions_rate=sum(w['parsed']['regions_lines'] > 1 for w in ww)/len(ww),
                             conflict_rate=sum(w['parsed']['conflict'] for w in ww)/len(ww),
                             bracketless_rate=sum(w['parsed']['bracketless'] for w in ww)/len(ww),
                             writer_truncation_rate=sum(w['truncated'] for w in ww)/len(ww))
        report = dict(schema='EX-smoke-r4', images=5, items=len(smoke_rows), dev_items=len(rows), timing=timing,
                      projected_seconds=sum(v['writer_seconds_per_item']+v['mapper_seconds_per_item'] for v in timing.values())*len(rows),
                      format_failure_over_10_percent=any(v['line_parse_failure_rate'] > .1 for v in timing.values()),
                      policy='r4 is one prompt revision; no second iteration whatever the score.',
                      timing_scope='Model calls only; excludes process startup/model load and file IO')
        text = '# EX r4 smoke (5 DEV images)\n\n'+report['policy']+'\n\n'+report['timing_scope']+'\n\n'
        text += ('| Condition | Writer s/item | Mapper s/item | Regions parse failure | Multiple Regions spans | '
                 'Conflicting sets | Bracketless | Writer truncation |\n| --- | --- | --- | --- | --- | --- | --- | --- |\n')
        for c, t in timing.items():
            text += (f'| {c} | {t["writer_seconds_per_item"]:.3f} | {t["mapper_seconds_per_item"]:.3f} | '
                     f'{t["line_parse_failure_rate"]:.1%} | {t["multiple_regions_rate"]:.1%} | {t["conflict_rate"]:.1%} | '
                     f'{t["bracketless_rate"]:.1%} | {t["writer_truncation_rate"]:.1%} |\n')
        text += f'\nProjected full DEV total: {report["projected_seconds"]:.1f} seconds.\n\n'
        text += 'Format failure over 10 percent: '+str(report['format_failure_over_10_percent'])+'\n'
    else:
        check_profile(wc, mc, None)
        if source is None or r3_writer is None or r3_mapper is None:
            raise ValueError('dev needs the source items and the r3 writer/mapper directories')
        _, r3 = bound(items_path, source, r3_writer, r3_mapper)
        wc3, mc3, wr3, mr3 = r3
        report = dev_report(rows, ({**wr3, **wr}, {**mr3, **mr}))
        report['population_counts'] = manifest['counts']
        report.update(source_items_file_sha256=sha256(source), r3_writer_config_sha256=wc3['sha256'],
                      r3_mapper_config_sha256=mc3['sha256'])
        text = markdown_report(report)
    output.mkdir(parents=True, exist_ok=False)
    report.update(items_file_sha256=sha256(items_path), writer_config_sha256=wc['sha256'],
                  mapper_config_sha256=mc['sha256'], writer_snapshot=wc['snapshot'], mapper_snapshot=mc['snapshot'])
    write_json(output/'report.json', seal(report))
    with (output/'report.md').open('x', encoding='utf-8', newline='\n') as f:
        f.write(text+'\n')
    if mode == 'dev':
        A.audit_sheet(output, rows, {**wr3, **wr}, {**mr3, **mr}, conditions=CONDITIONS)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    c = sub.add_parser('items')
    c.add_argument('--source', required=True, help='ex_r3/DEV/items.json')
    c.add_argument('--output', required=True)
    for mode in ('write', 'map'):
        c = sub.add_parser(mode)
        for name in ('items', 'output', 'cache'):
            c.add_argument('--'+name, required=True)
        c.add_argument('--media-root', required=mode == 'write')
        c.add_argument('--writer', required=mode == 'map')
        c.add_argument('--conditions', nargs='+', choices=CONDITIONS)
        c.add_argument('--limit-images', type=int)
        c.add_argument('--revision', help='Full cached HF commit (default: freeze cached refs/main)')
        c.add_argument('--resume', action='store_true')
    for mode in ('smoke-report', 'dev'):
        c = sub.add_parser(mode)
        for name in ('items', 'writer', 'mapper', 'output'):
            c.add_argument('--'+name, required=True)
        if mode == 'dev':
            c.add_argument('--source-items', required=True, help='ex_r3/DEV/items.json')
            c.add_argument('--r3-writer', required=True, help='ex_r3/dev_writer')
            c.add_argument('--r3-mapper', required=True, help='ex_r3/dev_mapper')
    a = p.parse_args()
    if a.command == 'items':
        make_items(a.source, a.output)
    elif a.command in ('write', 'map'):
        W.run(a.command, a.items, a.output, a.cache, a.media_root, a.writer, a.conditions, a.resume,
              a.limit_images, a.revision, bundle_loader=load_w4_bundle, profile=PROFILE)
    elif a.command == 'smoke-report':
        run(a.command, a.items, a.writer, a.mapper, a.output)
    else:
        run('dev', a.items, a.writer, a.mapper, a.output, a.source_items, a.r3_writer, a.r3_mapper)


if __name__ == '__main__':
    main()
