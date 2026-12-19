"""Frozen EXT W4-only scoring. No inference, tuning or record mutation."""
import argparse, json, re, sys
from collections import Counter
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
from ext_build import cpu

DEV = dict(source='FROZEN 2026-12-16 spec: DEV context; analysis/absent_score.py and runs/ex_r4 DEV report',
           line_jaccard=dict(mean=.812, N=253), prose_jaccard=dict(mean=.695, N=253),
           prior_jaccard=dict(mean=.887, N=253), claim_absent=dict(mean=.885, N=52),
           claim_present=dict(mean=.956, N=428),
           keep_in_gt=dict(mean=.929, N=None, N_note='Hint-pair denominator not supplied in frozen spec'),
           keep_not_in_gt=dict(mean=.671, N=None, N_note='Hint-pair denominator not supplied in frozen spec'))


def load_complete(run, C):
    path = Path(run)/'test_id/items.json'
    m, wc, mc, wr, mr = C.complete(path, Path(run)/'w4_writer', Path(run)/'w4_mapper', bundle_loader=C.load_w4_bundle)
    if m['split'] != 'test_id' or m['examples'] or not m['items']: raise ValueError('Expected test_id items')
    expected = {C.record_key(r['item_id'], 'W4') for r in m['items']}
    if len(expected) != len(m['items']): raise ValueError('Duplicate items')
    for filename, digest in m['package_code_sha256'].items():
        path_code = (C.source_root.parent.parent/'TriDF/3_Benchmark'/filename if filename == 'mapping_prompt.py'
                     else C.source_root/filename)
        if C.sha256(path_code) != digest: raise ValueError('Frozen package code changed')
    for config, rec, mode, tokens in ((wc, wr, 'write', 512), (mc, mr, 'map', 1024)):
        if (config.get('profile') != C.PROFILE or config.get('conditions') != ['W4'] or
            config.get('limit_images') is not None or config.get('max_new_tokens') != tokens or
            config.get('split') != 'test_id' or config.get('examples') is not False or
            config.get('batch') != 1 or config.get('greedy') is not True or config.get('seed') != 42 or
            set(rec) != expected or len(config['record_keys']) != len(expected)):
            raise ValueError('Requires complete W4-only outputs and frozen 512-token profile')
        if config.get('prompts_file_sha256') != C.sha256(path.parent/'prompts.json'):
            raise ValueError('Prompts binding mismatch')
        if (config.get('code_sha256') != m['package_code_sha256']['ex_write.py'] or
            config.get('region_code_sha256') != m['package_code_sha256']['ex_region.py']):
            raise ValueError('Inference code differs from frozen bundle')
        snapshot = config.get('snapshot', {})
        model = 'Qwen/Qwen3-VL-8B-Instruct' if mode == 'write' else 'Qwen/Qwen3-8B'
        if snapshot.get('model') != model or re.fullmatch('[0-9a-f]{40}', snapshot.get('revision', '')) is None:
            raise ValueError('Unpinned or incorrect model snapshot')
        if mode == 'map' and config.get('thinking') is not False: raise ValueError('Mapper thinking must be disabled')
        for r in m['items']:
            v = rec[C.record_key(r['item_id'], 'W4')]
            if v['condition'] != 'W4' or v['status'] != 'ok': raise ValueError('Invalid W4 record')
            parsed = C.parse_line(v['raw_text']) if mode == 'write' else C.parse_map(v['raw_text'])
            if parsed != v['parsed']: raise ValueError('Parsed record differs from frozen parser')
    return m, wc, mc, wr, mr


def outcome(stat, support):
    lo, hi = stat['ci95']; d = stat['mean']
    if not support or d is None or lo is None or hi is None: return 'descriptive only'
    if hi < 0: return 'reversed'
    if lo <= 0 <= hi: return 'no clear discrimination shown'
    return 'meets the prespecified empirical discrimination threshold' if d >= .20 else 'weak signal'


def e1(rows, claim, weights, include, C):
    n = len(rows); status = np.array([r['gt_status'] for r in rows])
    absent = (status == 'absent') & include
    present = np.isin(status, ['scorable', 'no_region']) & include
    cells = [(r['artifact'], r['task']) for r in rows]
    shared = sorted({cells[i] for i in np.flatnonzero(absent)} & {cells[i] for i in np.flatnonzero(present)})
    pairs = [(np.array([c == k for c in cells]) & absent, np.array([c == k for c in cells]) & present) for k in shared]
    def counts(mask):
        return dict(items=int(mask.sum()), groups=len({r['group_id'] for r, yes in zip(rows, mask) if yes}))
    am = np.logical_or.reduce([a for a, _ in pairs]) if pairs else np.zeros(n, bool)
    pm = np.logical_or.reduce([p for _, p in pairs]) if pairs else np.zeros(n, bool)
    def stat(w):
        da, dp = w @ absent, w @ present
        a = (w @ (claim*absent))/da if da else np.nan
        p = (w @ (claim*present))/dp if dp else np.nan
        num = den = 0.
        for aa, pp in pairs:
            wa, wp = w @ aa, w @ pp
            if wa and wp:
                num += wa*((w @ (claim*pp))/wp-(w @ (claim*aa))/wa); den += wa
        return [a, p, p-a, num/den if den else np.nan]
    point = stat(np.ones(n)); draws = np.array([stat(w) for w in weights]); result = {}
    for j, (key, mask) in enumerate((('claim_absent', absent), ('claim_present', present),
                                    ('present_minus_absent', absent | present), ('matched_present_minus_absent', am | pm))):
        valid = np.isfinite(draws[:, j]); ci = np.percentile(draws[valid, j], [2.5, 97.5]).tolist() if valid.any() else [None, None]
        result[key] = dict(mean=float(point[j]) if np.isfinite(point[j]) else None, ci95=ci,
                           N=int(mask.sum()), valid_replicates=int(valid.sum()))
    result['matched_claim_absent'] = C.interval(claim, weights, am)
    result['matched_claim_present'] = C.interval(claim, weights, pm)
    valid = result['matched_present_minus_absent']['valid_replicates']
    result['support'] = dict(N=int((absent | present).sum()), absent=counts(absent), present=counts(present),
        absent_shared=counts(am), present_shared=counts(pm), shared_cells=len(shared),
        absent_cells=len({cells[i] for i in np.flatnonzero(absent)}),
        present_cells=len({cells[i] for i in np.flatnonzero(present)}),
        valid_draws=valid, requested_draws=len(weights), valid_fraction=valid/len(weights),
        cells=[dict(artifact=k[0], task=k[1], absent=counts(a), present=counts(p)) for k, (a, p) in zip(shared, pairs)])
    enough = am.sum() >= 30 and counts(am)['groups'] >= 10 and valid >= .9*len(weights)
    result['sufficient_support'] = bool(enough)
    result['outcome'] = outcome(result['matched_present_minus_absent'], enough)
    return result


def score(rows, wr, mr, C):
    if not rows: raise ValueError('Empty scoring population')
    for r in rows:
        if r['gt_status'] not in ('absent', 'scorable', 'no_region', 'real_image'): raise ValueError('Invalid GT status')
        if (r['label'] == 'real') != (r['gt_status'] == 'real_image'): raise ValueError('Label/status mismatch')
        if bool(r['gt_regions']) != (r['gt_status'] == 'scorable'): raise ValueError('Invalid region annotation')
    # The sole bootstrap draw spans ALL groups, including reals. Every subset slices it.
    weights = C.bootstrap_weights([r['group_id'] for r in rows], 2000, 0)
    ww = [wr[C.record_key(r['item_id'], 'W4')] for r in rows]
    mm = [mr[C.record_key(r['item_id'], 'W4')] for r in rows]
    def pred(records): return [([] if r['parsed']['parse_failure'] else r['parsed']['regions']) for r in records]
    line, prose = pred(ww), pred(mm); claim = np.array([bool(p) for p in line], float)
    valid = np.array([not w['parsed']['parse_failure'] for w in ww]); all_mask = np.ones(len(rows), bool)
    scorable = np.array([r['gt_status'] == 'scorable' for r in rows]); idx = np.flatnonzero(scorable)
    predictions = {'W4/line': line, 'W4/prose': prose, 'prior': [r['prior'] for r in rows], 'all-12': [C.REGIONS]*len(rows)}
    scores = {k: np.array([C.metrics(p, r['gt_regions']) for p, r in zip(v, rows)]) for k, v in predictions.items()}
    e2, contrasts = {}, {}
    sizes = np.array([len(r['gt_regions']) for r in rows])
    for name, mask in [('all', scorable), ('GT 1', scorable & (sizes == 1)),
                       ('GT 2-5', scorable & (sizes >= 2) & (sizes <= 5)), ('GT 6-12', scorable & (sizes >= 6))]:
        e2[name] = {k: {metric: C.interval(v[:, j], weights, mask) for j, metric in enumerate(('jaccard', 'precision', 'recall'))}
                    for k, v in scores.items()}
        for k in e2[name]:
            e2[name][k]['predicted_size'] = C.interval([len(p) for p in predictions[k]], weights, mask)
            e2[name][k]['GT_size'] = C.interval(sizes, weights, mask)
        contrasts[name] = {k+' - prior': {metric: C.interval(scores[k][:, j]-scores['prior'][:, j], weights, mask)
                            for j, metric in enumerate(('jaccard', 'precision', 'recall'))} for k in ('W4/line', 'W4/prose')}
    keep = {k: C.keep_rates([rows[i] for i in idx], [predictions[k][i] for i in idx], weights[:, idx])
            for k in ('W4/line', 'W4/prose')} if len(idx) else {}
    diagnostics = {}
    for stream, records in [('line', ww), ('prose', mm)]:
        diagnostics[stream] = {key: C.interval([bool(r['parsed'].get(key, False)) for r in records], weights)
                               for key in ('parse_failure', 'abstention', 'conflict', 'bracketless') if stream == 'line' or key in ('parse_failure', 'abstention')}
        diagnostics[stream]['truncation'] = C.interval([r['truncated'] for r in records], weights)
        diagnostics[stream]['dropped_names'] = C.interval([r['parsed']['dropped_names'] for r in records], weights)
    diagnostics['line']['multiple_regions'] = C.interval([w['parsed']['regions_lines'] > 1 for w in ww], weights)
    diagnostics['line_prose_jaccard'] = C.interval([C.metrics(a, b)[0] for a, b in zip(line, prose)], weights)
    diagnostics['mean_hint_size'] = C.interval([len(r['prior']) for r in rows], weights)
    fake = np.array([r['label'] == 'fake' for r in rows]); real = ~fake
    def population(key):
        return {k: dict(N=int(sum(r[key] == k for r in rows)),
                        by_status=dict(Counter(r['gt_status'] for r in rows if r[key] == k)),
                        groups=len({r['group_id'] for r in rows if r[key] == k})) for k in sorted({r[key] for r in rows})}
    return dict(schema='EXT-report-r1', N=len(rows), images=len({r['sample_path'] for r in rows}),
        groups=len({r['group_id'] for r in rows}), bootstrap=dict(N=2000, seed=0, method='One shared group_id draw over all items; multiplicities retained'),
        E1=e1(rows, claim, weights, all_mask, C), E1_excluding_parse_failures=e1(rows, claim, weights, valid, C),
        E2=e2, contrasts=contrasts, keep_rates=keep, diagnostics=diagnostics,
        real_image_claim=C.interval(claim, weights, real), real_image_expected=dict(N=52, observed=int(real.sum())),
        listed_on_fakes_present_in_GT=C.interval([r['gt_status'] in ('scorable', 'no_region') for r in rows], weights, fake),
        by_artifact=population('artifact'), by_task=population('task'),
        format_status='failed format' if diagnostics['line']['parse_failure']['mean'] > .1 else 'passed format gate',
        DEV_context=DEV, interpretation='E2 agreement shows compliance with the hint, never correctness of the described defect. '
        'No E1 outcome establishes defect correctness. No clear discrimination shown is not proof of none. '
        'Only scorable items enter E2 and keep rates. No rerun whatever the result.')


def markdown(report):
    lines = ['# EXT frozen test_id W4', '', report['interpretation'], '',
             'Format: '+report['format_status']+'.', '',
             'DEV values below are fixed context, not a statistical test against test_id.', '']
    def walk(value, path):
        if isinstance(value, dict):
            if 'mean' in value:
                ci = ' CI95='+str(value['ci95']) if 'ci95' in value else ''
                lines.append('- '+path+': '+str(value['mean'])+ci+'; N='+str(value['N'])+
                             ('; '+value['N_note'] if 'N_note' in value else '')+
                             ('; valid draws='+str(value['valid_replicates']) if 'valid_replicates' in value else ''))
            else:
                for k, v in value.items(): walk(v, path+'/'+str(k))
        elif isinstance(value, list):
            for i, v in enumerate(value): walk(v, path+'/'+str(i))
        else: lines.append('- '+path+': '+str(value))
    walk(report, 'EXT')
    return '\n'.join(lines)+'\n'


def examples(rows, wr, mr, C):
    rng = np.random.default_rng(0); lines = ['# Fixed-seed examples', '', 'Seed 0; sampled only after scoring. No cherry-picking.', '']
    for status, n in [('absent', 4), ('scorable', 4), ('real_image', 2)]:
        pool = sorted([r for r in rows if r['gt_status'] == status], key=lambda r: r['item_id'])
        selected = rng.choice(len(pool), min(n, len(pool)), replace=False)
        lines += [f'## {status} (N={len(pool)}; shown={len(selected)}; requested={n})', '']
        for i in selected:
            r = pool[int(i)]; key = C.record_key(r['item_id'], 'W4')
            lines += [f"### {r['item_id']}", '', f"{r['sample_path']} | {r['artifact']}", '',
                      'Hint: '+str(r['prior'])+'; GT: '+str(r['gt_regions']), '',
                      'Writer:', '', '```text', wr[key]['raw_text'], '```', '',
                      'Mapper:', '', '```text', mr[key]['raw_text'], '```', '']
    return '\n'.join(lines)+'\n'


def run(run_dir):
    C = cpu(); root = Path(run_dir); out = root/'report'
    if out.exists(): raise FileExistsError(out)
    m, wc, mc, wr, mr = load_complete(root, C)
    report = score(m['items'], wr, mr, C)
    report['provenance'] = dict(items_sha256=C.sha256(root/'test_id/items.json'), writer_config_sha256=wc['sha256'],
        mapper_config_sha256=mc['sha256'], writer_snapshot=wc['snapshot'], mapper_snapshot=mc['snapshot'],
        scorer_sha256=C.sha256(__file__), cpu_loader_sha256=C.sha256(Path(__file__).with_name('ext_build.py')),
        records_sha256={stream: {k: v['sha256'] for k, v in rec.items()} for stream, rec in [('writer', wr), ('mapper', mr)]})
    out.mkdir(); C.write_json(out/'report.json', C.seal(report))
    (out/'report.md').write_text(markdown(report), encoding='utf-8')
    (out/'examples.md').write_text(examples(m['items'], wr, mr, C), encoding='utf-8')
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('run_dir'); run(p.parse_args().run_dir)
