"""Frozen Z2 repair and Z1 spatial-specificity analysis. All val is exploratory."""
import argparse
from collections import Counter, defaultdict
import copy
import json
import math
from pathlib import Path
import random
from statistics import mean
import subprocess
import sys

from .common import canonical, read_csv, record_path, write_json
from .m2_aggregate import checklist_response
from .m3_analyze import (UNIT_GRID, auc, choose as choose_q, evaluate_policy,
                         gate as deletion_gate, kept_claims)
from .m3_common import (bootstrap, groups_for, macro, new_output, policy_scores,
                        read_json, sample_index, sha256, percentile)
from .m3_compare import compare
from .m3_project import record_files
from .m4_agree import claim_manifest, category_kept, random_control
from .official import ARTIFACTS, get_prediction
from .p0 import digest
from .p0_report import load_run
from .validate import ACCEPTABLE, classify, validate

Z1_GRID = [-.3, -.2, -.1, -.05, 0, .05, .1, .2]
Z2_GRID = [.3, .5, .7, .8, .9, .95]
SCHEMA = 'Z-frozen-r2'
DISCLOSURE = [
    'Exploratory adaptive reuse: Z was designed after observing val Cover loss and category prevalence.',
    'Z1 spatial-specificity is a candidate GT-support ranking signal, not localization correctness; GT is image-level.',
    'Repair gate passage is not evidence of zoom benefit. Zoom vs independently selected full-image is non-gating.',
    'Native crops are primary. Model-side smart resize is unchanged. Upscaled subsets are descriptive and never selected.',
    'No Z1+Z2 combination or permutation control. No test split or val tuning.',
]


def load_m3(path):
    rule = read_json(path)
    if rule.get('schema') != 'M3-frozen-r2' or 'category_precision' not in rule:
        raise ValueError('Frozen M3 train rule required')
    return rule


def target_categories(rule):
    return sorted(a for a, p in rule['category_precision'].items()
                  if a in ARTIFACTS and p['claimed'] >= 5 and p['precision'] is not None and p['precision'] >= .8)


def load_frozen(path, method=None):
    f = read_json(path)
    signature = f.pop('sha256', None)
    if (f.get('schema') != SCHEMA or f.get('stage') != 'train_frozen' or
            signature != digest(f) or (method and f['method'] != method)):
        raise ValueError('Invalid/tampered Z train freeze')
    f['sha256'] = signature
    return f


def authorize(method, split, rule=None):
    if split not in ('train', 'val'):
        raise ValueError('Only train and val are permitted')
    if split == 'val':
        if not rule:
            raise ValueError('Train freeze required BEFORE val inference')
        f = load_frozen(rule, method)
        if f.get('smoke'):
            raise ValueError('Smoke freezes cannot authorize val')
        if method == 'z2' and not f['gate']['passed']:
            raise ValueError('Z2 failed gate: val inference is not permitted')
        return f
    return None


def base_checklists(samples, items, rule):
    rows = [dict(key=tuple(r['sample_key']), artifact=r['artifact']) for r in items]
    return kept_claims(samples, rows, dict(family='category', rho=.40), rule['category_precision'])


def eligible_pairs(samples, items, rule, detection):
    """Eligibility uses baseline validity, detector verdict and train prior only."""
    base, index = base_checklists(samples, items, rule), sample_index(samples)
    records = record_files(detection)
    if set(records) != set(index):
        raise ValueError('Detector/sample identity population mismatch')
    result = []
    for key, s in sorted(index.items()):
        r = records[key][1]
        if record_path(r) != canonical(s['sample_path']):
            raise ValueError('Detector/sample path mismatch')
        prediction = get_prediction(r)
        if prediction != s['prediction']:
            raise ValueError('Baseline detector verdict changed')
        if prediction != 'Likely Manipulated' or s['validation_status'] not in ACCEPTABLE:
            continue
        for a in target_categories(rule):
            if a not in base[key]:
                result.append(dict(id=digest([list(key), a]), sample_key=list(key), sample_path=s['sample_path'],
                                   artifact=a, modality='image', primary=True))
    return result


def z1_scores(claims, inventory, records):
    units = {u['id']: u for u in inventory['units']}
    by_unit = defaultdict(dict)
    for v in inventory['views']:
        by_unit[v['unit_id']][v['role']] = records.get(v['id'], {})
    result = []
    for c in claims:
        u = units[c['id']]
        r, status = dict(c), u['status']
        if status not in ('localized', 'nonlocal', 'invalid'):
            raise ValueError('Unknown Z1 localization status')
        evidence = by_unit[c['id']]
        required = ['claim']+[f'ctrl{i}' for i in range(4)]
        if status == 'localized' and any(evidence.get(k, {}).get('status') != 'ok' for k in required):
            status = 'invalid'
        if status == 'nonlocal' and evidence.get('claim', {}).get('status') != 'ok':
            status = 'invalid'
        valid = status == 'localized'
        q = evidence.get('claim', {}).get('q') if evidence.get('claim', {}).get('status') == 'ok' else None
        values = [evidence[k]['q'] for k in required[1:]] if valid else []
        raw = q-mean(values) if valid else None
        r.update(status=status, raw=raw, effective=raw if valid else 2,
                 retained_due_to_status=not valid, q_claim=q, q_controls=values if valid else None,
                 Z1max=q-max(values) if valid else None, box_area_fraction=u.get('box_area_fraction'),
                 negative_box_area_fraction=-u['box_area_fraction'] if u.get('box_area_fraction') is not None else None)
        result.append(r)
    return result


def z2_scores(units, views, records):
    by_unit = defaultdict(dict)
    for v in views:
        by_unit[v['unit_id']][v['role']] = records.get(v['id'], {})
    result = []
    for u in units:
        evidence = by_unit[u['id']]
        valid = all(evidence.get(k, {}).get('status') == 'ok' for k in ['full']+[f'tile{i}' for i in range(4)])
        result.append(dict(u, key=tuple(u['sample_key']), status='valid' if valid else 'invalid',
            s_zoom=max(evidence[f'tile{i}']['q'] for i in range(4)) if valid else None,
            q_full=evidence['full']['q'] if valid else None))
    return result


def failure_report(method, rows):
    bad = [r for r in rows if r['status'] == 'invalid']
    rate = len(bad)/len(rows) if rows else None
    if method == 'z1':
        return dict(claims_N=len(rows), invalid_N=len(bad), invalid_claim_rate=rate,
                    operational_failure=rate is not None and rate > .1)
    keys = {tuple(r['sample_key']) for r in rows}
    affected = {tuple(r['sample_key']) for r in bad}
    image_rate = len(affected)/len(keys) if keys else None
    return dict(eligible_pairs_N=len(rows), invalid_pairs_N=len(bad), invalid_pair_rate=rate,
                eligible_images_N=len(keys), affected_images_N=len(affected), affected_image_rate=image_rate,
                evaluable=bool(rows), operational_failure=not rows or rate > .1 or image_rate > .1)


def retain_z1(samples, rows, tau, sensitivity=None):
    scores = {(r['key'], r['artifact']): r for r in rows}
    result = {}
    for k, s in sample_index(samples).items():
        original = set(s['mapped_artifacts'])
        if tau is None or s['validation_status'] not in ACCEPTABLE:
            result[k] = original
        else:
            def score(a):
                r = scores[k, a]
                return 0 if r['status'] == sensitivity else r['effective']
            result[k] = {a for a in original if score(a) >= tau}
    return result


def add_z2(base, rows, tau, field='s_zoom', always=False):
    result = {k: set(v) for k, v in base.items()}
    for r in rows:
        if r['status'] == 'valid' and (always or tau is not None and r[field] >= tau):
            result[r['key']].add(r['artifact'])
    return result


def evaluate(samples, kept, baseline, tau=None, method='z2'):
    index = sample_index(samples)
    scores = macro(policy_scores(samples, kept))
    additions = sum(len(kept[k]-set(s['mapped_artifacts'])) for k, s in index.items())
    deletions = sum(len(set(s['mapped_artifacts'])-kept[k]) for k, s in index.items())
    delta = scores['Cover']-baseline['Cover'] if scores['Cover'] is not None else None
    return dict(policy=dict(family=method, tau=tau), **scores, added_N=additions, deleted_N=deletions,
                delta_Cover=delta, feasible=delta is not None and delta >= -.02-1e-12 and
                (method == 'z1' or scores['CHAIR'] < baseline['CHAIR']))


def choose(grid, method):
    feasible = [r for r in grid if r['feasible'] and (method != 'z1' or r['deleted_N'] >= 1)]
    def threshold(r):
        return r['policy']['tau'] if r['policy']['tau'] is not None else -2
    return min(feasible, key=(lambda r: (r['CHAIR'], r['deleted_N'], -threshold(r))) if method == 'z1' else
               (lambda r: (r['CHAIR'], -r['F0.5'], r['added_N'], -threshold(r)))) if feasible else None


def z2_gate(selected, always, random_f, failure=False):
    reasons = []
    if not selected or not selected['feasible']:
        reasons.append('no feasible repair policy')
    elif (selected['F0.5'] <= always['F0.5'] or random_f is None or selected['F0.5'] <= random_f
          or selected['CHAIR'] > always['CHAIR']):
        reasons.append('repair does not beat always-add and matched-random under frozen criteria')
    if failure:
        reasons.append('no evaluable Z2 or pair/image failure rate >10%')
    return dict(passed=not reasons, reasons=reasons)


def matched_add(samples, base, rows, target):
    pool = defaultdict(list)
    for r in rows:
        if r['status'] == 'valid':
            pool[r['artifact']].append(r['key'])
    counts = Counter(a for k in base for a in target[k]-base[k])
    values = []
    for seed in range(100):
        kept = {k: set(v) for k, v in base.items()}
        rng = random.Random(seed)
        for a, keys in sorted(pool.items()):
            for k in rng.sample(sorted(keys), counts[a]):
                kept[k].add(a)
        values.append(dict(seed=seed, **macro(policy_scores(samples, kept))))
    return dict(seeds=values, summary={m: dict(mean=mean(r[m] for r in values) if values[0][m] is not None else None,
        randomization_range=[percentile([r[m] for r in values if r[m] is not None], p) for p in (.025, .975)])
        for m in ('Cover', 'CHAIR', 'F0.5')}, interpretation='randomization range, not bootstrap CI')


def addition_report(samples, base, kept):
    index = sample_index(samples)
    result = {}
    for a in sorted({a for k in base for a in kept[k]-base[k]}):
        added = [k for k in base if a in kept[k]-base[k]]
        from .m3_common import scoring
        scored = [k for k in added if scoring(index[k])]
        supported = sum(a in index[k]['gt_artifacts'] for k in scored)
        contribution = sum((a in index[k]['gt_artifacts'] and a in index[k]['evaluation_artifacts'])/
                           len(index[k]['gt_artifacts']) for k in scored if index[k]['gt_artifacts'])
        n = sum(scoring(s) for s in samples)
        result[a] = dict(added_N=len(added), annotated_fake_added_N=len(scored), supported_N=supported,
                         addition_precision=supported/len(scored) if scored else None,
                         R5_Cover_contribution=contribution/n if n else None)
    return result


def paired(samples, baseline, target, groups_csv, n):
    def scored(kept):
        scores = {r['key']: r for r in policy_scores(samples, kept)}
        return [dict(s, mapped_artifacts=sorted(kept[k]), **{m: scores.get(k, {}).get(m)
                     for m in ('Cover', 'CHAIR', 'F0.5')}) for k, s in sample_index(samples).items()]
    return compare(scored(baseline), scored(target), groups_csv, n)


def e2(samples, kept):
    keys = [k for k, s in sample_index(samples).items() if s['label'] == 'real' and s['validation_status'] in ACCEPTABLE]
    return dict(N=len(keys), claim_rate=mean(bool(kept[k]) for k in keys) if keys else None)


def auc_report(rows, groups, n):
    population = [r for r in rows if r['scoring']]
    def summary(rs):
        def interval(fn):
            return bootstrap(rs, fn, lambda r: groups[r['key']], n, group_universe=groups.values())
        def difference(rs):
            a, q = auc(rs, 'effective'), auc(rs, 'q_orig')
            return a-q if a is not None and q is not None else None
        return dict(N=len(rs), supported_N=sum(r['supported'] for r in rs),
                    effective=interval(lambda r: auc(r, 'effective')),
                    q_orig=interval(lambda r: auc(r, 'q_orig')) if all('q_orig' in r for r in rs) else None,
                    paired_difference=interval(difference) if all('q_orig' in r for r in rs) else None)
    complete = [r for r in population if r['status'] == 'localized']
    within = {}
    for a in sorted({r['artifact'] for r in population}):
        rs = [r for r in population if r['artifact'] == a]
        yes = sum(r['supported'] for r in rs)
        within[a] = summary(rs) if yes >= 5 and len(rs)-yes >= 5 else dict(N=len(rs), reason='requires >=5 supported and >=5 unsupported')
    return dict(primary=summary(population), complete_case=summary(complete), within_category=within,
        descriptive={field: bootstrap([r for r in population if r.get(field) is not None],
            lambda rs, field=field: auc(rs, field), lambda r: groups[r['key']], n, group_universe=groups.values())
            for field in ('q_claim', 'negative_box_area_fraction')},
        Z1max=bootstrap(complete, lambda rs: auc(rs, 'Z1max'), lambda r: groups[r['key']], n, group_universe=groups.values()))


def export_checklists(samples, mapping, kept, output, rule_sha256, handled=()):
    """Rewrite every changed checklist, including add-only; preserve exclusions."""
    out, index, source = new_output(output), sample_index(samples), record_files(mapping)
    if set(index) != set(source) or set(kept) != set(index):
        raise ValueError('Export population mismatch')
    statuses = {tuple((r['batch'], r['task'], str(r['runner_sample_id']))): r for r in validate([r for _, r in source.values()], handled)}
    for k, s in index.items():
        r = source[k][1]
        status, parsed, _ = classify(r['response'])
        if (record_path(r) != canonical(s['sample_path']) or status != s['validation_status'] or
            {a for a, v in parsed.items() if v} != set(s['mapped_artifacts']) or statuses[k]['handled'] != s['handled']):
            raise ValueError('Baseline export binding mismatch')
        if status not in ACCEPTABLE and (not s['handled'] or kept[k] != set(s['mapped_artifacts'])):
            raise ValueError('Invalid baseline exclusion changed/unhandled')
        if not kept[k] <= set(ARTIFACTS):
            raise ValueError('Foreign export category')
    out.mkdir(parents=True)
    provenance = []
    root = Path(mapping).resolve()
    for k, (file, r) in sorted(source.items()):
        original = set(index[k]['mapped_artifacts'])
        entry = dict(key=list(k), added=sorted(kept[k]-original), dropped=sorted(original-kept[k]),
                     source_sha256=sha256(file), rule_sha256=rule_sha256)
        target = out/'mapB'/k[0]/file.resolve().relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        if original != kept[k]:
            changed = copy.deepcopy(r)
            changed['response'], changed['z_provenance'] = checklist_response(kept[k]), entry.copy()
            write_json(target, changed)
        else:
            target.write_bytes(file.read_bytes())
        provenance.append(dict(entry, output=str(target.relative_to(out)), output_sha256=sha256(target)))
    write_json(out/'application.json', dict(schema='Z-application-r2', records=provenance))
    return out


def official_score(export, gt_root, output):
    out = new_output(output)
    out.mkdir(parents=True)
    calls = [[sys.executable, '-B', '-m', 'inference.convert_mapping_result_to_eval_csv',
        '--input-root', str(Path(export)/'mapB/main'), '--output-root', str(out/'converted/main'),
        '--model', 'Qwen3-VL-8B-Instruct', '--benchmark', 'typeb_oeq', '--modality', 'image', '--prefer-source-id'],
        [sys.executable, '-B', '-m', 'inference.cal_score', '--eval-root', str(out/'converted/main'),
         '--gt-root', str(gt_root), '--benchmark-task', 'typeb_oeq', '--output', str(out/'official.csv')]]
    import os
    from .common import OFFICIAL
    env = dict(os.environ, PYTHONPATH=str(OFFICIAL)+os.pathsep+os.environ.get('PYTHONPATH', ''))
    for i, call in enumerate(calls):
        with (out/f'{i}.log').open('w', encoding='utf-8') as log:
            rc = subprocess.run(call, stdout=log, stderr=subprocess.STDOUT, env=env).returncode
        (out/f'{i}.rc').write_text(str(rc)+'\n')
        if rc:
            raise RuntimeError(f'Official scoring failed: {call[3]} rc={rc}')


def join_evidence(method, manifest, samples_path, inventory_path, probe, m3_rule, detection, split, rule):
    from .z_probe import load_records
    samples, items, inv = read_json(samples_path), read_json(manifest), read_json(inventory_path)
    claims = claim_manifest(manifest, samples)
    if (inv['schema'] != 'Z-media-r2' or inv['method'] != method or inv['split'] != split or inv['descriptive'] or
        inv['manifest_sha256'] != digest(items) or inv['samples_sha256'] != sha256(samples_path) or
        inv['rule_sha256'] != (sha256(rule) if rule else None)):
        raise ValueError('Primary view inventory population/provenance mismatch')
    if any(v['f'] != 1 or sha256(v['path']) != v['output_sha256'] for v in inv['views']):
        raise ValueError('Primary views must be unaltered native PNG crops')
    expected = eligible_pairs(samples, items, load_m3(m3_rule), detection) if method == 'z2' else items
    if method == 'z2' and inv['m3_rule_sha256'] != sha256(m3_rule):
        raise ValueError('View M3 train rule mismatch')
    def core(u):
        return {k: u[k] for k in ('id', 'artifact', 'sample_key', 'sample_path')}
    if (len(inv['units']) != len(expected) or {digest(core(u)) for u in inv['units']} != {digest(core(u)) for u in expected} or
        len({v['id'] for v in inv['views']}) != len(inv['views'])):
        raise ValueError('View units differ from full eligible/claim population')
    for u in inv['units']:
        for v in [v for v in inv['views'] if v['unit_id'] == u['id']]:
            if any(v[k] != u[k] for k in ('artifact', 'sample_key', 'sample_path', 'source_sha256')):
                raise ValueError('View/unit identity mismatch')
        roles = [v['role'] for v in inv['views'] if v['unit_id'] == u['id']]
        required = ['full']+[f'tile{i}' for i in range(4)] if method == 'z2' else (
            ['claim']+[f'ctrl{i}' for i in range(4)] if u['status'] == 'localized' else ['claim'] if u['status'] == 'nonlocal' else [])
        if sorted(roles) != sorted(required):
            raise ValueError('Required view roles mismatch')
    if any(v['unit_id'] not in {u['id'] for u in inv['units']} for v in inv['views']):
        raise ValueError('Foreign view unit')
    config = read_json(Path(probe)/'config.json')
    if (config['input_sha256'] != sha256(inventory_path) or config['split'] != split or
        config['rule_sha256'] != (sha256(rule) if rule else None)):
        raise ValueError('Probe provenance mismatch')
    records = load_records(probe, inv['views'])
    rows = z2_scores(inv['units'], inv['views'], records) if method == 'z2' else z1_scores(claims, inv, records)
    return samples, items, rows, config


def analyze(method, split, manifest, samples_path, groups_csv, inventory, probe, m3_rule, output,
            detection=None, selection=None, orig=None, rule=None, n=2000, mapping=None, handled=(), gt_root=None,
            smoke_source=None):
    frozen = authorize(method, split, rule)
    out = new_output(output)
    _, csv = read_csv(groups_csv)
    if not csv or any(r.get('split') != split for r in csv):
        raise ValueError('Explicit matching train/val split required')
    prior = load_m3(m3_rule)
    source_manifest, source_samples = manifest, samples_path
    if smoke_source:
        if split != 'train':
            raise ValueError('Smoke is train only')
        source_manifest = Path(smoke_source)/'manifest.json'
        source_samples = Path(smoke_source)/'samples.json'
        subset = read_json(samples_path)
        full = sample_index(read_json(source_samples))
        if len(subset) != 5 or any(full.get(k) != s for k, s in sample_index(subset).items()):
            raise ValueError('Smoke requires exactly five unchanged M3 train samples')
        expected = [r for r in read_json(source_manifest) if tuple(r['sample_key']) in sample_index(subset)]
        if read_json(manifest) != expected:
            raise ValueError('Smoke claims differ from full train subset')
    if split == 'train':
        audit = read_json(selection)
        if audit.get('group_overlap') != dict(val=0, test_id=0, test_ood=0):
            raise ValueError('M3 selection_audit group-overlap audit required')
        training = prior['training']
        if (training['manifest_sha256'] != digest(read_json(source_manifest)) or training['samples_sha256'] != sha256(source_samples)
                or training['groups_sha256'] != sha256(groups_csv)):
            raise ValueError('Frozen M3 train population mismatch')
    elif sha256(m3_rule) != frozen['training']['m3_rule_sha256']:
        raise ValueError('Val M3 rule differs from train freeze')
    samples, items, rows, config = join_evidence(method, manifest, samples_path, inventory, probe, m3_rule, detection, split, rule)
    groups = groups_for(samples, groups_csv)
    if frozen and set(groups.values()) & set(frozen['training']['group_ids']):
        raise ValueError('Val/train group overlap')
    if frozen and config['revision'] != frozen['training']['revision']:
        raise ValueError('Val probe revision differs from train')
    failures = failure_report(method, rows)
    base = {k: set(s['mapped_artifacts']) for k, s in sample_index(samples).items()}
    baseline = macro(policy_scores(samples, base))
    if baseline['CHAIR'] is None:
        raise ValueError('Empty R5 scoring population')
    report = dict(method=method, split=split, exploratory=split == 'val', disclosure=DISCLOSURE,
        baseline_R5=baseline, failures=failures, descriptive_upscaled=dict(ran=False, reason='separate optional train subset; never selected'))
    if method == 'z2':
        filtered = base_checklists(samples, items, prior)
        if split == 'train':
            grids = {field: [evaluate(samples, add_z2(filtered, rows, t, field), baseline, t) for t in [None]+Z2_GRID]
                     for field in ('s_zoom', 'q_full')}
            selected, full_selected = choose(grids['s_zoom'], method), choose(grids['q_full'], method)
            target_tau = (selected or grids['s_zoom'][0])['policy']['tau']
            full_tau = (full_selected or grids['q_full'][0])['policy']['tau']
            report['grids'] = grids
        else:
            target_tau, full_tau = frozen['selected']['policy']['tau'], frozen['full_selected']['policy']['tau']
        target, full = add_z2(filtered, rows, target_tau), add_z2(filtered, rows, full_tau, 'q_full')
        always = add_z2(filtered, rows, None, always=True)
        target_eval, full_eval = evaluate(samples, target, baseline, target_tau), evaluate(samples, full, baseline, full_tau)
        always_eval = evaluate(samples, always, baseline)
        randoms = matched_add(samples, filtered, rows, target)
        verdict = z2_gate(selected, always_eval, randoms['summary']['F0.5']['mean'], failures['operational_failure']) if split == 'train' else frozen['gate']
        report.update(selected=target_eval, full_selected=full_eval, always_add=always_eval, random_matched=randoms,
            filter_alone=macro(policy_scores(samples, filtered)),
            zoom_specific_benefit=target_eval['F0.5'] > full_eval['F0.5'], zoom_comparison_gating=False,
            additions={name: addition_report(samples, filtered, k) for name, k in [('zoom', target), ('full', full), ('always', always)]},
            paired_vs_filter=paired(samples, filtered, target, groups_csv, n), target_categories=target_categories(prior))
    else:
        if split == 'train':
            orig_rows = load_run(orig, source_manifest)
            original = {r['item']['id']: r for r in orig_rows}
            for r in rows:
                q = original[r['id']]['q']
                from .verify import tf_prompt, system_hint
                original_row = original[r['id']]
                if (not math.isfinite(q) or not 0 <= q <= 1 or original_row['prompt'] != tf_prompt('image', r['artifact'])
                    or original_row['system_hint'] != system_hint() or original_row.get('question_variant', 'official') != 'official'):
                    raise ValueError('Invalid q_orig/prompt provenance')
                r['q_orig'] = q
        aurocs = auc_report(rows, groups, n)
        report.update(AUROCs=aurocs, status_by_category={a: dict(Counter(r['status'] for r in rows if r['artifact'] == a)) for a in sorted({r['artifact'] for r in rows})},
            nonlocal_rate_by_category={a: mean(r['status'] == 'nonlocal' for r in rows if r['artifact'] == a) for a in sorted({r['artifact'] for r in rows})},
            descriptives=[{k: r.get(k) for k in ('id', 'q_claim', 'negative_box_area_fraction', 'Z1max', 'status')} for r in rows])
        if split == 'train':
            grid = [evaluate(samples, retain_z1(samples, rows, t), baseline, t, 'z1') for t in [None]+Z1_GRID]
            selected = choose(grid, 'z1')
            target_eval = selected or grid[0]
            q_grid = [evaluate_policy(samples, rows, dict(family='q_orig', tau=t), prior['category_precision'], baseline) for t in [None]+UNIT_GRID]
            best_q = choose_q(q_grid)
            target_tau = target_eval['policy']['tau']
            target = retain_z1(samples, rows, target_tau)
            randoms = random_control(samples, rows, target)
            primary = aurocs['primary']
            verdict = deletion_gate(primary['effective']['estimate'], primary['paired_difference']['estimate'], selected,
                                    best_q, baseline, randoms['summary']['CHAIR']['mean'])
            verdict['reasons'] = [r.replace('s_blur', 'Z1 effective').replace('M3', 'Z1') for r in verdict['reasons']]
            if failures['operational_failure']:
                verdict['reasons'].append('invalid claim rate >10%')
            verdict['passed'] = not verdict['reasons']
            report.update(grid=grid, q_orig_grid=q_grid, best_q_orig=best_q, selected=target_eval, random_matched=randoms)
        else:
            verdict = frozen['gate']
            if not verdict['passed']:
                report.update(gate=verdict, scores=rows, verdict='exploratory AUROC diagnostics only', rule_sha256=sha256(rule))
                out.mkdir(parents=True)
                write_json(out/'report.json', report)
                return frozen, report
            target_tau = frozen['selected']['policy']['tau']
            target = retain_z1(samples, rows, target_tau)
            target_eval = evaluate(samples, target, baseline, target_tau, 'z1')
        report.update(category_matched_retention=macro(policy_scores(samples, category_kept(samples, rows, prior, target))),
            sensitivities={status: evaluate(samples, retain_z1(samples, rows, target_tau, status), baseline, target_tau, 'z1')
                           for status in ('invalid', 'nonlocal')})
    report.update(gate=verdict, scores=rows)
    if method == 'z1':
        for r in rows:
            r['retained'] = r['artifact'] in target[r['key']]
    out.mkdir(parents=True)
    if split == 'train':
        frozen = dict(schema=SCHEMA, stage='train_frozen', method=method, gate=verdict, selected=target_eval,
            smoke=bool(smoke_source),
            full_selected=report.get('full_selected'), target_categories=target_categories(prior),
            category_precision=prior['category_precision'], disclosure=DISCLOSURE, failure_limit=.1,
            training=dict(manifest_sha256=digest(items), samples_sha256=sha256(samples_path), groups_sha256=sha256(groups_csv),
                group_ids=sorted(set(groups.values())), selection_sha256=sha256(selection), m3_rule_sha256=sha256(m3_rule),
                inventory_sha256=sha256(inventory), probe_config_sha256=sha256(Path(probe)/'config.json'), revision=config['revision'],
                probe_records={p.name: sha256(p) for p in sorted((Path(probe)/'records').glob('*.json'))},
                orig_config_sha256=sha256(Path(orig)/'config.json') if orig else None))
        frozen['sha256'] = digest(frozen)
        write_json(out/'frozen_rule.json', frozen)
        freeze_path = out/'frozen_rule.json'
    else:
        freeze_path = Path(rule)
    allowed = (split == 'train' or verdict['passed']) and not failures['operational_failure']
    if allowed:
        comparison = paired(samples, base, target, groups_csv, n)
        report.update(paired_vs_baseline=comparison, E2=dict(baseline=e2(samples, base), policy=e2(samples, target)),
            Acc_unchanged=True, success=split == 'val' and comparison['val_success'] and not failures['operational_failure'])
        if mapping:
            exported = export_checklists(samples, mapping, target, out/'applied', sha256(freeze_path), handled)
            if gt_root:
                official_score(exported, gt_root, out/'official')
    report['verdict'] = ('STOP' if split == 'train' else 'inconclusive') if failures['operational_failure'] else (
        'exploratory success' if report.get('success') else 'no success claim')
    report['rule_sha256'] = sha256(freeze_path)
    write_json(out/'report.json', report)
    return frozen, report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('method', choices=('z2', 'z1'))
    p.add_argument('stage', choices=('train', 'val'))
    for k in ('manifest', 'samples', 'groups', 'inventory', 'probe', 'm3-rule', 'output'):
        p.add_argument('--'+k, required=True)
    for k in ('detection', 'selection', 'orig', 'rule', 'mapping', 'handled-list', 'gt-root', 'smoke-source'):
        p.add_argument('--'+k)
    p.add_argument('--bootstrap', type=int, default=2000)
    a = p.parse_args()
    _, report = analyze(a.method, a.stage, a.manifest, a.samples, a.groups, a.inventory, a.probe, a.m3_rule, a.output,
        a.detection, a.selection, a.orig, a.rule, a.bootstrap, a.mapping,
        read_json(a.handled_list) if a.handled_list else [], a.gt_root, a.smoke_source)
    if a.stage == 'train' and report['failures']['operational_failure']:
        raise SystemExit('STOP: Z failure rule exceeded; report and failed freeze written')


if __name__ == '__main__':
    main()
