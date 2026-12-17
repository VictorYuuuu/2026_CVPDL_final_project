"""Frozen H r2 DEV analysis, explicit freeze, and one exploratory val application.

Uses the unchanged M4 R5 claim join, repository rank AUROC/group bootstrap,
Z1 feasibility/chooser, Z paired metrics and official checklist exporter.
All intervals are conditional on fitted heads, prior predictions and selected
policy. Missing scores serialize as null+status; infinity exists only in ranks.
"""
import argparse
from collections import Counter, defaultdict
import math
from pathlib import Path
import random
from statistics import mean

import numpy as np

from .common import write_json, canonical
from .h_extract import checked, signed, IMAGE_ARTIFACTS, load_features
from .h_icb import load_heads, predict, crossfit_priors, prior_scores
from .m3_analyze import auc, UNIT_GRID, choose as choose_q, evaluate_policy, gate as z_deletion_gate
from .m3_common import (bootstrap, groups_for, macro, new_output, policy_scores,
                        read_json, sample_index, sha256, percentile)
from .m4_agree import claim_manifest
from .p0 import digest
from .p0_report import load_run
from .validate import ACCEPTABLE
from .z_analyze import (choose, evaluate, paired, e2, category_kept, load_m3,
                        export_checklists, official_score)

SCHEMA = 'H-frozen-r2'
GRID = [.05, .1, .2, .3, .4, .5, .6, .7]
DISCLOSURE = [
    'Success means better GT-support prediction for Qwen claims than verbal and no-look baselines.',
    'Failure means no demonstrated incremental value under this protocol.',
    'Layers 24/30, C=.1 and feature choice were selected by the source author on train+val.',
    'Val is reused and exploratory; DEV threshold selection is optimistic.',
    'Bootstrap CIs conditional on fitted heads, prior predictions and selected policy.',
    'Missing/out-of-16 claims are force-retained, with effective ranks above finite scores.',
    'Matched controls adapt M4: same per-image counts among eligible claims and identical forced retention.',
]


def effective_auc(rows, field='H'):
    ranked = [dict(r, rank=float('inf') if r[field] is None else r[field]) for r in rows]
    return auc(ranked, 'rank')


def failures(rows):
    # Out-of-taxonomy claims are counted separately and excluded from denominator.
    inside = [r for r in rows if r['status'] != 'out_of_16']
    bad = sum(r['status'] != 'ok' for r in inside)
    rate = bad/len(inside) if inside else 0.
    return dict(claims_N=len(rows), in_16_N=len(inside), out_of_16_N=len(rows)-len(inside),
        invalid_N=bad, invalid_rate=rate, operational_stop=rate > .1,
        status_counts=dict(Counter(r['status'] for r in rows)))


def auc_comparison(rows, comparator, groups, n=2000):
    """Identical rows and cluster draws for both methods; no independent drops."""
    if any(r.get(comparator) is None or not math.isfinite(r[comparator]) for r in rows):
        raise ValueError('Comparator missing on contracted population')
    def interval(fn):
        return bootstrap(rows, fn, lambda r: groups[r['key']], n, seed=0, group_universe=groups.values())
    def difference(rs):
        h, c = effective_auc(rs), auc(rs, comparator)
        return h-c if h is not None and c is not None else None
    return dict(N=len(rows), ids=[r['id'] for r in rows], supported_N=sum(r['supported'] for r in rows),
        H=interval(effective_auc), comparator=interval(lambda rs: auc(rs, comparator)),
        paired_difference=interval(difference))


def auc_report(rows, groups, n=2000, comparisons=True):
    full = [r for r in rows if r['scoring']]
    common = [r for r in full if r['status'] == 'ok']
    def summary(rs):
        return dict(N=len(rs), supported_N=sum(r['supported'] for r in rs), ids=[r['id'] for r in rs],
            AUROC=bootstrap(rs, effective_auc, lambda r: groups[r['key']], n, seed=0, group_universe=groups.values()))
    report = dict(full=summary(full), scorable_only=summary(common))
    if comparisons:
        report['comparisons'] = {f: auc_comparison(full if f in ('q_orig', 'P_cat', 'P_cat_task') else common, f, groups, n)
                                 for f in ('q_orig', 'rung2', 'V', 'P_cat', 'P_cat_task')}
    def conditional(fields):
        cells = defaultdict(list)
        for r in full:
            cells['|'.join(r[f] for f in fields)].append(r)
        values, covered = {}, 0
        for name, rs in sorted(cells.items()):
            yes = sum(r['supported'] for r in rs)
            if yes >= 5 and len(rs)-yes >= 5:
                values[name] = summary(rs)
                covered += len(rs)
            else:
                values[name] = dict(N=len(rs), supported_N=yes, unsupported_N=len(rs)-yes,
                                    reason='requires >=5 supported and >=5 unsupported')
        return dict(cells=values, covered_N=covered, total_N=len(full), coverage=covered/len(full) if full else None)
    report.update(within_category=conditional(['artifact']), within_category_task=conditional(['artifact', 'task']))
    return report


def permutation_reference(rows, groups, repetitions=200):
    cells = defaultdict(list)
    for r in rows:
        if r['scoring']:
            cells[r['artifact']+'|'+r['task']].append(r)
    feasible, excluded, included = {}, {}, []
    for cell, rs in sorted(cells.items()):
        finite = [r for r in rs if r['status'] == 'ok']
        sizes = Counter(groups[r['key']] for r in finite)
        ok = bool(finite) and max(sizes.values())*2 <= len(finite)
        if ok:
            feasible[cell] = rs
            included.extend(rs)
        else:
            excluded[cell] = dict(N=len(rs), finite_N=len(finite), group_sizes=dict(sizes),
                reason='cross-group derangement impossible: largest finite group exceeds half, or no finite scores')
    rng, distribution = random.Random(0), []
    for _ in range(repetitions):
        shuffled = []
        for rs in feasible.values():
            buckets = defaultdict(list)
            for r in rs:
                if r['status'] == 'ok':
                    buckets[groups[r['key']]].append(r)
            order = sorted(buckets)
            rng.shuffle(order)
            ordered = []
            for g in order:
                bucket = list(buckets[g])
                rng.shuffle(bucket)
                ordered.extend(bucket)
            largest = max(map(len, buckets.values()))
            shift = rng.randint(largest, len(ordered)-largest)
            sources = ordered[shift:]+ordered[:shift]
            for target, source in zip(ordered, sources):
                if groups[target['key']] == groups[source['key']]:
                    raise AssertionError('Permutation crossed same group')
                shuffled.append(dict(target, H=source['H']))
            shuffled.extend(r for r in rs if r['status'] != 'ok')
        distribution.append(effective_auc(shuffled))
    finite_dist = [x for x in distribution if x is not None]
    return dict(label='permutation reference distribution', seed=0, repetitions=repetitions,
        feasible_cells=sorted(feasible), excluded_cells=excluded, excluded_claims_N=sum(r['N'] for r in excluded.values()),
        N=len(included), ids=[r['id'] for r in included], observed=effective_auc(included), distribution=distribution,
        reference_range=[percentile(finite_dist, .025), percentile(finite_dist, .975)],
        missing_statuses_fixed=True, interpretation='descriptive reference distribution; no p-value claim')


def retain(samples, rows, p):
    lookup = {(r['key'], r['artifact']): r for r in rows}
    target = {}
    threshold = math.log(p/(1-p)) if p is not None else None
    for key, sample in sample_index(samples).items():
        original = set(sample['mapped_artifacts'])
        if p is None or sample['validation_status'] not in ACCEPTABLE:
            target[key] = original
        else:
            target[key] = {a for a in original if lookup[key, a]['status'] != 'ok' or lookup[key, a]['H'] >= threshold}
    return target


def matched(samples, rows, target, seed=None):
    lookup = {(r['key'], r['artifact']): r for r in rows}
    kept = {}
    for key, sample in sorted(sample_index(samples).items()):
        original = set(sample['mapped_artifacts'])
        forced = {a for a in original if lookup[key, a]['status'] != 'ok'}
        if sample['validation_status'] not in ACCEPTABLE:
            forced = original
        if not forced <= target[key] or not target[key] <= original:
            raise ValueError('Target violates shared forced retention')
        pool, count = sorted(original-forced), len(target[key]-forced)
        if seed is None:
            selected = sorted(pool, key=lambda a: (-lookup[key, a]['P_cat_task'], a))[:count]
        else:
            if seed not in range(100):
                raise ValueError('Random seeds must be 0..99')
            selected = random.Random(digest([seed, list(key)])).sample(pool, count)
        kept[key] = forced | set(selected)
    return kept


def random_report(samples, rows, target):
    values = [dict(seed=s, **macro(policy_scores(samples, matched(samples, rows, target, s)))) for s in range(100)]
    return dict(seeds=values, summary={m: dict(mean=mean(r[m] for r in values),
        randomization_range=[percentile([r[m] for r in values], .025), percentile([r[m] for r in values], .975)])
        for m in ('Cover', 'CHAIR', 'F0.5')}, interpretation='randomization range, not bootstrap CI')


def gate(aurocs, selected, best_q, baseline, random_chair, prior_chair, operational_stop=False):
    differences = aurocs['comparisons']
    verdict = z_deletion_gate(aurocs['full']['AUROC']['estimate'], differences['q_orig']['paired_difference']['estimate'],
                             selected, best_q, baseline, random_chair)
    reasons = [s.replace('s_blur', 'H effective').replace('M3', 'H') for s in verdict['reasons']]
    for field in ('rung2', 'V', 'P_cat', 'P_cat_task'):
        delta = differences[field]['paired_difference']['estimate']
        if delta is None or delta <= 0:
            reasons.append('H AUROC difference vs '+field+' is not positive')
    if selected is None or prior_chair is None or selected['CHAIR'] >= prior_chair:
        reasons.append('H CHAIR is not strictly below matched-prior CHAIR')
    if operational_stop:
        reasons.append('invalid/unscorable in-16 rate >10%: operational STOP')
    return dict(passed=not reasons, reasons=reasons, decision='development decision, not statistical significance')


def join_scores(manifest, samples, membership, split, z, predictions, priors, orig=None):
    m = checked(membership, 'H-membership-r2')
    by_path = {canonical(s['sample_path']): s for s in samples}
    if set(by_path) != set(m['ids'][split]) or len(by_path) != len(samples):
        raise ValueError('Claims image population differs from membership')
    for r in m['sets'][split]:
        if any(str(by_path[r['sample_path']][k]) != str(r[k]) for k in ('task', 'label')):
            raise ValueError('Claim image metadata differs from membership')
    rows = claim_manifest(manifest, samples)
    paths = {k: s['sample_path'] for k, s in sample_index(samples).items()}
    idx = {sid: i for i, sid in enumerate(z.get('ids', []))}
    qs = {r['item']['id']: r for r in load_run(orig, manifest)} if orig else None
    for r in rows:
        r['sample_path'] = paths[r['key']]
        r.update(H=None, rung2=None, V=None)
        if r['artifact'] not in IMAGE_ARTIFACTS:
            r['status'] = 'out_of_16'
        elif r['sample_path'] not in idx:
            r['status'] = 'extraction_failed'
        else:
            i, j = idx[r['sample_path']], IMAGE_ARTIFACTS.index(r['artifact'])
            scores = {k: float(predictions[k][i, j]) for k in ('H', 'rung2', 'V')}
            if not all(math.isfinite(v) for v in scores.values()):
                r['status'] = 'nonfinite_head_score'
            else:
                r.update(scores, status='ok')
        if qs is not None:
            from .verify import tf_prompt, system_hint
            q = qs[r['id']]
            if (q['prompt'] != tf_prompt('image', r['artifact']) or q['system_hint'] != system_hint() or
                    q.get('question_variant', 'official') != 'official' or not math.isfinite(q['q']) or not 0 <= q['q'] <= 1):
                raise ValueError('Invalid q_orig/prompt provenance')
            r['q_orig'] = q['q']
        if priors is not None:
            pc, pct = (priors['scores'][r['id']] if split == 'DEV' else prior_scores(priors['val_table'], r['artifact'], r['task']))
            r.update(P_cat=pc, P_cat_task=pct)
    return rows


def bindings(paths):
    return {k: dict(path=str(Path(p).resolve()), sha256=sha256(p)) for k, p in paths.items() if p is not None}


def verify_bindings(values):
    for k, value in values.items():
        if sha256(value['path']) != value['sha256']:
            raise ValueError('Provenance mismatch: '+k)


def code_bindings():
    names = ['h_extract.py', 'h_icb.py', 'h_analyze.py', 'm4_agree.py', 'm3_analyze.py', 'm3_common.py',
             'z_analyze.py', 'common.py', 'metrics.py', 'm3_compare.py', 'p0_report.py', 'verify.py']
    return bindings({n: Path(__file__).parent/n for n in names})


def port_sanity(z, predictions, rows):
    from scipy.stats import spearmanr
    det = {str(layer): dict(N=len(z.get('ids', [])), accuracy=float(np.mean((predictions['detection'+str(layer)] >= 0) == z['label']))
              if len(z.get('ids', [])) else None) for layer in (24, 30)}
    paired_rows = [r for r in rows if r['status'] == 'ok']
    corr = spearmanr([r['rung2'] for r in paired_rows], [r['q_orig'] for r in paired_rows]).statistic if len(paired_rows) > 1 else None
    return dict(detection=det, rung2_vs_q_spearman=float(corr) if corr is not None and math.isfinite(corr) else None,
        rung2_vs_q_N=len(paired_rows), investigation_required=any(v['accuracy'] is None or v['accuracy'] < .8 for v in det.values()))


def train(a):
    out = new_output(a.output)
    m = checked(a.membership, 'H-membership-r2')
    heads, artifacts = load_heads(a.heads, a.membership)
    z, inventory, config = load_features(a.features, a.membership, 'DEV')
    if config['revision'] != artifacts['revision']:
        raise ValueError('FIT/DEV model revision mismatch')
    samples = read_json(a.samples)
    groups = groups_for(samples, a.groups)
    if set(groups.values()) != set(m['groups']['DEV']):
        raise ValueError('DEV group mismatch')
    # Freeze baseline M3 provenance against the exact DEV population.
    m3 = load_m3(a.m3_rule)
    if any(m3['training'][k] != v for k, v in dict(manifest_sha256=digest(read_json(a.manifest)),
        samples_sha256=sha256(a.samples), groups_sha256=sha256(a.groups)).items()):
        raise ValueError('M3 training population mismatch')
    if read_json(Path(a.orig)/'config.json') != m3['training']['runs']['orig']:
        raise ValueError('q_orig config differs from frozen M3 provenance')
    pred = predict(heads, z)
    rows = join_scores(a.manifest, samples, a.membership, 'DEV', z, pred, None, a.orig)
    priors = crossfit_priors(m['sets']['DEV'], rows)
    for r in rows:
        r['P_cat'], r['P_cat_task'] = priors['scores'][r['id']]
    status = failures(rows)
    sanity = port_sanity(z, pred, rows)
    report = dict(schema='H-train-r2', disclosure=DISCLOSURE, failures=status, port_sanity=sanity,
                  scores=rows, prevalence_descriptive=artifacts['prevalence_descriptive'])
    out.mkdir(parents=True)
    write_json(out/'priors.json', priors)
    inputs = dict(membership=a.membership, artifacts=Path(a.heads)/'artifacts.json',
        heads=Path(a.heads)/'heads.pkl', fit_targets=Path(a.heads)/'fit_targets.npz',
        manifest=a.manifest, samples=a.samples, groups=a.groups, orig_config=Path(a.orig)/'config.json',
        m3_rule=a.m3_rule, features_config=Path(a.features)/'config.json', features_inventory=Path(a.features)/'inventory.json')
    for p in sorted((Path(a.orig)/'records').glob('*.json')):
        inputs['orig_record:'+p.name] = p
    inputs['priors'] = out/'priors.json'
    if getattr(a, 'port_investigation', None):
        inputs['port_investigation'] = a.port_investigation
        report['port_investigation'] = read_json(a.port_investigation)
        if not report['port_investigation'].get('resolved') or not report['port_investigation'].get('evidence'):
            raise ValueError('Port investigation needs resolved=true and concrete evidence')
    stopped = status['operational_stop'] or (sanity['investigation_required'] and not getattr(a, 'port_investigation', None))
    report['operational_stop'] = stopped
    if stopped:
        report.update(gate=dict(passed=False, reasons=['operational failure or port sanity requires investigation']), verdict='STOP')
    else:
        aurocs = auc_report(rows, groups, a.bootstrap)
        base = {k: set(s['mapped_artifacts']) for k, s in sample_index(samples).items()}
        baseline = macro(policy_scores(samples, base))
        if baseline['CHAIR'] is None:
            raise ValueError('Empty R5 population')
        grid = [evaluate(samples, retain(samples, rows, p), baseline, p, 'z1') for p in [None]+GRID]
        for row in grid:
            row['policy']['family'] = 'H'
        selected = choose(grid, 'z1')
        target = retain(samples, rows, selected['policy']['tau'] if selected else None)
        qgrid = [evaluate_policy(samples, rows, dict(family='q_orig', tau=t), None, baseline) for t in [None]+UNIT_GRID]
        best_q = choose_q(qgrid)
        randoms = random_report(samples, rows, target)
        prior = macro(policy_scores(samples, matched(samples, rows, target)))
        verdict = gate(aurocs, selected, best_q, baseline, randoms['summary']['CHAIR']['mean'], prior['CHAIR'])
        report.update(AUROCs=aurocs, permutation=permutation_reference(rows, groups), baseline_R5=baseline,
            grid=grid, selected=selected, q_orig_grid=qgrid, best_q_orig=best_q, random_matched=randoms,
            prior_matched=prior, gate=verdict, verdict='gate passed' if verdict['passed'] else 'no demonstrated incremental value under this protocol',
            paired_vs_baseline=paired(samples, base, target, a.groups, a.bootstrap))
    report.update(bindings=bindings(inputs), code=code_bindings())
    write_json(out/'report.json', report)
    if stopped:
        raise SystemExit('STOP: inspect report.json; no freeze authorized')
    return report


def freeze(training, membership, heads_root, output):
    out = new_output(output)
    report = read_json(Path(training)/'report.json')
    if report.get('schema') != 'H-train-r2' or report['operational_stop']:
        raise ValueError('Completed DEV analysis required')
    verify_bindings(report['bindings'])
    verify_bindings(report['code'])
    if report['code'] != code_bindings():
        raise ValueError('Code differs from DEV analysis')
    if sha256(membership) != report['bindings']['membership']['sha256'] or sha256(Path(heads_root)/'artifacts.json') != report['bindings']['artifacts']['sha256']:
        raise ValueError('Freeze membership/heads differ from DEV')
    _, artifacts = load_heads(heads_root, membership)
    priors_path = Path(training)/'priors.json'
    priors = checked(priors_path, 'H-priors-r2')
    files = dict(report['bindings'])
    files.update(bindings(dict(training_report=Path(training)/'report.json')))
    selected = report['selected']
    value = signed(dict(schema=SCHEMA, gate=report['gate'], threshold=selected['policy']['tau'] if selected else None,
        membership_sha256=sha256(membership), artifacts_sha256=sha256(Path(heads_root)/'artifacts.json'),
        revision=artifacts['revision'], verbal_order=artifacts['verbal_order'],
        fold_assignments=priors['folds'], prior_tables=priors, bindings=files, code=report['code'],
        disclosure=DISCLOSURE, policy='delete iff sigmoid(H)<p; unavailable force-retained', stage='frozen_before_val'))
    write_json(out/'frozen.json', value)
    return value


def authorize_val(rule, membership, heads):
    frozen = checked(rule, SCHEMA)
    verify_bindings(frozen['bindings'])
    verify_bindings(frozen['code'])
    if frozen['stage'] != 'frozen_before_val' or frozen['code'] != code_bindings():
        raise ValueError('Frozen code provenance mismatch')
    if sha256(membership) != frozen['membership_sha256'] or sha256(Path(heads)/'artifacts.json') != frozen['artifacts_sha256']:
        raise ValueError('Val membership/heads differ from freeze')
    return frozen


def val(a):
    out = new_output(a.output)
    f = authorize_val(a.rule, a.membership, a.heads)
    heads, artifacts = load_heads(a.heads, a.membership)
    z, inventory, config = load_features(a.features, a.membership, 'val')
    if config['revision'] != f['revision']:
        raise ValueError('Val extraction model revision mismatch')
    if f['gate']['passed']:
        if not all(getattr(a, k, None) for k in ('mapping', 'handled_list', 'gt_root', 'm3_rule')):
            raise ValueError('Passing gate val requires mapping, handled-list, gt-root and frozen M3 rule')
        if sha256(a.m3_rule) != f['bindings']['m3_rule']['sha256']:
            raise ValueError('Val M3 rule differs from freeze')
    # Exclusive receipt before val label access prevents repeat application to new outputs.
    write_json(Path(a.rule).parent/'val_started.json', dict(rule_sha256=sha256(a.rule), output=str(out),
        features_sha256=sha256(Path(a.features)/'inventory.json')))
    samples = read_json(a.samples)
    groups = groups_for(samples, a.groups)
    m = checked(a.membership)
    if set(groups.values()) != set(m['groups']['val']):
        raise ValueError('Val group membership mismatch')
    rows = join_scores(a.manifest, samples, a.membership, 'val', z, predict(heads, z), f['prior_tables'])
    status = failures(rows)
    report = dict(schema='H-val-r2', exploratory=True, disclosure=DISCLOSURE, rule_sha256=sha256(a.rule),
        AUROCs=auc_report(rows, groups, a.bootstrap, comparisons=False), scores=rows, failures=status,
        gate=f['gate'], inputs=bindings(dict(manifest=a.manifest, samples=a.samples, groups=a.groups,
            features_inventory=Path(a.features)/'inventory.json')))
    out.mkdir(parents=True)
    if not f['gate']['passed'] or status['operational_stop']:
        report['verdict'] = 'standalone exploratory val AUROC diagnostics only'
    else:
        base = {k: set(s['mapped_artifacts']) for k, s in sample_index(samples).items()}
        target = retain(samples, rows, f['threshold'])
        category = category_kept(samples, rows, load_m3(a.m3_rule))
        report.update(paired_vs_baseline=paired(samples, base, target, a.groups, a.bootstrap),
            paired_vs_M3_category=paired(samples, category, target, a.groups, a.bootstrap),
            baseline_R5=macro(policy_scores(samples, base)), H_R5=macro(policy_scores(samples, target)),
            M3_category_R5=macro(policy_scores(samples, category)), E2=dict(baseline=e2(samples, base), H=e2(samples, target)),
            Acc_unchanged=True)
        if getattr(a, 'z2_report', None):
            report['Z2_reference_exploratory'] = read_json(a.z2_report).get('selected')
        export = export_checklists(samples, a.mapping, target, out/'applied', sha256(a.rule), read_json(a.handled_list))
        official_score(export, a.gt_root, out/'official')
        report['verdict'] = 'exploratory success' if report['paired_vs_baseline']['val_success'] else 'no success claim'
    write_json(out/'report.json', report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sp = p.add_subparsers(dest='command', required=True)
    q = sp.add_parser('freeze')
    for k in ('training', 'membership', 'heads', 'output'):
        q.add_argument('--'+k, required=True)
    for command in ('train', 'val'):
        q = sp.add_parser(command)
        for k in ('membership', 'heads', 'features', 'manifest', 'samples', 'groups', 'output'):
            q.add_argument('--'+k, required=True)
        q.add_argument('--bootstrap', type=int, default=2000)
        if command == 'train':
            for k in ('orig', 'm3-rule'):
                q.add_argument('--'+k, required=True)
            q.add_argument('--port-investigation')
        else:
            q.add_argument('--rule', required=True)
            for k in ('mapping', 'handled-list', 'gt-root', 'm3-rule', 'z2-report'):
                q.add_argument('--'+k)
    a = p.parse_args()
    if a.command == 'freeze':
        freeze(a.training, a.membership, a.heads, a.output)
    elif a.command == 'train':
        train(a)
    else:
        val(a)


if __name__ == '__main__':
    main()
