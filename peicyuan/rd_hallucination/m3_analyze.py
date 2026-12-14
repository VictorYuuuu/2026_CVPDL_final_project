"""Frozen M3 train analysis: blur candidate, prespecified comparisons, R3 gate."""
import argparse
from collections import defaultdict
import math
from pathlib import Path
import random
from statistics import mean

from .common import OFFICIAL_COMMIT, crosswalk_identity, write_json
from .m3_common import (bootstrap, groups_for, macro, new_output, percentile, policy_scores,
                        read_json, sample_index, scoring, sha256)
from .p0 import digest
from .p0_report import distribution, load_run
from .validate import ACCEPTABLE
from .verify import tf_prompt

SCORES = ('q_orig', 's_blur', 'q_blur', 'q_gray', 's_gray', 's_blur_vs_sham', 'q_sham')
BLUR_GRID = [i / 100 for i in range(-50, 51, 5)]
UNIT_GRID = [i / 100 for i in range(0, 101, 5)]
DISCLOSURE = [
    'Exploratory follow-up after M2 on reused val; val is not untouched.',
    'Category comparator motivated by inspecting val GT descriptive_20261214; precision and thresholds fit on train only.',
    'No categories hardcoded and no method promoted after seeing val results.',
    'GT-supported / GT-unsupported labels may reflect incomplete GT. Contrast is a candidate ranking signal, not proof of language priors.',
    'Gray, M3+category, and sham contrast are descriptive only and never gate.',
    'Image P0 motivation AUROC: official 0.502 / definition 0.539.',
]


def auc(rows, field):
    """Mann-Whitney AUROC, average ranks for ties; undefined for a single class."""
    ordered = sorted(rows, key=lambda r: r[field])
    pos = sum(bool(r['supported']) for r in rows)
    neg = len(rows) - pos
    if not pos or not neg:
        return None
    total, i = 0., 0
    while i < len(ordered):
        j = i + 1
        while j < len(ordered) and ordered[j][field] == ordered[i][field]:
            j += 1
        total += sum(bool(r['supported']) for r in ordered[i:j]) * (i + 1 + j) / 2
        i = j
    return (total - pos * (pos + 1) / 2) / (pos * neg)


def join_runs(manifest, samples, runs, inventory=None):
    """Complete one-to-one join; no implicit inner joins, foreign claims or variants."""
    items = read_json(manifest)
    ids = [r['id'] for r in items]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate manifest IDs')
    index = sample_index(samples)
    if any(s.get('media_modality', s.get('modality')) != 'image' for s in samples):
        raise ValueError('M3 samples must contain images only, including zero-claim samples')
    expected = {(k, a) for k, s in index.items() for a in s['mapped_artifacts']}
    actual = set()
    for item in items:
        key, artifact = tuple(item['sample_key']), item['artifact']
        if key not in index or (key, artifact) in actual:
            raise ValueError('Foreign/duplicate manifest claim')
        s = index[key]
        if (item['sample_path'] != s['sample_path'] or item['modality'] != 'image'
                or item['primary'] != (s['validation_status'] in ACCEPTABLE)):
            raise ValueError('Manifest/sample path, modality or primary mismatch')
        actual.add((key, artifact))
    if actual != expected:
        raise ValueError('Incomplete manifest vs samples')
    if not {'orig', 'blur'} <= runs.keys():
        raise ValueError('orig and blur verifier runs required')
    loaded, bindings, reference = {}, {}, None
    for kind, path in runs.items():
        binding = read_json(Path(path)/'config.json')
        contract = {k: binding.get(k) for k in ('manifest_sha256', 'settings', 'official_commit', 'question_variant', 'definition')}
        contract.setdefault('question_variant', 'official')
        if contract['question_variant'] != 'official' or contract['official_commit'] != OFFICIAL_COMMIT:
            raise ValueError('M3 requires official prompts and pinned official commit')
        settings = contract['settings'] or {}
        required = dict(dtype='bf16', frames=16, max_new_tokens=512, seed=42, do_sample=False, temperature=0.0)
        if any(settings.get(k) != v for k, v in required.items()) or not settings.get('cache_dir'):
            raise ValueError('Verifier settings differ from frozen P0 settings')
        if reference is not None and contract != reference:
            raise ValueError('Verifier settings/manifests/prompts mismatch')
        reference = contract
        rows = load_run(path, manifest)
        if len({r['item']['id'] for r in rows}) != len(rows):
            raise ValueError('Duplicate verifier IDs')
        loaded[kind] = {r['item']['id']: r for r in rows}
        bindings[kind] = binding
    if len({b['data_root'] for b in bindings.values()}) != len(bindings):
        raise ValueError('Verifier runs must use distinct media roots')
    if inventory is not None:
        media = read_json(inventory)
        if media['manifest_sha256'] != digest(items):
            raise ValueError('Inventory manifest mismatch')
        paths = {i['sample_path'] for i in items}
        if {r['sample_path'] for r in media['images']} != paths or len(media['images']) != len(paths):
            raise ValueError('Inventory image population mismatch')
        for kind, binding in bindings.items():
            if kind != 'orig' and (binding.get('ablation_inventory_sha256') != sha256(inventory)
                                   or binding.get('ablation_kind') != kind):
                raise ValueError('Verifier ablation inventory provenance mismatch')
            for row in media['images']:
                expected_hash = row['source_sha256'] if kind == 'orig' else row['outputs'][kind]
                if sha256(Path(binding['data_root']) / row['sample_path']) != expected_hash:
                    raise ValueError('Source/output media hash mismatch')
    result = []
    token_contract = None
    for item in items:
        key = tuple(item['sample_key'])
        sample = index[key]
        row = dict(id=item['id'], key=key, artifact=item['artifact'], task=key[1],
                   primary=item['primary'], scoring=scoring(sample), label=sample['label'],
                   supported=item['artifact'] in sample['gt_artifacts'])
        prompt = None
        for kind, data in loaded.items():
            record = data[item['id']]
            if record.get('prompt') != tf_prompt('image', item['artifact']) or record.get('definition') is not None:
                raise ValueError('Verifier prompt/definition mismatch')
            current = (record['prompt'], record.get('system_hint'))
            if prompt is not None and current != prompt:
                raise ValueError('Verifier prompt/system mismatch')
            prompt = current
            token = record.get('token_decision')
            if not token:
                raise ValueError('Missing token decision provenance')
            if token_contract is not None and token != token_contract:
                raise ValueError('Verifier token settings mismatch')
            token_contract = token
            q, mass = record['q'], record['mass']
            if not (math.isfinite(q) and math.isfinite(mass) and 0 <= q <= 1 and 0 <= mass <= 1.000001):
                raise ValueError('Invalid q/mass')
            row['q_'+kind], row['mass_'+kind] = q, mass
        row['s_blur'] = row['q_orig'] - row['q_blur']
        if 'gray' in runs:
            row['s_gray'] = row['q_orig'] - row['q_gray']
        if 'sham' in runs:
            row['s_blur_vs_sham'] = row['q_sham'] - row['q_blur']
        result.append(row)
    return result, bindings


def category_precision(samples):
    counts = defaultdict(lambda: [0, 0])
    for s in samples:
        if scoring(s):
            for artifact in s['mapped_artifacts']:
                counts[artifact][0] += artifact in s['gt_artifacts']
                counts[artifact][1] += 1
    from .official import ARTIFACTS
    return {a: dict(supported=counts[a][0], claimed=counts[a][1],
                    precision=counts[a][0]/counts[a][1] if counts[a][1] else None) for a in ARTIFACTS}


def kept_claims(samples, claims, policy, priors=None, seed=None, matched=None):
    if policy['family'] not in ('keep_all', 'm3', 'q_orig', 'category', 'm3_category', 'random_matched'):
        raise ValueError('Unknown policy family')
    scores = {(r['key'], r['artifact']): r for r in claims}
    kept = {}
    for key, sample in sorted(sample_index(samples).items()):
        original = set(sample['mapped_artifacts'])
        if sample['validation_status'] not in ACCEPTABLE:
            kept[key] = original
            continue
        family = policy['family']
        if family == 'random_matched':
            if seed is None or seed not in range(100) or matched is None:
                raise ValueError('Random matched requires seed 0..99 and target policy')
            count = len(original) - len(matched[key])
            # Independent, stable stream per sample; exactly uniform k-subsets.
            rng = random.Random(digest([seed, list(key)]))
            kept[key] = original - set(rng.sample(sorted(original), count))
            continue
        selected = set()
        for artifact in original:
            row = scores[key, artifact]
            blur_keep = family not in ('m3', 'm3_category') or policy.get('tau') is None or row['s_blur'] >= policy['tau']
            prior = (priors or {}).get(artifact, {}).get('precision')
            cat_keep = policy.get('rho') is None or prior is None or prior >= policy['rho']
            if (family == 'keep_all' or (family == 'm3' and blur_keep)
                    or (family == 'q_orig' and (policy.get('tau') is None or row['q_orig'] >= policy['tau']))
                    or (family == 'category' and cat_keep) or (family == 'm3_category' and blur_keep and cat_keep)):
                selected.add(artifact)
            elif family not in ('m3', 'q_orig', 'category', 'm3_category'):
                raise ValueError('Unknown policy family')
        kept[key] = selected
    return kept


def evaluate_policy(samples, claims, policy, priors, baseline):
    kept = kept_claims(samples, claims, policy, priors)
    rows = policy_scores(samples, kept)
    scores = macro(rows)
    deleted = sum(len(s['mapped_artifacts']) - len(kept[k]) for k, s in sample_index(samples).items())
    scoring_deleted = sum(len(s['mapped_artifacts']) - len(kept[k]) for k, s in sample_index(samples).items() if scoring(s))
    delta = scores['Cover'] - baseline['Cover'] if scores['Cover'] is not None else None
    return dict(policy=policy, **scores, delta_Cover=delta, deleted_N=deleted,
                scoring_deleted_N=scoring_deleted, scored_N=len(rows), feasible=delta is not None and delta >= -.02 - 1e-12)


def choose(policies):
    feasible = [p for p in policies if p['feasible']]
    def threshold(value):
        return float('-inf') if value is None else value
    return min(feasible, key=lambda p: (p['CHAIR'], p['deleted_N'],
               -threshold(p['policy'].get('tau')), -threshold(p['policy'].get('rho')))) if feasible else None


def qualifies(policy, baseline):
    return bool(policy and policy['feasible'] and policy['deleted_N'] >= 1 and policy['CHAIR'] < baseline['CHAIR'])


def gate(blur_auc, difference, m3, q_orig, baseline, random_chair):
    reasons = []
    if blur_auc is None or blur_auc < .65:
        reasons.append('train AUROC(s_blur) < 0.65 or undefined')
    if difference is None or difference <= 0:
        reasons.append('train AUROC(s_blur) - AUROC(q_orig) is not positive')
    if not qualifies(m3, baseline):
        reasons.append('no nontrivial feasible M3 policy strictly improves baseline CHAIR')
    if not m3 or not q_orig or m3['CHAIR'] is None or q_orig['CHAIR'] is None or m3['CHAIR'] >= q_orig['CHAIR']:
        reasons.append('M3 CHAIR is not lower than best feasible q_orig')
    if not m3 or random_chair is None or m3['CHAIR'] is None or m3['CHAIR'] >= random_chair:
        reasons.append('M3 CHAIR is not below per-sample-matched random mean')
    return dict(passed=not reasons, verdict='proceed to val' if not reasons else 'insufficient evidence under this protocol', reasons=reasons)


def auc_report(claims, groups, n):
    population = [r for r in claims if r['scoring']]
    def report(rows):
        metrics = {f: bootstrap(rows, lambda rs, f=f: auc(rs, f), lambda r: groups[r['key']], n,
                               group_universe=groups.values())
                   for f in SCORES if all(f in r for r in rows)}
        def difference(rs):
            x, y = auc(rs, 's_blur'), auc(rs, 'q_orig')
            return x-y if x is not None and y is not None else None
        return dict(N=len(rows), supported_N=sum(r['supported'] for r in rows),
                    unsupported_N=sum(not r['supported'] for r in rows), AUROC=metrics,
                    blur_minus_orig=bootstrap(rows, difference, lambda r: groups[r['key']], n,
                                              group_universe=groups.values()))
    artifacts = {}
    for artifact in sorted({r['artifact'] for r in population}):
        rows = [r for r in population if r['artifact'] == artifact]
        yes = sum(r['supported'] for r in rows)
        artifacts[artifact] = report(rows) if yes >= 5 and len(rows)-yes >= 5 else dict(
            N=len(rows), supported_N=yes, unsupported_N=len(rows)-yes, reason='requires >=5 supported and >=5 unsupported')
    return dict(pooled=report(population), by_task={t: report([r for r in population if r['task'] == t])
                for t in sorted({r['task'] for r in population})}, within_artifact=artifacts)


def distribution_report(claims, runs):
    subsets = dict(all=claims, primary=[r for r in claims if r['primary']],
                   supported=[r for r in claims if r['scoring'] and r['supported']],
                   unsupported=[r for r in claims if r['scoring'] and not r['supported']],
                   real=[r for r in claims if r['label'] == 'real' and r['primary']])
    return {name: {kind: dict(q=distribution([r['q_'+kind] for r in rows]),
                             yes_no_mass=distribution([r['mass_'+kind] for r in rows]),
                             p_yes=distribution([r['q_'+kind]*r['mass_'+kind] for r in rows]),
                             p_no=distribution([(1-r['q_'+kind])*r['mass_'+kind] for r in rows]))
                   for kind in runs} for name, rows in subsets.items()}


def analyze(manifest, samples_path, runs, groups_csv, inventory, output, n=2000):
    out = new_output(output)
    samples = read_json(samples_path)
    # Never fit on val, even if the caller supplies a val samples.json.
    from .common import read_csv
    _, split = read_csv(groups_csv)
    if not split or any(r.get('split') != 'train' for r in split):
        raise ValueError('Analysis/rule fitting requires explicit train split rows')
    if set(runs) != {'orig', 'blur', 'gray', 'sham'}:
        raise ValueError('Train analysis requires all four verifier runs')
    claims, bindings = join_runs(manifest, samples, runs, inventory)
    groups = groups_for(samples, groups_csv)
    priors = category_precision(samples)
    baseline_kept = {k: set(s['mapped_artifacts']) for k, s in sample_index(samples).items()}
    baseline_rows = policy_scores(samples, baseline_kept)
    baseline = macro(baseline_rows)
    if not baseline_rows:
        raise ValueError('Empty R5 scoring population')
    families = dict(keep_all=[dict(family='keep_all')],
                    m3=[dict(family='m3', tau=t) for t in [None]+BLUR_GRID],
                    q_orig=[dict(family='q_orig', tau=t) for t in [None]+UNIT_GRID],
                    category=[dict(family='category', rho=t) for t in [None]+UNIT_GRID],
                    m3_category=[dict(family='m3_category', tau=t, rho=r) for t in [None]+BLUR_GRID for r in [None]+UNIT_GRID])
    evaluated = {f: [evaluate_policy(samples, claims, p, priors, baseline) for p in policies] for f, policies in families.items()}
    selected = {f: choose(rows) for f, rows in evaluated.items()}
    target = kept_claims(samples, claims, selected['m3']['policy'], priors)
    random_rows = []
    for seed in range(100):
        kept = kept_claims(samples, claims, dict(family='random_matched'), priors, seed, target)
        random_rows.append(dict(seed=seed, **macro(policy_scores(samples, kept))))
    random_summary = {m: dict(mean=mean(r[m] for r in random_rows),
                        randomization_range=[percentile([r[m] for r in random_rows], .025), percentile([r[m] for r in random_rows], .975)])
                      for m in ('Cover', 'CHAIR', 'F0.5')}
    aurocs = auc_report(claims, groups, n)
    pooled = aurocs['pooled']
    verdict = gate(pooled['AUROC']['s_blur']['estimate'], pooled['blur_minus_orig']['estimate'],
                   selected['m3'], selected['q_orig'], baseline, random_summary['CHAIR']['mean'])
    policy_intervals = {}
    for f, chosen in selected.items():
        kept = kept_claims(samples, claims, chosen['policy'], priors)
        scored = policy_scores(samples, kept)
        base = {r['key']: r for r in baseline_rows}
        policy_intervals[f] = {m: bootstrap(scored, lambda rs, m=m: mean(r[m]-base[r['key']][m] for r in rs) if rs else None,
                                          lambda r: groups[r['key']], n, group_universe=groups.values()) for m in ('Cover', 'CHAIR', 'F0.5')}
    # E1 is separately restricted to baseline detector-positive fake samples.
    e1_samples = [s for s in samples if s['prediction'] == 'Likely Manipulated']
    e1 = {f: macro(policy_scores(e1_samples, kept_claims(samples, claims, row['policy'], priors))) for f, row in selected.items()}
    frozen = dict(schema='M3-frozen-r2', candidate='blur', selected_m3=selected['m3'],
                  selected_category=selected['category'], selected_q_orig=selected['q_orig'],
                  m3_allowed=verdict['passed'], category_allowed=qualifies(selected['category'], baseline),
                  category_precision=priors, gate=verdict, tie_order='lower CHAIR, fewer deletions, larger threshold',
                  training=dict(manifest_sha256=digest(read_json(manifest)), samples_sha256=sha256(samples_path),
                                groups_sha256=sha256(groups_csv), inventory_sha256=sha256(inventory), runs=bindings),
                  disclosure=DISCLOSURE)
    report = dict(AUROCs=aurocs, distributions=distribution_report(claims, runs),
                  baseline_R5=baseline, R5_keys=[list(r['key']) for r in baseline_rows],
                  policies=evaluated, selected=selected, selected_delta_group_CIs=policy_intervals,
                  E1=e1, random_matched=dict(seeds=random_rows, summary=random_summary,
                      interpretation='100 per-sample-matched random deletions; range is not a bootstrap CI'),
                  gate=verdict, disclosure=DISCLOSURE,
                  official_output='Run the official converter/cal_score separately; R5 and E1 populations are reported independently.')
    out.mkdir(parents=True)
    write_json(out/'report.json', report)
    write_json(out/'frozen_rule.json', frozen)
    return frozen, report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest', 'samples', 'groups', 'inventory', 'orig', 'blur', 'gray', 'sham', 'output'):
        p.add_argument('--'+name, required=True)
    p.add_argument('--bootstrap', type=int, default=2000)
    a = p.parse_args()
    analyze(a.manifest, a.samples, {k: getattr(a, k) for k in ('orig', 'blur', 'gray', 'sham')},
            a.groups, a.inventory, a.output, a.bootstrap)


if __name__ == '__main__':
    main()
