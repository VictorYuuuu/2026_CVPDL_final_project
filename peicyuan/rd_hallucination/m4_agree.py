"""Frozen M4 r2: external corroboration, effective retention, and train-only gate.

No inference imports. All joins are total over the baseline image population;
missing external records are evidence failures, never implicit inner joins.
"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import random
from statistics import mean

from .common import canonical, read_csv, record_path, write_json
from .m3_analyze import (UNIT_GRID, auc, choose as choose_q, evaluate_policy,
                         gate as m3_gate, join_runs, kept_claims)
from .m3_common import (bootstrap, groups_for, macro, new_output, percentile,
                        policy_scores, read_json, sample_index, scoring, sha256)
from .m3_project import record_files
from .metrics import sample_scores
from .official import ARTIFACTS, get_prediction
from .p0 import digest
from .validate import ACCEPTABLE, classify

SCHEMA = 'M4-frozen-r2'
MODELS = ('X1', 'X2')
MISSING = 'retain_all_if_either_missing'
DISCLOSURE = [
    'External corroboration is a candidate GT-support signal; annotations may be incomplete.',
    'Primary AUROC is effective retention score AUROC, not pure agreement discrimination.',
    'InternVL3.5 shares a Qwen3 language backbone; MiMo is a different family.',
    'Shared Qwen3-8B mapper can introduce correlated mapping errors; no blinded audit.',
    'Exploratory reused val; q_orig comparator is train-only and omitted on val.',
    'Single-model and missing-evidence sensitivities are descriptive and never selected.',
]


def claim_manifest(manifest, samples):
    """Same manifest/sample population checks as M3, without blur inventory."""
    items, index, seen = read_json(manifest), sample_index(samples), set()
    if any(s.get('media_modality', s.get('modality')) != 'image' for s in samples):
        raise ValueError('M4 requires images only')
    if len({r['id'] for r in items}) != len(items):
        raise ValueError('Duplicate manifest IDs')
    result = []
    for item in items:
        key, a = tuple(item['sample_key']), item['artifact']
        if key not in index or (key, a) in seen:
            raise ValueError('Foreign/duplicate manifest claim')
        s = index[key]
        if (item['sample_path'] != s['sample_path'] or item['modality'] != 'image'
                or item['primary'] != (s['validation_status'] in ACCEPTABLE)):
            raise ValueError('Manifest/sample path, modality or primary mismatch')
        seen.add((key, a))
        result.append(dict(id=item['id'], key=key, artifact=a, task=key[1],
                           primary=item['primary'], scoring=scoring(s), label=s['label'],
                           supported=a in s['gt_artifacts']))
    if seen != {(k, a) for k, s in index.items() for a in s['mapped_artifacts']}:
        raise ValueError('Incomplete manifest vs samples')
    return result


def external_evidence(samples, roots):
    """Validate identities even when the response itself will be excluded."""
    if set(roots) != set(MODELS):
        raise ValueError('Both X1 and X2 detection and mapping roots required')
    index, result, bindings = sample_index(samples), {}, {}
    for model in MODELS:
        if set(roots[model]) != {'detection', 'mapping'}:
            raise ValueError('External roots require detection and mapping')
        trees = {kind: record_files(path, require_response=False) for kind, path in roots[model].items()}
        bindings[model] = {}
        for kind, records in trees.items():
            if not set(records) <= set(index):
                raise ValueError(f'Foreign external identity: {model}/{kind}')
            bindings[model][kind] = []
            for key, (path, record) in sorted(records.items()):
                if record_path(record) != canonical(index[key]['sample_path']):
                    raise ValueError(f'External source-path identity mismatch: {model}/{kind}/{key}')
                meta = record['sample'].get('media_meta') or {}
                label = meta.get('source_label') or record['sample'].get('label')
                if label is not None and label != index[key]['label']:
                    raise ValueError('External label identity mismatch')
                bindings[model][kind].append(dict(key=list(key), path=str(path.resolve()), sha256=sha256(path)))
        result[model] = {}
        for key in index:
            det = trees['detection'].get(key)
            mapping = trees['mapping'].get(key)
            prediction = get_prediction(det[1]) if det else None
            response = det[1].get('response') if det else None
            status, parsed, _ = classify(mapping[1].get('response')) if mapping else ('missing', {}, [])
            if det is None:
                reason = 'missing_record'
            elif (not isinstance(response, str) or not response.strip()
                  or '[ERROR]' in response or response.strip().lower() in ('r', 'dk')):
                reason = 'inference_error'
            elif mapping is None:
                reason = 'missing_record'
            elif status not in ACCEPTABLE:
                reason = 'invalid_mapping'
            else:
                reason = 'valid_claims' if any(parsed.values()) else 'valid_zero_claim'
            valid = reason in ('valid_claims', 'valid_zero_claim')
            result[model][key] = dict(valid=valid, reason=reason, mapping_status=status,
                                     artifacts=sorted(a for a, v in parsed.items() if v) if valid else [],
                                     prediction=prediction, detection_present=det is not None)
    return result, bindings


def failure_report(samples, evidence):
    index = sample_index(samples)
    def summarize(model, keys):
        bad = [k for k in keys if not evidence[model][k]['valid']]
        claims = sum(len(index[k]['mapped_artifacts']) for k in keys)
        failed_claims = sum(len(index[k]['mapped_artifacts']) for k in bad)
        return dict(images_N=len(keys), failed_images_N=len(bad),
                    image_failure_rate=len(bad)/len(keys) if keys else None,
                    claims_N=claims, failed_claims_N=failed_claims,
                    claim_failure_rate=failed_claims/claims if claims else None,
                    reasons=dict(Counter(evidence[model][k]['reason'] for k in keys)))
    report = {m: dict(overall=summarize(m, list(index)),
                     by_task={t: summarize(m, [k for k in index if k[1] == t])
                              for t in sorted({k[1] for k in index})}) for m in MODELS}
    report['operational_failure'] = any(report[m]['overall']['image_failure_rate'] > .10 for m in MODELS)
    return report


def score_claims(claims, evidence):
    result = []
    for row in claims:
        r, k, a = dict(row), row['key'], row['artifact']
        complete = all(evidence[m][k]['valid'] for m in MODELS)
        for m in MODELS:
            r['a_'+m] = int(a in evidence[m][k]['artifacts']) if evidence[m][k]['valid'] else None
        r['complete'] = complete
        r['A'] = r['a_X1'] + r['a_X2'] if complete else None
        r['A_eff'] = r['A'] if complete else 2
        result.append(r)
    return result


def retain(samples, claims, policy, missing=MISSING):
    if missing not in (MISSING, 'disagree', 'agree'):
        raise ValueError('Unknown missing evidence policy')
    if policy['family'] not in ('keep_all', 'external_agree', 'single_model'):
        raise ValueError('Unknown M4 policy')
    if policy['family'] == 'external_agree' and policy.get('m') not in (1, 2):
        raise ValueError('M4 threshold must be 1 or 2')
    rows = {(r['key'], r['artifact']): r for r in claims}
    result = {}
    for k, s in sample_index(samples).items():
        original = set(s['mapped_artifacts'])
        if policy['family'] == 'keep_all' or s['validation_status'] not in ACCEPTABLE:
            result[k] = original
            continue
        selected = set()
        for a in original:
            r = rows[k, a]
            if not r['complete'] and missing == MISSING:
                selected.add(a)
                continue
            scores = {m: r['a_'+m] if r['a_'+m] is not None else int(missing == 'agree') for m in MODELS}
            keep = (sum(scores.values()) >= policy['m'] if policy['family'] == 'external_agree'
                    else bool(scores[policy['model']]))
            if keep:
                selected.add(a)
        result[k] = selected
    return result


def evaluate(samples, claims, policy, baseline, missing=MISSING):
    kept = retain(samples, claims, policy, missing)
    scores = macro(policy_scores(samples, kept))
    deleted = sum(len(s['mapped_artifacts']) - len(kept[k]) for k, s in sample_index(samples).items())
    delta = scores['Cover'] - baseline['Cover'] if scores['Cover'] is not None else None
    return dict(policy=policy, missing=missing, **scores, deleted_N=deleted, delta_Cover=delta,
                feasible=delta is not None and delta >= -.02 - 1e-12)


def choose(policies):
    candidates = [r for r in policies if r['policy']['family'] == 'external_agree'
                  and r['feasible'] and r['deleted_N'] >= 1]
    return min(candidates, key=lambda r: (r['CHAIR'], r['deleted_N'], -r['policy'].get('m', 0))) if candidates else None


def gate(auroc, difference, selected, q_orig, baseline, random_chair, failure=False):
    verdict = m3_gate(auroc, difference, selected, q_orig, baseline, random_chair)
    verdict['reasons'] = [r.replace('s_blur', 'A_eff').replace('M3', 'M4') for r in verdict['reasons']]
    if failure:
        verdict['reasons'].append('train image failure rate > 10% for at least one model; stop')
    verdict['passed'] = not verdict['reasons']
    verdict['verdict'] = 'proceed to val' if verdict['passed'] else 'insufficient evidence under this protocol'
    return verdict


def auc_summary(claims, groups, n=2000):
    population = [r for r in claims if r['scoring']]
    def paired(rows, field):
        def interval(fn):
            return bootstrap(rows, fn, lambda r: groups[r['key']], n, group_universe=groups.values())
        def difference(rs):
            a, q = auc(rs, field), auc(rs, 'q_orig')
            return a-q if a is not None and q is not None else None
        return dict(N=len(rows), supported_N=sum(r['supported'] for r in rows),
                    unsupported_N=sum(not r['supported'] for r in rows),
                    score=interval(lambda rs: auc(rs, field)), q_orig=interval(lambda rs: auc(rs, 'q_orig')),
                    paired_difference=interval(difference))
    within = {}
    for a in sorted({r['artifact'] for r in population}):
        rows = [r for r in population if r['artifact'] == a]
        yes = sum(r['supported'] for r in rows)
        within[a] = (paired(rows, 'A_eff') if yes >= 5 and len(rows)-yes >= 5 else
                     dict(N=len(rows), supported_N=yes, unsupported_N=len(rows)-yes,
                          reason='requires >=5 supported and >=5 unsupported'))
    return dict(label='effective retention score AUROC', primary=paired(population, 'A_eff'),
                complete_evidence_raw_A=paired([r for r in population if r['complete']], 'A'),
                within_category=within)


def random_control(samples, claims, target):
    rows = [dict(seed=seed, **macro(policy_scores(samples, kept_claims(
        samples, claims, dict(family='random_matched'), seed=seed, matched=target)))) for seed in range(100)]
    return dict(seeds=rows, summary={m: dict(mean=mean(r[m] for r in rows),
                randomization_range=[percentile([r[m] for r in rows], .025), percentile([r[m] for r in rows], .975)])
                for m in ('Cover', 'CHAIR', 'F0.5')}, interpretation='randomization range, not bootstrap CI')


def category_kept(samples, claims, frozen, matched=None):
    """Frozen rho=.40; optional top-prior retention at the M4 per-image count.

    Matching uses no val GT or fitting. Unseen categories have no precision
    estimate and are kept preferentially, consistent with M3's keep-unknown rule.
    Alphabetical ties are deterministic. Baseline exclusions remain untouched.
    """
    priors = frozen['category_precision']
    if matched is None:
        return kept_claims(samples, claims, dict(family='category', rho=.40), priors)
    def rank(a):
        p = priors.get(a, {}).get('precision')
        return (-(p if p is not None else 1.), a)
    return {k: set(sorted(s['mapped_artifacts'], key=rank)[:len(matched[k])])
            if s['validation_status'] in ACCEPTABLE else set(s['mapped_artifacts'])
            for k, s in sample_index(samples).items()}


def permute_pairs(samples, groups, rng):
    """Random perfect matching on allowed edges; never relax a group constraint.

    Augmenting paths give an exact feasibility check rather than retry sampling.
    Matching distribution is seeded, but is not claimed to be uniform.
    """
    strata = defaultdict(list)
    for k, s in sample_index(samples).items():
        strata[k[1], s['label']].append(k)
    result, infeasible = {}, []
    for stratum, keys in sorted(strata.items()):
        keys = sorted(keys)
        counts = Counter(groups[k] for k in keys)
        if max(counts.values()) * 2 > len(keys):
            infeasible.append(dict(task=stratum[0], label=stratum[1], N=len(keys), groups=dict(counts)))
            continue
        edges = {k: [j for j in keys if groups[j] != groups[k]] for k in keys}
        for values in edges.values():
            rng.shuffle(values)
        order = list(keys)
        rng.shuffle(order)
        matched = {}
        def augment(k, visited):
            for j in edges[k]:
                if j in visited:
                    continue
                visited.add(j)
                if j not in matched or augment(matched[j], visited):
                    matched[j] = k
                    return True
            return False
        if not all(augment(k, set()) for k in order):
            raise RuntimeError('Unexpected infeasible matching after exact group-count preflight')
        result.update({k: j for j, k in matched.items()})
    return result, infeasible


def permutation_report(samples, claims, evidence, groups, policy):
    _, infeasible = permute_pairs(samples, groups, random.Random(42))
    if infeasible:
        return dict(ran=False, infeasible_strata=infeasible, image_specific=False,
                    conclusion='image-specificity conclusion withheld; no relaxation or dropped claims')
    rng, values = random.Random(42), []
    base = macro(policy_scores(samples, retain(samples, claims, dict(family='keep_all'))))
    for i in range(200):
        assignment, _ = permute_pairs(samples, groups, rng)
        moved = {m: {k: evidence[m][j] for k, j in assignment.items()} for m in MODELS}
        scored = score_claims(claims, moved)
        values.append(dict(permutation=i, AUROC=auc([r for r in scored if r['scoring']], 'A_eff'),
                           CHAIR=evaluate(samples, scored, policy, base)['CHAIR']))
    aurocs = [r['AUROC'] for r in values if r['AUROC'] is not None]
    real = auc([r for r in claims if r['scoring']], 'A_eff')
    cutoff = percentile(aurocs, .95)
    return dict(ran=True, seed=42, replicates=200, values=values, AUROC_p95=cutoff,
                image_specific=real is not None and cutoff is not None and real > cutoff,
                sampling='seeded randomized perfect matchings; not uniform over all feasible permutations',
                policy=policy, reselection=False)


def descriptives(samples, claims, evidence, policy):
    index = sample_index(samples)
    def standalone(model):
        valid = [k for k in index if evidence[model][k]['valid']]
        categories = {}
        for a in ARTIFACTS:
            claiming = [k for k in valid if a in evidence[model][k]['artifacts']]
            eligible = [k for k in claiming if index[k]['label'] == 'fake' and
                        index[k]['gt_status'] == 'matched' and index[k]['gt_artifacts']]
            supported = sum(a in index[k]['gt_artifacts'] for k in eligible)
            categories[a] = dict(claims_N=len(claiming), frequency=len(claiming)/len(valid) if valid else None,
                                 precision_N=len(eligible), supported_N=supported,
                                 precision=supported/len(eligible) if eligible else None)
        scored = []
        for k in valid:
            s, e = index[k], evidence[model][k]
            if s['label'] == 'fake' and s['gt_status'] == 'matched' and s['gt_artifacts']:
                scored.append(sample_scores(set(e['artifacts']) & set(s['evaluation_artifacts']), s['gt_artifacts'],
                                            e['prediction'] == 'Likely Authentic'))
        return dict(population_N=len(index), valid_evidence_N=len(valid),
                    Acc=mean(evidence[model][k]['prediction'] == ('Likely Manipulated' if s['label'] == 'fake' else 'Likely Authentic')
                             for k, s in index.items()),
                    verdicts=dict(Counter(str(evidence[model][k]['prediction']) for k in index)),
                    valid_zero_claim_rate=mean(not evidence[model][k]['artifacts'] for k in valid) if valid else None,
                    claim_count=sum(len(evidence[model][k]['artifacts']) for k in valid),
                    valid_fake_metrics={m: mean(r[m] for r in scored) if scored else None
                                        for m in ('Cover', 'CHAIR', 'Hal', 'F0.5')}, per_category=categories,
                    official_metrics='Run unmodified converter/cal_score; valid-only descriptive metrics above are separately labelled.')
    jaccard = {}
    for left, right in (('Qwen', 'X1'), ('Qwen', 'X2'), ('X1', 'X2')):
        values = []
        for k, s in index.items():
            if (('Qwen' in (left, right) and s['validation_status'] not in ACCEPTABLE) or
                    any(m != 'Qwen' and not evidence[m][k]['valid'] for m in (left, right))):
                continue
            a, b = [set(s['mapped_artifacts'] if m == 'Qwen' else evidence[m][k]['artifacts']) for m in (left, right)]
            values.append(len(a & b)/len(a | b) if a | b else 1.)
        jaccard[left+'/'+right] = dict(N=len(values), mean=mean(values) if values else None, empty_empty=1)
    levels = {}
    for level in (0, 1, 2, 'unavailable'):
        rows = [r for r in claims if r['scoring'] and r['A'] == (None if level == 'unavailable' else level)]
        levels[str(level)] = dict(N=len(rows), supported_N=sum(r['supported'] for r in rows),
                                  precision=mean(r['supported'] for r in rows) if rows else None)
    kept = retain(samples, claims, policy)
    def retention(rows):
        return dict(N=len(rows), kept_N=sum(r['artifact'] in kept[r['key']] for r in rows),
                    rate=mean(r['artifact'] in kept[r['key']] for r in rows) if rows else None)
    return dict(standalone={m: standalone(m) for m in MODELS}, pairwise_Jaccard=jaccard,
                precision_by_raw_A=levels,
                retention_by_task={t: retention([r for r in claims if r['task'] == t]) for t in sorted({r['task'] for r in claims})},
                retention_by_category={a: retention([r for r in claims if r['artifact'] == a]) for a in ARTIFACTS})


def load_frozen(path):
    r = read_json(path)
    if (r.get('schema') != SCHEMA or r.get('missing_handling') != MISSING
            or r.get('failure_limit') != .10 or r.get('stage') != 'train_frozen'
            or type(r.get('gate', {}).get('passed')) is not bool
            or r.get('selected', {}).get('policy', {}).get('family') not in ('keep_all', 'external_agree')
            or (r.get('selected', {}).get('policy', {}).get('family') == 'external_agree'
                and r['selected']['policy'].get('m') not in (1, 2))):
        raise ValueError('Invalid M4 frozen train rule')
    return r


def inference_bindings(roots, split, rule=None):
    """Bind production analyses to guarded launcher telemetry, including revisions."""
    from .m4_revision import EXTERNAL_IDS, MAPPER_ID
    result = {}
    for model, model_id in zip(MODELS, EXTERNAL_IDS):
        result[model_id] = {}
        for stage, kind, levels in (('detection', 'detection', 3), ('mapper', 'mapping', 1)):
            path = Path(roots[model][kind]).parents[levels]/'telemetry.json'
            log = read_json(path)
            resolved = log['resolved']
            if (log['stage'] != stage or log['split'] != split or log['model_id'] != model_id
                    or resolved['model_id'] != (model_id if stage == 'detection' else MAPPER_ID)
                    or (split == 'val' and log.get('rule_sha256') != sha256(rule))):
                raise ValueError('Guarded inference provenance mismatch')
            result[model_id][stage] = dict(telemetry_sha256=sha256(path), resolved=resolved)
    return result


def analyze(manifest, samples_path, roots, groups_csv, m3_rule, runs, inventory, selection, output, n=2000,
            expected=(200, 243, 106, 137, 177, 54)):
    out = new_output(output)
    samples = read_json(samples_path)
    _, splits = read_csv(groups_csv)
    if not splits or any(r.get('split') != 'train' for r in splits):
        raise ValueError('M4 fitting requires explicit train split')
    audit = read_json(selection)
    if audit.get('group_overlap') != dict(val=0, test_id=0, test_ood=0):
        raise ValueError('M3 train/val/test group-disjointness audit required')
    # Reuse M3 validation and verifier provenance. No new q measurements.
    claims, verifier_bindings = join_runs(manifest, samples, runs, inventory)
    claim_manifest(manifest, samples)
    groups = groups_for(samples, groups_csv)
    prior_rule = read_json(m3_rule)
    if (prior_rule.get('schema') != 'M3-frozen-r2' or
            prior_rule['training']['manifest_sha256'] != digest(read_json(manifest)) or
            prior_rule['training']['samples_sha256'] != sha256(samples_path)
            or prior_rule['training']['groups_sha256'] != sha256(groups_csv)
            or prior_rule['training']['inventory_sha256'] != sha256(inventory)):
        raise ValueError('M3 train reference population mismatch')
    priors = prior_rule['category_precision']
    evidence, bindings = external_evidence(samples, roots)
    claims = score_claims(claims, evidence)
    aurocs = auc_summary(claims, groups, n)
    primary = aurocs['primary']
    actual = (len(samples), primary['N'], primary['supported_N'], primary['unsupported_N'],
              primary['score']['groups_N'], primary['score']['represented_groups_N'])
    if expected is not None and actual != expected:
        raise ValueError(f'Frozen train population mismatch: {actual} != {expected}')
    if expected is not None:
        if (len(claims) != 303 or Counter(s['label'] for s in samples) != dict(fake=103, real=97)
                or sum(s['handled'] and s['validation_status'] not in ACCEPTABLE for s in samples) != 4):
            raise ValueError('Frozen train image/claim/handled accounting mismatch')
    revisions = inference_bindings(roots, 'train') if expected is not None else {}
    failures = failure_report(samples, evidence)
    baseline = macro(policy_scores(samples, retain(samples, claims, dict(family='keep_all'))))
    if baseline['CHAIR'] is None:
        raise ValueError('Empty R5 population')
    policies = [dict(family='keep_all')] + [dict(family='external_agree', m=m) for m in (1, 2)]
    grid = [evaluate(samples, claims, p, baseline) for p in policies]
    selected = choose(grid)
    # When no feasible deletion exists, preserve baseline and freeze a failed gate.
    target = selected or grid[0]
    q_grid = [evaluate_policy(samples, claims, dict(family='q_orig', tau=t), priors, baseline) for t in [None]+UNIT_GRID]
    best_q = choose_q(q_grid)
    randoms = random_control(samples, claims, retain(samples, claims, target['policy']))
    verdict = gate(primary['score']['estimate'], primary['paired_difference']['estimate'], selected, best_q,
                   baseline, randoms['summary']['CHAIR']['mean'], failures['operational_failure'])
    frozen = dict(schema=SCHEMA, stage='train_frozen', selected=target, gate=verdict,
                  missing_handling=MISSING, failure_limit=.10, val_operational_rule='inconclusive (operational failure)',
                  tie_order='lower CHAIR, fewer deletions, larger m', score='A_eff=2 if incomplete else A',
                  category_precision=priors, category_policy=dict(family='category', rho=.40),
                  comparators=dict(keep_all=grid[0], best_q_orig=best_q, random_matched=randoms['summary']),
                  training=dict(manifest_sha256=digest(read_json(manifest)), samples_sha256=sha256(samples_path),
                                groups_sha256=sha256(groups_csv), selection_sha256=sha256(selection),
                                m3_rule_sha256=sha256(m3_rule), external_bindings=bindings,
                                verifier_bindings=verifier_bindings, revisions=revisions, population=list(actual)), disclosure=DISCLOSURE)
    out.mkdir(parents=True)
    # Freeze BEFORE any standalone/descriptive output (R5/R9). Exclusive writer.
    write_json(out/'frozen_rule.json', frozen)
    matched_category = category_kept(samples, claims, frozen, retain(samples, claims, target['policy']))
    report = dict(AUROCs=aurocs, failures=failures, baseline_R5=baseline, policies=grid, selected=target,
                  q_orig_grid=q_grid, random_matched=randoms, gate=verdict,
                  best_F05_descriptive=max(grid, key=lambda r: r['F0.5']) if selected is None else None,
                  sensitivities={missing: [evaluate(samples, claims, p, baseline, missing) for p in policies]
                                 for missing in ('disagree', 'agree')},
                  single_model_ablations=[evaluate(samples, claims, dict(family='single_model', model=m), baseline) for m in MODELS],
                  category_reference=evaluate_policy(samples, claims, frozen['category_policy'], priors, baseline),
                  category_matched_retention=dict(**macro(policy_scores(samples, matched_category)),
                      rule='per-image top frozen train precision; unknown first, alphabetical ties; no fitting'),
                  permutation=(dict(ran=False, reason='train operational failure; stopped') if failures['operational_failure'] else
                               permutation_report(samples, claims, evidence, groups, target['policy'])),
                  descriptives=descriptives(samples, claims, evidence, target['policy']), disclosure=DISCLOSURE)
    write_json(out/'report.json', report)
    return frozen, report


def val_report(rule, manifest, samples_path, roots, groups_csv, output, n=2000, expected=(201, 84)):
    frozen = load_frozen(rule)  # required even for standalone diagnostics
    out = new_output(output)
    samples = read_json(samples_path)
    _, split = read_csv(groups_csv)
    if not split or any(r.get('split') != 'val' for r in split):
        raise ValueError('Val diagnostics require val split')
    groups = groups_for(samples, groups_csv)
    if expected is not None and (len(samples), len(set(groups.values()))) != expected:
        raise ValueError('Frozen val image/group population mismatch')
    evidence, bindings = external_evidence(samples, roots)
    revisions = inference_bindings(roots, 'val', rule) if expected is not None else {}
    if expected is not None:
        for model_id, stages in revisions.items():
            for stage, binding in stages.items():
                recorded = frozen['training']['revisions'][model_id][stage]['resolved']
                if any(binding['resolved'][k] != recorded[k] for k in ('revision', 'log_sha256')):
                    raise ValueError('Val revisions differ from train freeze')
    claims = score_claims(claim_manifest(manifest, samples), evidence)
    failures = failure_report(samples, evidence)
    baseline = macro(policy_scores(samples, retain(samples, claims, dict(family='keep_all'))))
    policies = [dict(family='keep_all')] + [dict(family='external_agree', m=m) for m in (1, 2)]
    report = dict(rule_sha256=sha256(rule), failures=failures, external_bindings=bindings,
                  descriptives=descriptives(samples, claims, evidence, frozen['selected']['policy']),
                  baseline_R5=baseline,
                  sensitivities={missing: [evaluate(samples, claims, p, baseline, missing) for p in policies]
                                 for missing in ('disagree', 'agree')},
                  single_model_ablations=[evaluate(samples, claims, dict(family='single_model', model=m), baseline) for m in MODELS],
                  gate=frozen['gate'], success=False, disclosure=DISCLOSURE)
    if frozen['gate']['passed']:
        from .m3_compare import compare
        base = retain(samples, claims, dict(family='keep_all'))
        target = retain(samples, claims, frozen['selected']['policy'])
        def scored(kept):
            scores = {r['key']: r for r in policy_scores(samples, kept)}
            return [dict(s, mapped_artifacts=sorted(kept[k]), **{m: scores.get(k, {}).get(m)
                         for m in ('Cover', 'CHAIR', 'F0.5')}) for k, s in sample_index(samples).items()]
        paired = compare(scored(base), scored(target), groups_csv, n)
        report.update(paired=paired, random_matched=random_control(samples, claims, target),
                      category_reference=macro(policy_scores(samples, category_kept(samples, claims, frozen))),
                      category_matched_retention=macro(policy_scores(samples, category_kept(samples, claims, frozen, target))),
                      success=paired['val_success'] and not failures['operational_failure'])
        paired['metric_criterion_passed'] = paired['val_success']
        paired['val_success'] = report['success']
    report['verdict'] = ('inconclusive (operational failure)' if failures['operational_failure'] else
                         'success' if report['success'] else 'no success claim')
    out.mkdir(parents=True)
    write_json(out/'report.json', report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('train', 'val'))
    for name in ('manifest', 'samples', 'groups', 'output', 'x1-detection', 'x1-mapping', 'x2-detection', 'x2-mapping'):
        p.add_argument('--'+name, required=True)
    for name in ('m3-rule', 'orig', 'blur', 'inventory', 'selection', 'rule'):
        p.add_argument('--'+name)
    p.add_argument('--bootstrap', type=int, default=2000)
    a = p.parse_args()
    roots = {m: {kind: getattr(a, m.lower()+'_'+kind) for kind in ('detection', 'mapping')} for m in MODELS}
    if a.stage == 'train':
        for key in ('m3_rule', 'orig', 'blur', 'inventory', 'selection'):
            if not getattr(a, key):
                p.error('--'+key.replace('_', '-')+' is required for train')
        _, report = analyze(a.manifest, a.samples, roots, a.groups, a.m3_rule, dict(orig=a.orig, blur=a.blur),
                            a.inventory, a.selection, a.output, a.bootstrap)
        if report['failures']['operational_failure']:
            raise SystemExit('STOP: train image failure rate >10%; frozen failed gate and report written')
    else:
        if not a.rule:
            p.error('--rule is required before val diagnostics')
        val_report(a.rule, a.manifest, a.samples, roots, a.groups, a.output, a.bootstrap)


if __name__ == '__main__':
    main()
