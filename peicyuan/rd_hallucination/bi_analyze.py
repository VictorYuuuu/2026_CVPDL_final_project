"""Frozen Step 1 BI (r3 > r2 > r1 > r0), CPU and saved features only.

MQT port: Wu Pengyuan, rd_pengyuan/image_eval.py, lr/mqt_x, commit
e9825f8c09713d856485dd6486abe9117321e2fe. FIT-only rebuild, not reproduction.
Spec v1 attribution and faithful metric arithmetic are in bi_spec.py.
"""
import argparse
import copy
import csv
import json
import math
from pathlib import Path
import pickle
from statistics import mean

import numpy as np

from . import bi_spec as SM
from .common import OFFICIAL, canonical, read_csv, record_path
from .h_analyze import bindings, verify_bindings, retain
from .h_extract import IMAGE_ARTIFACTS, TASKS, checked, signed, load_features
from .h_icb import load_heads, predict, lr
from .m2_aggregate import checklist_response
from .m3_common import (groups_for, new_output, policy_scores, read_json,
                        sample_index, scoring, sha256)
from .m3_compare import compare
from .m3_project import record_files
from .metrics import sample_scores
from .official import get_prediction
from .p0 import digest
from .validate import ACCEPTABLE, classify, validate
from .z_analyze import export_checklists, official_score

SCHEMA = 'BI-frozen-r3'
T = [.05, .1, .2, .3, .4, .5, .6, .7, .8, .9]
FAKE, REAL = 'Likely Manipulated', 'Likely Authentic'
METRICS = ('Cover', 'CHAIR', 'Hal', 'F0.5')
SPEC_METRICS = ('real_halluc_rate', 'grounded_cover', 'memorization_share')
DISCLOSURE = [
    'All val comparisons are exploratory adaptive reuse after M3/Z/H and known teammate results; no multiplicity correction.',
    'MQT is a FIT-only rebuild on our val, not a reproduction of train+val/test_id results.',
    'Layers 24/30, C=.1 and features were chosen by the source author on train+val.',
    'ICB real targets were all zero: image-dependent signals may be generator or is-fake cues, not artifact localization.',
    'A4 still contains Qwen image-dependent claims; C3 tests replacing ICB with the specified FIT prior.',
    'Category matched to original manipulated-response text denotes provenance, not explanation correctness or causality.',
    'Official columns include all annotated fakes; A0-A4 preserve incomplete lists on baseline exclusions, A5 does not.',
    'Spec v1 uses RAW lists, a 16-category projection and the fixed baseline-ACCEPTABLE mask M.',
]


def save(path, value):
    """Exclusive UTF-8/LF JSON on both Windows and Linux."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def code_bindings():
    paths = list(Path(__file__).parent.glob('*.py'))
    paths += list((OFFICIAL/'inference').rglob('*.py'))
    paths += [Path(__file__).parent/'tests/test_bi.py']
    return bindings({str(p.resolve()): p for p in paths})


def tree_bindings(**paths):
    result = {}
    for label, value in paths.items():
        p = Path(value)
        if not p.exists():
            raise FileNotFoundError(p)
        files = sorted(f for f in p.rglob('*') if f.is_file()) if p.is_dir() else [p]
        if not files:
            raise ValueError('Empty input tree: '+str(p))
        result.update(bindings({label+':'+str(f.resolve()): f for f in files}))
    return result


def verify_tree(snapshot, **paths):
    verify_bindings(snapshot)
    if tree_bindings(**paths) != snapshot:
        raise ValueError('Input tree changed (including added files)')


def mqt_x(z):
    """Source order: det30, float32-before-mean art24, fixed task one-hot."""
    if any(t not in TASKS for t in z['task']):
        raise ValueError('Unknown MQT task')
    return np.hstack([z['det_last'][:, 1].astype(np.float32),
                      z['art_last'].astype(np.float32).mean(1),
                      (z['task'][:, None] == np.array(TASKS)[None, :]).astype(np.float32)])


def complete_features(root, membership, split):
    z, inv, config = load_features(root, membership, split)
    m = checked(membership, 'H-membership-r2')
    if inv['failures_N'] or set(z.get('ids', [])) != set(m['ids'][split]):
        raise ValueError('BI requires complete features; stop rather than invent missing probabilities')
    return z, config


def fit_mqt(a):
    out = new_output(a.output)
    z, config = complete_features(a.features, a.membership, 'FIT')
    head = lr(mqt_x(z), z['label'])
    out.mkdir(parents=True)
    with (out/'mqt.pkl').open('xb') as stream:
        pickle.dump(head, stream, protocol=pickle.HIGHEST_PROTOCOL)
    import sklearn
    meta = signed(dict(schema='BI-MQT-r3', membership_sha256=sha256(a.membership),
        revision=config['revision'], fit_ids=list(z['ids']), tasks=TASKS,
        features='det30,mean(float32(art24)),task one-hot', C=.1, max_iter=5000,
        verdict='decision_function > 0', versions=dict(numpy=np.__version__, sklearn=sklearn.__version__),
        bindings=tree_bindings(membership=a.membership, features=a.features),
        code=code_bindings(), head_sha256=sha256(out/'mqt.pkl')))
    save(out/'mqt.json', meta)
    return meta


def load_mqt(root, membership, revision):
    root = Path(root)
    meta = checked(root/'mqt.json', 'BI-MQT-r3')
    verify_bindings(meta['bindings'])
    if (meta['membership_sha256'] != sha256(membership) or meta['revision'] != revision
            or meta['tasks'] != TASKS or meta['code'] != code_bindings()
            or meta['head_sha256'] != sha256(root/'mqt.pkl')
            or set(meta['fit_ids']) != set(checked(membership)['ids']['FIT'])):
        raise ValueError('MQT FIT provenance mismatch')
    with (root/'mqt.pkl').open('rb') as stream:
        return pickle.load(stream)


def fit_prior(targets_path, membership):
    """Join targets to FIT task; never use H claim-conditioned prior_table()."""
    rows = {r['sample_path']: r for r in checked(membership)['sets']['FIT']}
    with np.load(targets_path, allow_pickle=False) as z:
        ids, y, fake = z['ids'], z['targets'], z['image_label'] == 1
    if len(set(ids)) != len(ids) or set(ids) != set(rows) or y.shape != (len(ids), 16):
        raise ValueError('FIT target identity/shape mismatch')
    if any(bool(f) != (rows[sid]['label'] == 'fake') for sid, f in zip(ids, fake)):
        raise ValueError('FIT target label mismatch')
    if not fake.any() or not np.isin(y, [0, 1]).all():
        raise ValueError('Binary FIT targets and FIT fakes required')
    task = np.array([rows[sid]['task'] for sid in ids])
    pc = (y[fake].sum(0)+1)/(fake.sum()+2)
    table, top5 = {}, {}
    for t in TASKS:
        mask = fake & (task == t)
        if not mask.any():
            raise ValueError('Top-5 undefined: no FIT fake for task '+t)
        s, n = y[mask].sum(0), int(mask.sum())
        table[t] = dict(s=s.tolist(), n=n, p=((s+5*pc)/(n+5)).tolist())
        top5[t] = np.argsort(-s, kind='stable')[:5].tolist()
    return dict(P_cat=pc.tolist(), tasks=table, top5=top5, categories=IMAGE_ARTIFACTS,
                source='FIT fakes; (s+5*P_cat)/(n+5), P_cat=(s+1)/(n+2)')


def load_population(paths, split):
    samples = read_json(paths['samples'])
    index = sample_index(samples)
    groups = groups_for(samples, paths['groups'])
    m = checked(paths['membership'], 'H-membership-r2')
    expected = {r['sample_path']: r for r in m['sets'][split]}
    if len(samples) != len(expected) or {canonical(s['sample_path']) for s in samples} != set(expected):
        raise ValueError('BI sample population differs from membership')
    for k, s in index.items():
        r = expected[canonical(s['sample_path'])]
        if any(str(s[f]) != str(r[f]) for f in ('task', 'label')) or groups[k] != r['group_id']:
            raise ValueError('BI sample metadata/group mismatch')
    z, config = complete_features(paths['features'], paths['membership'], split)
    heads, artifacts = load_heads(paths['heads'], paths['membership'])
    if config['revision'] != artifacts['revision']:
        raise ValueError('Feature/head revision mismatch')
    logits = predict(heads, z)['H']
    head = load_mqt(paths['mqt'], paths['membership'], config['revision'])
    order = {sid: i for i, sid in enumerate(z['ids'])}
    keys = list(index)
    ii = [order[canonical(index[k]['sample_path'])] for k in keys]
    logits = logits[ii]
    if not np.isfinite(logits).all():
        raise ValueError('Nonfinite saved-feature head score')
    # Delay the new MQT arm's scores until historical reproduction and receipt.
    def mqt_scores():
        mq = head.decision_function(mqt_x(z))[ii]
        if not np.isfinite(mq).all():
            raise ValueError('Nonfinite MQT head score')
        return mq
    return samples, groups, keys, logits, mqt_scores


def policy(samples, keys, score, keep, add, raw=False, strict=False, pure=False):
    """None keep = never delete; None add = never add. Pure drops out-of-16."""
    result = {}
    index = sample_index(samples)
    cats = set(IMAGE_ARTIFACTS)
    for i, k in enumerate(keys):
        s = index[k]
        original = set(s['mapped_artifacts'])
        if not raw and s['validation_status'] not in ACCEPTABLE:
            result[k] = original
            continue
        # Spec r0: additions need a manipulated verdict; stated claims are filtered either way (as in H).
        may_add = raw or s['prediction'] == FAKE
        if pure:
            selected = {a for j, a in enumerate(IMAGE_ARTIFACTS) if score[i, j] > .5}
        else:
            above_keep = np.ones(16, bool) if keep is None else (score[i] > keep if strict else score[i] >= keep)
            above_add = np.zeros(16, bool) if add is None else (score[i] > add if strict else score[i] >= add)
            selected = (original-cats) | {a for j, a in enumerate(IMAGE_ARTIFACTS)
                if (above_keep[j] if a in original else may_add and above_add[j])}
        result[k] = selected if may_add or not pure else set()
    return result


def historical(samples, keys, logits):
    # Reuse H's original logit arithmetic and unavailable/out-of-16 retention.
    rows = [dict(key=k, artifact=a, status='ok' if a in IMAGE_ARTIFACTS else 'out_of_16',
                 H=float(logits[i, IMAGE_ARTIFACTS.index(a)]) if a in IMAGE_ARTIFACTS else None)
            for i, (k, s) in enumerate(zip(keys, samples)) for a in s['mapped_artifacts']]
    return {k: set(s['mapped_artifacts']) for k, s in zip(keys, samples)}, retain(samples, rows, .4)


def scored_records(samples, kept, verdict=None):
    """Merge scores into full copies; never revalidate or alter fixed membership."""
    copies = copy.deepcopy(samples)
    for k, s in sample_index(copies).items():
        if verdict is not None:
            s['prediction'] = verdict[k]
        s['detection_correct'] = float(s['prediction'] in (FAKE, REAL)
                                       and (s['prediction'] == FAKE) == (s['label'] == 'fake'))
    rows = policy_scores(copies, kept)
    base_keys = {r['key'] for r in policy_scores(samples, {k: set(s['mapped_artifacts']) for k, s in sample_index(samples).items()})}
    if {r['key'] for r in rows} != base_keys:
        raise AssertionError('R5 membership changed')
    lookup = {r['key']: r for r in rows}
    for k, s in sample_index(copies).items():
        s['mapped_artifacts'] = sorted(kept[k])
        if k in lookup:
            s.update({m: lookup[k][m] for m in METRICS})
        else:
            s.update({m: None for m in METRICS})
    return copies, rows


def mean_metrics(rows):
    # Match H's statistics.mean exactly for the historical R5 check.
    return {m: mean(r[m] for r in rows) if rows else None for m in METRICS}


def rank(row):
    return (row['R5']['F0.5'], -row['R5']['CHAIR'], row['R5']['Cover'],
            2 if row['add'] is None else row['add'], -1 if row['keep'] is None else row['keep'])


def select(samples, keys, p, prior):
    grids, selected = {}, {}
    for name, scores in [('A2', p), ('A4', prior)]:
        rows = []
        for keep in [None]+T:
            for add in T+[None]:
                if keep is not None and add is not None and add < keep:
                    continue
                kept = policy(samples, keys, scores, keep, add)
                rows.append(dict(keep=keep, add=add, R5=mean_metrics(policy_scores(samples, kept))))
        if not rows or rows[0]['R5']['F0.5'] is None:
            raise ValueError('No DEV R5 rows for selection')
        grids[name] = rows
        selected[name] = max(rows, key=rank)
        diagonal = [r for r in rows if r['keep'] == r['add'] and r['keep'] is not None]
        other = 'A3' if name == 'A2' else 'A4b'
        grids[other] = diagonal
        selected[other] = max(diagonal, key=rank)
    selected['A1-F'] = max([r for r in grids['A2'] if r['add'] is None], key=rank)
    return selected, grids


def arms(samples, keys, logits, mq, prior, selected):
    p = np.exp(-np.logaddexp(0, -logits))
    pr = np.array([prior['tasks'][s['task']]['p'] for s in samples])
    original, h = historical(samples, keys, logits)
    output, raw = dict(A0=original, A1=h), dict(A0=original)
    raw['A1'] = policy(samples, keys, p, .4, None, raw=True)
    for name in ('A2', 'A3', 'A4', 'A4b', 'A1-F'):
        r = selected[name]
        scores = pr if name in ('A4', 'A4b') else p
        output[name] = policy(samples, keys, scores, r['keep'], r['add'])
        raw[name] = policy(samples, keys, scores, r['keep'], r['add'], raw=True)
    # Fixed references use strict logit > 0, avoiding sigmoid rounding at zero.
    binary = (logits > 0).astype(float)
    raw['A3-ref'] = policy(samples, keys, binary, .5, .5, raw=True, pure=True)
    output['A3-ref'] = policy(samples, keys, binary, .5, .5, pure=True)
    raw['B50-Q'] = policy(samples, keys, binary, .5, .5, raw=True, strict=True)
    output['B50-Q'] = policy(samples, keys, binary, .5, .5, strict=True)
    raw['A5'] = copy.deepcopy(raw['A3-ref'])
    vd5 = {k: FAKE if mq[i] > 0 else REAL for i, k in enumerate(keys)}
    output['A5'] = {k: raw['A5'][k] if vd5[k] == FAKE else set() for k in keys}
    raw['top-5'] = {k: {IMAGE_ARTIFACTS[j] for j in prior['top5'][s['task']]} for k, s in zip(keys, samples)}
    output['top-5'] = copy.deepcopy(raw['top-5'])
    verdict = {name: ({k: FAKE for k in keys} if name == 'top-5' else vd5 if name == 'A5'
                     else {k: s['prediction'] for k, s in zip(keys, samples)}) for name in output}
    return output, raw, verdict, p, pr


def export_verdicts(samples, mapping, kept, verdict, output, rule_sha, handled):
    """A5/top-5 rewrite every verdict line AND checklist, including exclusions."""
    out, source = new_output(output), record_files(mapping)
    index = sample_index(samples)
    if set(source) != set(index) or set(verdict) != set(index) or set(kept) != set(index):
        raise ValueError('Verdict exporter population mismatch')
    # Validate immutable baseline before intentionally overriding invalid records.
    statuses = {tuple((r['batch'], r['task'], str(r['runner_sample_id']))): r
                for r in validate([r for _, r in source.values()], handled)}
    for k, s in index.items():
        r = source[k][1]
        status, parsed, _ = classify(r['response'])
        if (record_path(r) != canonical(s['sample_path']) or status != s['validation_status']
                or {a for a, v in parsed.items() if v} != set(s['mapped_artifacts'])
                or statuses[k]['handled'] != s['handled'] or original_verdict(r) != s['prediction']):
            raise ValueError('Verdict exporter baseline binding mismatch')
        if status not in ACCEPTABLE and not s['handled']:
            raise ValueError('Unresolved baseline exclusion')
    root = Path(mapping).resolve()
    provenance = []
    for k, (file, r) in source.items():
        changed = copy.deepcopy(r)
        changed['response'] = checklist_response(kept[k])
        changed['sample'].setdefault('media_meta', {})['analysis_text'] = verdict[k]
        if original_verdict(changed) != verdict[k]:
            raise AssertionError('Verdict rewrite failed')
        changed['bi_provenance'] = dict(rule_sha256=rule_sha, source_sha256=sha256(file))
        target = out/'mapB'/k[0]/file.resolve().relative_to(root)
        save(target, changed)
        provenance.append(dict(key=list(k), output=str(target.relative_to(out)), sha256=sha256(target)))
    save(out/'application.json', dict(records=provenance, schema='BI-application-r3'))
    return out


def original_verdict(record):
    return get_prediction({'response': (record.get('sample', {}).get('media_meta') or {}).get('analysis_text', '')})


def official_numbers(path):
    _, rows = read_csv(path)
    matches = [r for r in rows if r['modality'] == 'image' and r['benchmark_task'] == 'typeb_oeq']
    if len(matches) != 1:
        raise ValueError('Expected one official image/typeb_oeq model row')
    r = matches[0]
    return {m: float(r[f]) for m, f in zip(METRICS,
            ('macro_cover', 'macro_chair', 'hal_rate', 'macro_f_beta'))}


def check_close(actual, expected, label, tolerance=1e-12):
    for k in expected:
        if actual.get(k) is None or not math.isclose(actual[k], expected[k], rel_tol=0, abs_tol=tolerance):
            raise ValueError(f'{label} reproduction mismatch: {k}: {actual.get(k)} != {expected[k]}')


def check_converted(root, samples, verdict):
    expected = {(s['task'], canonical(s['sample_path'])): verdict[k] if verdict[k] in (FAKE, REAL) else ''
                for k, s in sample_index(samples).items()}
    actual = {}
    for file in (Path(root)/'converted/main').rglob('*.csv'):
        _, rows = read_csv(file)
        for r in rows:
            key = (file.stem, canonical(r['sample_path']))
            if key in actual:
                raise ValueError('Duplicate converted image')
            actual[key] = r['detection_prediction']
    if actual != expected:
        raise AssertionError('Converted detection_prediction differs from arm verdict')


def export_score(name, samples, kept, verdict, paths, out, rule_sha):
    handled = read_json(paths['handled_list'])
    if name in ('A5', 'top-5'):
        exported = export_verdicts(samples, paths['mapping'], kept, verdict,
                                  out/name/'applied', rule_sha, handled)
    else:
        exported = export_checklists(samples, paths['mapping'], kept, out/name/'applied', rule_sha, handled)
    official_score(exported, paths['gt_root'], out/name/'official')
    check_converted(out/name/'official', samples, verdict)
    numbers = official_numbers(out/name/'official/official.csv')
    # Independent internal arithmetic against all matched fakes, including exclusions.
    internal = [sample_scores(set(kept[k]) & set(s['evaluation_artifacts']), s['gt_artifacts'], verdict[k] == REAL)
                for k, s in sample_index(samples).items()
                if s['label'] == 'fake' and s['gt_status'] == 'matched' and s['gt_artifacts']]
    check_close(numbers, mean_metrics(internal), name+' internal vs official')
    return numbers


def provenance_bucket(s, category):
    if s.get('prediction') not in (FAKE, REAL) or s.get('validation_status') not in ACCEPTABLE:
        return 'absent_or_invalid_original'
    if s['prediction'] == REAL:
        return 'Qwen_said_authentic'
    return 'original_manipulated_text' if category in s['mapped_artifacts'] else 'added_Qwen_manipulated'


def coverage(samples, kept, verdict):
    buckets = ('original_manipulated_text', 'added_Qwen_manipulated', 'Qwen_said_authentic', 'absent_or_invalid_original')
    result = {}
    for label in ('fake', 'real'):
        rows = [(k, s) for k, s in sample_index(samples).items() if s['label'] == label and verdict[k] == FAKE]
        total = sum(len(kept[k]) for k, s in rows)
        parts = {}
        for b in buckets:
            categories = {}
            for a in sorted({a for k, s in rows for a in kept[k]}):
                cells = [(s, a in s['gt_artifacts']) for k, s in rows if a in kept[k] and provenance_bucket(s, a) == b]
                elig = [hit for s, hit in cells if scoring(s)]
                categories[a] = dict(N=len(cells), R5_N=len(elig), supported_N=sum(elig),
                                     R5_precision=float(np.mean(elig)) if elig else None)
            count = sum(c['N'] for c in categories.values())
            ne = sum(c['R5_N'] for c in categories.values())
            hit = sum(c['supported_N'] for c in categories.values())
            parts[b] = dict(items_N=count, item_share=count/total if total else None,
                            R5_N=ne, R5_precision=hit/ne if ne else None, per_category=categories)
        images = sum(any(provenance_bucket(s, a) == buckets[0] for a in kept[k]) for k, s in rows)
        result[label] = dict(items_N=total, fake_called_images_N=len(rows), original_text_images_N=images,
                             image_coverage=images/len(rows) if rows else None, parts=parts)
    return result


def changes(samples, kept):
    out = {}
    for a in sorted({a for s in samples for a in s['mapped_artifacts']} | {a for v in kept.values() for a in v}):
        row = {}
        for kind in ('added', 'deleted'):
            selected = [s for k, s in sample_index(samples).items()
                        if a in (kept[k]-set(s['mapped_artifacts']) if kind == 'added' else set(s['mapped_artifacts'])-kept[k])]
            elig = [s for s in selected if scoring(s)]
            supported = sum(a in s['gt_artifacts'] for s in elig)
            row[kind] = dict(N=len(selected), real_N=sum(s['label'] == 'real' for s in selected),
                             R5_N=len(elig), supported_N=supported, precision=supported/len(elig) if elig else None)
        out[a] = row
    return out


def weighted_mean(values, weights):
    values = np.asarray(values, float)
    den = weights.sum(1)
    return np.divide(weights @ values, den, out=np.full(len(weights), np.nan), where=den > 0)


def contrast_wording(ci):
    if ci[0] is not None and ci[0] > 0:
        return 'supports improvement'
    if ci[1] is not None and ci[1] < 0:
        return 'supports lower F0.5'
    return 'no demonstrated difference'


def evaluate_stage(samples, groups, keys, logits, mq, prior, selected, paths, out, rule_sha,
                   n=2000, reproduction=None, receipt=None, split='DEV'):
    """Shared DEV dry-run/val path. New-arm construction/scoring follows receipt."""
    out.mkdir(parents=True)
    base, h = historical(samples, keys, logits)
    historical_scores = {}
    for name, kept in [('A0', base), ('A1', h)]:
        vd = {k: s['prediction'] for k, s in zip(keys, samples)}
        historical_scores[name] = dict(R5=mean_metrics(policy_scores(samples, kept)),
            official=export_score(name, samples, kept, vd, paths, out, rule_sha))
    if reproduction is not None:
        hreport = read_json(reproduction['h_report'])
        for name, field in [('A0', 'baseline_R5'), ('A1', 'H_R5')]:
            check_close(historical_scores[name]['R5'], hreport[field], name+' historical OUTPUT R5', tolerance=0)
            check_close(historical_scores[name]['official'], official_numbers(reproduction[name]),
                        name+' historical OUTPUT official', tolerance=0)
    save(out/'reproduction.json', dict(passed=True, historical_OUTPUT=historical_scores,
         source=reproduction, dry_run=split == 'DEV'))
    if receipt is not None:
        # Exclusive create: fail closed on a second attempt, even with a new --output.
        save(receipt, dict(rule_sha256=rule_sha, output=str(out.resolve()), reproduction_passed=True,
                           inputs=tree_bindings(**paths)))
    if callable(mq):
        mq = mq()
    output, raw, verdict, p, pr = arms(samples, keys, logits, mq, prior, selected)
    index = sample_index(samples)
    group_array = [groups[k] for k in keys]
    weights = SM.group_weights(group_array, n, 0)
    pos = {k: i for i, k in enumerate(keys)}
    mask = [i for i, s in enumerate(samples) if s['validation_status'] in ACCEPTABLE
            and (scoring(s) if s['label'] == 'fake' else True)]
    Y = np.array([[int(a in samples[i]['gt_artifacts']) for a in IMAGE_ARTIFACTS] for i in mask], dtype=int).reshape(-1, 16)
    fk = np.array([samples[i]['label'] == 'fake' for i in mask])
    grp = np.array([group_array[i] for i in mask])
    report = dict(schema='BI-report-r3', split=split, disclosure=DISCLOSURE, selected=selected,
                  bootstrap=dict(replicates=n, seed=0, unit='group_id', shared_draws=True),
                  M_N=len(mask), R5_N=sum(scoring(s) for s in samples),
                  output={}, raw_spec_16_category_projection={}, contrasts={}, raw_contrasts={},
                  explanation_coverage={}, changes={}, rule_sha256=rule_sha, reproduction=historical_scores,
                  B50_C_alias='A5')
    qpositive = [k for k in keys if scoring(index[k]) and index[k]['prediction'] == FAKE]
    report['Qwen_verdict_ceiling'] = dict(E1_N=len(qpositive), R5_N=report['R5_N'],
        max_R5_F05=len(qpositive)/report['R5_N'] if report['R5_N'] else None,
        applies_to='Qwen-verdict arms only')
    draws, spec_draws, copies_by_arm, qualitative = {}, {}, {}, []
    for name, kept in output.items():
        copies, rows = scored_records(samples, kept, verdict[name])
        copies_by_arm[name] = copies
        oi = historical_scores[name]['official'] if name in historical_scores else export_score(
            name, samples, kept, verdict[name], paths, out, rule_sha)
        ids = [pos[r['key']] for r in rows]
        draws[name] = {m: weighted_mean([r[m] for r in rows], weights[:, ids]) for m in METRICS}
        acc = [s['detection_correct'] for s in copies]
        draws[name]['Acc'] = weighted_mean(acc, weights)
        e1 = [r for r in rows if r['key'] in qpositive]
        report['output'][name] = dict(R5=mean_metrics(rows), E1=mean_metrics(e1), E1_N=len(e1),
            official=oi, Acc=float(np.mean(acc)), images_N=len(copies),
            mean_list_size=float(np.mean([len(v) for v in kept.values()])),
            fake_called_mean_list_size=float(np.mean([len(kept[k]) for k in keys if verdict[name][k] == FAKE]))
            if any(verdict[name][k] == FAKE for k in keys) else None)
        claim = np.array([[a in raw[name][keys[i]] for a in IMAGE_ARTIFACTS] for i in mask], bool).reshape(-1, 16)
        items = SM.spec_items(claim, Y, fk, grp)
        wanted = {m: items[m] for m in SPEC_METRICS}
        point = SM.aggregate(wanted)
        spec_draws[name] = SM.item_bootstrap(wanted, weights[:, mask])
        report['raw_spec_16_category_projection'][name] = {m: SM.interval(point[m], spec_draws[name][m],
            len(items[m][0]), items[m][2].sum() if len(items[m]) == 3 else len(items[m][0])) for m in SPEC_METRICS}
        # Val GIP is intentionally not computed; min_n never lowered. DEV may lack generator metadata.
        if split == 'DEV':
            if all('generator' in samples[i] for i in mask):
                cells = SM.gip_cells(Y, fk, [samples[i]['task'] for i in mask], [samples[i]['generator'] for i in mask])
                scores = pr[mask] if name in ('A4', 'A4b') else p[mask] if name in ('A2', 'A3', 'A3-ref', 'A5', 'B50-Q', 'A1', 'A1-F') else claim.astype(float)
                value = SM.gip(scores, Y, cells)
                report['raw_spec_16_category_projection'][name]['GIP'] = dict(
                    estimate=value if np.isfinite(value) else None, eligible_cells_N=len(cells),
                    reason=None if np.isfinite(value) else 'no >=5 positive / >=5 negative cells')
            else:
                report['raw_spec_16_category_projection'][name]['GIP'] = dict(estimate=None, reason='generator metadata unavailable')
        report['explanation_coverage'][name] = coverage(samples, kept, verdict[name])
        report['changes'][name] = changes(samples, kept)
        for i, k in enumerate(keys):
            qualitative.append(dict(arm=name, key=list(k), sample_path=index[k]['sample_path'],
                verdict=verdict[name][k], output_list=sorted(kept[k]), raw_list=sorted(raw[name][k]),
                ICB_probabilities={a: float(p[i, j]) for j, a in enumerate(IMAGE_ARTIFACTS)},
                provenance_bucket={a: provenance_bucket(index[k], a) for a in sorted(kept[k])}))
    pairs = [('C1 BI policy vs frozen H policy', 'A2', 'A1'), ('C2', 'A2', 'A3'), ('C3', 'A2', 'A4'),
             ('additions attribution (descriptive)', 'A2', 'A1-F'), ('B50-Q - A1 (descriptive)', 'B50-Q', 'A1'),
             ('combined verdict/list-handling difference (descriptive)', 'A5', 'B50-Q')]
    for label, a, b in pairs:
        report['contrasts'][label] = dict(arms=[a, b], **{m: SM.interval(
            report['output'][a]['R5'][m]-report['output'][b]['R5'][m], draws[a][m]-draws[b][m], report['R5_N'])
            for m in ('F0.5', 'Cover', 'CHAIR')})
        ci = report['contrasts'][label]['F0.5']['ci95']
        report['contrasts'][label]['wording'] = contrast_wording(ci)
    report['contrasts']['Acc A5 - Qwen (all images; descriptive)'] = SM.interval(
        report['output']['A5']['Acc']-report['output']['A0']['Acc'], draws['A5']['Acc']-draws['A0']['Acc'], len(samples))
    for a, b in [('A2', 'A4'), ('A3', 'A4b')]:
        report['raw_contrasts'][a+'raw - '+b+'raw'] = {m: SM.interval(
            (report['raw_spec_16_category_projection'][a][m]['estimate']-report['raw_spec_16_category_projection'][b][m]['estimate'])
            if all(report['raw_spec_16_category_projection'][x][m]['estimate'] is not None for x in (a, b)) else None,
            spec_draws[a][m]-spec_draws[b][m], report['raw_spec_16_category_projection'][a][m]['N']) for m in SPEC_METRICS}
    report['interpretation'] = []
    if selected['A2']['keep'] == selected['A2']['add']:
        report['interpretation'].append('DEV selected equal thresholds for the 16 modeled categories; DEV selection discarded Qwen\'s stated list for those categories.')
    for c, wording in [('C2', 'no evidence Qwen\'s stated list helps beyond ICB'),
                        ('C3', 'no evidence of looking beyond the prior under the paper metric')]:
        lo = report['contrasts'][c]['F0.5']['ci95'][0]
        if lo is None or lo <= 0:
            report['interpretation'].append(wording)
    # Required independent, verdict-aware compare path, with full copied samples.
    report['A5_compare'] = compare(copies_by_arm['A0'], copies_by_arm['A5'], paths['groups'], n)
    for m in ('Cover', 'CHAIR', 'F0.5'):
        check_close({'value': report['A5_compare']['overall']['R5'][m]['policy']},
                    {'value': report['output']['A5']['R5'][m]}, 'A5 policy_scores vs compare')
    save(out/'per_image.json', qualitative)
    save(out/'report.json', report)
    write_summary(out/'summary.md', report)
    return report


def write_summary(path, report):
    def f(v):
        return 'null' if v is None else f'{v:.6f}' if isinstance(v, (int, float)) else str(v)
    def ci(v):
        return f(v['estimate'])+' ['+', '.join(f(x) for x in v['ci95'])+']'
    lines = ['# Step 1 BI ('+report['split']+')', '', *[s+'\n' for s in report['disclosure']],
             *report['interpretation'], '', 'B50-C is A5. All deltas are first minus second.',
             'Qwen-verdict ceiling: '+str(report['Qwen_verdict_ceiling']), '']
    def table(title, headers, rows):
        lines.extend(['## '+title, '', '| '+' | '.join(headers)+' |', '| '+' | '.join(['---']*len(headers))+' |'])
        lines.extend('| '+' | '.join(str(x).replace('|', '/') for x in row)+' |' for row in rows)
        lines.append('')
    table('Output metrics', ['Arm', *['R5 '+m for m in METRICS], *['Official '+m for m in METRICS], 'Type-B Acc', 'List size', 'E1 N', 'E1 F0.5'],
          [[a, *[f(v['R5'][m]) for m in METRICS], *[f(v['official'][m]) for m in METRICS], f(v['Acc']),
            f(v['mean_list_size']), v['E1_N'], f(v['E1']['F0.5'])] for a, v in report['output'].items()])
    table('Contrasts (paired group 95% CIs; exploratory)', ['Contrast', 'F0.5', 'Cover', 'CHAIR', 'Interpretation'],
          [[a, ci(v['F0.5']), ci(v['Cover']), ci(v['CHAIR']), v['wording']] for a, v in report['contrasts'].items() if 'F0.5' in v]
          +[['Acc A5 - Qwen (all images)', ci(report['contrasts']['Acc A5 - Qwen (all images; descriptive)']), '', '', 'descriptive']])
    rows = [[a+' raw', *[ci(v[m])+'; N='+str(v[m]['N'])+'; denominator='+f(v[m]['denominator']) for m in SPEC_METRICS]]
            for a, v in report['raw_spec_16_category_projection'].items()]
    rows += [[a, *[ci(v[m])+'; N='+str(v[m]['N']) for m in SPEC_METRICS]] for a, v in report['raw_contrasts'].items()]
    table('Raw Spec v1 (16-category projection, M)', ['Arm / contrast', *SPEC_METRICS], rows)
    lines.append('GIP is not reported on val: 0 eligible cells under the frozen min_n=5. Undefined values are null; see report.json for reasons and valid replicate counts.\n')
    rows = []
    for arm, labels in report['explanation_coverage'].items():
        for label, data in labels.items():
            for part, v in data['parts'].items():
                for category, cell in v['per_category'].items():
                    if cell['N']:
                        rows.append([arm, label, part, category, cell['N'], f(v['item_share']),
                                     cell['R5_N'], f(cell['R5_precision']), data['fake_called_images_N'], f(data['image_coverage'])])
            if not data['items_N']:
                rows.append([arm, label, 'no listed items', '-', 0, 'null', 0, 'null', data['fake_called_images_N'], f(data['image_coverage'])])
    table('Category matched to original manipulated-response text (provenance)',
          ['Arm', 'GT label', 'Bucket', 'Category', 'Items', 'Bucket item share', 'R5 items N', 'R5 precision', 'Arm-fake images incl empty', 'Image coverage'], rows)
    table('Selected thresholds (DEV only)', ['Arm', 'Keep (null = never delete)', 'Add (null = none)'],
          [[a, f(v['keep']), f(v['add'])] for a, v in report['selected'].items()]
          +[['B50-Q', '> .5 (logit > 0)', '> .5 (logit > 0)'], ['A3-ref / A5', 'pure 16, logit > 0', 'pure 16, logit > 0']])
    table('Additions and deletions per category (precision on fixed R5 fakes)',
          ['Arm', 'Category', 'Added N', 'Added reals', 'Added R5 N', 'Added precision', 'Deleted N', 'Deleted reals', 'Deleted R5 N', 'Deleted precision'],
          [[a, cat, *[f(v[k][m]) for k in ('added', 'deleted') for m in ('N', 'real_N', 'R5_N', 'precision')]]
           for a, cats in report['changes'].items() for cat, v in cats.items()])
    with Path(path).open('x', encoding='utf-8', newline='\n') as stream:
        stream.write('\n'.join(lines)+'\n')


TRAIN_PATHS = ('membership', 'heads', 'mqt', 'features', 'samples', 'groups', 'mapping', 'handled_list', 'gt_root')
HISTORY_PATHS = ('h_rule', 'h_report', 'a0_official', 'a1_official')


def train(a):
    out = new_output(a.output)
    paths = {k: str(Path(getattr(a, k)).resolve()) for k in TRAIN_PATHS}
    hist = {k: str(Path(getattr(a, k)).resolve()) for k in HISTORY_PATHS}
    hf = checked(hist['h_rule'], 'H-frozen-r2')
    verify_bindings(hf['bindings'])
    verify_bindings(hf['code'])
    if hf['threshold'] != .4 or hf['membership_sha256'] != sha256(paths['membership']):
        raise ValueError('BI requires the specified frozen H threshold .4 and membership')
    samples, groups, keys, logits, mq = load_population(paths, 'DEV')
    prior = fit_prior(Path(paths['heads'])/'fit_targets.npz', paths['membership'])
    p = np.exp(-np.logaddexp(0, -logits))
    pr = np.array([prior['tasks'][s['task']]['p'] for s in samples])
    selected, grids = select(samples, keys, p, pr)
    # Exactly the val evaluator, converter, official scorer, comparisons and exports on DEV.
    report = evaluate_stage(samples, groups, keys, logits, mq, prior, selected, paths,
                            out/'dry_run', digest(selected), n=a.bootstrap, split='DEV')
    save(out/'prior.json', prior)
    save(out/'grids.json', grids)
    save(out/'report.json', dict(schema='BI-train-r3', selected=selected, paths=paths, history=hist,
        prior=prior, dry_run_completed=True, dry_run_report_sha256=sha256(out/'dry_run/report.json'),
        bindings=tree_bindings(**paths, **hist), code=code_bindings(), bootstrap=a.bootstrap))
    return report


def freeze(a):
    out = new_output(a.output)
    training = Path(a.training)
    report = read_json(training/'report.json')
    if report['schema'] != 'BI-train-r3' or not report['dry_run_completed']:
        raise ValueError('Completed DEV dry run required')
    if report['bootstrap'] != 2000:
        raise ValueError('Frozen analysis requires 2000 bootstrap replicates')
    verify_tree(report['bindings'], **report['paths'], **report['history'])
    verify_bindings(report['code'])
    if report['code'] != code_bindings() or sha256(training/'dry_run/report.json') != report['dry_run_report_sha256']:
        raise ValueError('DEV code/dry-run changed')
    paths = dict(report['paths'])
    for k in ('features', 'samples', 'groups', 'mapping', 'handled_list', 'gt_root'):
        paths[k] = str(Path(getattr(a, k)).resolve())
    # No val label interpretation here: only bytes, hashes and path bindings.
    value = signed(dict(schema=SCHEMA, stage='frozen_before_val', paths=paths, history=report['history'],
        selected=report['selected'], prior=report['prior'], code=code_bindings(),
        bindings=tree_bindings(**paths, **report['history'], training=training),
        bootstrap=2000, disclosure=DISCLOSURE))
    save(out/'frozen.json', value)
    return value


def val(a):
    out = new_output(a.output)
    f = checked(a.rule, SCHEMA)
    receipt = Path(a.rule).parent/'val_started.json'
    if receipt.exists():
        raise FileExistsError('Exclusive BI val receipt already exists')
    verify_bindings(f['bindings'])
    verify_bindings(f['code'])
    if f['stage'] != 'frozen_before_val' or f['code'] != code_bindings():
        raise ValueError('BI freeze code/stage mismatch')
    # Detect added mapping/feature/GT files, not merely modifications of known files.
    current = tree_bindings(**f['paths'], **f['history'])
    if any(k not in f['bindings'] or f['bindings'][k] != v for k, v in current.items()):
        raise ValueError('Val input tree changed')
    samples, groups, keys, logits, mq = load_population(f['paths'], 'val')
    history = f['history']
    return evaluate_stage(samples, groups, keys, logits, mq, f['prior'], f['selected'], f['paths'],
        out, sha256(a.rule), n=f['bootstrap'], split='val', receipt=receipt,
        reproduction=dict(h_report=history['h_report'], A0=history['a0_official'], A1=history['a1_official']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('fit-mqt')
    for k in ('membership', 'features', 'output'):
        p.add_argument('--'+k, required=True)
    p = sub.add_parser('train')
    for k in (*TRAIN_PATHS, *HISTORY_PATHS, 'output'):
        p.add_argument('--'+k.replace('_', '-'), required=True)
    p.add_argument('--bootstrap', type=int, default=2000)
    p = sub.add_parser('freeze')
    for k in ('training', 'features', 'samples', 'groups', 'mapping', 'handled-list', 'gt-root', 'output'):
        p.add_argument('--'+k, required=True)
    p = sub.add_parser('val')
    for k in ('rule', 'output'):
        p.add_argument('--'+k, required=True)
    a = parser.parse_args()
    {'fit-mqt': fit_mqt, 'train': train, 'freeze': freeze, 'val': val}[a.command](a)


if __name__ == '__main__':
    main()
