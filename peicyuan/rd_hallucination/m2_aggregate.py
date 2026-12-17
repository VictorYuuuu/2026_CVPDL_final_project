"""M2 aggregator: N sampled (detection + mapper) runs -> one official-looking run pair.

Frozen rules (spec step 1, M1/M2 section 3):
  * verdict = majority vote over samples whose verdict parses with the official
    eval_accuracy.get_prediction; invalid samples do not vote; tie -> Likely Manipulated;
    no valid verdict -> Likely Manipulated (0-0 tie), with an all-invalid diagnostic.
  * artifacts are counted only from samples whose own verdict is Manipulated AND whose
    mapper record classifies as valid / valid-equivalent (others are logged + excluded;
    the denominator n_eligible is reported). Keep an artifact with votes >= k.
  * voted Authentic -> all 27 flags False. Voted Manipulated with no artifact >= k -> all
    False too (official CHAIR=1 for fake samples; same convention as M1-keep).

Output layout (identical to one official detection run + one mapper run):
  <out>/B/<batch>/models/<model>/<task>/<sid>.json   (+ <task>.json summary list)
  <out>/B/<batch>/tasks/  (copied from sample 0: loader manifests used by check_sets/metrics)
  <out>/mapB/<batch>/<safe_task>__<safe_sid>.json    (+ summary__<task>.json)
  <out>/m2_diagnostics.csv, m2_report.json, m2_aggregate_config.json  (outside both trees)
Input sample dir i: <run>/s{i}/B/<batch>/..., <run>/s{i}/mapB/<batch>/...
"""
from __future__ import annotations

import argparse
import copy
import itertools
import json
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

from .common import BATCHES, modality as task_modality, write_csv, write_json
from . import official
from .official import ARTIFACTS
from .validate import ACCEPTABLE, classify

sys.dont_write_bytecode = True
from inference.eval_accuracy import PRED_AUTH, PRED_FAKE  # noqa: E402  (official, via .official sys.path)

DEFAULT_K = 2
DIAG_FIELDS = ['batch', 'task', 'sample_id', 'modality', 'label', 'n_samples', 'n_valid_verdicts', 'all_invalid', 'verdicts',
               'voted_verdict', 'verdict_disagreement', 'n_eligible', 'n_mapper_excluded', 'mean_jaccard',
               'kept_count', 'kept_artifacts']


def verdict_of(response):
    """Same parser as eval_accuracy / converter (official get_prediction)."""
    return official.get_prediction({'response': response})


def vote_verdict(verdicts):
    """-> (voted, counts). Invalid never votes; every tie (including 0-0) -> Manipulated."""
    counts = Counter(v for v in verdicts if v in (PRED_AUTH, PRED_FAKE))
    return (PRED_AUTH if counts[PRED_AUTH] > counts[PRED_FAKE] else PRED_FAKE), counts


def vote_artifacts(eligible_sets, k):
    votes = Counter(a for s in eligible_sets for a in set(s))
    return votes, [a for a in ARTIFACTS if votes[a] >= k]


def jaccard(a, b):
    a, b = set(a), set(b)
    return 1.0 if not a and not b else len(a & b) / len(a | b)


def mean_pairwise_jaccard(sets):
    pairs = list(itertools.combinations(sets, 2))
    return sum(jaccard(x, y) for x, y in pairs) / len(pairs) if pairs else None


def voted_response(voted):
    """Detection `response`: verdict line only, so eval_accuracy and the converter agree."""
    return f'{voted}.' if voted else '[M2] no valid verdict among samples'


def checklist_response(kept):
    kept = set(kept)
    return json.dumps({a: 'True' if a in kept else 'False' for a in ARTIFACTS})


def _key(record):
    sample = record.get('sample') or {}
    meta = sample.get('media_meta') or {}
    task = meta.get('source_sample_task') or sample.get('task')
    sid = meta.get('source_sample_id') or sample.get('sample_id')
    if not task or sid is None:
        raise ValueError('Record without task/sample id')
    return str(task), str(sid)


def _read_dir(root, pred):
    found = {}
    if not root.is_dir():
        return found
    for file in sorted(root.rglob('*.json')):
        if file.name.startswith('summary__'):
            continue
        payload = json.loads(file.read_text(encoding='utf-8'))
        if not isinstance(payload, dict) or not pred(payload):
            continue  # summaries (lists) and non-record files
        key = _key(payload)
        if key in found:
            raise ValueError(f'Duplicate task/sample id {key} under {root}')
        found[key] = (file, payload)
    return found


def load_sample(sample_dir):
    """-> {batch: {'det': {key: (path, rec)}, 'map': {key: (path, rec)}}} for one sampled run."""
    sample_dir = Path(sample_dir)
    result = {}
    for batch in BATCHES:
        det = _read_dir(sample_dir / 'B' / batch / 'models', lambda r: 'response' in r and 'sample' in r)
        mp = _read_dir(sample_dir / 'mapB' / batch, lambda r: 'response' in r and 'sample' in r)
        if det or mp:
            result[batch] = dict(det=det, map=mp)
    return result


def _safe(text):
    return re.sub(r'[^A-Za-z0-9_.-]+', '_', str(text))


def validate_sampling(sample_dirs, loaded):
    """Validate independent sampled runs using base seeds, never retry final_seed values."""
    seen_seeds, seen_indices = {}, {}
    for directory, sample in zip(sample_dirs, loaded):
        identity = None
        for batch in sample.values():
            for path, record in batch['det'].values():
                tag = record.get('m2_sampling')
                if (not isinstance(tag, dict) or tag.get('do_sample') is not True
                        or type(tag.get('seed')) is not int or type(tag.get('sample_index')) is not int):
                    raise ValueError(f'{path}: m2_sampling requires do_sample=true (boolean), '
                                     'integer seed and integer sample_index')
                current = (tag['seed'], tag['sample_index'])
                if identity is not None and current != identity:
                    raise ValueError(f'{directory}: inconsistent m2_sampling seed/sample_index at {path}')
                identity = current
        if identity is None:
            continue  # missing detection records remain reported by the existing missing-record logic
        seed, index = identity
        if seed in seen_seeds:
            raise ValueError(f'Duplicate m2_sampling seed {seed}: {seen_seeds[seed]} and {directory}')
        if index in seen_indices:
            raise ValueError(f'Duplicate m2_sampling sample_index {index}: {seen_indices[index]} and {directory}')
        seen_seeds[seed], seen_indices[index] = directory, directory


def aggregate_records(det_recs, map_recs, k, new_det_path):
    """Pure per-sample-id aggregation. det_recs/map_recs: lists aligned by sample index (None = missing).

    Returns (det_out, map_out, diag, info). Needs at least one det and one map template.
    """
    per_sample, eligible_sets = [], []
    for i, (d, m) in enumerate(zip(det_recs, map_recs)):
        verdict = verdict_of(d.get('response')) if d else None
        status, parsed, _ = classify(m.get('response')) if m else ('missing', {}, [])
        artifacts = [a for a in ARTIFACTS if parsed.get(a)] if status in ACCEPTABLE else []
        eligible = verdict == PRED_FAKE and status in ACCEPTABLE
        if eligible:
            eligible_sets.append(artifacts)
        per_sample.append(dict(index=i, verdict=verdict, mapper_status=status, eligible=eligible,
                               artifacts=artifacts if status in ACCEPTABLE else None,
                               seed=(d or {}).get('m2_sampling', {}).get('seed') if d else None,
                               detection_missing=d is None))
    voted, counts = vote_verdict([s['verdict'] for s in per_sample])
    votes, kept = vote_artifacts(eligible_sets, k)
    if voted != PRED_FAKE:
        kept = []
    det_template = next((d for d in det_recs if d), None)
    map_template = next((m for m in map_recs if m), None)
    if det_template is None or map_template is None:
        raise ValueError('No detection or mapper template record for this sample id')
    response = voted_response(voted)
    provenance = dict(N=len(per_sample), k=k, voted_verdict=voted, verdict_counts=dict(counts),
                      n_valid_verdicts=sum(counts.values()), all_invalid=not counts, n_eligible=len(eligible_sets),
                      n_mapper_excluded=sum(1 for s in per_sample if s['verdict'] == PRED_FAKE and not s['eligible']),
                      artifact_votes={a: votes[a] for a in ARTIFACTS if votes[a]}, kept=kept, samples=per_sample,
                      rule='majority of valid verdicts; tie->Manipulated; artifacts from Manipulated+valid-mapper '
                           'samples only; keep votes>=k')

    det_out = copy.deepcopy(det_template)
    det_out.pop('m2_sampling', None)
    det_out['response'] = response
    meta = (det_out.get('sample') or {}).get('media_meta')
    if isinstance(meta, dict) and 'analysis_text' in meta:
        meta['analysis_text'] = response
    det_out['m2_provenance'] = provenance

    map_out = copy.deepcopy(map_template)
    map_out['response'] = checklist_response(kept)
    msample = map_out.setdefault('sample', {})
    mmeta = msample.setdefault('media_meta', {})
    mmeta['analysis_text'] = response  # the converter reads the verdict from here
    mmeta['source_record_path'] = str(new_det_path)
    if 'fake_path' in msample:
        msample['fake_path'] = str(new_det_path)
    map_out['m2_provenance'] = provenance

    sample = det_template.get('sample') or {}
    task, sid = _key(det_template)
    try:
        mod = task_modality(task)
    except ValueError:
        mod = 'other'
    valid_verdicts = [s['verdict'] for s in per_sample if s['verdict']]
    diag = dict(task=task, sample_id=sid, modality=mod, label=sample.get('label'), n_samples=len(per_sample),
                n_valid_verdicts=len(valid_verdicts), all_invalid=provenance['all_invalid'],
                verdicts='|'.join({PRED_FAKE: 'M', PRED_AUTH: 'A', None: '-'}[s['verdict']] for s in per_sample),
                voted_verdict=voted or 'invalid',
                verdict_disagreement=int(len(set(valid_verdicts)) > 1) if len(valid_verdicts) >= 2 else '',
                n_eligible=len(eligible_sets), n_mapper_excluded=provenance['n_mapper_excluded'],
                mean_jaccard='' if (j := mean_pairwise_jaccard(eligible_sets)) is None else round(j, 6),
                kept_count=len(kept), kept_artifacts='|'.join(kept))
    return det_out, map_out, diag, provenance


def aggregate(sample_dirs, out_dir, k=DEFAULT_K):
    n = len(sample_dirs)
    if n < 1 or not 1 <= k <= n:
        raise ValueError(f'need 1 <= k <= N (k={k}, N={n})')
    sample_dirs = [Path(d).resolve() for d in sample_dirs]
    if len(set(sample_dirs)) != n:
        raise ValueError('Duplicate resolved sample directory paths; give each sampled run only once')
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f'{out_dir} is not empty; use a new output directory')
    loaded = [load_sample(d) for d in sample_dirs]
    validate_sampling(sample_dirs, loaded)
    batches = sorted({b for s in loaded for b in s}, key=BATCHES.index)
    diags, problems = [], []
    for batch in batches:
        keys = sorted({k_ for s in loaded for k_ in s.get(batch, {}).get('det', {})})
        det_by_task, map_by_task = defaultdict(list), defaultdict(list)
        base_dir = Path(sample_dirs[0])
        for key in keys:
            dets = [s.get(batch, {}).get('det', {}).get(key) for s in loaded]
            maps = [s.get(batch, {}).get('map', {}).get(key) for s in loaded]
            for i, (d, m) in enumerate(zip(dets, maps)):
                if d is None or m is None:
                    problems.append(dict(batch=batch, task=key[0], sample_id=key[1], sample_index=i,
                                         missing='detection' if d is None else 'mapper'))
            tmpl_det = next(d for d in dets if d)
            tmpl_map = next((m for m in maps if m), None)
            if tmpl_map is None:
                raise ValueError(f'{batch} {key}: no mapper record in any sample; run the mapper for every sample')
            sdir = next(Path(sample_dirs[i]) for i, d in enumerate(dets) if d)
            rel = tmpl_det[0].relative_to(sdir / 'B' / batch)
            new_det = out_dir / 'B' / batch / rel
            det_out, map_out, diag, _ = aggregate_records([d[1] if d else None for d in dets],
                                                          [m[1] if m else None for m in maps], k, new_det)
            write_json(new_det, det_out)
            map_name = tmpl_map[0].name
            write_json(out_dir / 'mapB' / batch / map_name, map_out)
            det_by_task[new_det.parent].append(det_out)
            map_by_task[_safe(map_out['sample'].get('task', key[0]))].append(map_out)
            diags.append(dict(batch=batch, **diag))
        tasks_dir = Path(sample_dirs[0]) / 'B' / batch / 'tasks'  # loader manifests, needed by check_sets/metrics
        if tasks_dir.is_dir():
            shutil.copytree(tasks_dir, out_dir / 'B' / batch / 'tasks')
        for folder, recs in det_by_task.items():
            write_json(folder.parent / f'{folder.name}.json', recs)
        for task, recs in map_by_task.items():
            write_json(out_dir / 'mapB' / batch / f'summary__{task}.json', recs)
    write_csv(out_dir / 'm2_diagnostics.csv', diags, DIAG_FIELDS)
    from .m2_report import build_report
    report = build_report(diags, n=n, k=k, problems=problems)
    write_json(out_dir / 'm2_report.json', report)
    write_json(out_dir / 'm2_aggregate_config.json',
               dict(sample_dirs=[str(Path(d).resolve()) for d in sample_dirs], N=n, k=k, batches=batches,
                    n_records=len(diags), missing_records=problems))
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--sample-dir', action='append', required=True,
                   help='repeat per sample, in sample-index order (<run>/s0 <run>/s1 ...)')
    p.add_argument('--output', required=True, help='new directory for the aggregate run pair')
    p.add_argument('--k', type=int, default=DEFAULT_K, help='keep artifacts with votes >= k (default 2)')
    a = p.parse_args(argv)
    report = aggregate(a.sample_dir, a.output, a.k)
    print(json.dumps(report['overall'], indent=2))


if __name__ == '__main__':
    main()
