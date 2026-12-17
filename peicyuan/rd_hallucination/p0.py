"""Train-only P0 selection, claims preparation, and resumable verifier execution."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import time
import uuid

from .common import (OFFICIAL, OFFICIAL_COMMIT, canonical, read_csv, write_csv,
                     write_json, input_records, MAPPER_DESCRIPTION, index_records, crosswalk_identity)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def stratified_sample(rows, n, fields, seed=42):
    """Hamilton proportional allocation, stable tie order and input-order independence."""
    if not 0 < n <= len(rows):
        raise ValueError('Sample size must be positive and no larger than population')
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(str(row[f]) for f in fields)].append(row)
    keys = sorted(groups)
    quotas = {k: n * len(groups[k]) // len(rows) for k in keys}
    remainder = sorted(keys, key=lambda k: (-(n * len(groups[k]) % len(rows)), k))
    for k in remainder[:n - sum(quotas.values())]:
        quotas[k] += 1
    rng, selected, counts = random.Random(seed), [], []
    for key in keys:
        population = sorted(groups[key], key=lambda r: json.dumps(r, sort_keys=True))
        selected += rng.sample(population, quotas[key])
        counts.append(dict(zip(fields, key), population_N=len(population), sample_N=quotas[key]))
    return selected, counts


def train_rows(train):
    fields, rows = read_csv(train)
    if any(r.get('split', 'train') != 'train' for r in rows):
        raise ValueError('Only train rows permitted')
    paths = [canonical(r['sample_path']) for r in rows]
    if len(paths) != len(set(paths)):
        raise ValueError('Duplicate train paths')
    return fields, [dict(r, sample_path=p) for r, p in zip(rows, paths)]


def tf_population(train, questions_dir):
    from . import official
    from inference.dataio.tf_questions import collect_question_files, _load_json_any, resolve_sample_paths, MODALITY_MAP
    _, train_data = train_rows(train)
    lookup = {r['sample_path']: r for r in train_data}
    rows = []
    for file in collect_question_files(Path(questions_dir), ('image', 'video')):
        for index, entry in enumerate(_load_json_any(file)):
            mod = MODALITY_MAP.get(entry.get('modality'))
            if entry.get('question_type') != 'artifact' or mod not in ('image', 'video'):
                continue
            _, relative = resolve_sample_paths(entry['task'], entry['sample_path'],
                                                data_root=Path('.'), sample_root=None)
            path = canonical(relative)
            if path not in lookup:
                continue
            if entry['artifact'] not in official.ARTIFACTS or type(entry['ground_truth']) is not bool:
                raise ValueError('Unknown artifact or nonboolean TF GT')
            if lookup[path]['task'] != entry['task']:
                raise ValueError('TF task/path conflict')
            rows.append(dict(id=f'{file.name}:{index}', sample_path=path, modality=mod,
                             artifact=entry['artifact'], gt_answer=entry['ground_truth'],
                             label=lookup[path]['label'], location=entry.get('location'),
                             group_id=lookup[path]['group_id'], source_question=entry['question'],
                             question_file=file.name, question_index=index))
    summary = dict(N=len(rows), yes_N=sum(r['gt_answer'] for r in rows),
                   no_N=sum(not r['gt_answer'] for r in rows), media_N=len({r['sample_path'] for r in rows}),
                   nonfake_N=sum(r['label'] != 'fake' for r in rows),
                   nonnull_location_N=sum(r['location'] is not None for r in rows))
    expected = dict(N=8331, yes_N=4350, no_N=3981, media_N=1944, nonfake_N=0, nonnull_location_N=0)
    # Fail on ANY discrepancy, a stronger guard than guessing what counts as large.
    if summary != expected:
        raise ValueError(f'Frozen TF population discrepancy: actual={summary}, expected={expected}')
    return rows, summary


def select_tf(train, questions_dir, output, n=1000, seed=42):
    rows, summary = tf_population(train, questions_dir)
    _, all_train = train_rows(train)
    groups = {r['group_id'] for r in all_train}
    summary['group_overlap'] = {}
    for name in ('val', 'test_id', 'test_ood'):
        path = Path(train).with_name(name + '.csv')
        if not path.is_file():
            raise ValueError(f'Missing split for group disjointness check: {path}')
        _, other = read_csv(path)
        overlap = groups & {r['group_id'] for r in other}
        summary['group_overlap'][name] = len(overlap)
        if overlap:
            raise ValueError(f'Train group overlap with {name}: {len(overlap)}')
    selected, strata = stratified_sample(rows, n, ('modality', 'artifact', 'gt_answer'), seed)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / 'manifest.json', selected)
    write_json(out / 'selection.json', dict(kind='P0a', seed=seed, population=summary, strata=strata,
                                          official_commit=OFFICIAL_COMMIT,
                                          question_policy='Frozen Is there template; source wording retained for audit'))
    return summary


def select_claim_samples(train, output, n=100, seed=42):
    from .manifest import select_val
    # Same eligibility and amendment-1 batching as step 0, applied ONLY to train.
    fields, _ = train_rows(train)
    rows = select_val(train)
    # Audit the supplied population (including image-only filtered CSVs), before
    # sampling or creating output. Sibling split files must remain available.
    _, population = train_rows(train)
    groups = {r['group_id'] for r in population}
    overlaps = {}
    for name in ('val', 'test_id', 'test_ood'):
        path = Path(train).with_name(name + '.csv')
        if not path.is_file():
            raise ValueError(f'Missing split for group disjointness check: {path}')
        _, other = read_csv(path)
        overlaps[name] = len(groups & {r['group_id'] for r in other})
        if overlaps[name]:
            raise ValueError(f'Train group overlap with {name}: {overlaps[name]}')
    selected, strata = stratified_sample(rows, n, ('task', 'label'), seed)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out / 'samples.csv', selected, fields)
    write_json(out / 'selection.json', dict(kind='P0b', seed=seed, strata=strata,
                                          population_N=len(rows), sample_N=len(selected), group_overlap=overlaps))


def prepare_claims(crosswalk, predictions, mappings, gt_root, output, handled=(),
                   train='baseline_data/splits/v1/train.csv', population='train', val_csv=None):
    from .metrics import assemble
    from .validate import ACCEPTABLE
    _, cross = read_csv(crosswalk)
    if population == 'train':
        _, training = train_rows(train)
    elif population == 'val' and val_csv:
        _, training = read_csv(val_csv)
        if any(r.get('split', 'val') != 'val' for r in training):
            raise ValueError('Only val rows permitted')
        training = [dict(r, sample_path=canonical(r['sample_path'])) for r in training]
        if len({r['sample_path'] for r in training}) != len(training):
            raise ValueError('Duplicate val paths')
    else:
        raise ValueError('population must be train or val (with --val-csv)')
    lookup = {r['sample_path']: r for r in training}
    if any(r['sample_path'] not in lookup or lookup[r['sample_path']]['label'] != r['label']
           or lookup[r['sample_path']]['task'] != r['task'] for r in cross):
        raise ValueError(f'Claim population must match {population} paths, tasks and labels')
    pred_rows = input_records(predictions)
    if any(not str(r.get('response', '')).strip() or '[ERROR]' in str(r.get('response', '')) for r in pred_rows):
        raise ValueError('Empty/error detector response; stop and resolve before claim preparation')
    pred_index = index_records(pred_rows)
    samples = assemble(cross, pred_rows, input_records(mappings), gt_root, 'B', handled)
    from inference.cal_score import GroundTruthStore
    store = GroundTruthStore(Path(gt_root))
    for sample in samples:
        truth = store.get(sample['task']) if sample['label'] == 'fake' else None
        sample['evaluation_artifacts'] = sorted(truth.artifacts) if truth else []
        # Video-task real images use the source loader's IMAGE preprocessing;
        # task modality remains unchanged for report grouping (amendment 1).
        sample['media_modality'] = pred_index[crosswalk_identity(sample)]['sample']['modality']
        if sample['media_modality'] not in ('image', 'video'):
            raise ValueError('Unsupported source media modality')
    claims = []
    for sample in samples:
        # Handled invalid rows remain excluded from primary reporting, but every
        # official True claim is still verified and retained for sensitivity.
        for artifact in sample['mapped_artifacts']:
            key = [sample['batch'], sample['task'], sample['runner_sample_id'], artifact]
            claims.append(dict(id=digest(key), sample_path=sample['sample_path'], modality=sample['media_modality'],
                               artifact=artifact, sample_key=key[:3],
                               primary=sample['validation_status'] in ACCEPTABLE))
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / 'manifest.json', claims)
    write_json(out / 'samples.json', samples)
    write_json(out / 'selection.json', dict(kind='P0b', claims_N=len(claims), samples_N=len(samples),
                                          mapper_configuration=MAPPER_DESCRIPTION))


def run_manifest(manifest, data_root, output, factory, resume=False, config=None,
                 question_variant='official'):
    """One exclusive JSON per question; no truncation, overwrites, or silent errors.

    Resume binds exact manifest, root and settings. Corrupt/foreign records fail.
    A failed write is preserved for inspection instead of being repaired/deleted.
    """
    rows = json.loads(Path(manifest).read_text(encoding='utf-8'))
    from .verify import question_definition
    definitions = {r['artifact']: question_definition(r['artifact'], question_variant) for r in rows}
    # Validate even empty manifests.
    question_definition('Noise', question_variant)
    ids = [r['id'] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate question IDs')
    root, out = Path(data_root).resolve(), Path(output)
    binding = dict(manifest_sha256=digest(rows), data_root=str(root), settings=config or {},
                   official_commit=OFFICIAL_COMMIT, question_variant=question_variant,
                   definition=definitions if question_variant == 'definition' else None)
    # Ordinary P0 roots retain their original binding/defaults. M3 roots bind
    # pre-generated bytes into provenance and resume checks before model loading.
    if (root.parent / 'm3_inventory.json').is_file():
        from .m3_ablate import media_binding
        binding.update(media_binding(root, rows))
    if out.exists():
        if not resume:
            raise FileExistsError('Use a new directory or explicit --resume')
        previous = json.loads((out / 'config.json').read_text(encoding='utf-8'))
        previous.setdefault('question_variant', 'official')
        previous.setdefault('definition', None)
        if previous != binding:
            raise ValueError('Resume configuration mismatch')
    else:
        if resume:
            raise ValueError('Cannot resume nonexistent run')
        out.mkdir(parents=True)
        write_json(out / 'config.json', binding)
        (out / 'records').mkdir()
    expected = {digest(r['id']) + '.json': r for r in rows}
    done = set()
    for file in (out / 'records').iterdir():
        result = json.loads(file.read_text(encoding='utf-8'))
        if file.name not in expected or result.get('item') != expected[file.name]:
            raise ValueError('Foreign/mismatched resume record')
        if (result.get('question_variant', 'official') != question_variant or
                result.get('definition') != definitions[result['item']['artifact']]):
            raise ValueError('Resume record question variant/definition mismatch')
        if not all(k in result for k in ('q', 'mass', 'answer', 'token_decision')):
            raise ValueError('Incomplete resume record')
        if not (0 <= result['q'] <= 1 and 0 <= result['mass'] <= 1.000001):
            raise ValueError('Invalid saved probabilities')
        done.add(file.name)
    paths = {r['id']: root / canonical(r['sample_path']) for r in rows}
    if any(not p.is_file() for p in paths.values()):
        raise ValueError('Missing media; refusing silent skips')
    start = datetime.now(timezone.utc).isoformat()
    tick, completed, model_calls, code = time.perf_counter(), 0, 0, 1
    # torch is used only for telemetry; selection/reporting never loads weights.
    import torch
    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    try:
        pending = [r for r in rows if digest(r['id']) + '.json' not in done]
        verifier = factory() if pending else None
        for row in pending:
            begin = time.perf_counter()
            result = verifier(paths[row['id']], row['modality'], row['artifact'])
            definition = definitions[row['artifact']]
            if (result.get('question_variant', question_variant) != question_variant or
                    result.get('definition', definition) != definition):
                raise ValueError('Verifier question variant/definition mismatch')
            write_json(out / 'records' / (digest(row['id']) + '.json'),
                       dict(result, item=row, question_variant=question_variant, definition=definition,
                            wall_seconds=time.perf_counter() - begin))
            completed += 1
            model_calls += result.get('model_calls', 1)
        code = 0
    finally:
        if cuda:
            torch.cuda.synchronize()
        write_json(out / ('attempt_' + uuid.uuid4().hex + '.json'),
                   dict(start_utc=start, end_utc=datetime.now(timezone.utc).isoformat(), exit_code=code,
                        wall_seconds=time.perf_counter() - tick, completed_N=completed, skipped_N=len(done),
                        model_calls=model_calls, peak_allocated_bytes=torch.cuda.max_memory_allocated() if cuda else 0,
                        peak_reserved_bytes=torch.cuda.max_memory_reserved() if cuda else 0))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    for command, default_n in (('select-tf', 1000), ('select-claims', 100)):
        s = sub.add_parser(command)
        s.add_argument('--train', default='baseline_data/splits/v1/train.csv')
        s.add_argument('--output', required=True)
        s.add_argument('--n', type=int, default=default_n)
        s.add_argument('--seed', type=int, default=42)
        if command == 'select-tf':
            s.add_argument('--questions-dir', default=str(OFFICIAL / 'benchmark_perception_tf'))
    s = sub.add_parser('prepare-claims')
    for name in ('crosswalk', 'gt-root', 'output'):
        s.add_argument('--' + name, required=True)
    for name in ('predictions', 'mapping'):
        s.add_argument('--' + name, required=True, action='append')
    s.add_argument('--handled-list')
    s.add_argument('--train', default='baseline_data/splits/v1/train.csv')
    s.add_argument('--population', choices=('train', 'val'), default='train')
    s.add_argument('--val-csv')
    s = sub.add_parser('run')
    for name in ('manifest', 'data-root', 'output', 'cache-dir'):
        s.add_argument('--' + name, required=True)
    s.add_argument('--resume', action='store_true')
    s.add_argument('--question-variant', choices=('official', 'definition'), default='official')
    a = p.parse_args()
    if a.command == 'select-tf':
        print(json.dumps(select_tf(a.train, a.questions_dir, a.output, a.n, a.seed), indent=2))
    elif a.command == 'select-claims':
        select_claim_samples(a.train, a.output, a.n, a.seed)
    elif a.command == 'prepare-claims':
        handled = json.loads(Path(a.handled_list).read_text(encoding='utf-8')) if a.handled_list else []
        prepare_claims(a.crosswalk, a.predictions, a.mapping, a.gt_root, a.output, handled, a.train,
                       a.population, a.val_csv)
    else:
        from .verify import load_verifier
        run_manifest(a.manifest, a.data_root, a.output,
                     lambda: load_verifier(a.cache_dir, a.question_variant), a.resume,
                     dict(cache_dir=str(Path(a.cache_dir).resolve()), dtype='bf16', frames=16,
                          max_new_tokens=512, seed=42, do_sample=False, temperature=0.0),
                     question_variant=a.question_variant)


if __name__ == '__main__':
    main()
