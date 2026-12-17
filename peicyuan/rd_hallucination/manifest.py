"""Filter ORIGINAL collect rows; media remain under their original task root."""
import argparse
from collections import Counter
from pathlib import Path
from .common import canonical, modality, read_csv, write_csv, write_json

REALVIDEO_TASKS = frozenset(('vid_face_reenactment', 'vid_face_swapping', 'vid_human_img2video'))


def val_batch(row):
    return 'realvideo' if (row['task'] in REALVIDEO_TASKS and row['label'] == 'real'
                           and Path(row['sample_path']).suffix.lower() == '.mp4') else 'main'


def select_val(path):
    _, rows = read_csv(path)
    selected = [r for r in rows if r['task'].startswith(('img_', 'vid_'))
                and (r['label'] == 'fake' or (r['label'] == 'real' and r['eval_real'] == '1'))]
    seen = set()
    for r in selected:
        r['sample_path'] = canonical(r['sample_path'])
        if not r['sample_path'].startswith(r['task'] + '/'):
            raise ValueError('val path does not start with its task')
        if r['sample_path'] in seen:
            raise ValueError('Duplicate val sample path')
        seen.add(r['sample_path'])
    return selected


def media_column(headers, task, label):
    # Use exactly the official resolver, including fake_data/real_data fallback.
    from . import official  # sets import path and disables upstream bytecode
    from inference.dataio.samples import resolve_media_column
    labels = tuple(dict.fromkeys((label, 'fake', 'real')))
    mod, column, _ = resolve_media_column(headers, labels)
    if not column or mod not in ('image', 'video'):
        lower = {h.lower(): h for h in headers}
        column = lower.get('real_data') if label == 'real' else None
        column = column or lower.get('fake_data') or lower.get('real_data')
    if not column:
        raise ValueError(f'{task}/{label}: cannot resolve media column')
    return column


def build(val, benchmark_root, output):
    selected = select_val(val)
    if not selected:
        raise ValueError('No selected visual val samples')
    benchmark_root, output = Path(benchmark_root).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f'Use a new output directory: {output}')
    wanted = {(val_batch(r), r['sample_path']): r for r in selected}
    found, plan, crosswalk, ids = set(), [], [], set()
    for task in sorted({r['task'] for r in selected}):
        task_dir = benchmark_root / task
        if not any((task_dir / name).is_file() for name in ('fake_collect.csv', 'collect.csv')):
            raise ValueError(f'{task}: official discovery requires fake_collect.csv or collect.csv')
        for label in ('fake', 'real'):
            source = task_dir / ('real_collect.csv' if label == 'real' else 'fake_collect.csv')
            if label == 'fake' and not source.exists():
                source = task_dir / 'collect.csv'
            requested = {p for (b, p), r in wanted.items() if r['task'] == task and r['label'] == label}
            if not source.exists():
                if requested:
                    raise ValueError(f'Missing original collect: {source}')
                continue
            headers, rows = read_csv(source)
            variants = [('main', media_column(headers, task, label), headers)]
            if label == 'real' and task in REALVIDEO_TASKS:
                lower = {h.lower(): h for h in headers}
                # Only dual-column collects need a second pass; no schema guess.
                if 'real_image' in lower and 'real_video' in lower:
                    variants.append(('realvideo', lower['real_video'], ['idx', 'real_video']))
            for batch, column, out_headers in variants:
                filtered = []
                for original_index, original in enumerate(rows):
                    row = dict(original)
                    if not row.get(column, '').strip():
                        continue
                    relative = canonical(row[column]).removeprefix(task + '/')  # exactly ONE prefix
                    path = task + '/' + relative
                    key = batch, path
                    if key not in wanted or wanted[key]['task'] != task or wanted[key]['label'] != label:
                        continue
                    if key in found:
                        raise ValueError(f'Duplicate selected collect path: {key}')
                    if not row.get('idx'):
                        raise ValueError(f'{path}: original idx missing; refusing unstable filtered-row IDs')
                    if batch == 'realvideo' and Path(relative).suffix.lower() != '.mp4':
                        raise ValueError('realvideo batch requires mp4 paths')
                    sid = row['idx'] if label == 'fake' else 'real-' + row['idx']
                    runner_key = batch, task, sid
                    if runner_key in ids:
                        raise ValueError(f'Duplicate runner identity: {runner_key}')
                    ids.add(runner_key)
                    found.add(key)
                    row[column] = relative
                    filtered.append(dict(idx=row['idx'], real_video=relative) if batch == 'realvideo' else row)
                    crosswalk.append(dict(batch=batch, sample_path=path, task=task, runner_sample_id=sid,
                                          label=label, modality=modality(task), eval_real=wanted[key]['eval_real'],
                                          original_row=original_index))
                destination = output / task if batch == 'main' else output / batch / task
                plan.append((destination / f'{label}_collect.csv', filtered, out_headers))
                if batch == 'realvideo':
                    plan.append((destination / 'fake_collect.csv', [], ['idx', 'fake_video']))
    if found != set(wanted):
        raise ValueError(f'Val paths not found in original collects: {sorted(set(wanted)-found)}')
    # All validation precedes writing. Never change original collects or media.
    output.mkdir(parents=True)
    for path, rows, headers in plan:
        write_csv(path, rows, headers)
    write_csv(output / 'crosswalk.csv', crosswalk, list(crosswalk[0]))
    counts = Counter((r['batch'], r['task'], r['modality'], r['label']) for r in crosswalk)
    report = [dict(batch=b, task=t, modality=m, label=l, N=n) for (b, t, m, l), n in sorted(counts.items())]
    write_json(output / 'counts.json', report)
    write_json(output / 'population_counts.json', [
        dict(modality=m, type_b_fake=sum(r['label'] == 'fake' and r['modality'] == m for r in crosswalk),
             type_b_real=sum(r['label'] == 'real' and r['modality'] == m for r in crosswalk),
             type_a_fake=sum(r['label'] == 'fake' and r['modality'] == m for r in crosswalk))
        for m in ('image', 'video')])
    write_json(output / 'manifest_config.json', {'benchmark_root': str(benchmark_root),
               'tasks': sorted({r['task'] for r in selected}),
               'batches': {b: sorted({r['task'] for r in crosswalk if r['batch'] == b}) for b in ('main', 'realvideo')},
               'missing_N': len(set(wanted)-found),
               'video_task_real_image_N': sum(r['label'] == 'real' and r['modality'] == 'video'
                    and Path(r['sample_path']).suffix.lower() in ('.jpg', '.jpeg', '.png') for r in crosswalk)})
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--val', default='baseline_data/splits/v1/val.csv')
    p.add_argument('--benchmark-root', required=True)
    p.add_argument('--output', required=True)
    a = p.parse_args()
    import json
    print(json.dumps(build(a.val, a.benchmark_root, a.output), indent=2))


if __name__ == '__main__':
    main()
