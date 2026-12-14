"""A10: verify filtered CSV identities against val without opening any media."""
import argparse
import json
from collections import Counter
from pathlib import Path
from .common import assert_same_sets, crosswalk_identity, read_csv, write_json
from .manifest import REALVIDEO_TASKS, media_column, select_val, val_batch


def verify(val, manifest):
    manifest = Path(manifest)
    selected = select_val(val)
    _, crosswalk = read_csv(manifest / 'crosswalk.csv')
    assert_same_sets(val=[(val_batch(r), r['sample_path']) for r in selected],
                     crosswalk=[(r['batch'], r['sample_path']) for r in crosswalk])
    expected = {crosswalk_identity(r): r['sample_path'] for r in crosswalk}
    if len(expected) != len(crosswalk):
        raise ValueError('Duplicate crosswalk batch/task/ID')
    config = json.loads((manifest / 'manifest_config.json').read_text(encoding='utf-8'))
    derived = {}
    for batch, tasks in config['batches'].items():
        for task in tasks:
            folder = manifest / task if batch == 'main' else manifest / batch / task
            for label in ('fake', 'real'):
                path = folder / (label + '_collect.csv')
                if not path.exists():
                    continue
                headers, rows = read_csv(path)
                column = media_column(headers, task, label)
                if batch == 'realvideo':
                    if label == 'fake' and rows:
                        raise ValueError('realvideo must have zero fake rows')
                    if label == 'real' and (headers != ['idx', 'real_video'] or column != 'real_video'):
                        raise ValueError('realvideo must resolve idx + real_video')
                for row in rows:
                    relative = row[column]
                    if batch == 'realvideo' and Path(relative).suffix.lower() != '.mp4':
                        raise ValueError('Non-mp4 realvideo row')
                    key = batch, task, row['idx'] if label == 'fake' else 'real-' + row['idx']
                    if key in derived:
                        raise ValueError(f'Duplicate derived runner key: {key}')
                    derived[key] = task + '/' + relative
    if derived != expected:
        raise ValueError('Filtered collect path/ID pairs differ from crosswalk')
    fake = [r for r in crosswalk if r['label'] == 'fake']
    assert_same_sets(val_type_a=[(val_batch(r), r['sample_path']) for r in selected if r['label'] == 'fake'],
                     crosswalk_type_a=[(r['batch'], r['sample_path']) for r in fake])
    counts = Counter((r['batch'], r['task'], r['label']) for r in crosswalk)
    task_counts = [dict(batch=b, task=t, fake_N=counts[b, t, 'fake'], real_N=counts[b, t, 'real'],
                        type_b_N=counts[b, t, 'fake'] + counts[b, t, 'real'], type_a_N=counts[b, t, 'fake'])
                   for b, t in sorted({(r['batch'], r['task']) for r in crosswalk})]
    return dict(type_b_N=len(crosswalk), type_a_N=len(fake), missing_N=0, extra_N=0,
                batch_counts={b: dict(type_b_N=sum(r['batch'] == b for r in crosswalk),
                                     fake_N=sum(r['batch'] == b and r['label'] == 'fake' for r in crosswalk),
                                     real_N=sum(r['batch'] == b and r['label'] == 'real' for r in crosswalk),
                                     type_a_N=sum(r['batch'] == b for r in fake)) for b in ('main', 'realvideo')},
                video_task_real_image_N=config['video_task_real_image_N'], per_task_batch=task_counts,
                dual_column_video_task_real_image_N=sum(r['label'] == 'real' and r['task'] in REALVIDEO_TASKS
                    and Path(r['sample_path']).suffix.lower() in ('.jpg', '.jpeg', '.png') for r in crosswalk),
                note='CSV-only acceptance; actual loader media existence/decoding is not exercised on real records')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--val', default='baseline_data/splits/v1/val.csv')
    p.add_argument('--manifest', required=True)
    p.add_argument('--output', required=True)
    a = p.parse_args()
    report = verify(a.val, a.manifest)
    if report['type_b_N'] != 542 or report['type_a_N'] != 262:
        raise ValueError('A10 full visual val must contain 542 Type-B and 262 Type-A samples')
    write_json(a.output, report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
