"""A1 gate: val, crosswalk, loaded manifests, predictions, mapping identities."""
import argparse
from pathlib import Path
from .common import (assert_same_sets, batch_of, crosswalk_identity, index_records,
                     input_records, input_spec, record_path, read_csv, records, write_json)
from .manifest import select_val, val_batch
from .official import get_prediction


def check(val, crosswalk, loaded, predictions, mappings, kind='B', view='team-split'):
    expected = [r for r in select_val(val) if kind == 'B' or r['label'] == 'fake']
    crosswalk = [r for r in crosswalk if kind == 'B' or r['label'] == 'fake']
    if view == 'official':
        expected = [r for r in expected if val_batch(r) == 'main']
        crosswalk = [r for r in crosswalk if batch_of(r) == 'main']
        loaded = [r for r in loaded if batch_of({'sample': r}) == 'main']
        predictions = [r for r in predictions if batch_of(r) == 'main']
        mappings = [r for r in mappings if batch_of(r) == 'main']
    assert_same_sets(val=[(val_batch(r), r['sample_path']) for r in expected],
                     crosswalk=[(batch_of(r), r['sample_path']) for r in crosswalk],
                     loaded=[(batch_of({'sample': r}), r['relative_fake_path']) for r in loaded],
                     predictions=[(batch_of(r), record_path(r)) for r in predictions],
                     mappings=[(batch_of(r), record_path(r)) for r in mappings])
    expected_ids = {crosswalk_identity(r): r['sample_path'] for r in crosswalk}
    if len(expected_ids) != len(crosswalk):
        raise ValueError('Duplicate crosswalk IDs')
    for name, rows in [('loaded', [{'sample': r} for r in loaded]), ('predictions', predictions), ('mappings', mappings)]:
        indexed = index_records(rows)
        if set(indexed) != set(expected_ids):
            raise ValueError(f'{name}: identity set differs from crosswalk')
        for key, row in indexed.items():
            if record_path(row) != expected_ids[key]:
                raise ValueError(f'{name}: path/ID pair differs from crosswalk: {key}')
    return dict(N=len(expected), view=view, sets_equal=True,
                invalid_detection_prediction_N=sum(get_prediction(r) is None for r in predictions) if kind == 'B' else None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--val', default='baseline_data/splits/v1/val.csv')
    for arg in ('crosswalk', 'output'):
        p.add_argument('--' + arg, required=True)
    for arg in ('loaded', 'predictions', 'mapping'):
        p.add_argument('--' + arg, required=True, action='append', help='Repeat BATCH=PATH for each run')
    p.add_argument('--type', choices=('A', 'B'), default='B')
    p.add_argument('--view', choices=('official', 'team-split'), default='team-split')
    a = p.parse_args()
    loaded = []
    # Official persist_task_manifests writes arrays under run/tasks/<task>.json.
    for spec in a.loaded:
        batch, directory = input_spec(spec)
        for path in sorted(directory.glob('*.json')):
            loaded.extend(records(path, batch))
    _, crosswalk = read_csv(a.crosswalk)
    report = check(a.val, crosswalk, loaded, input_records(a.predictions), input_records(a.mapping), a.type, a.view)
    write_json(a.output, report)
    print(report)


if __name__ == '__main__':
    main()
