"""Project official per-record trees onto exact crosswalk identities and paths."""
import argparse
from collections import defaultdict
from pathlib import Path

from .common import canonical, crosswalk_identity, identity, record_path, read_csv, write_json
from .m3_common import new_output, read_json, sha256
from .p0 import digest
from .validate import ACCEPTABLE, validate

MODEL = 'Qwen3-VL-8B-Instruct'


def record_files(root, require_response=True):
    """Individual JSON objects only; summaries must never become duplicate records."""
    result = {}
    for path in sorted(Path(root).rglob('*.json')):
        if path.name.startswith('summary__'):
            continue
        record = read_json(path)
        if not isinstance(record, dict) or 'sample' not in record or (require_response and 'response' not in record):
            continue
        key = identity(record)
        if key in result:
            raise ValueError(f'Duplicate record identity: {key}')
        result[key] = (path, record)
    return result


def project(crosswalk, predictions, mapping, output, handled=(), model_name=MODEL):
    if not model_name or Path(model_name).name != model_name or model_name in ('.', '..'):
        raise ValueError('Unsafe model output label')
    out = new_output(output)
    fields, cross = read_csv(crosswalk)
    keys = {crosswalk_identity(r) for r in cross}
    if not keys or len(keys) != len(cross):
        raise ValueError('Empty or duplicate crosswalk identities')
    if len({(crosswalk_identity(r)[0], canonical(r['sample_path'])) for r in cross}) != len(cross):
        raise ValueError('Duplicate crosswalk paths')
    pred, maps = record_files(predictions), record_files(mapping)
    for name, records in (('prediction', pred), ('mapping', maps)):
        if not keys <= records.keys():
            raise ValueError(f'Missing {name} crosswalk identities')
        for row in cross:
            key = crosswalk_identity(row)
            if record_path(records[key][1]) != canonical(row['sample_path']):
                raise ValueError(f'{name} source-path mismatch: {key}')
            sample = records[key][1]['sample']
            label = (sample.get('media_meta') or {}).get('source_label') or sample.get('label')
            if label != row['label']:
                raise ValueError(f'{name} source label mismatch: {key}')
    selected_maps = [maps[k][1] for k in sorted(keys)]
    statuses = validate(selected_maps, handled)
    if any(s['status'] not in ACCEPTABLE and not s['handled'] for s in statuses):
        raise ValueError('Unresolved invalid mapping in projection')
    out.mkdir(parents=True)
    from .common import write_csv
    write_csv(out / 'crosswalk.csv', cross, fields)
    write_json(out / 'handled.json', [r for r in handled if crosswalk_identity(r) in keys])
    task_records, loaded = defaultdict(list), defaultdict(list)
    provenance = []
    for key in sorted(keys):
        batch, task, sid = key
        # Names are hashed rather than trusting arbitrary source IDs as paths.
        stem = digest(list(key))
        destinations = [('prediction', pred[key], out/'B'/batch/'models'/model_name/canonical(task)/(stem+'.json')),
                        ('mapping', maps[key], out/'mapB'/batch/(stem+'.json'))]
        for kind, (source, record), target in destinations:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(source.read_bytes())
            provenance.append(dict(key=list(key), kind=kind, source=str(source.resolve()),
                                   source_sha256=sha256(source), output=str(target.relative_to(out))))
        task_records[batch, task].append(pred[key][1])
        loaded[batch, task].append(pred[key][1]['sample'])
    for (batch, task), records in task_records.items():
        write_json(out/'B'/batch/'models'/model_name/(canonical(task)+'.json'), records)
        write_json(out/'B'/batch/'tasks'/(canonical(task)+'.json'), loaded[batch, task])
    write_json(out/'projection.json', dict(crosswalk_sha256=sha256(crosswalk), records=provenance))
    return provenance


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('crosswalk', 'predictions', 'mapping', 'output'):
        p.add_argument('--'+name, required=True)
    p.add_argument('--handled-list')
    p.add_argument('--model-name', default=MODEL)
    a = p.parse_args()
    project(a.crosswalk, a.predictions, a.mapping, a.output,
            read_json(a.handled_list) if a.handled_list else [], a.model_name)


if __name__ == '__main__':
    main()
