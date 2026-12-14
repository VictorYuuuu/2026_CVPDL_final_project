"""Apply frozen train rules to evaluated-split claims; preserve baseline exclusions."""
import argparse
import copy
from pathlib import Path

from .common import crosswalk_identity, record_path, write_json
from .m2_aggregate import checklist_response
from .m3_analyze import join_runs, kept_claims
from .m3_common import new_output, read_json, sample_index, sha256
from .m3_project import record_files
from .p0 import digest
from .validate import ACCEPTABLE, classify, validate


def apply(rule, manifest, samples_path, mapping, output, policy='m3', runs=None,
          inventory=None, handled=(), seed=None):
    out = new_output(output)
    frozen = read_json(rule)
    if frozen.get('schema') != 'M3-frozen-r2':
        raise ValueError('Unknown frozen rule schema')
    if policy not in ('m3', 'category', 'random_matched'):
        raise ValueError('Only M3, secondary category, or random_matched may be applied')
    allowed = frozen['category_allowed'] if policy == 'category' else frozen['m3_allowed']
    if not allowed:
        raise ValueError('Frozen train rule does not qualify for val evaluation')
    samples = read_json(samples_path)
    index = sample_index(samples)
    if any(s.get('media_modality', s.get('modality')) != 'image' for s in samples):
        raise ValueError('M3 application is images only')
    source = record_files(mapping)
    if set(index) != set(source):
        raise ValueError('Mapping/sample population mismatch')
    statuses = {crosswalk_identity(r): r for r in validate([r for _, r in source.values()], handled)}
    for key, sample in index.items():
        record = source[key][1]
        status, parsed, _ = classify(record['response'])
        if (record_path(record) != sample['sample_path'] or status != sample['validation_status']
                or {a for a, v in parsed.items() if v} != set(sample['mapped_artifacts'])
                or statuses[key]['handled'] != sample['handled']):
            raise ValueError('Baseline mapper/sample path, claims, status or handled mask mismatch')
        if status not in ACCEPTABLE and not statuses[key]['handled']:
            raise ValueError('Unresolved invalid baseline mapper')
    if policy == 'category' and not runs:
        # No GPU or verifier is needed by the category-only secondary rule.
        items = read_json(manifest)
        claims = []
        actual = set()
        for item in items:
            key = tuple(item['sample_key'])
            pair = key, item['artifact']
            if (key not in index or pair in actual or item['sample_path'] != index[key]['sample_path']
                    or item['primary'] != (index[key]['validation_status'] in ACCEPTABLE)
                    or item['modality'] != 'image'):
                raise ValueError('Category manifest/sample mismatch')
            actual.add(pair)
            claims.append(dict(key=key, artifact=item['artifact']))
        if (len({r['id'] for r in items}) != len(items)
                or actual != {(k, a) for k, s in index.items() for a in s['mapped_artifacts']}):
            raise ValueError('Incomplete/duplicate category claim manifest')
        bindings = {}
    else:
        if not inventory:
            raise ValueError('Evaluated split inventory and verifier runs required')
        claims, bindings = join_runs(manifest, samples, runs or {}, inventory)
    selected = frozen['selected_category' if policy == 'category' else 'selected_m3']['policy']
    kept = kept_claims(samples, claims, selected, frozen['category_precision'])
    if policy == 'random_matched':
        kept = kept_claims(samples, claims, dict(family='random_matched'), frozen['category_precision'], seed, kept)
    out.mkdir(parents=True)
    provenance = []
    root = Path(mapping).resolve()
    for key, (file, record) in sorted(source.items()):
        sample = index[key]
        dropped = sorted(set(sample['mapped_artifacts']) - kept[key])
        entry = dict(key=list(key), baseline_status=sample['validation_status'],
                     source=str(file.resolve()), source_sha256=sha256(file),
                     eligible=sample['validation_status'] in ACCEPTABLE, dropped=dropped,
                     policy=policy, seed=seed, frozen_rule_sha256=sha256(rule))
        target = out/'mapB'/key[0]/file.resolve().relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        if dropped:
            updated = copy.deepcopy(record)
            updated['response'] = checklist_response(kept[key])
            updated['m3_provenance'] = entry
            write_json(target, updated)
        else:
            target.write_bytes(file.read_bytes())
        entry['output'] = str(target.relative_to(out))
        entry['output_sha256'] = sha256(target)
        provenance.append(entry)
    write_json(out/'application.json', dict(schema='M3-application-v1', rule_sha256=sha256(rule),
               manifest_sha256=digest(read_json(manifest)), samples_sha256=sha256(samples_path),
               inventory_sha256=sha256(inventory) if inventory else None,
               verifier_bindings=bindings, records=provenance))
    return provenance


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('rule', 'manifest', 'samples', 'mapping', 'output'):
        p.add_argument('--'+name, required=True)
    p.add_argument('--policy', choices=('m3', 'category', 'random_matched'), default='m3')
    for name in ('orig', 'blur', 'sham', 'inventory', 'handled-list'):
        p.add_argument('--'+name)
    p.add_argument('--seed', type=int)
    a = p.parse_args()
    apply(a.rule, a.manifest, a.samples, a.mapping, a.output, a.policy,
          {k: getattr(a, k) for k in ('orig', 'blur', 'sham') if getattr(a, k)},
          a.inventory, read_json(a.handled_list) if a.handled_list else [], a.seed)


if __name__ == '__main__':
    main()
