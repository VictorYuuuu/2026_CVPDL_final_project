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
          inventory=None, handled=(), seed=None, external=None, external_comparator=None):
    out = new_output(output)
    frozen = read_json(rule)
    is_m4 = policy == 'external_agree'
    if is_m4:
        from .m4_agree import load_frozen
        frozen = load_frozen(rule)
    elif frozen.get('schema') != 'M3-frozen-r2':
        raise ValueError('Unknown frozen rule schema')
    if policy not in ('m3', 'category', 'random_matched', 'external_agree'):
        raise ValueError('Only M3, secondary category, or random_matched may be applied')
    allowed = frozen['gate']['passed'] if is_m4 else frozen['category_allowed'] if policy == 'category' else frozen['m3_allowed']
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
    if is_m4:
        from .m4_agree import category_kept, claim_manifest, external_evidence, failure_report, retain, score_claims
        evidence, bindings = external_evidence(samples, external or {})
        claims = score_claims(claim_manifest(manifest, samples), evidence)
        kept = retain(samples, claims, frozen['selected']['policy'])
        failures = failure_report(samples, evidence)
        if external_comparator is not None:
            if external_comparator not in ('category', 'category_matched') or seed is not None:
                raise ValueError('Invalid external comparator or comparator/random combination')
            kept = category_kept(samples, claims, frozen, kept if external_comparator == 'category_matched' else None)
        if seed is not None:
            kept = kept_claims(samples, claims, dict(family='random_matched'), seed=seed, matched=kept)
    elif policy == 'category' and not runs:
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
    if not is_m4:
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
        if is_m4:
            entry['comparator'] = external_comparator
        target = out/'mapB'/key[0]/file.resolve().relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        if dropped:
            updated = copy.deepcopy(record)
            updated['response'] = checklist_response(kept[key])
            updated['m4_provenance' if is_m4 else 'm3_provenance'] = entry
            write_json(target, updated)
        else:
            target.write_bytes(file.read_bytes())
        entry['output'] = str(target.relative_to(out))
        entry['output_sha256'] = sha256(target)
        provenance.append(entry)
    application = dict(schema='M4-application-r2' if is_m4 else 'M3-application-v1', rule_sha256=sha256(rule),
               manifest_sha256=digest(read_json(manifest)), samples_sha256=sha256(samples_path),
               inventory_sha256=sha256(inventory) if inventory else None,
               verifier_bindings=bindings, records=provenance)
    if is_m4:
        application.update(failures=failures, success_claim_allowed=not failures['operational_failure'],
                           verdict='inconclusive (operational failure)' if failures['operational_failure'] else 'pending evaluation')
    write_json(out/'application.json', application)
    return provenance


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('rule', 'manifest', 'samples', 'mapping', 'output'):
        p.add_argument('--'+name, required=True)
    p.add_argument('--policy', choices=('m3', 'category', 'random_matched', 'external_agree'), default='m3')
    for name in ('orig', 'blur', 'sham', 'inventory', 'handled-list'):
        p.add_argument('--'+name)
    p.add_argument('--seed', type=int)
    p.add_argument('--external-comparator', choices=('category', 'category_matched'))
    for model in ('x1', 'x2'):
        for kind in ('detection', 'mapping'):
            p.add_argument('--'+model+'-'+kind)
    a = p.parse_args()
    apply(a.rule, a.manifest, a.samples, a.mapping, a.output, a.policy,
          {k: getattr(a, k) for k in ('orig', 'blur', 'sham') if getattr(a, k)},
          a.inventory, read_json(a.handled_list) if a.handled_list else [], a.seed,
          {m: {k: getattr(a, m.lower()+'_'+k) for k in ('detection', 'mapping')} for m in ('X1', 'X2')}
          if a.policy == 'external_agree' else None, a.external_comparator)


if __name__ == '__main__':
    main()
