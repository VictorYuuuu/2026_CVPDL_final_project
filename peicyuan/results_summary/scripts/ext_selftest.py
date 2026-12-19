"""CPU synthetic regression checks. Run with peicyuan on PYTHONPATH and python -B."""
import csv, json, sys, tempfile
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
from ext_build import build, cpu, fit_prior
from ext_score import load_complete, outcome, run, score


def check_raises(fn, message):
    try: fn()
    except ValueError as exc:
        assert message.lower() in str(exc).lower(), str(exc)
    else: raise AssertionError('Expected failure: '+message)


def main():
    C = cpu(); passed = []
    def ok(name): passed.append(name); print('PASS '+name)
    # TemporaryDirectory owns only synthetic data and cleans up its own fixtures.
    with tempfile.TemporaryDirectory(prefix='ext_synthetic_') as tmp:
        root = Path(tmp); split = root/'splits'; gt = root/'GT'; split.mkdir(); gt.mkdir()
        def csv_write(path, rows):
            with path.open('w', newline='', encoding='utf-8') as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        def row(s, label, group, partition, task=None):
            return dict(sample_path=s, label=label, group_id=group, split=partition, task=task or C.TASKS[0], eval_real='1')
        train = [row('train/a.png', 'fake', 'ta', 'train'), row('train/b.png', 'fake', 'tb', 'train', C.TASKS[1]),
                 row('train/r.png', 'real', 'tr', 'train')]
        test = [row('test/a.png', 'fake', 'ea', 'test_id'), row('test/b.png', 'fake', 'eb', 'test_id'),
                row('test/c.png', 'fake', 'ec', 'test_id'), row('test/r.png', 'real', 'er', 'test_id+test_ood')]
        csv_write(split/'train.csv', train); csv_write(split/'test_id.csv', test)
        def annotation(s, values): return dict(sample_path=s, **{a: values.get(a, 'False') for a in C.ART})
        a, b = C.ART[:2]; region = C.REGIONS[0]
        annotations = [annotation(train[0]['sample_path'], {a: str([region]), b: 'True'}),
                       annotation(train[1]['sample_path'], {b: str([C.REGIONS[1]])}),
                       annotation(test[0]['sample_path'], {}),
                       annotation(test[1]['sample_path'], {a: str([region])}),
                       annotation(test[2]['sample_path'], {a: 'True'})]
        csv_write(gt/'img_fixture.csv', annotations)
        final = root/'final.json'; C.write_json(final, {'A': {'artifacts': C.ART[::-1]}})
        npz = root/'scores.npz'; listed = np.zeros((4, len(C.ART))); listed[:, C.ART[::-1].index(a)] = 1
        # Object dtype task is a trap: reading it with allow_pickle=False must fail.
        def save(labels=None):
            np.savez(npz, rel=np.array([r['sample_path'] for r in test]),
                     y=np.array(labels or [1, 1, 1, 0]), S_MQT=np.ones(4), C_ICB=listed,
                     task=np.array([object() for _ in test], object))
        save(); first = root/'run'; build(npz, final, split, gt, first, expect=4)
        manifest, prompts = C.load_w4_bundle(first/'test_id/items.json'); rows = manifest['items']
        assert all(r['artifact'] == a for r in rows)
        assert all(set(v) == {'W4', 'W4-gray'} for v in prompts['prompts'].values())
        ok('name-mapped artifact order and untouched object task')
        report = json.loads((first/'build_report.json').read_text())
        assert 'gt_status' not in json.dumps(report)
        assert 'absent' not in json.dumps(report) and 'scorable' not in json.dumps(report)
        annotations[2][a] = str([C.REGIONS[2]]); annotations[3][a] = 'False'; annotations[4][a] = str([region])
        csv_write(gt/'img_fixture.csv', annotations)
        second = root/'second'; build(npz, final, split, gt, second, expect=4)
        m2, _ = C.load_w4_bundle(second/'test_id/items.json')
        assert (first/'test_id/prompts.json').read_bytes() == (second/'test_id/prompts.json').read_bytes()
        assert [r['item_id'] for r in rows] == [r['item_id'] for r in m2['items']]
        assert [r['prior'] for r in rows] == [r['prior'] for r in m2['items']]
        ok('test GT never influences prompts, hints or selected IDs; no build GT aggregates')
        priors, n = fit_prior({r['sample_path']: r for r in train}, {r['sample_path']: r for r in annotations[:2]}, C)
        base = np.zeros(12); base[:2] = .5
        y = np.zeros(12); y[0] = 1; pa = (y+2*base)/3
        assert n == 2
        np.testing.assert_allclose(priors[a, C.TASKS[0]], (y+5*pa)/6)
        np.testing.assert_allclose(priors[a, C.TASKS[1]], pa)
        np.testing.assert_allclose(priors[C.ART[2], C.TASKS[0]], base)
        ok('prior matches hand calculation; absent/no_region excluded')
        check_raises(lambda: fit_prior({r['sample_path']: r for r in train}, {}, C), 'Missing train fake GT')
        ok('missing train fake GT abort')
        check_raises(lambda: build(npz, final, split, gt, root/'bad_count'), 'count')
        ok('count abort')
        save([0, 1, 1, 0])
        check_raises(lambda: build(npz, final, split, gt, root/'bad_label', 4), 'label mismatch'); save()
        ok('label mismatch abort')
        train[2]['group_id'] = 'er'; csv_write(split/'train.csv', train)
        check_raises(lambda: build(npz, final, split, gt, root/'bad_group', 4), 'overlap')
        train[2]['group_id'] = 'tr'; csv_write(split/'train.csv', train)
        ok('group overlap abort includes real image rows')
        for d, ci, enough, want in [(.3, [.1, .5], True, 'meets the prespecified empirical discrimination threshold'),
                                    (.1, [.01, .19], True, 'weak signal'), (.1, [-.1, .3], True, 'no clear discrimination shown'),
                                    (-.3, [-.5, -.1], True, 'reversed'), (.3, [.1, .5], False, 'descriptive only')]:
            assert outcome(dict(mean=d, ci95=ci), enough) == want
        assert outcome(dict(mean=None, ci95=[None, None]), True) == 'descriptive only'
        ok('all five E1 outcomes and unavailable interval')
        # Build sealed synthetic records with genuine parsers and config/mapper bindings.
        def records(condition='W4', omit=False, target=first):
            configs, result = {}, {}
            for mode, directory in [('write', 'w4_writer'), ('map', 'w4_mapper')]:
                dest = target/directory; dest.mkdir(exist_ok=True); (dest/'records').mkdir(exist_ok=True)
                config = C.seal(dict(mode=mode, split='test_id', examples=False, batch=1, greedy=True, seed=42,
                    max_new_tokens=512 if mode == 'write' else 1024, conditions=[condition], profile=C.PROFILE,
                    limit_images=None, thinking=False if mode == 'map' else None,
                    snapshot={'model': 'Qwen/Qwen3-VL-8B-Instruct' if mode == 'write' else 'Qwen/Qwen3-8B', 'revision': '0'*40},
                    code_sha256=C.sha256(C.source_root/'ex_write.py'), region_code_sha256=C.sha256(C.source_root/'ex_region.py'),
                    items_file_sha256=C.sha256(target/'test_id/items.json'),
                    prompts_file_sha256=C.sha256(target/'test_id/prompts.json'),
                    record_keys=[C.record_key(r['item_id'], condition) for r in rows],
                    writer_records_sha256={k: v['sha256'] for k, v in result.get('write', {}).items()}))
                (dest/'config.json').write_text(json.dumps(config), encoding='utf-8'); result[mode] = {}
                for i, r in enumerate(rows):
                    raw = ('No terminal line' if i == 0 else 'Description.\nRegions: ['+region+']') if mode == 'write' else json.dumps({'regions': [region]})
                    parsed = C.parse_line(raw) if mode == 'write' else C.parse_map(raw)
                    rec = C.seal(dict(item_id=r['item_id'], condition=condition, config_sha256=config['sha256'],
                                     status='ok', raw_text=raw, parsed=parsed, truncated=False))
                    key = C.record_key(r['item_id'], condition); result[mode][key] = rec
                    if not (omit and i == 0): (dest/'records'/f'{key}.json').write_text(json.dumps(rec), encoding='utf-8')
                configs[mode] = config
            return result['write'], result['map']
        wr, mr = records(); load_complete(first, C)
        result = score(rows, wr, mr, C)
        assert result['E1']['claim_absent']['mean'] == 0 and result['E1']['claim_absent']['N'] == 1
        assert result['E1']['claim_present']['N'] == 2
        assert result['E1_excluding_parse_failures']['claim_absent']['N'] == 0
        assert result['E2']['all']['W4/line']['jaccard']['N'] == 1
        assert result['E1']['support']['N'] == 3
        assert result['real_image_claim']['N'] == 1
        assert result['format_status'] == 'failed format'
        ok('parse failure is no claim; real_image excluded from E1/E2; scorable-only E2/keep')
        # Reals and no_region cannot alter the keep-pair denominator.
        assert result['keep_rates']['W4/line']['pairs'] == len(rows[1]['prior'])
        again = score(rows, wr, mr, C); assert result == again
        frozen = {str(p): C.sha256(p) for d in ('w4_writer', 'w4_mapper') for p in (first/d).rglob('*.json')}
        run(first)
        assert all((first/'report'/f).is_file() for f in ('report.json', 'report.md', 'examples.md'))
        assert frozen == {p: C.sha256(p) for p in frozen}
        ok('deterministic shared bootstrap and end-to-end scoring leaves records intact')
        incomplete = root/'incomplete'; build(npz, final, split, gt, incomplete, 4)
        records(omit=True, target=incomplete)
        check_raises(lambda: load_complete(incomplete, C), 'Incomplete')
        ok('incomplete outputs abort')
        # Gray-only outputs are otherwise complete, parsed, sealed and mapper-bound.
        third = root/'gray'; build(npz, final, split, gt, third, 4)
        records(condition='W4-gray', target=third)
        check_raises(lambda: load_complete(third, C), 'W4-only')
        ok('W4-only completeness check rejects gray')
        # Preserve an otherwise valid writer and rebind its records to a bad token config.
        path = first/'w4_writer/config.json'; config = json.loads(path.read_text()); config.pop('sha256')
        config['max_new_tokens'] = 256; config = C.seal(config); path.write_text(json.dumps(config), encoding='utf-8')
        new_writer = {}
        for path in (first/'w4_writer/records').glob('*.json'):
            rec = json.loads(path.read_text()); rec.pop('sha256'); rec['config_sha256'] = config['sha256']; rec = C.seal(rec)
            path.write_text(json.dumps(rec), encoding='utf-8'); new_writer[path.stem] = rec['sha256']
        path = first/'w4_mapper/config.json'; config = json.loads(path.read_text()); config.pop('sha256')
        config['writer_records_sha256'] = new_writer; config = C.seal(config); path.write_text(json.dumps(config), encoding='utf-8')
        for path in (first/'w4_mapper/records').glob('*.json'):
            rec = json.loads(path.read_text()); rec.pop('sha256'); rec['config_sha256'] = config['sha256']
            path.write_text(json.dumps(C.seal(rec)), encoding='utf-8')
        check_raises(lambda: load_complete(first, C), '512-token')
        ok('512-token profile required despite complete sealed records')
        # Support gating uses shared absent items/groups, not global absent totals.
        from ext_score import e1
        shared = []
        for i in range(10):
            for st, number in [('absent', 3), ('scorable', 1)]:
                for j in range(number): shared.append(dict(artifact=a, task=C.TASKS[0], group_id=str(i), gt_status=st))
        weights = C.bootstrap_weights([r['group_id'] for r in shared])
        claims = np.array([r['gt_status'] == 'scorable' for r in shared], float)
        e = e1(shared, claims, weights, np.ones(40, bool), C)
        assert e['sufficient_support'] and e['outcome'].startswith('meets')
        low_valid = weights.copy(); low_valid[:201] = 0
        e = e1(shared, claims, low_valid, np.ones(40, bool), C)
        assert e['support']['valid_draws'] == 1799 and e['outcome'] == 'descriptive only'
        for r in shared:
            if r['gt_status'] == 'absent': r['task'] = C.TASKS[1]
        e = e1(shared, claims, weights, np.ones(40, bool), C)
        assert e['outcome'] == 'descriptive only' and e['support']['shared_cells'] == 0
        ok('R1.2 support and shared-cell gating')
    print(f'OK: {len(passed)} synthetic CPU checks; no real test data accessed.')


if __name__ == '__main__': main()
