"""CPU tests for BI r3, real official conversion/scoring and source equivalence."""
import copy
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from rd_hallucination import bi_analyze as B
from rd_hallucination import bi_spec as SM
from rd_hallucination.common import ROOT, write_csv, write_json
from rd_hallucination.h_extract import IMAGE_ARTIFACTS, TASKS, signed
from rd_hallucination.h_icb import fit as fit_icb
from rd_hallucination.m3_common import policy_scores, read_json, sample_index, sha256
from rd_hallucination.p0 import prepare_claims
from rd_hallucination.tests.test_h import image, membership_file, features
from rd_hallucination.tests.test_phase1 import response, mapped


def toy_samples():
    return [dict(batch='main', task=TASKS[0], runner_sample_id=str(i), sample_path=f'{TASKS[0]}/{i}.png',
                 mapped_artifacts=['Noise', 'Unnatural Prosody'] if i != 1 else [],
                 evaluation_artifacts=IMAGE_ARTIFACTS+['Unnatural Prosody'], gt_artifacts=['Noise'],
                 validation_status='valid', gt_status='matched', handled=False, label='fake' if i < 2 else 'real',
                 prediction=B.REAL if i == 1 else B.FAKE, detection_correct=float(i == 0)) for i in range(4)]


def prior_fixture():
    return dict(tasks={t: dict(p=[.6]*16) for t in TASKS}, top5={t: list(range(5)) for t in TASKS})


def selected_fixture():
    return {a: dict(keep=.5, add=.5) for a in ('A2', 'A3', 'A4', 'A4b', 'A1-F')}


def test_full_grid_diagonal_ties_and_no_gt_eligibility():
    samples = toy_samples()
    keys = list(sample_index(samples))
    p = np.full((4, 16), .5)
    selected, grids = B.select(samples, keys, p, p)
    assert len(grids['A2']) == len(grids['A4']) == 76
    assert len(grids['A3']) == len(grids['A4b']) == 10
    assert len([r for r in grids['A2'] if r['add'] is None]) == 11
    assert all(r['keep'] is None or r['add'] is None or r['add'] >= r['keep'] for r in grids['A2'])
    assert B.rank(dict(keep=.5, add=.5, R5={'F0.5': 1, 'CHAIR': 0, 'Cover': 1})) < B.rank(
        dict(keep=.5, add=None, R5={'F0.5': 1, 'CHAIR': 0, 'Cover': 1}))
    for t in B.T:
        diag = B.policy(samples, keys, p, t, t)
        raw = B.policy(samples, keys, p, t, t, raw=True)
        assert 'Unnatural Prosody' in diag[keys[0]]
        assert diag[keys[1]] == set()
        assert bool(raw[keys[1]]) == (t <= .5)
    changed_labels = [dict(s, label='real', gt_artifacts=[]) for s in samples]
    assert B.policy(samples, keys, p, .3, .6) == B.policy(changed_labels, keys, p, .3, .6)
    assert set(selected) == {'A2', 'A3', 'A4', 'A4b', 'A1-F'}


def test_authentic_verdict_filters_stated_but_never_adds():
    samples = toy_samples()
    samples[1]['mapped_artifacts'] = ['Noise', 'Banding', 'Unnatural Prosody']
    samples[3].update(validation_status='missing-keys', mapped_artifacts=['Noise'])
    keys = list(sample_index(samples))
    p = np.full((4, 16), .9)
    p[:, IMAGE_ARTIFACTS.index('Noise')] = .1
    kept = B.policy(samples, keys, p, .4, .5)
    assert kept[keys[1]] == {'Banding', 'Unnatural Prosody'}  # delete Noise, keep out-of-16, add nothing
    assert 'Blurriness' in kept[keys[0]] and kept[keys[3]] == {'Noise'}
    # Deletion-only at H's threshold must be H itself.
    assert B.policy(samples, keys, p, .4, None) | {keys[3]: {'Noise'}} == B.historical(samples, keys, np.log(p/(1-p)))[1] | {keys[3]: {'Noise'}}


def test_zero_boundary_raw_equality_and_fixed_membership():
    samples = toy_samples()
    keys = list(sample_index(samples))
    logit = np.zeros((4, 16))
    logit[:, 0] = np.nextafter(0., 1.)
    out, raw, verdict, _, _ = B.arms(samples, keys, logit, np.array([1., -1., 0., 1.]), prior_fixture(), selected_fixture())
    assert out['A2'] == out['A3']
    assert raw['A3-ref'] == raw['A5']
    assert raw['B50-Q'][keys[0]] == {'Blurriness', 'Unnatural Prosody'}
    assert raw['B50-Q'][keys[1]] == {'Blurriness'}
    assert 'Noise' not in out['B50-Q'][keys[0]]  # exact-zero logit must be absent
    assert 'Noise' in out['A2'][keys[0]]  # grid uses >=
    assert verdict['A5'][keys[2]] == B.REAL  # strict MQT score > 0
    copies, scores = B.scored_records(samples, out['A5'], verdict['A5'])
    assert {r['key'] for r in scores} == {r['key'] for r in policy_scores(samples, out['A0'])}
    assert all('sample_path' in s and 'gt_artifacts' in s for s in copies)
    assert samples == toy_samples()


def test_historical_h_retain_and_outside_categories():
    samples = toy_samples()
    samples[-1]['validation_status'] = 'error'
    keys = list(sample_index(samples))
    logits = np.full((4, 16), -100.)
    logits[0, IMAGE_ARTIFACTS.index('Noise')] = np.log(.4/.6)
    base, h = B.historical(samples, keys, logits)
    assert base[keys[0]] == {'Noise', 'Unnatural Prosody'}
    assert h[keys[0]] == base[keys[0]]
    assert h[keys[2]] == {'Unnatural Prosody'}
    assert h[keys[-1]] == base[keys[-1]]


def test_mqt_cast_before_average_and_source_order():
    z = dict(task=np.array(TASKS[:2]), det_last=np.arange(12).reshape(2, 2, 3),
             art_last=np.full((2, 16, 3), 60000, dtype=np.float16))
    x = B.mqt_x(z)
    assert x.dtype == np.float32 and np.isfinite(x).all()
    np.testing.assert_array_equal(x[:, :3], z['det_last'][:, 1])
    np.testing.assert_array_equal(x[:, 3:6], np.full((2, 3), 60000))
    np.testing.assert_array_equal(x[:, 6:], np.eye(5)[:2])


def test_prior_fit_fake_shrinkage_task_join_and_stable_ties(tmp_path):
    rows = [image(i, task=t, label=lab) for i, (t, lab) in enumerate((t, l) for t in TASKS for l in ('fake', 'real'))]
    mp = membership_file(tmp_path, [], rows, [])
    ids = np.array([r['sample_path'] for r in rows])[::-1]
    fake = np.array([r['label'] == 'fake' for r in rows])[::-1]
    targets = np.ones((10, 16), int)
    targets[fake, 0] = 0
    with (tmp_path/'targets.npz').open('xb') as stream:
        np.savez(stream, ids=ids, targets=targets, image_label=fake.astype(int))
    prior = B.fit_prior(tmp_path/'targets.npz', mp)
    assert prior['P_cat'][0] == 1/7
    assert prior['P_cat'][1] == 6/7
    assert prior['tasks'][TASKS[0]]['p'][0] == pytest.approx((5/7)/6)
    assert prior['top5'][TASKS[0]] == [1, 2, 3, 4, 5]


def test_spec_upstream_equivalence_on_weighted_fixtures():
    proc = subprocess.run(['git', 'show', 'e9825f8c09713d856485dd6486abe9117321e2fe:rd_pengyuan/spec_metrics.py'],
                          cwd=ROOT, capture_output=True, check=True)
    upstream = {}
    exec(compile(proc.stdout.decode('utf-8'), 'upstream/spec_metrics.py', 'exec'), upstream)
    rng = np.random.default_rng(0)
    Y = rng.integers(0, 2, (24, 16))
    fake = np.arange(24) % 3 != 0
    Y[~fake] = -1
    claim = rng.integers(0, 2, (24, 16)).astype(bool)
    group = np.array([str(i//3) for i in range(24)])
    verdict = rng.integers(0, 2, 24).astype(bool)
    a = SM.spec_items(claim, Y, fake, group, verdict)
    b = upstream['spec_items'](claim, Y, fake, group, verdict)
    assert a.keys() == b.keys()
    weights = SM.group_weights(group, 20)
    for key in a:
        for x, y in zip(a[key], b[key]):
            np.testing.assert_array_equal(x, y)
    for w in [None, *weights]:
        assert SM.aggregate(a, w) == upstream['aggregate'](b, w)
    task, gen = np.array(['t']*24), np.array(['g']*24)
    cells = SM.gip_cells(Y, fake, task, gen)
    assert len(cells) == len(upstream['gip_cells'](Y, fake, task, gen))
    scores = rng.normal(size=(24, 16))
    assert SM.gip(scores, Y, cells) == upstream['gip'](scores, Y, cells)
    assert SM.spec_report(claim, scores, Y, fake, group, task, gen, verdict) == upstream['spec_report'](
        claim, scores, Y, fake, group, task, gen, verdict)


def test_no_look_compatible_lists_and_empty_undefined():
    Y = np.array([[1, 0], [-1, -1], [1, 1], [-1, -1]])
    fake = np.array([True, False, True, False])
    group = np.array(['a', 'a', 'b', 'b'])
    claim = np.tile([True, False], (4, 1))
    items = SM.spec_items(claim, Y, fake, group)
    values = SM.aggregate(items)
    assert values['grounded_cover'] == 0 and values['memorization_share'] == 1 and values['real_halluc_rate'] == 1
    empty = SM.aggregate(SM.spec_items(np.zeros_like(claim), Y, fake, group))
    assert empty['grounded_cover'] == 0 and np.isnan(empty['memorization_share']) and empty['real_halluc_rate'] == 0
    unpaired = SM.spec_items(claim, Y, fake, np.array(['a', 'x', 'b', 'y']))
    assert np.isnan(SM.aggregate(unpaired)['grounded_cover'])
    null = SM.interval(float('nan'), [float('nan')], 0)
    assert null['estimate'] is None and null['reason'] and null['ci95'] == [None, None]
    json.dumps(null, allow_nan=False)
    y = np.array([[i % 2] for i in range(10)])
    assert SM.gip(np.ones((10, 1)), y, SM.gip_cells(y, np.ones(10, bool), ['t']*10, ['g']*10)) == .5


def test_bootstrap_shared_draws_precomputed_items_and_ratio():
    assert B.contrast_wording([.01, .2]) == 'supports improvement'
    assert B.contrast_wording([-.2, -.01]) == 'supports lower F0.5'
    assert B.contrast_wording([0, .2]) == B.contrast_wording([None, None]) == 'no demonstrated difference'
    groups = ['a', 'a', 'b', 'c']
    w = SM.group_weights(groups, 40)
    np.testing.assert_array_equal(w, SM.group_weights(groups, 40))
    np.testing.assert_array_equal(w[:, 0], w[:, 1])
    item = (np.array([0, 2]), np.array([1., 0.]), np.array([2., 3.]))
    boot = SM.item_bootstrap({'m': item}, w)['m']
    manual = np.array([SM.aggregate({'m': item}, x)['m'] for x in w])
    np.testing.assert_array_equal(boot, manual)
    assert SM.interval(0, boot-boot, 2)['ci95'] == [0, 0]


def test_coverage_immutable_buckets_denominators_and_r5_precision():
    samples = toy_samples()
    samples[2]['prediction'] = B.REAL
    samples[3]['validation_status'] = 'error'
    keys = list(sample_index(samples))
    kept = {keys[0]: {'Noise', 'Banding'}, keys[1]: set(), keys[2]: {'Noise'}, keys[3]: {'Noise'}}
    verdict = {k: B.FAKE for k in keys}
    cov = B.coverage(samples, kept, verdict)
    assert cov['fake']['fake_called_images_N'] == 2 and cov['fake']['image_coverage'] == .5
    assert cov['fake']['parts']['original_manipulated_text']['item_share'] == .5
    assert cov['fake']['parts']['added_Qwen_manipulated']['R5_precision'] == 0
    assert cov['real']['parts']['Qwen_said_authentic']['items_N'] == 1
    assert cov['real']['parts']['absent_or_invalid_original']['items_N'] == 1
    assert cov['real']['parts']['Qwen_said_authentic']['R5_precision'] is None
    absent = dict(samples[0], prediction=None)
    assert B.provenance_bucket(absent, 'Noise') == 'absent_or_invalid_original'
    assert B.coverage(samples, kept, {k: B.REAL for k in keys})['fake']['image_coverage'] is None


def population(root, prefix):
    """Six images: paired real/fake, both baseline verdicts, one handled invalid."""
    maps, dets, cross, gtrows, handled = [], [], [], [], []
    rows = []
    import hashlib
    for i in range(6):
        label = 'fake' if i < 4 else 'real'
        text = B.FAKE if i in (0, 2, 3, 5) else B.REAL
        path = f'{TASKS[0]}/{prefix}{i}.png'
        r = response(sid=str(i), label=label, text=text, path=path)
        r['sample']['modality'] = 'image'
        m = mapped(r, *(['Noise'] if text == B.FAKE else []))
        if i == 3:
            m['response'] = '{"Noise": True}\n[ERROR] handled BI fixture'
            handled.append(dict(task=TASKS[0], runner_sample_id=str(i),
                response_sha256=hashlib.sha256(m['response'].encode()).hexdigest(), resolution='Acknowledged fixture'))
        write_json(root/'B/models/Qwen3-VL-8B-Instruct'/TASKS[0]/(str(i)+'.json'), r)
        write_json(root/'mapB'/(str(i)+'.json'), m)
        cross.append(dict(batch='main', task=TASKS[0], runner_sample_id=str(i), sample_path=path,
                          label=label, eval_real='1' if label == 'real' else '0'))
        gtrows.append(dict(sample_path=path, question_id=str(i), **{a: int(a == 'Noise' and label == 'fake') for a in IMAGE_ARTIFACTS}))
        rows.append(dict(sample_path=path, task=TASKS[0], label=label,
                         group_id=prefix+str(i % 2), split='val', eval_real='1' if label == 'real' else '0'))
    write_csv(root/'gt'/f'{TASKS[0]}.csv', gtrows, ['sample_path', 'question_id']+IMAGE_ARTIFACTS)
    write_csv(root/'cross.csv', cross, list(cross[0]))
    write_csv(root/'groups.csv', rows, list(rows[0]))
    write_json(root/'handled.json', handled)
    prepare_claims(root/'cross.csv', [root/'B/models/Qwen3-VL-8B-Instruct'], [root/'mapB'], root/'gt', root/'claims',
                   handled, population='val', val_csv=root/'groups.csv')
    return read_json(root/'claims/samples.json'), rows


@pytest.fixture
def export_fixture(tmp_path):
    samples, rows = population(tmp_path/'pop', 'v')
    keys = list(sample_index(samples))
    paths = dict(mapping=str(tmp_path/'pop/mapB'), handled_list=str(tmp_path/'pop/handled.json'),
                 gt_root=str(tmp_path/'pop/gt'), groups=str(tmp_path/'pop/groups.csv'))
    return samples, keys, paths


def test_all_arms_through_real_converter_official_and_a5_both_flips(tmp_path, export_fixture):
    samples, keys, paths = export_fixture
    logits = np.full((6, 16), -2.)
    logits[:, IMAGE_ARTIFACTS.index('Noise')] = 2
    mq = np.array([-1., 1., -1., 1., 0., -1.])
    output, raw, vd, _, _ = B.arms(samples, keys, logits, mq, prior_fixture(), selected_fixture())
    # A5 flips fake->real, real->fake; image 1 has a verdict-only change with an empty raw list.
    logits[1] = -2
    output, raw, vd, _, _ = B.arms(samples, keys, logits, mq, prior_fixture(), selected_fixture())
    assert output['A5'][keys[1]] == output['A0'][keys[1]] == set()
    assert vd['A5'][keys[1]] != vd['A0'][keys[1]]
    for name in output:
        numbers = B.export_score(name, samples, output[name], vd[name], paths, tmp_path/'exports', 'rule')
        assert set(numbers) == set(B.METRICS)
    converted = list((tmp_path/'exports/A5/official/converted/main').rglob('*.csv'))
    assert converted
    assert samples == read_json(tmp_path/'pop/claims/samples.json')


@pytest.mark.parametrize('failure', ['R5', 'official'])
def test_reproduction_failure_precedes_receipt_and_any_new_arm(tmp_path, export_fixture, monkeypatch, failure):
    samples, keys, paths = export_fixture
    logits = np.full((6, 16), -1.)
    base, h = B.historical(samples, keys, logits)
    hb = B.mean_metrics(policy_scores(samples, base))
    hh = B.mean_metrics(policy_scores(samples, h))
    calls = []
    def fake_export(name, *args):
        calls.append(name)
        return dict(Cover=0., CHAIR=1., Hal=1., **{'F0.5': 0.})
    monkeypatch.setattr(B, 'export_score', fake_export)
    monkeypatch.setattr(B, 'official_numbers', lambda p: dict(Cover=99., CHAIR=1., Hal=1., **{'F0.5': 0.}))
    write_json(tmp_path/'hreport.json', dict(baseline_R5=dict(hb, Cover=99) if failure == 'R5' else hb, H_R5=hh))
    receipt = tmp_path/'freeze/val_started.json'
    with pytest.raises(ValueError, match='A0 historical OUTPUT '+failure+' reproduction mismatch'):
        B.evaluate_stage(samples, {k: str(i//2) for i, k in enumerate(keys)}, keys, logits,
                         lambda: pytest.fail('MQT scores computed before reproduction'),
                         prior_fixture(), selected_fixture(), paths, tmp_path/'bad', 'rule', n=5,
                         reproduction=dict(h_report=str(tmp_path/'hreport.json'), A0='unused', A1='unused'),
                         receipt=receipt, split='val')
    assert calls == ['A0', 'A1'] and not receipt.exists()
    B.save(receipt, dict(attempt=1))
    with pytest.raises(FileExistsError):
        B.save(receipt, dict(attempt=2))


def test_dev_shared_stage_full_reports_exports_and_summary(tmp_path, export_fixture):
    samples, keys, paths = export_fixture
    groups = {k: str(i % 2) for i, k in enumerate(keys)}
    logits = np.full((6, 16), -1.)
    logits[:, 2] = 1.
    report = B.evaluate_stage(samples, groups, keys, logits, np.arange(6)-3,
                              prior_fixture(), selected_fixture(), paths, tmp_path/'dry', 'rule', n=8)
    assert len(report['output']) == 11
    assert report['contrasts']['C2']['F0.5']['ci95'] == [0, 0]
    assert report['A5_compare']['population_asserted']
    assert report['Qwen_verdict_ceiling']['E1_N'] == 2
    for f in ('report.json', 'summary.md', 'per_image.json', 'reproduction.json'):
        assert (tmp_path/'dry'/f).exists()
    per = read_json(tmp_path/'dry/per_image.json')
    assert len(per) == 11*6 and len(per[0]['ICB_probabilities']) == 16
    assert b'\r\n' not in (tmp_path/'dry/summary.md').read_bytes()
    assert 'Official F0.5' in (tmp_path/'dry/summary.md').read_text()
    json.dumps(report, allow_nan=False)


def test_cli_fit_train_freeze_val_provenance_and_repeat(tmp_path, monkeypatch):
    # Full orchestration, real FIT loading/fitting, DEV and val official exports.
    fitrows = [image(100+i, task=TASKS[i % 5], label='real' if i >= 10 else 'fake') for i in range(15)]
    samples, dev = population(tmp_path/'dev', 'd')
    vsamples, va = population(tmp_path/'val', 'v')
    mp = membership_file(tmp_path, dev, fitrows, va)
    for name, split, rows in [('FIT', 'FIT', fitrows), ('DEV_features', 'DEV', dev), ('VA', 'val', va)]:
        features(tmp_path/name, mp, split, rows)
    for t in TASKS:
        rows = [dict(sample_path=r['sample_path'], question_id=str(i), **{a: (i+j) % 2 for j, a in enumerate(IMAGE_ARTIFACTS)})
                for i, r in enumerate(fitrows) if r['task'] == t and r['label'] == 'fake']
        write_csv(tmp_path/'fitgt'/(t+'.csv'), rows, ['sample_path', 'question_id']+IMAGE_ARTIFACTS)
    fit_icb(mp, tmp_path/'FIT', tmp_path/'fitgt', tmp_path/'heads')
    B.fit_mqt(SimpleNamespace(output=tmp_path/'mqt', features=tmp_path/'FIT', membership=mp))
    model = B.load_mqt(tmp_path/'mqt', mp, dict(revision='synthetic'))
    assert model[0].n_samples_seen_ == 15 and model[1].C == .1 and model[1].max_iter == 5000
    with pytest.raises(ValueError, match='membership/split'):
        B.fit_mqt(SimpleNamespace(output=tmp_path/'wrong', features=tmp_path/'DEV_features', membership=mp))
    # Signed H fixture with actual hashes; only H historical val numbers are synthetic here.
    hf = signed(dict(schema='H-frozen-r2', threshold=.4, membership_sha256=sha256(mp), bindings={}, code={}))
    write_json(tmp_path/'h.json', hf)
    # Produce the H/A0 reference files using the actual val input lists and official path.
    paths = dict(membership=str(mp), heads=str(tmp_path/'heads'), mqt=str(tmp_path/'mqt'),
                 features=str(tmp_path/'VA'), samples=str(tmp_path/'val/claims/samples.json'),
                 groups=str(tmp_path/'val/groups.csv'), mapping=str(tmp_path/'val/mapB'),
                 handled_list=str(tmp_path/'val/handled.json'), gt_root=str(tmp_path/'val/gt'))
    ss, gg, kk, ll, mm = B.load_population(paths, 'val')
    base, hh = B.historical(ss, kk, ll)
    for name, kept in [('A0', base), ('A1', hh)]:
        B.export_score(name, ss, kept, {k: s['prediction'] for k, s in zip(kk, ss)}, paths, tmp_path/'historic', 'h')
    write_json(tmp_path/'hreport.json', dict(baseline_R5=B.mean_metrics(policy_scores(ss, base)), H_R5=B.mean_metrics(policy_scores(ss, hh))))
    args = dict(paths, output=str(tmp_path/'train'), bootstrap=2000,
                h_rule=str(tmp_path/'h.json'), h_report=str(tmp_path/'hreport.json'),
                a0_official=str(tmp_path/'historic/A0/official/official.csv'),
                a1_official=str(tmp_path/'historic/A1/official/official.csv'))
    args.update(features=str(tmp_path/'DEV_features'), samples=str(tmp_path/'dev/claims/samples.json'),
                groups=str(tmp_path/'dev/groups.csv'), mapping=str(tmp_path/'dev/mapB'),
                handled_list=str(tmp_path/'dev/handled.json'), gt_root=str(tmp_path/'dev/gt'))
    B.train(SimpleNamespace(**args))
    assert read_json(tmp_path/'train/report.json')['dry_run_completed']
    B.freeze(SimpleNamespace(training=tmp_path/'train', output=tmp_path/'freeze', **{k: paths[k]
        for k in ('features', 'samples', 'groups', 'mapping', 'handled_list', 'gt_root')}))
    report = B.val(SimpleNamespace(rule=tmp_path/'freeze/frozen.json', output=tmp_path/'result'))
    assert report['split'] == 'val' and (tmp_path/'freeze/val_started.json').is_file()
    with pytest.raises(FileExistsError, match='receipt'):
        B.val(SimpleNamespace(rule=tmp_path/'freeze/frozen.json', output=tmp_path/'second'))
    assert not (tmp_path/'second').exists()
    # Both directory additions and edits are bound.
    snapshot = B.tree_bindings(mapping=tmp_path/'val/mapB')
    write_json(tmp_path/'val/mapB/new.json', dict(new=True))
    with pytest.raises(ValueError, match='tree changed'):
        B.verify_tree(snapshot, mapping=tmp_path/'val/mapB')
