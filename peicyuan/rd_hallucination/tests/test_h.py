"""CPU-only fake models/features for the frozen H r0+r1+r2+r3 contracts."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from rd_hallucination.common import write_csv, write_json
from rd_hallucination.h_extract import (TASKS, IMAGE_ARTIFACTS, SCHEMA, Extractor,
    token_ids, save_chunk, validate_arrays, build_membership, checked,
    signed, fallback_membership, load_features, extract_one, extract)
from rd_hallucination.h_icb import (fit_heads, verbal_features, predict, prior_table,
    prior_scores, crossfit_priors, load_heads, fit)
from rd_hallucination.h_analyze import (effective_auc, auc_report, failures, retain,
    matched, permutation_reference, gate, join_scores, freeze, authorize_val, code_bindings,
    bindings, train, val)
from rd_hallucination.m3_common import sha256, read_json, sample_index
from rd_hallucination.p0 import digest


def image(i, split='train', task=None, label='fake', group=None):
    task = task or TASKS[i % 5]
    return dict(sample_path=f'{task}/{i}.png', task=task, label=label, group_id=group or f'{split}-g{i}',
                split=split, eval_real='1' if label == 'real' else '0')


def membership_file(tmp_path, dev, fit_rows, val_rows, excluded=()):
    sets = dict(DEV=dev, FIT=fit_rows, val=val_rows, excluded=list(excluded))
    m = signed(dict(schema='H-membership-r2', sets=sets, counts={}, ids={k: [r['sample_path'] for r in v] for k, v in sets.items()},
        groups={k: sorted({r['group_id'] for r in v}) for k, v in sets.items()}, fallback=False))
    path = tmp_path/'membership.json'
    write_json(path, m)
    return path


def arrays(rows, d=4):
    rng = np.random.default_rng(0)
    n = len(rows)
    y = np.array([r['label'] == 'fake' for r in rows], dtype=np.int8)
    targets = np.array([[(i+j) % 2 for j in range(16)] for i in range(n)])
    targets[y == 0] = 0
    art = np.zeros((n, 16, d), dtype=np.float16)
    art[..., 0] = targets*2-1
    art[..., 1:] = rng.normal(0, .01, (n, 16, d-1))
    det = np.broadcast_to((y*2-1)[:, None, None], (n, 2, d)).astype(np.float16).copy()
    return dict(ids=np.array([r['sample_path'] for r in rows]), group=np.array([r['group_id'] for r in rows]),
        task=np.array([r['task'] for r in rows]), label=y, layers=np.array([24, 30]), artifacts=np.array(IMAGE_ARTIFACTS),
        det_last=det, art_last=art, det_lp=np.zeros((n, 2), dtype=np.float32),
        art_lp=np.stack([targets*.4-.5, np.full((n, 16), -.6)], axis=-1).astype(np.float32), n_img=np.ones(n, dtype=np.int64)*100), targets


def features(root, membership, split, rows):
    z, y = arrays(rows)
    root.mkdir()
    config = dict(membership_sha256=sha256(membership), split=split, revision=dict(revision='synthetic'))
    write_json(root/'config.json', config)
    with (root/'chunk.npz').open('xb') as f:
        np.savez(f, **z)
    write_json(root/'inventory.json', signed(dict(schema=SCHEMA, config_sha256=sha256(root/'config.json'),
        chunks=[dict(file='chunk.npz', sha256=sha256(root/'chunk.npz'))],
        images=[dict(id=r['sample_path'], status='ok') for r in rows], failures_N=0)))
    return z, y


class Tokenizer:
    def encode(self, s, add_special_tokens=False):
        assert add_special_tokens is False
        return {'yes': [1, 9], 'Yes': [1], 'no': [2], 'No': [3, 8],
                ' Authentic': [4, 8], ' Manipulated': [5]}[s]


def test_token_rule_keeps_first_ids_and_duplicates():
    assert token_ids(Tokenizer()) == dict(yes=[1, 1], no=[2, 3], auth=[4], manip=[5])


@pytest.mark.parametrize('n,prefixes', [(0, []), (2, ['', '']), (1, []), (1, ['', ''])])
def test_forward_rejects_non_singleton(n, prefixes):
    with pytest.raises(ValueError, match='batch 1 without padding'):
        Extractor.__new__(Extractor).run([[]]*n, prefixes)


def test_forward_processor_never_pads(monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, 'qwen_vl_utils', SimpleNamespace(process_vision_info=lambda m: ([object()], None)))
    class Encoding(dict):
        def to(self, device):
            assert device == 'cpu'
            return self
    class Processor:
        def apply_chat_template(self, msg, **kwargs):
            return 'prompt'
        def __call__(self, **kwargs):
            assert kwargs['padding'] is False
            assert kwargs['text'] == ['promptLikely'] and len(kwargs['images']) == 1
            return Encoding(input_ids=torch.tensor([[7, 1]]))
    ex = Extractor.__new__(Extractor)
    ex.proc, ex.dev, ex.layers, ex.image_token_id = Processor(), 'cpu', [24, 30], 7
    def model(**kwargs):
        ex.buf = {li: torch.ones(1, 4) for li in ex.layers}
        return SimpleNamespace(logits=torch.zeros(1, 1, 8))
    ex.model = model
    lp, last, n_img, check = ex.run([[]], ['Likely'])
    assert lp.shape == (1, 8) and last.shape == (1, 2, 4)
    assert list(n_img) == [1] and check is None


def test_hook_tensor_and_tuple_matches_hidden_index():
    model = SimpleNamespace(config=SimpleNamespace(image_token_id=7), model=SimpleNamespace(language_model=SimpleNamespace(
        layers=[torch.nn.Identity() for _ in range(32)])))
    ex = Extractor(None, device='cpu', model=model, processor=SimpleNamespace(tokenizer=Tokenizer()))
    assert model.model.language_model.layers[23]._forward_hooks
    assert model.model.language_model.layers[29]._forward_hooks
    assert not model.model.language_model.layers[24]._forward_hooks
    state = torch.arange(24).reshape(2, 3, 4).float()
    model.model.language_model.layers[23](state)
    ex._hook(30)(None, None, (state, 'ignored'))
    assert torch.equal(ex.buf[24], state[:, -1]) and torch.equal(ex.buf[30], state[:, -1])


@pytest.mark.parametrize('n_img', [100, 2000, 12600])
def test_extract_semantics_unbatched_and_schema(tmp_path, n_img):
    class Fake:
        tid = token_ids(Tokenizer())
        calls = []
        def run(self, msgs, prefixes):
            self.calls.append((msgs, prefixes))
            n = len(msgs)
            return torch.log_softmax(torch.arange(8).float(), 0).repeat(n, 1), np.ones((n, 2, 4)), np.array([n_img]*n), None
    ex = Fake()
    r = image(0)
    result = extract_one(ex, r, tmp_path)
    assert ex.calls[0][1] == ['Likely']
    assert [len(c[0]) for c in ex.calls] == [1]*17
    assert [c[1] for c in ex.calls[1:]] == [['']]*16
    assert 'Is there Blurriness in the image?' in ex.calls[1][0][0][-1]['content'][1]['text']
    assert result['art_lp'][0, 0] == pytest.approx(torch.log_softmax(torch.arange(8).float(), 0)[1].item()+np.log(2))
    assert save_chunk(tmp_path/'chunk.npz', [r], {r['sample_path']: result})
    with np.load(tmp_path/'chunk.npz', allow_pickle=False) as z:
        validate_arrays(z)
        assert z['art_last'].shape == (1, 16, 4) and z['det_last'].shape == (1, 2, 4)
        assert z['art_last'].dtype == np.float16


def test_membership_314_excluded_without_GT(tmp_path):
    dev = [image(i) for i in range(200)]
    # Exactly 177 groups among 200 selected images.
    for i in range(177, 200):
        dev[i]['group_id'] = dev[i-177]['group_id']
    excluded = [image(1000+i, group=dev[i % 177]['group_id']) for i in range(314)]
    fit_rows = [image(2000+i) for i in range(993)]
    val_rows = [image(4000+i, 'val') for i in range(201)]
    for name, rows in [('train', dev+excluded+fit_rows), ('val', val_rows), ('selection', dev)]:
        write_csv(tmp_path/(name+'.csv'), rows, list(rows[0]))
    write_json(tmp_path/'audit.json', dict(group_overlap=dict(val=0, test_id=0, test_ood=0)))
    m = build_membership(tmp_path/'train.csv', tmp_path/'val.csv', tmp_path/'selection.csv', tmp_path/'audit.json', tmp_path/'out')
    assert len(m['ids']['excluded']) == 314 and not m['GT_read']
    assert len(m['ids']['FIT']) == 993
    assert not set(m['groups']['FIT']) & set(m['groups']['DEV'])
    all_ids = sum((m['ids'][k] for k in m['ids']), [])
    assert len(all_ids) == len(set(all_ids))
    assert checked(tmp_path/'out/membership.json')['sha256'] == m['sha256']
    with pytest.raises(FileExistsError):
        build_membership(tmp_path/'train.csv', tmp_path/'val.csv', tmp_path/'selection.csv', tmp_path/'audit.json', tmp_path/'out')


def test_fallback_whole_group_hash_order(tmp_path):
    fit_rows = [image(1000+i, group=f'fit-{i//13}', label='fake' if i % 2 else 'real') for i in range(993)]
    mpath = membership_file(tmp_path, [image(0)], fit_rows, [image(4000, 'val')])
    spath = tmp_path/'smoke.json'
    write_json(spath, signed(dict(schema='H-smoke-r2', passed=True, membership_sha256=sha256(mpath), projected_seconds_1394=10801)))
    fallback_membership(mpath, spath, tmp_path/'fallback')
    m = checked(tmp_path/'fallback/membership.json')
    assert 700 <= len(m['ids']['FIT']) < 713 and m['fallback']
    for g in m['groups']['FIT']:
        assert sum(r['group_id'] == g for r in m['sets']['FIT']) == sum(r['group_id'] == g for r in fit_rows)


def test_fit_only_and_reals_zero():
    rows = [image(i, label='real' if i % 3 == 0 else 'fake') for i in range(15)]
    z, targets = arrays(rows)
    targets[z['label'] == 0] = 1  # adversarial annotations on reals must be discarded
    heads, y = fit_heads(z, targets)
    assert (y[z['label'] == 0] == 0).all()
    assert heads['icb'][0].n_samples_seen_ == len(rows)*16
    assert heads['verbal'][0].n_samples_seen_ == len(rows)*16
    assert heads['detection24'][0].n_samples_seen_ == len(rows)
    assert verbal_features(z).shape == (len(rows)*16, 22)
    assert heads['icb'][1].C == .1 and heads['icb'][1].max_iter == 5000
    out = predict(heads, z)
    assert out['H'].shape == (15, 16)
    targets[:, 0] = 0
    with pytest.raises(ValueError, match='positive per artifact'):
        fit_heads(z, targets)


def claim(i, artifact='Noise', task=TASKS[0], supported=False, path=None, status='ok'):
    return dict(id=str(i), key=('main', task, str(i)), artifact=artifact, task=task, supported=supported,
        scoring=True, primary=True, label='fake', sample_path=path or f'{task}/{i}.png', status=status,
        H=float(i), rung2=float(i)*.2, V=float(i)*.3, q_orig=.3, P_cat=.5, P_cat_task=.6)


def test_shrinkage_unseen_and_training_fold_global():
    rows = [claim(0, supported=True), claim(1), claim(2, artifact='Blurriness', supported=True)]
    t = prior_table(rows)
    assert prior_scores(t, 'Noise', TASKS[0]) == pytest.approx((.5, (1+5*.5)/7))
    assert prior_scores(t, 'Noise', TASKS[1]) == (.5, .5)
    assert prior_scores(t, 'Banding', TASKS[1]) == pytest.approx((2/3, 2/3))


def test_priors_heldout_labels_never_enter_even_global():
    images = [image(i, group=f'g{i//2}') for i in range(50)]
    rows = [claim(i, task=r['task'], path=r['sample_path'], artifact='unique' if i == 0 else 'Noise', supported=i % 3 == 0)
            for i, r in enumerate(images)]
    p = crossfit_priors(images, rows)
    fold = p['folds'][images[0]['sample_path']]
    held = {r['sample_path'] for r in images if p['folds'][r['sample_path']] == fold}
    changed = [dict(r, supported=not r['supported']) if r['sample_path'] in held else r for r in rows]
    p2 = crossfit_priors(images, changed)
    assert p['tables'][str(fold)] == p2['tables'][str(fold)]
    assert all(p['scores'][r['id']] == p2['scores'][r['id']] for r in rows if r['sample_path'] in held)
    assert p['scores']['0'][0] == p['tables'][str(fold)]['global_precision']
    for g in {r['group_id'] for r in images}:
        assert len({p['folds'][r['sample_path']] for r in images if r['group_id'] == g}) == 1


def test_populations_identical_missing_effective_and_null():
    rows = [claim(i, supported=i % 2 == 0) for i in range(8)]
    rows[0].update(status='out_of_16', H=None, V=None, rung2=None)
    rows[1].update(status='extraction_failed', H=None, V=None, rung2=None)
    groups = {r['key']: str(i) for i, r in enumerate(rows)}
    report = auc_report(rows, groups, n=10)
    assert report['full']['N'] == 8 and report['scorable_only']['N'] == 6
    for field in ('q_orig', 'P_cat', 'P_cat_task'):
        assert report['comparisons'][field]['ids'] == [r['id'] for r in rows]
    for field in ('rung2', 'V'):
        assert report['comparisons'][field]['ids'] == [r['id'] for r in rows[2:]]
    assert effective_auc([dict(rows[0], supported=True), dict(rows[2], supported=False, H=1e300)]) == 1
    assert 'Infinity' not in json.dumps(rows, allow_nan=False)
    assert failures(rows)['out_of_16_N'] == 1 and failures(rows)['invalid_rate'] == 1/7
    assert failures(rows)['operational_stop']


def test_category_mapping_full_taxonomy_and_invalid(tmp_path):
    image_row = image(0)
    mpath = membership_file(tmp_path, [image_row], [], [])
    arts = ['Noise', 'Unnatural Gaze or Blinking', 'Unnatural Body or Head Movement', 'Unnatural Prosody', 'Audio-Visual Desynchronization']
    sample = dict(image_row, runner_sample_id='0', batch='main', modality='image', mapped_artifacts=arts,
        gt_artifacts=['Noise'], validation_status='valid', gt_status='matched')
    manifest = [dict(id=str(i), sample_key=['main', image_row['task'], '0'], artifact=a, sample_path=image_row['sample_path'],
        modality='image', primary=True) for i, a in enumerate(arts)]
    write_json(tmp_path/'manifest.json', manifest)
    z, y = arrays([image_row])
    pred = {k: np.zeros((1, 16)) for k in ('H', 'V', 'rung2')}
    result = join_scores(tmp_path/'manifest.json', [sample], mpath, 'DEV', z, pred, None)
    assert [r['status'] for r in result] == ['ok']+['out_of_16']*4
    result = join_scores(tmp_path/'manifest.json', [sample], mpath, 'DEV', {}, {}, None)
    assert result[0]['H'] is None and result[0]['status'] == 'extraction_failed'


def test_matched_prior_random_shared_forced_counts():
    rows = [claim(i, artifact=a) for i, a in enumerate(['Noise', 'Banding', 'Blurriness', 'Unnatural Prosody'])]
    key = rows[0]['key']
    for r in rows:
        r['key'] = key
    rows[-1].update(status='out_of_16', H=None)
    rows[0].update(H=-9, P_cat_task=.9)
    rows[1].update(H=-8, P_cat_task=.8)
    rows[2].update(H=9, P_cat_task=.7)
    sample = dict(batch='main', task=key[1], runner_sample_id=key[2], sample_path='x.png',
        mapped_artifacts=[r['artifact'] for r in rows], validation_status='valid')
    target = retain([sample], rows, .5)
    assert target[key] == {'Blurriness', 'Unnatural Prosody'}
    prior = matched([sample], rows, target)
    assert prior[key] == {'Noise', 'Unnatural Prosody'}
    for seed in range(100):
        random = matched([sample], rows, target, seed)
        assert len(random[key]) == 2 and 'Unnatural Prosody' in random[key]
    rows[0]['P_cat_task'] = rows[1]['P_cat_task']
    assert matched([sample], rows, target)[key] == {'Banding', 'Unnatural Prosody'}


def test_permutation_feasibility_and_missing_fixed():
    rows = [claim(i, supported=i % 2 == 0, artifact='Noise' if i < 4 else 'Banding') for i in range(8)]
    groups = {r['key']: 'same' if i >= 4 else str(i//2) for i, r in enumerate(rows)}
    rows.append(dict(claim(9), H=None, status='extraction_failed'))
    groups[rows[-1]['key']] = 'missing'
    ref = permutation_reference(rows, groups)
    assert ref['N'] == 5 and ref['excluded_claims_N'] == 4
    assert len(ref['distribution']) == 200 and ref['observed'] == effective_auc(rows[:4]+rows[-1:])
    assert 'Banding|'+TASKS[0] in ref['excluded_cells']
    rows[0]['H'] = 5
    assert permutation_reference(rows, groups)['ids'] == ref['ids']


def passing_gate():
    aurocs = dict(full=dict(AUROC=dict(estimate=.7)), comparisons={k: dict(paired_difference=dict(estimate=.1))
        for k in ('q_orig', 'rung2', 'V', 'P_cat', 'P_cat_task')})
    selected = dict(feasible=True, CHAIR=.1, deleted_N=1)
    return [aurocs, selected, dict(CHAIR=.3), dict(CHAIR=.4), .3, .2]


@pytest.mark.parametrize('condition', ['pass', 'auc', 'q_orig', 'rung2', 'V', 'P_cat', 'P_cat_task',
    'none', 'infeasible', 'zero', 'baseline', 'q_policy', 'random', 'prior', 'operational'])
def test_all_gate_conditions(condition):
    args = passing_gate()
    if condition == 'auc':
        args[0]['full']['AUROC']['estimate'] = .649
    elif condition in args[0]['comparisons']:
        args[0]['comparisons'][condition]['paired_difference']['estimate'] = 0
    elif condition == 'none':
        args[1] = None
    elif condition == 'infeasible':
        args[1]['feasible'] = False
    elif condition == 'zero':
        args[1]['deleted_N'] = 0
    elif condition == 'baseline':
        args[3]['CHAIR'] = .1
    elif condition == 'q_policy':
        args[2]['CHAIR'] = .1
    elif condition == 'random':
        args[4] = .1
    elif condition == 'prior':
        args[5] = .1
    verdict = gate(*args, operational_stop=condition == 'operational')
    assert verdict['passed'] == (condition == 'pass')


def test_feature_inventory_tampering_and_fit_membership(tmp_path):
    rows = [image(i, label='real' if i % 3 == 0 else 'fake') for i in range(15)]
    membership = membership_file(tmp_path, [image(100)], rows, [image(200, 'val')])
    features(tmp_path/'FIT', membership, 'FIT', rows)
    z, _, _ = load_features(tmp_path/'FIT', membership, 'FIT')
    assert len(z['ids']) == 15
    with pytest.raises(ValueError, match='membership/split'):
        load_features(tmp_path/'FIT', membership, 'DEV')
    (tmp_path/'FIT/chunk.npz').write_bytes(b'changed')
    with pytest.raises(ValueError, match='chunk changed'):
        load_features(tmp_path/'FIT', membership, 'FIT')


def fitted_fixture(tmp_path):
    fit_rows = [image(1000+i, label='real' if i % 3 == 0 else 'fake') for i in range(15)]
    dev = [image(i, label='fake') for i in range(50)]
    va = [image(2000+i, 'val') for i in range(10)]
    membership = membership_file(tmp_path, dev, fit_rows, va)
    features(tmp_path/'FIT', membership, 'FIT', fit_rows)
    features(tmp_path/'DEV', membership, 'DEV', dev)
    features(tmp_path/'valfeatures', membership, 'val', va)
    gt = tmp_path/'gt'
    for task in TASKS:
        rows = []
        for i, r in enumerate(fit_rows):
            if r['task'] == task and r['label'] == 'fake':
                rows.append(dict(sample_path=r['sample_path'], question_id=str(i), **{a: (i+j) % 2 for j, a in enumerate(IMAGE_ARTIFACTS)}))
        write_csv(gt/(task+'.csv'), rows, ['sample_path', 'question_id']+IMAGE_ARTIFACTS)
    fit(membership, tmp_path/'FIT', gt, tmp_path/'heads')
    return membership, dev, va


def test_fit_artifacts_freeze_and_val_provenance(tmp_path):
    membership, dev, va = fitted_fixture(tmp_path)
    heads, manifest = load_heads(tmp_path/'heads', membership)
    assert len(manifest['fit_ids']) == 15 and not set(manifest['fit_ids']) & {r['sample_path'] for r in dev}
    training = tmp_path/'training'
    priors = signed(dict(schema='H-priors-r2', folds={r['sample_path']: i % 5 for i, r in enumerate(dev)},
        tables={}, scores={}, val_table=prior_table([claim(1), claim(2, supported=True)])))
    write_json(training/'priors.json', priors)
    paths = dict(membership=membership, artifacts=tmp_path/'heads/artifacts.json', heads=tmp_path/'heads/heads.pkl',
        priors=training/'priors.json')
    report = dict(schema='H-train-r2', operational_stop=False, bindings=bindings(paths), code=code_bindings(),
        selected=dict(policy=dict(tau=.3)), gate=dict(passed=False))
    write_json(training/'report.json', report)
    frozen = freeze(training, membership, tmp_path/'heads', tmp_path/'freeze')
    rule = tmp_path/'freeze/frozen.json'
    assert authorize_val(rule, membership, tmp_path/'heads')['sha256'] == frozen['sha256']
    changed = read_json(rule)
    changed['threshold'] = .5
    write_json(tmp_path/'bad.json', changed)
    with pytest.raises(ValueError, match='signature'):
        authorize_val(tmp_path/'bad.json', membership, tmp_path/'heads')
    (training/'priors.json').write_text('{}')
    with pytest.raises(ValueError, match='Provenance mismatch'):
        authorize_val(rule, membership, tmp_path/'heads')


def test_failed_gate_val_only_auroc_and_once(tmp_path):
    membership, dev, va = fitted_fixture(tmp_path)
    priors = signed(dict(schema='H-priors-r2', folds={}, tables={}, scores={},
        val_table=prior_table([claim(1), claim(2, supported=True)])))
    training = tmp_path/'training'
    write_json(training/'priors.json', priors)
    write_json(training/'report.json', dict(schema='H-train-r2', operational_stop=False,
        bindings=bindings(dict(membership=membership, artifacts=tmp_path/'heads/artifacts.json', priors=training/'priors.json')),
        code=code_bindings(), selected=None, gate=dict(passed=False)))
    freeze(training, membership, tmp_path/'heads', tmp_path/'freeze')
    samples, items = [], []
    for i, r in enumerate(va):
        samples.append(dict(r, batch='main', runner_sample_id=str(i), mapped_artifacts=['Noise'], gt_artifacts=['Noise'] if i % 2 else ['Banding'],
            evaluation_artifacts=IMAGE_ARTIFACTS, gt_status='matched', validation_status='valid', modality='image',
            prediction='Likely Manipulated', detection_correct=True))
        items.append(dict(id=str(i), sample_key=['main', r['task'], str(i)], artifact='Noise', sample_path=r['sample_path'], modality='image', primary=True))
    write_json(tmp_path/'samples.json', samples)
    write_json(tmp_path/'manifest.json', items)
    write_csv(tmp_path/'val.csv', va, list(va[0]))
    a = SimpleNamespace(output=tmp_path/'valout', rule=tmp_path/'freeze/frozen.json', membership=membership,
        heads=tmp_path/'heads', features=tmp_path/'valfeatures', samples=tmp_path/'samples.json', manifest=tmp_path/'manifest.json',
        groups=tmp_path/'val.csv', bootstrap=5)
    report = val(a)
    assert report['AUROCs']['full']['N'] == 10
    assert 'standalone' in report['verdict'] and 'E2' not in report and not (tmp_path/'valout/applied').exists()
    a.output = tmp_path/'secondval'
    with pytest.raises(FileExistsError):
        val(a)


def test_end_to_end_dev_train_and_freeze(tmp_path):
    from rd_hallucination.verify import tf_prompt, system_hint
    membership, dev, va = fitted_fixture(tmp_path)
    samples, items = [], []
    orig = tmp_path/'orig'
    for i, r in enumerate(dev):
        arts = ['Noise', 'Banding']
        sample = dict(r, runner_sample_id=str(i), batch='main', mapped_artifacts=arts,
            gt_artifacts=['Noise'] if i % 2 else ['Banding'], evaluation_artifacts=IMAGE_ARTIFACTS,
            gt_status='matched', validation_status='valid', modality='image', prediction='Likely Manipulated',
            detection_correct=True)
        samples.append(sample)
        for j, a in enumerate(arts):
            item = dict(id=f'{i}-{j}', sample_key=['main', r['task'], str(i)], artifact=a,
                sample_path=r['sample_path'], modality='image', primary=True)
            items.append(item)
            write_json(orig/f'records/{i}-{j}.json', dict(item=item, q=(i % 7)/7, prompt=tf_prompt('image', a), system_hint=system_hint()))
    write_json(tmp_path/'samples.json', samples)
    write_json(tmp_path/'manifest.json', items)
    write_csv(tmp_path/'train.csv', dev, list(dev[0]))
    config = dict(manifest_sha256=digest(items))
    write_json(orig/'config.json', config)
    write_json(tmp_path/'m3.json', dict(schema='M3-frozen-r2', category_precision={}, training=dict(
        manifest_sha256=digest(items), samples_sha256=sha256(tmp_path/'samples.json'),
        groups_sha256=sha256(tmp_path/'train.csv'), runs=dict(orig=config))))
    a = SimpleNamespace(output=tmp_path/'training', membership=membership, heads=tmp_path/'heads',
        features=tmp_path/'DEV', samples=tmp_path/'samples.json', manifest=tmp_path/'manifest.json',
        groups=tmp_path/'train.csv', orig=orig, m3_rule=tmp_path/'m3.json', bootstrap=5)
    report = train(a)
    assert report['AUROCs']['full']['N'] == 100 and report['port_sanity']['detection']['24']['accuracy'] == 1
    assert len(report['random_matched']['seeds']) == 100
    frozen = freeze(tmp_path/'training', membership, tmp_path/'heads', tmp_path/'freeze')
    assert frozen['fold_assignments'] == checked(tmp_path/'training/priors.json')['folds']
    assert frozen['prior_tables']['val_table']['claims_N'] == 100


def test_resume_preserves_failed_attempts_and_orphans(tmp_path, monkeypatch):
    import rd_hallucination.h_extract as hx
    rows = [image(0), image(1)]
    m = membership_file(tmp_path, rows, [], [])
    for r in rows:
        path = tmp_path/'media'/r['sample_path']
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'fake image')
    monkeypatch.setattr(hx, 'model_snapshot', lambda cache: (Path('.'), dict(revision='synthetic')))
    calls = []
    def fake(ex, row, media):
        calls.append(row['sample_path'])
        if row == rows[1]:
            raise RuntimeError('fake failure')
        z, _ = arrays([row])
        return {k: z[k][0] for k in ('det_last', 'art_last', 'det_lp', 'art_lp', 'n_img')}
    monkeypatch.setattr(hx, 'extract_one', fake)
    extract(m, 'DEV', tmp_path/'media', None, tmp_path/'run', chunk_size=1, factory=lambda c: object())
    z, inv, _ = load_features(tmp_path/'run', m, 'DEV')
    assert len(z['ids']) == 1 and inv['failures_N'] == 1
    extract(m, 'DEV', tmp_path/'media', None, tmp_path/'run', resume=True, chunk_size=1, factory=lambda c: object())
    assert len(calls) == 2  # saved failure is not retried
    with pytest.raises(ValueError, match='Resume config'):
        extract(m, 'DEV', tmp_path/'media', None, tmp_path/'run', resume=True, chunk_size=2)
    config_path = tmp_path/'run/config.json'
    config = read_json(config_path)
    assert config['batch'] == 1
    config['batch'] = 6
    config_path.write_text(json.dumps(config), encoding='utf-8')
    with pytest.raises(ValueError, match='Resume config'):
        extract(m, 'DEV', tmp_path/'media', None, tmp_path/'run', resume=True, chunk_size=1)


def test_npz_nonfinite_rejected():
    z, _ = arrays([image(0)])
    z['art_last'][0, 0, 0] = np.inf
    with pytest.raises(ValueError, match='Invalid npz'):
        validate_arrays(z)


def test_interrupted_chunk_resume_keeps_orphan(tmp_path, monkeypatch):
    import rd_hallucination.h_extract as hx
    rows = [image(0), image(1)]
    m = membership_file(tmp_path, rows, [], [])
    for r in rows:
        path = tmp_path/'media'/r['sample_path']
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'fake image')
    monkeypatch.setattr(hx, 'model_snapshot', lambda cache: (Path('.'), dict(revision='synthetic')))
    interrupted = [False]
    def fake(ex, row, media):
        if row == rows[1] and not interrupted[0]:
            interrupted[0] = True
            raise KeyboardInterrupt()
        z, _ = arrays([row])
        return {k: z[k][0] for k in ('det_last', 'art_last', 'det_lp', 'art_lp', 'n_img')}
    monkeypatch.setattr(hx, 'extract_one', fake)
    with pytest.raises(KeyboardInterrupt):
        extract(m, 'DEV', tmp_path/'media', None, tmp_path/'run', chunk_size=1, factory=lambda c: object())
    orphan = tmp_path/'run/chunk_00001.npz'
    orphan.write_bytes(b'interrupted write')
    extract(m, 'DEV', tmp_path/'media', None, tmp_path/'run', resume=True, chunk_size=1, factory=lambda c: object())
    z, inv, _ = load_features(tmp_path/'run', m, 'DEV')
    assert len(z['ids']) == 2 and inv['failures_N'] == 0
    assert orphan.read_bytes() == b'interrupted write'
    assert read_json(tmp_path/'run/chunk_00001.json')['npz_file'] != orphan.name


@pytest.mark.parametrize('changed,delta,hook_error,passed', [
    (None, 0, 0, True), ('det_last', .05, 0, True), ('art_lp', .005, 0, True),
    ('det_last', .2, 0, False), ('art_last', .2, 0, False),
    ('det_lp', .02, 0, False), ('art_lp', .02, 0, False), (None, 0, 1e-4, False)])
def test_smoke_strata_largest_and_determinism(tmp_path, monkeypatch, changed, delta, hook_error, passed):
    from PIL import Image
    import rd_hallucination.h_extract as hx
    dev = [image(i, label='real' if i >= 5 else 'fake') for i in range(10)]
    largest = image(100, task=TASKS[2], label='real')
    membership = membership_file(tmp_path, dev, [], [], excluded=[largest])
    for row in dev+[largest]:
        path = tmp_path/'media'/row['sample_path']
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new('RGB', (30, 20) if row == largest else (10, 10) if row == dev[0] else (2, 3)).save(path)
    calls = []
    class Fake:
        revision = dict(revision='synthetic')
        tid = token_ids(Tokenizer())
        def run(self, msgs, prefixes, hidden_check=False):
            n = len(msgs)
            assert n == len(prefixes) == 1
            return torch.zeros(n, 8), np.ones((n, 2, 4)), np.full(n, 10), {'24': hook_error, '30': 0.} if hidden_check else None
    original = hx.extract_one
    def repeated(ex, row, media_root):
        calls.append(row['sample_path'])
        result = original(ex, row, media_root)
        if changed and len(calls) > 10:
            result[changed] += delta
        return result
    monkeypatch.setattr(hx, 'extract_one', repeated)
    ticks = iter(v for i in range(10) for v in (i*1000, i*1000+(100 if i == 0 else 1)))
    monkeypatch.setattr(hx.time, 'perf_counter', lambda: next(ticks))
    if passed:
        hx.smoke(membership, tmp_path/'media', None, tmp_path/'smoke', factory=lambda c: Fake())
    else:
        with pytest.raises(ValueError, match='Smoke agreement failed'):
            hx.smoke(membership, tmp_path/'media', None, tmp_path/'smoke', factory=lambda c: Fake())
    report = checked(tmp_path/'smoke/smoke.json')
    assert report['passed'] == passed and report['finite']
    assert report['largest_train'] == largest['sample_path']
    assert len(report['images']) == 10
    assert all(sum(r['id'].startswith(t+'/') for r in report['images']) == 2 for t in TASKS)
    assert report['projected_seconds_1394'] == report['seconds_per_image']*1394
    assert report['projected_seconds_1394_median'] == 1394
    assert report['fallback_required']  # mean exceeds 3h while median does not
    assert calls[-2:] == [largest['sample_path'], dev[0]['sample_path']]
    assert [r['id'] for r in report['determinism']] == calls[-2:]
    assert 'artifact_batch_vs_single' not in report and 'detection_batch_vs_single' not in report


def test_passing_gate_val_uses_frozen_threshold_and_export(tmp_path, monkeypatch):
    import rd_hallucination.h_analyze as ha
    membership, dev, va = fitted_fixture(tmp_path)
    training = tmp_path/'training'
    priors = signed(dict(schema='H-priors-r2', folds={}, tables={}, scores={}, val_table=prior_table([claim(1), claim(2, supported=True)])))
    write_json(training/'priors.json', priors)
    write_json(tmp_path/'m3.json', dict(schema='M3-frozen-r2', category_precision={'Noise': dict(precision=.6)}))
    write_json(tmp_path/'handled.json', [])
    paths = dict(membership=membership, artifacts=tmp_path/'heads/artifacts.json', priors=training/'priors.json', m3_rule=tmp_path/'m3.json')
    write_json(training/'report.json', dict(schema='H-train-r2', operational_stop=False, bindings=bindings(paths), code=code_bindings(),
        selected=dict(policy=dict(tau=.3)), gate=dict(passed=True)))
    freeze(training, membership, tmp_path/'heads', tmp_path/'freeze')
    samples, items = [], []
    for i, r in enumerate(va):
        samples.append(dict(r, runner_sample_id=str(i), batch='main', mapped_artifacts=['Noise'], gt_artifacts=['Noise'] if i % 2 else ['Banding'],
            evaluation_artifacts=IMAGE_ARTIFACTS, gt_status='matched', validation_status='valid', modality='image',
            prediction='Likely Manipulated', detection_correct=True))
        items.append(dict(id=str(i), sample_key=['main', r['task'], str(i)], artifact='Noise', sample_path=r['sample_path'], modality='image', primary=True))
    write_json(tmp_path/'samples.json', samples)
    write_json(tmp_path/'manifest.json', items)
    write_csv(tmp_path/'val.csv', va, list(va[0]))
    captured = {}
    def export(samples, mapping, target, output, rule_sha, handled):
        captured['target'] = target
        return output
    monkeypatch.setattr(ha, 'export_checklists', export)
    monkeypatch.setattr(ha, 'official_score', lambda *args: captured.update(official=True))
    a = SimpleNamespace(output=tmp_path/'valout', rule=tmp_path/'freeze/frozen.json', membership=membership,
        heads=tmp_path/'heads', features=tmp_path/'valfeatures', samples=tmp_path/'samples.json', manifest=tmp_path/'manifest.json',
        groups=tmp_path/'val.csv', bootstrap=5, mapping='fake_tree', handled_list=tmp_path/'handled.json', gt_root='fake_gt', m3_rule=tmp_path/'m3.json')
    report = val(a)
    assert captured['official']
    assert report['paired_vs_baseline']['population_asserted'] and report['paired_vs_M3_category']['population_asserted']
    assert report['Acc_unchanged'] and report['E2']['H']['N'] == 0
    assert captured['target'] == retain(samples, report['scores'], .3)
