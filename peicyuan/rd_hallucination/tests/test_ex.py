"""EX r1 CPU contracts: no git history, network, downloads or model loading."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
import pytest
from PIL import Image

from rd_hallucination import ex_region as R, ex_write as W, ex_analyze as A
from rd_hallucination.common import write_csv, write_json
from rd_hallucination.m3_common import sha256
from rd_hallucination.tests.test_h import features, image, membership_file


@pytest.fixture
def bundle(tmp_path):
    h = tmp_path/'h'
    h.mkdir()
    fit_rows = [image(i, group=f'fit-{i}') for i in range(24)]
    dev_rows = [image(100+i, group=f'dev-{i//2}') for i in range(12)]
    val_rows = [image(200+i, 'val', group=f'val-{i}') for i in range(15)]
    member = h/'membership_full'
    member.mkdir()
    membership = membership_file(member, dev_rows, fit_rows, val_rows)
    for split, rows in [('FIT', fit_rows), ('DEV', dev_rows), ('val', val_rows)]:
        features(h/f'features_{split}', membership, split, rows)
    gt = tmp_path/'gt'
    gt.mkdir()
    gt_rows = []
    for i, row in enumerate(fit_rows):
        regions = R.REGIONS[i % 2::2]
        gt_rows.append(dict(sample_path=row['sample_path'], **{a: str(regions) for a in R.ART}))
    for row in dev_rows:
        values = {a: '[]' for a in R.ART}
        values.update(Blurriness="['Back']", Noise='present without a region')
        gt_rows.append(dict(sample_path=row['sample_path'], **values))
    for task in R.TASKS:
        write_csv(gt/f'{task}.csv', [r for r in gt_rows if r['sample_path'].startswith(task+'/')],
                  ['sample_path']+R.ART)
    bi = tmp_path/'bi.json'
    write_json(bi, [dict(arm=arm, sample_path=r['sample_path'], verdict='Likely Manipulated',
                         output_list=['Blurriness', 'Noise', 'Banding'])
                    for r in dev_rows+val_rows for arm in ('A0', 'A5')])
    media = tmp_path/'media'
    for row in dev_rows+val_rows:
        path = media/row['sample_path']
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new('RGB', (17, 19), (10, 20, 30)).save(path)
    ex = tmp_path/'ex'
    R.fit(h, gt, ex)
    R.items(h, gt, bi, ex)
    return dict(h=h, gt=gt, bi=bi, ex=ex, media=media, dev=dev_rows, val=val_rows)


def fake_snapshot(cache, model, revision=None):
    return dict(model=model, revision='a'*40, path='offline-synthetic', files={})


class FakeEngine:
    calls = []

    def __init__(self, spec, cache, mode):
        self.mode = mode

    def __call__(self, prompt, image=None):
        self.calls.append((self.mode, prompt, image))
        if self.mode == 'map':
            assert image is None
            assert 'Regions:' not in prompt
            assert 'It may affect' not in prompt
            raw = '{"regions": ["Back"]}'
        else:
            assert image is not None
            if 'gray' in Path(image).parts:
                with Image.open(image) as im:
                    assert im.size == (17, 19)
                    assert im.getextrema() == ((128, 128),)*3
            raw = 'The back shows an unusual blur. The edge looks smeared.\nRegions: [Back]'
        return dict(raw_text=raw, seconds=2., input_tokens=20, output_tokens=12,
                    truncated=False, model_calls=1, peak_cuda_bytes=0)


def infer(b, prefix='dev', conditions=None, limit=None):
    items = b['ex']/('val' if prefix == 'val' else 'DEV')/'items.json'
    writer, mapper = b['ex']/(prefix+'-writer'), b['ex']/(prefix+'-mapper')
    W.run('write', items, writer, 'cache', b['media'], conditions=conditions, limit_images=limit,
          factory=FakeEngine, snapshot_fn=fake_snapshot)
    W.run('map', items, mapper, 'cache', writer=writer, conditions=conditions, limit_images=limit,
          factory=FakeEngine, snapshot_fn=fake_snapshot)
    return items, writer, mapper


def test_fit_prior_and_cpu_prediction_match_sklearn():
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    rng = np.random.default_rng(1)
    n = 30
    z = dict(ids=np.array([f'{R.TASKS[0]}/{i}' for i in range(n)]), label=np.ones(n),
             task=np.array([R.TASKS[i % 5] for i in range(n)]), group=np.array([str(i) for i in range(n)]),
             art_last=rng.normal(size=(n, len(R.ART), 3)))
    gt = {sid: {a: str(R.REGIONS[i % 2::2]) if k == 0 else '[]' for k, a in enumerate(R.ART)}
          for i, sid in enumerate(z['ids'])}
    model = R.fit_arrays(z, gt)
    pairs = [(i, 0) for i in range(n)]
    pred, prior = R.predict(model, z, pairs)
    X = R.feature_matrix(z, pairs)
    Y = np.array([[r in R.REGIONS[i % 2::2] for r in R.REGIONS] for i in range(n)])
    scaler = StandardScaler().fit(X)
    expected = np.stack([LogisticRegression(C=.1, max_iter=5000).fit(scaler.transform(X), Y[:, j])
                         .predict_proba(scaler.transform(X))[:, 1] for j in range(12)], 1)
    np.testing.assert_allclose(pred, expected)
    task = z['task'] == R.TASKS[0]
    pa = (Y.sum(0)+Y.mean(0)*2)/(n+2)
    np.testing.assert_allclose(prior[0], (Y[task].sum(0)+5*pa)/(task.sum()+5))
    # Empty artifact/task cells use the global/artifact smoothing, never test GT.
    np.testing.assert_allclose(model['prior'][R.ART[1]][R.TASKS[0]], Y.mean(0))
    z['label'][:] = 0
    with pytest.raises(ValueError, match='Empty region items'):
        R.fit_arrays(z, gt)


def test_no_constant_head_fallback():
    z = dict(ids=['x'], label=[1], task=np.array([R.TASKS[0]]), group=['g'], art_last=np.zeros((1,16,2)))
    with pytest.raises(ValueError, match='lacks both classes'):
        R.fit_arrays(z, {'x': {a: "['Back']" for a in R.ART}})


def test_strict_half_threshold_and_argmax():
    assert R.select_regions([.5]*12) == ['Back']
    p = [0.]*12
    p[2] = p[7] = .5001
    assert R.select_regions(p) == [R.REGIONS[2], R.REGIONS[7]]


@pytest.mark.parametrize('value,status,regions', [('', 'absent', []), ('[]', 'absent', []),
    ('false', 'absent', []), ('0', 'absent', []), ('[ ]', 'absent', []),
    ('detail', 'no_region', []), ("['Back']", 'scorable', ['Back'])])
def test_gt_population_categories(value, status, regions):
    assert R.gt_regions(value) == (status, regions)


def test_items_freeze_counts_prompts_and_tamper(bundle):
    b = bundle
    m, p = R.load_bundle(b['ex']/'DEV/items.json')
    assert len(m['items']) == 12
    assert m['counts'] == dict(a5_called_fake_images=12, listed_scorable=12,
                               listed_absent=12, listed_no_region=12, listed_nonquality=0)
    r = m['items'][0]
    prompts = p['prompts'][r['item_id']]
    assert prompts['W1'] == prompts['W1-gray']
    assert all(R.ABSTAIN in t for t in prompts.values())
    tail = ('In 2-3 sentences, describe where this artifact is visible and what looks wrong. '
            'Describe only what you can see; if you cannot see it, say so.\n'
            'After the description, write exactly one final line: Regions: [names chosen from: '
            + ', '.join(R.REGIONS) + ']. If you cannot see the artifact, leave the brackets empty.')
    assert all(t.endswith(tail) and t.count('Regions:') == 1 for t in prompts.values())
    assert all('write: Regions: []' not in t and 'Then write one last line' not in t for t in prompts.values())
    assert 'It may affect:' not in prompts['W1']
    assert prompts['W2'].replace('It may affect: '+', '.join(r['head'])+'.\n', '') == prompts['W1']
    assert prompts['W3'].replace('It may affect: '+', '.join(r['prior'])+'.\n', '') == prompts['W1']
    region = b['ex']/'region.json'
    region.write_text(region.read_text()+' ', encoding='utf-8')
    with pytest.raises(ValueError, match='changed'):
        R.load_bundle(b['ex']/'DEV/items.json')


def test_val_selection_is_gt_independent_and_stratified(bundle, monkeypatch):
    b = bundle
    chosen = R.choose_examples(b['val'])
    counts = [sum(r['task'] == task for r in chosen) for task in R.TASKS]
    assert max(counts)-min(counts) <= 1
    assert chosen == R.choose_examples(list(reversed(b['val'])))
    real_gt = R.gt_index
    def check_order(root):
        # The fixed selection is stable even when every annotation is absent.
        return {}
    monkeypatch.setattr(R, 'gt_index', check_order)
    m = R.items(b['h'], b['gt'], b['bi'], b['ex'], 'val', 12)
    assert m['selected_examples']['paths'] == [r['sample_path'] for r in chosen]
    assert len({r['sample_path'] for r in m['items']}) == 12
    assert all(r['examples'] and r['gt_regions'] == [] for r in m['items'])
    assert all(r['artifact'] in R.ART for r in m['items'])
    monkeypatch.setattr(R, 'gt_index', real_gt)
    with pytest.raises(ValueError, match='Exactly 12'):
        R.choose_examples(b['val'], 11)


@pytest.mark.parametrize('text,regions,fail,abstain,dropped', [
    ('Looks wrong.\nRegions: [Back, Upper Limb]', ['Back', 'Upper Limb'], False, False, 0),
    ('Cannot see it.\nRegions: []', [], False, True, 0),
    ('Regions: ["Atlantis"]', [], False, False, 1),
    ('No final line', [], True, False, 0),
    ('Regions: Back', ['Back'], False, False, 0),
    ('Regions: []\nRegions: [Back]', ['Back'], False, False, 0),
])
def test_regions_line(text, regions, fail, abstain, dropped):
    p = W.parse_line(text)
    assert (p['regions'], p['parse_failure'], p['abstention'], p['dropped_names']) == (regions, fail, abstain, dropped)
    assert 'Regions:' not in p['prose']


@pytest.mark.parametrize('text,regions,fail,spans,conflict,prose', [
    ('Regions: []\nThe back looks blurred.\nRegions: [Back]',
     ['Back'], False, 2, True, 'The back looks blurred.'),
    ('The back looks blurred. Regions: [Back].  \n',
     ['Back'], False, 1, False, 'The back looks blurred.'),
    ('The back looks blurred.\nRegions: [Back] trailing text',
     [], True, 1, False, 'The back looks blurred.'),
    ('The back looks blurred.\nRegions: [Back]\nTrailing prose.',
     [], True, 1, False, 'The back looks blurred.\nTrailing prose.'),
    ('The back looks blurred.', [], True, 0, False, 'The back looks blurred.'),
    ('Regions: [Back, Upper Limb]\nA blur.\nRegions: ["Upper Limb", "Back", "Back"]',
     ['Back', 'Upper Limb'], False, 2, False, 'A blur.'),
    ('Regions: []\nNo visible defect. Regions: [].',
     [], False, 2, False, 'No visible defect.'),
    ('Regions: malformed\nThe back looks blurred. Regions: [Back].',
     ['Back'], False, 2, True, 'The back looks blurred.'),
    ('Regions: []\nA blur. Regions: invalid\nRegions: [Back]\nRegions: [Upper Limb].',
     ['Upper Limb'], False, 4, True, 'A blur.'),
    ('A blur. Regions: [Back] Regions: missing', [], True, 2, True, 'A blur.'),
    ('A blur. Regions: [Back]..', [], True, 1, False, 'A blur. .'),
])
def test_r2_last_regions_span_and_clean_prose(text, regions, fail, spans, conflict, prose):
    p = W.parse_line(text)
    assert p['regions'] == regions
    assert p['parse_failure'] is fail
    assert p['regions_lines'] == spans
    assert p['conflict'] is conflict
    assert p['bracketless'] is False
    assert p['prose'] == prose
    assert 'Regions:' not in p['prose']


def test_r2_conflict_compares_sets_before_dropping_unknown_names():
    p = W.parse_line('Regions: [Atlantis]\nRegions: [Mars]')
    assert p['conflict'] and not p['parse_failure']
    assert p['regions'] == [] and p['dropped_names'] == 1 and not p['abstention']


@pytest.mark.parametrize('text,regions,fail,bracketless,prose', [
    ('Regions: Background, Object', ['Background', 'Object'], False, True, ''),
    ('Regions: Background, Object.', ['Background', 'Object'], False, True, ''),
    ('A blur.\n  Regions:  Background , Object .  \n\n',
     ['Background', 'Object'], False, True, 'A blur.'),
    ('A blur.\r\n\tRegions: Object\r\n  \r\n', ['Object'], False, True, 'A blur.'),
    ('Regions: Background, Atlantis', [], True, False, ''),
    ('Regions: background, Object', [], True, False, ''),
    ('Regions: "Background", Object', [], True, False, ''),
    ('Regions: ', [], True, False, ''),
    ('Regions: .', [], True, False, ''),
    ('Regions: Background,', [], True, False, ''),
    ('Regions: Background, Object..', [], True, False, ''),
    ('A blur. Regions: Background, Object', [], True, False, 'A blur.'),
    ('A blur. Regions: Background, Object. More prose.', [], True, False, 'A blur.'),
    ('Regions: Background, Object\nMore prose.', [], True, False, 'More prose.'),
    ('A blur. Regions: [Background, Object].',
     ['Background', 'Object'], False, False, 'A blur.'),
    ('Regions: [Background, Atlantis]', ['Background'], False, False, ''),
    ('Regions: []', [], False, False, ''),
])
def test_r3_bracketless_only_on_last_standalone_line(text, regions, fail, bracketless, prose):
    p = W.parse_line(text)
    assert p['regions'] == regions
    assert p['parse_failure'] is fail
    assert p['bracketless'] is bracketless
    assert p['prose'] == prose
    assert p['regions_lines'] == 1
    assert p['abstention'] is (not fail and text == 'Regions: []')


@pytest.mark.parametrize('first,conflict', [('[Object, Background, Object]', False), ('[]', True)])
def test_r3_conflict_uses_final_bracketless_set(first, conflict):
    p = W.parse_line('Regions: '+first+'\nA blur.\nRegions: Background, Object.')
    assert p['regions'] == ['Background', 'Object']
    assert p['bracketless'] and not p['parse_failure']
    assert p['conflict'] is conflict and p['regions_lines'] == 2
    assert p['prose'] == 'A blur.'


def test_mapper_json_and_frozen_blind_prompt():
    assert W.parse_map('{"regions":["Back","Mars"]}')['dropped_names'] == 1
    assert W.parse_map('{"regions":[]}')['abstention']
    for raw in ('invalid', '{"regions": "Back"}', '[]', '{}', '```json\n{"regions":[]}\n```'):
        assert W.parse_map(raw)['parse_failure']
    prompt = R.mapper_prompt('The back is blurry.', 'Blurriness')
    assert 'Exclude regions that are negated, uncertain' in prompt
    assert all(r+': '+g in prompt for r, g in zip(R.REGIONS, R.GLOSSES))
    assert R.MAPPER_SYSTEM == 'You extract information from text. Reply with JSON only.'


def test_offline_snapshot_hashes_and_revision(tmp_path):
    root = tmp_path/'models--Qwen--Qwen3-8B'
    (root/'refs').mkdir(parents=True)
    revision = 'f'*40
    (root/'refs/main').write_text(revision)
    snap = root/'snapshots'/revision
    snap.mkdir(parents=True)
    (snap/'config.json').write_text('{}')
    (snap/'model.safetensors').write_bytes(b'synthetic-not-model')
    spec = W.snapshot(tmp_path, 'Qwen/Qwen3-8B')
    assert spec['revision'] == revision
    assert spec['files']['model.safetensors'] == sha256(snap/'model.safetensors')
    with pytest.raises(ValueError, match='immutable'):
        W.snapshot(tmp_path, 'Qwen/Qwen3-8B', 'main')


def test_writer_mapper_resume_binding_and_gray(bundle):
    b = bundle
    FakeEngine.calls = []
    items, writer, mapper = infer(b)
    assert len(FakeEngine.calls) == 96
    W.run('write', items, writer, 'cache', b['media'], resume=True,
          factory=FakeEngine, snapshot_fn=fake_snapshot)
    assert len(FakeEngine.calls) == 96
    wc, wr = W.load_records(writer)
    assert len(wr) == 48
    assert wc['snapshot']['revision'] == 'a'*40
    assert all(w['model_calls'] == 1 for w in wr.values())
    assert W.load_records(mapper)[0]['thinking'] is False
    Image.new('RGB', (17, 19)).save(b['media']/b['dev'][0]['sample_path'])
    with pytest.raises(ValueError, match='changed'):
        W.run('write', items, writer, 'cache', b['media'], resume=True,
              factory=FakeEngine, snapshot_fn=fake_snapshot)


def test_call_failure_is_recorded_and_can_resume(bundle):
    b = bundle
    class Broken(FakeEngine):
        def __call__(self, prompt, image=None):
            raise RuntimeError('synthetic failure')
    out = b['ex']/'broken'
    with pytest.raises(RuntimeError):
        W.run('write', b['ex']/'DEV/items.json', out, 'cache', b['media'],
              factory=Broken, snapshot_fn=fake_snapshot)
    assert len(list((out/'errors').glob('*.json'))) == 1
    W.run('write', b['ex']/'DEV/items.json', out, 'cache', b['media'], resume=True,
          factory=FakeEngine, snapshot_fn=fake_snapshot)
    assert len(W.load_records(out)[1]) == 48


def test_group_multiplicity_shared_draws_and_empty_scores():
    assert A.metrics([], ['Back']) == [0, 0, 0]
    assert A.metrics([], [])[0] == 1  # agreement of two abstentions
    assert A.metrics(['Back'], ['Back', 'Object']) == [.5, 1, .5]
    weights = A.bootstrap_weights(['g', 'g', 'h'], 200)
    np.testing.assert_array_equal(weights[:, 0], weights[:, 1])
    assert (weights[:, 0] == 2).any()
    np.testing.assert_array_equal(weights, A.bootstrap_weights(['g', 'g', 'h'], 200))
    assert A.interval([0, 1, 1], weights)['mean'] == pytest.approx(2/3)
    assert A.interval([0, 1, 1], weights, [False]*3)['mean'] is None


def test_end_to_end_dev_report_and_blind_40_sheet(bundle):
    b = bundle
    items, writer, mapper = infer(b)
    out = b['ex']/'analysis'
    report = A.run('dev', items, writer, mapper, out)
    assert report['N'] == 12 and report['bootstrap'] == 2000
    assert report['metrics']['all']['W1/line']['jaccard']['mean'] == 1
    assert report['metrics']['all']['all-12']['jaccard']['mean'] == pytest.approx(1/12)
    assert report['metrics']['GT 2-5']['W1/line']['jaccard']['N'] == 0
    assert report['contrasts']['all']['W1/prose - W1-gray/prose']['jaccard']['ci95'] == [0, 0]
    with (out/'mapper_audit.csv').open(encoding='utf-8', newline='') as f:
        sheet = list(csv.DictReader(f))
    assert len(sheet) == 40
    assert all(r['human_regions'] == '' for r in sheet)
    assert all('condition' not in r and 'gt_regions' not in r for r in sheet)
    assert 'Region agreement is not evidence' in (out/'report.md').read_text(encoding='utf-8')
    assert report['diagnostics']['W2']['mean_hint_size'] > 0
    for condition in R.CONDITIONS:
        assert report['diagnostics'][condition]['multiple_regions_rate'] == 0
        assert report['diagnostics'][condition]['conflict_rate'] == 0
        assert report['diagnostics'][condition]['bracketless_rate'] == 0
    assert 'multiple_regions_rate' in (out/'report.md').read_text(encoding='utf-8')
    assert 'conflict_rate' in (out/'report.md').read_text(encoding='utf-8')
    assert 'bracketless_rate' in (out/'report.md').read_text(encoding='utf-8')


def test_smoke_5_images_timing_projection(bundle):
    b = bundle
    items, writer, mapper = infer(b, prefix='smoke', limit=5)
    report = A.run('smoke-report', items, writer, mapper, b['ex']/'smoke-report')
    assert report['images'] == 5
    assert report['projected_seconds'] == 12*4*4
    assert not report['format_failure_over_10_percent']
    for condition in R.CONDITIONS:
        assert report['timing'][condition]['multiple_regions_rate'] == 0
        assert report['timing'][condition]['conflict_rate'] == 0
        assert report['timing'][condition]['bracketless_rate'] == 0
    text = (b['ex']/'smoke-report/report.md').read_text(encoding='utf-8')
    assert 'Multiple Regions spans' in text and 'Conflicting sets' in text
    assert 'Bracketless' in text
    with pytest.raises(ValueError, match='all items'):
        A.run('dev', items, writer, mapper, b['ex']/'bad-report')


@pytest.mark.parametrize('raw,multiple,conflict,failure,bracketless', [
    ('Regions: []\nA blur.\nRegions: [Back]', 1., 1., 0., 0.),
    ('Regions: [Back]\nA blur. Regions: [Back].', 1., 0., 0., 0.),
    ('A blur. Regions: [Back] trailing text', 0., 0., 1., 0.),
    ('A blur.\nRegions: Back', 0., 0., 0., 1.),
    ('Regions: [Back]\nA blur.\nRegions: Back.', 1., 0., 0., 1.),
])
def test_r2_report_rates_and_same_smoke_gate(bundle, monkeypatch, raw, multiple, conflict, failure, bracketless):
    original = FakeEngine.__call__
    def generate(self, prompt, image=None):
        result = original(self, prompt, image)
        if self.mode == 'write':
            result['raw_text'] = raw
        return result
    monkeypatch.setattr(FakeEngine, '__call__', generate)
    b = bundle
    items, writer, mapper = infer(b, prefix='r2-smoke', limit=5)
    report = A.run('smoke-report', items, writer, mapper, b['ex']/'r2-smoke-report')
    assert report['format_failure_over_10_percent'] is (failure > .1)
    for c in R.CONDITIONS:
        assert report['timing'][c]['multiple_regions_rate'] == multiple
        assert report['timing'][c]['conflict_rate'] == conflict
        assert report['timing'][c]['line_parse_failure_rate'] == failure
        assert report['timing'][c]['bracketless_rate'] == bracketless
    m, _, _, wr, mr = A.complete(items, writer, mapper)
    ids = {w['item_id'] for w in wr.values()}
    dev = A.dev_report([r for r in m['items'] if r['item_id'] in ids], wr, mr, n=20)
    for c in R.CONDITIONS:
        assert dev['diagnostics'][c]['multiple_regions_rate'] == multiple
        assert dev['diagnostics'][c]['conflict_rate'] == conflict
        assert dev['diagnostics'][c]['line_parse_failure_rate'] == failure
        assert dev['diagnostics'][c]['bracketless_rate'] == bracketless


def test_val_examples_all_12_unscored(bundle):
    b = bundle
    R.items(b['h'], b['gt'], b['bi'], b['ex'], 'val', 12)
    items, writer, mapper = infer(b, prefix='val', conditions=['W1', 'W2'])
    out = b['ex']/'examples'
    report = A.run('examples', items, writer, mapper, out, b['media'])
    text = (out/'report.md').read_text(encoding='utf-8')
    assert text.count('## Example ') == 12
    assert '#### W1' in text and '#### W2' in text
    assert report['scored'] is False and 'metrics' not in report
    with pytest.raises(ValueError, match='DEV scoring'):
        A.run('dev', items, writer, mapper, b['ex']/'no-val-scores')


@pytest.mark.parametrize('module', ['ex_region', 'ex_write', 'ex_analyze'])
def test_cli_help_cpu(module, monkeypatch, capsys):
    modules = dict(ex_region=R, ex_write=W, ex_analyze=A)
    monkeypatch.setattr(sys, 'argv', [module, '--help'])
    with pytest.raises(SystemExit) as result:
        modules[module].main()
    assert result.value.code == 0
    assert 'usage:' in capsys.readouterr().out


def test_meter_batch_one_and_token_telemetry():
    import torch
    class Model:
        def generate(self, **kw):
            return torch.zeros((kw['input_ids'].shape[0], 8), dtype=torch.long)
    meter = W.GenerateMeter(Model())
    meter.generate(input_ids=torch.zeros((1, 3)), max_new_tokens=5)
    assert meter.calls == 1 and meter.input_tokens == 3 and meter.output_tokens == 5 and meter.truncated
    with pytest.raises(ValueError, match='batch 1'):
        meter.generate(input_ids=torch.zeros((2, 3)), max_new_tokens=5)


@pytest.mark.parametrize('mode', ['write', 'map'])
def test_engine_selects_exact_wrapper_but_loads_pinned_path(monkeypatch, mode):
    import torch
    from types import SimpleNamespace
    from rd_hallucination import mapper_launch
    observed = {}
    def instantiate(model_id, **kwargs):
        observed.update(selected=model_id, kwargs=kwargs)
        class Wrapper:
            def ensure_loaded(self):
                observed['loaded'] = self.model_id
        return Wrapper()
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 1)
    monkeypatch.setitem(sys.modules, 'inference.runner.tf_eval', SimpleNamespace(instantiate_wrapper=instantiate))
    monkeypatch.setitem(sys.modules, 'inference.wrappers.qwen', SimpleNamespace(Qwen3TextWrapper=object))
    monkeypatch.setattr(mapper_launch, 'install_prompt_patch', lambda cls: observed.update(patch=cls))
    model = 'Qwen/Qwen3-8B' if mode == 'map' else 'Qwen/Qwen3-VL-8B-Instruct'
    engine = W.Engine(dict(model=model, path='/cache/snapshots/'+'a'*40), 'cache', mode)
    assert observed['selected'] == model
    assert observed['loaded'] == '/cache/snapshots/'+'a'*40
    assert observed['kwargs']['offline'] is True
    assert observed['kwargs']['max_new_tokens'] == (1024 if mode == 'map' else 256)
    assert engine.wrapper.generation_overrides == dict(do_sample=False)
    assert ('patch' in observed) == (mode == 'map')
