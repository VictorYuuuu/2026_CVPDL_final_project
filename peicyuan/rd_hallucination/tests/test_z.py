"""CPU fake-model tests for frozen Z r0+r1+r2."""
import copy
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from rd_hallucination.common import write_json, write_csv
from rd_hallucination.m3_common import read_json, sample_index, sha256
from rd_hallucination.m3_analyze import analyze as m3_analyze
from rd_hallucination.m3_project import record_files
from rd_hallucination.p0 import digest, prepare_claims
from rd_hallucination.tests.test_m3_analysis import experiment
from rd_hallucination.tests.test_m3_pipeline import tree_fixture
from rd_hallucination.tests.test_phase1 import response, mapped
from rd_hallucination.z_localize import parse_box, relative_to_pixels, Localizer, SYSTEM, prompt
from rd_hallucination.z_views import (pixel_box, tiles, expand_box, controls, iou,
                                      upscale_factor, materialize, overlay)
from rd_hallucination.z_probe import run, load_records, ObservedModel
from rd_hallucination.z_analyze import (target_categories, eligible_pairs, z1_scores, z2_scores,
    failure_report, retain_z1, add_z2, choose, z2_gate, load_frozen, authorize, analyze,
    export_checklists, official_score, join_evidence, matched_add, SCHEMA)


@pytest.mark.parametrize('text', ['{}', 'no box', '{"bbox_2d":[-1,0,1,1]}',
    '{"bbox_2d":[0,0,1001,900]}', '{"bbox_2d":[1,0,1,1]}',
    '{"bbox_2d":[0,2,1,1]}', '{"bbox_2d":[0,0,NaN,2]}',
    '{"bbox_2d":[false,0,1,1]}', '{"bbox_2d":["0",0,1,1]}',
    '{"wrong":0} {"bbox_2d":[0,0,1,1]}', '{"bbox_2d":[0,0,Infinity,2]}'])
def test_parser_rejects_without_clamping(text):
    assert parse_box(text) is None


def test_non_square_relative_mapping_rounding():
    b = parse_box('prefix ```json\n{"bbox_2d":[101,200,500,801]}\n```')
    assert relative_to_pixels(b, 200, 100) == (20, 20, 100, 81)
    # Values that happen to fit pixels are still interpreted as relative, never auto-detected.
    assert relative_to_pixels([0, 0, 100, 50], 200, 100) == (0, 0, 20, 5)
    assert pixel_box([.2, .9, 9.2, 8.1], 10, 9) == (0, 0, 10, 9)


def test_geometry_controls_nonlocal_and_upscale():
    assert tiles(100, 100)[0] == (0, 0, 55, 55)
    assert tiles(101, 51) == [(0, 0, 56, 29), (45, 0, 101, 29), (0, 22, 56, 51), (45, 22, 101, 51)]
    box = expand_box((0, 0, 4, 4), 200, 100)
    assert box == (0, 0, 25, 25)
    assert expand_box((90, 90, 100, 100), 100, 100) == (75, 75, 100, 100)
    c = controls(box, 200, 100, 'claim')
    assert len(c) == 4 and c == controls(box, 200, 100, 'claim')
    assert all(iou(box, b) < .1 and b[2]-b[0] == 25 and b[3]-b[1] == 25 for b in c)
    assert controls((0, 0, 100, 100), 100, 100, 'whole') is None
    assert upscale_factor(box, 200, 100) == 4
    assert upscale_factor((0, 0, 200, 100), 200, 100) == 1


def test_localizer_frozen_prompt_and_restore():
    class Wrapper:
        system_hint, user_prefix, max_new_tokens, generation_overrides = 'old', 'old', 512, {}
        def generate(self, sample):
            assert self.system_hint == SYSTEM and self.max_new_tokens == 128
            assert sample.prompt == prompt('Noise')
            return '{"bbox_2d":[0,0,200,300]}'
    w = Wrapper()
    r = Localizer(w)('x.png', 'image', 'Noise')
    assert r['status'] == 'localized' and r['raw_text'].startswith('{')
    assert w.system_hint == 'old' and w.max_new_tokens == 512


def test_z1_missing_nonlocal_failure_and_finite_serialization():
    claims = [dict(id=str(i), key=('main', 'img_editing', str(i)), artifact='Noise') for i in range(3)]
    inv = dict(units=[dict(id=str(i), status=s) for i, s in enumerate(['localized', 'nonlocal', 'invalid'])], views=[])
    records = {}
    for role, q in [('claim', .9)]+[(f'ctrl{i}', .2) for i in range(4)]:
        inv['views'].append(dict(id=role, unit_id='0', role=role))
        records[role] = dict(status='ok', q=q)
    inv['views'].append(dict(id='nonlocal_claim', unit_id='1', role='claim'))
    records['nonlocal_claim'] = dict(status='ok', q=.6)
    rows = z1_scores(claims, inv, records)
    assert rows[0]['raw'] == pytest.approx(.7) and rows[0]['Z1max'] == pytest.approx(.7)
    assert [r['effective'] for r in rows[1:]] == [2, 2]
    assert all(r['raw'] is None for r in rows[1:])
    json.dumps(rows, allow_nan=False)
    assert failure_report('z1', rows)['invalid_claim_rate'] == 1/3
    records['ctrl0']['status'] = 'invalid'
    assert z1_scores(claims, inv, records)[0]['status'] == 'invalid'


def test_z2_both_failure_denominators_and_shared_population():
    # One failed pair of 20, but one of two eligible images -> image failure rule.
    rows = [dict(sample_key=['main', 'img_editing', '0' if i < 19 else '1'], status='valid') for i in range(20)]
    rows[-1]['status'] = 'invalid'
    f = failure_report('z2', rows)
    assert f['invalid_pair_rate'] == .05 and f['affected_image_rate'] == .5 and f['operational_failure']
    rows = [dict(sample_key=['main', 'img_editing', str(i)], status='invalid' if i < 2 else 'valid') for i in range(10)]
    assert failure_report('z2', rows)['operational_failure']
    concentrated = [dict(sample_key=['main', 'img_editing', str(i)], status='valid') for i in range(20)]
    concentrated += [dict(sample_key=['main', 'img_editing', '0'], status='invalid') for _ in range(5)]
    f = failure_report('z2', concentrated)
    assert f['invalid_pair_rate'] == .2 and f['affected_image_rate'] == .05 and f['operational_failure']
    boundary = [dict(sample_key=['main', 'img_editing', str(i)], status='invalid' if i == 0 else 'valid') for i in range(10)]
    assert not failure_report('z2', boundary)['operational_failure']
    assert not failure_report('z2', rows[1:])['invalid_pair_rate'] < .1
    assert failure_report('z2', [])['evaluable'] is False
    units = [dict(id='x', sample_key=['main', 'img_editing', '0'], artifact='Noise')]
    views = [dict(id=str(i), unit_id='x', role=k) for i, k in enumerate(['full', 'tile0', 'tile1', 'tile2', 'tile3'])]
    records = {str(i): dict(status='ok', q=.9) for i in range(5)}
    records['0']['status'] = 'invalid'
    scored = z2_scores(units, views, records)
    assert scored[0]['status'] == 'invalid' and scored[0]['s_zoom'] is None
    base = {('main', 'img_editing', '0'): set()}
    assert add_z2(base, scored, None, always=True) == base
    assert add_z2(base, scored, .3) == base


def test_choosers_gate_and_freeze(tmp_path):
    def policy(t, added=1, deleted=1):
        return dict(policy=dict(tau=t), feasible=True, CHAIR=.1, **{'F0.5': .8}, added_N=added, deleted_N=deleted)
    assert choose([policy(.1), policy(.2)], 'z1')['policy']['tau'] == .2
    assert choose([policy(.1, deleted=1), policy(.2, deleted=2)], 'z1')['policy']['tau'] == .1
    assert choose([policy(.8), policy(.9)], 'z2')['policy']['tau'] == .9
    assert choose([policy(.8, added=1), policy(.9, added=2)], 'z2')['policy']['tau'] == .8
    selected, always = policy(.9), dict(CHAIR=.2, **{'F0.5': .7})
    assert z2_gate(selected, always, .75)['passed']
    assert not z2_gate(selected, always, .8)['passed']
    assert not z2_gate(selected, always, .75, True)['passed']
    f = dict(schema=SCHEMA, stage='train_frozen', method='z2', gate=dict(passed=True))
    f['sha256'] = digest(f)
    write_json(tmp_path/'f.json', f)
    assert authorize('z2', 'val', tmp_path/'f.json') == f
    f['gate']['passed'] = False
    (tmp_path/'f.json').write_text(json.dumps(f))
    with pytest.raises(ValueError):
        load_frozen(tmp_path/'f.json')
    with pytest.raises(ValueError):
        authorize('z2', 'val')


def setup_z(tmp_path, experiment):
    e = experiment
    m3_analyze(e['manifest'], e['samples'], e['runs'], e['groups'], e['inventory'], tmp_path/'m3', n=2)
    samples = read_json(e['samples'])
    # Frozen rule identifies Noise as the high-precision target; remove it from one checklist
    # only in a separate target test; full fixture has no eligible additions by design.
    detection = tmp_path/'det'
    for s in samples:
        write_json(detection/(s['runner_sample_id']+'.json'), response(task=s['task'], sid=s['runner_sample_id'], path=s['sample_path'], label=s['label']))
    write_json(tmp_path/'selection.json', dict(group_overlap=dict(val=0, test_id=0, test_ood=0)))
    return tmp_path/'m3/frozen_rule.json', detection


def test_target_rule_and_label_free_eligibility(tmp_path, experiment):
    e = experiment
    m3, det = setup_z(tmp_path, e)
    rule, samples, items = read_json(m3), read_json(e['samples']), read_json(e['manifest'])
    rule['category_precision']['Anatomical Inconsistency'] = dict(claimed=25, precision=21/25)
    rule['category_precision']['Unnatural Texture'] = dict(claimed=4, precision=1)
    assert target_categories(rule) == ['Anatomical Inconsistency', 'Noise']
    first = eligible_pairs(samples, items, rule, det)
    changed = copy.deepcopy(samples)
    for s in changed:
        s['label'], s['gt_artifacts'] = 'real', []
    assert eligible_pairs(changed, items, rule, det) == first
    assert len(first) == 6 and all(r['artifact'] == 'Anatomical Inconsistency' for r in first)


def test_native_materialization_resume_probe_overlay_analysis(tmp_path, experiment):
    e = experiment
    m3, det = setup_z(tmp_path, e)
    # Add a train-derived eligible category to synthetic frozen M3, no hardcoded production target.
    f = read_json(m3)
    f['category_precision']['Anatomical Inconsistency'] = dict(claimed=25, precision=21/25)
    m3.write_text(json.dumps(f))
    media = tmp_path/'original'
    inv = materialize('z2', e['manifest'], e['samples'], media, tmp_path/'views', m3, det)
    assert len(inv['views']) == 30 and all(v['f'] == 1 for v in inv['views'])
    for v in inv['views']:
        assert sha256(v['path']) == v['output_sha256']
        assert list(Image.open(v['path']).size) == v['output_size']
    calls = []
    def fake(path, modality, artifact):
        calls.append(path)
        return dict(q=.9, mass=.8)
    run(tmp_path/'views/inventory.json', tmp_path/'probe', lambda: fake)
    assert len(calls) == 30
    run(tmp_path/'views/inventory.json', tmp_path/'probe', lambda: pytest.fail('loaded on complete resume'), resume=True)
    assert len(calls) == 30
    _, report = analyze('z2', 'train', e['manifest'], e['samples'], e['groups'], tmp_path/'views/inventory.json',
        tmp_path/'probe', m3, tmp_path/'analysis', det, tmp_path/'selection.json', n=3)
    assert len(report['random_matched']['seeds']) == 100
    assert report['zoom_comparison_gating'] is False
    assert load_frozen(tmp_path/'analysis/frozen_rule.json')['method'] == 'z2'
    assert report['failures']['invalid_pairs_N'] == 0
    with pytest.raises(FileExistsError):
        materialize('z2', e['manifest'], e['samples'], media, tmp_path/'views', m3, det)
    # Z1 localization + overlays + primary and descriptive native/upscaled crops.
    def locate(*args):
        return dict(raw_text='{"bbox_2d":[0,0,200,200]}', bbox_2d=[0, 0, 200, 200], status='localized')
    run(e['manifest'], tmp_path/'local', lambda: locate, kind='localize', media_root=media)
    overlay(tmp_path/'local', e['manifest'], media, tmp_path/'overlay')
    assert len(list((tmp_path/'overlay').glob('*.png'))) == 12
    z1 = materialize('z1', e['manifest'], e['samples'], media, tmp_path/'z1views', localization=tmp_path/'local')
    up = materialize('z1', e['manifest'], e['samples'], media, tmp_path/'z1up', localization=tmp_path/'local', upscaled=True)
    assert all(v['f'] == 1 for v in z1['views']) and any(v['f'] > 1 for v in up['views'])
    run(tmp_path/'z1views/inventory.json', tmp_path/'z1probe', lambda: fake)
    # Existing q_orig fixture's synthetic system hint is replaced with actual official hint.
    from rd_hallucination.verify import system_hint
    for path in (e['runs']['orig']/'records').glob('*.json'):
        r = read_json(path)
        r['system_hint'] = system_hint()
        path.write_text(json.dumps(r))
    _, rep = analyze('z1', 'train', e['manifest'], e['samples'], e['groups'], tmp_path/'z1views/inventory.json',
        tmp_path/'z1probe', m3, tmp_path/'z1analysis', selection=tmp_path/'selection.json', orig=e['runs']['orig'], n=3)
    assert rep['AUROCs']['primary']['N'] == 12 and rep['failures']['invalid_N'] == 0
    json.dumps(rep, allow_nan=False)
    # Inventory tampering fails before joining.
    v = inv['views'][0]
    Path(v['path']).write_bytes(b'changed')
    with pytest.raises(ValueError, match='unaltered'):
        join_evidence('z2', e['manifest'], e['samples'], tmp_path/'views/inventory.json', tmp_path/'probe', m3, det, 'train', None)


@pytest.mark.parametrize('mode', ['add', 'drop', 'mixed'])
def test_export_add_drop_mixed_official_and_exclusions(tmp_path, mode):
    from rd_hallucination.m3_project import MODEL
    from rd_hallucination.validate import classify
    _, _, _, gt, handled = tree_fixture(tmp_path/'source')
    root = tmp_path/'source'
    prepare_claims(root/'cross.csv', [root/'B/models'/MODEL], [root/'mapB'], gt, tmp_path/'claims',
                   handled, population='val', val_csv=root/'val.csv')
    samples = read_json(tmp_path/'claims/samples.json')
    index = sample_index(samples)
    kept = {k: set(s['mapped_artifacts']) for k, s in index.items()}
    for k, s in index.items():
        if s['validation_status'] not in ('valid', 'valid-equivalent'):
            continue
        if mode in ('drop', 'mixed'):
            kept[k].discard('Noise')
        if mode in ('add', 'mixed'):
            kept[k].add('Unnatural Texture')
    exported = export_checklists(samples, root/'mapB', kept, tmp_path/'export', 'frozen', handled)
    before, after = record_files(root/'mapB'), record_files(exported/'mapB/main')
    for k in index:
        if index[k]['validation_status'] not in ('valid', 'valid-equivalent'):
            assert before[k][0].read_bytes() == after[k][0].read_bytes()
        else:
            parsed = classify(after[k][1]['response'])[1]
            assert {a for a, yes in parsed.items() if yes} == kept[k]
    official_score(exported, gt, tmp_path/'scores')
    assert (tmp_path/'scores/official.csv').is_file()
    assert (tmp_path/'scores/1.rc').read_text().strip() == '0'


def test_processor_telemetry_observes_actual_inputs():
    import torch
    seen = {}
    class Model:
        def generate(self, **kwargs):
            seen.update(kwargs)
            return 'same'
    telemetry = {}
    model = ObservedModel(Model(), SimpleNamespace(image_processor=SimpleNamespace(patch_size=16, merge_size=2)), telemetry)
    grid = torch.tensor([[1, 10, 20]])
    assert model.generate(image_grid_thw=grid, other=42) == 'same'
    assert seen['image_grid_thw'] is grid and seen['other'] == 42
    assert telemetry['processed_image_dims'] == [[160, 320]] and telemetry['visual_token_count'] == 50


def test_z1_retention_sensitivities():
    samples = [dict(batch='main', task='img_editing', runner_sample_id='0', sample_path='x',
        validation_status='valid', mapped_artifacts=['Noise', 'Blurriness'])]
    key = next(iter(sample_index(samples)))
    rows = [dict(key=key, artifact=a, status=s, effective=2) for a, s in [('Noise', 'invalid'), ('Blurriness', 'nonlocal')]]
    assert retain_z1(samples, rows, .1)[key] == {'Noise', 'Blurriness'}
    assert retain_z1(samples, rows, .1, 'invalid')[key] == {'Blurriness'}
    assert retain_z1(samples, rows, .1, 'nonlocal')[key] == {'Noise'}


def test_probe_failures_resume_mismatch_and_foreign_records(tmp_path):
    image = tmp_path/'x.png'
    Image.new('RGB', (40, 20)).save(image)
    rows = [dict(id='x', path=str(image), output_sha256=sha256(image), artifact='Noise')]
    inv = dict(method='z2', split='train', rule_sha256=None, views=rows)
    write_json(tmp_path/'inventory.json', inv)
    run(tmp_path/'inventory.json', tmp_path/'probe', lambda: lambda *args: dict(q=math.nan))
    r = load_records(tmp_path/'probe', rows)['x']
    assert r['status'] == 'invalid' and r['telemetry']['peak_vram_bytes'] == 0
    attempt = read_json(next((tmp_path/'probe').glob('attempt_*.json')))
    assert attempt['failed_N'] == 1 and attempt['load_seconds'] >= 0
    file = next((tmp_path/'probe/records').glob('*.json'))
    changed = read_json(file)
    changed['item']['artifact'] = 'Blurriness'
    file.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match='mismatched'):
        run(tmp_path/'inventory.json', tmp_path/'probe', lambda: None, resume=True)
    inv['views'][0]['artifact'] = 'Blurriness'
    (tmp_path/'inventory.json').write_text(json.dumps(inv))
    with pytest.raises(ValueError, match='Resume provenance'):
        run(tmp_path/'inventory.json', tmp_path/'probe', lambda: None, resume=True)


def test_val_provenance_and_frozen_thresholds(tmp_path, experiment):
    e = experiment
    m3, det = setup_z(tmp_path, e)
    f = read_json(m3)
    f['category_precision']['Anatomical Inconsistency'] = dict(claimed=25, precision=21/25)
    m3.write_text(json.dumps(f))
    materialize('z2', e['manifest'], e['samples'], tmp_path/'original', tmp_path/'views', m3, det)
    fake = lambda *args: dict(q=.9, mass=.8)
    run(tmp_path/'views/inventory.json', tmp_path/'probe', lambda: fake)
    frozen, _ = analyze('z2', 'train', e['manifest'], e['samples'], e['groups'], tmp_path/'views/inventory.json',
        tmp_path/'probe', m3, tmp_path/'analysis', det, tmp_path/'selection.json', n=2)
    # Synthetic eligible additions are unsupported, so the real gate must fail.
    assert not frozen['gate']['passed']
    with pytest.raises(ValueError, match='failed gate'):
        authorize('z2', 'val', tmp_path/'analysis/frozen_rule.json')
    # A separate synthetic passing freeze tests the downstream provenance contract.
    frozen.pop('sha256')
    frozen['gate'] = dict(passed=True, reasons=[])
    frozen['selected']['policy']['tau'] = .95
    frozen['full_selected']['policy']['tau'] = .3
    frozen['sha256'] = digest(frozen)
    write_json(tmp_path/'synthetic_rule.json', frozen)
    rule = tmp_path/'synthetic_rule.json'
    materialize('z2', e['manifest'], e['samples'], tmp_path/'original', tmp_path/'valviews', m3, det, split='val', rule=rule)
    run(tmp_path/'valviews/inventory.json', tmp_path/'valprobe', lambda: fake, split='val', rule=rule)
    fields, csv = __import__('rd_hallucination.common', fromlist=['read_csv']).read_csv(e['groups'])
    write_csv(tmp_path/'overlap.csv', [dict(r, split='val') for r in csv], fields)
    with pytest.raises(ValueError, match='group overlap'):
        analyze('z2', 'val', e['manifest'], e['samples'], tmp_path/'overlap.csv', tmp_path/'valviews/inventory.json',
            tmp_path/'valprobe', m3, tmp_path/'badval', det, rule=rule, n=2)
    write_csv(tmp_path/'val.csv', [dict(r, split='val', group_id='val_'+r['group_id']) for r in csv], fields)
    _, report = analyze('z2', 'val', e['manifest'], e['samples'], tmp_path/'val.csv', tmp_path/'valviews/inventory.json',
        tmp_path/'valprobe', m3, tmp_path/'valanalysis', det, rule=rule, n=2)
    assert report['selected']['policy']['tau'] == .95
    assert report['full_selected']['policy']['tau'] == .3
    assert report['exploratory'] and 'grids' not in report
    inv = read_json(tmp_path/'valviews/inventory.json')
    inv['rule_sha256'] = 'other'
    (tmp_path/'valviews/inventory.json').write_text(json.dumps(inv))
    with pytest.raises(ValueError, match='provenance'):
        join_evidence('z2', e['manifest'], e['samples'], tmp_path/'valviews/inventory.json', tmp_path/'valprobe', m3, det, 'val', rule)


def test_five_image_smoke_is_bound_to_full_train_and_cannot_authorize_val(tmp_path, experiment):
    e = experiment
    m3, det = setup_z(tmp_path, e)
    f = read_json(m3)
    f['category_precision']['Anatomical Inconsistency'] = dict(claimed=25, precision=21/25)
    m3.write_text(json.dumps(f))
    samples = read_json(e['samples'])[:5]
    keys = set(sample_index(samples))
    items = [r for r in read_json(e['manifest']) if tuple(r['sample_key']) in keys]
    write_json(tmp_path/'smoke/samples.json', samples)
    write_json(tmp_path/'smoke/manifest.json', items)
    for k, (p, r) in record_files(det).items():
        if k in keys:
            write_json(tmp_path/'smokedet'/p.name, r)
    materialize('z2', tmp_path/'smoke/manifest.json', tmp_path/'smoke/samples.json', tmp_path/'original',
                tmp_path/'views', m3, tmp_path/'smokedet')
    run(tmp_path/'views/inventory.json', tmp_path/'probe', lambda: lambda *args: dict(q=.9))
    f, _ = analyze('z2', 'train', tmp_path/'smoke/manifest.json', tmp_path/'smoke/samples.json', e['groups'],
        tmp_path/'views/inventory.json', tmp_path/'probe', m3, tmp_path/'smokeanalysis', tmp_path/'smokedet',
        tmp_path/'selection.json', n=2, smoke_source=Path(e['manifest']).parent)
    assert f['smoke']
    with pytest.raises(ValueError, match='Smoke freezes'):
        authorize('z2', 'val', tmp_path/'smokeanalysis/frozen_rule.json')
