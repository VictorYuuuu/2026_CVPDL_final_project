import copy
import hashlib
import json
from pathlib import Path

import pytest

from rd_hallucination.common import (crosswalk_identity, input_records, read_csv, write_csv, write_json)
from rd_hallucination.m3_apply import apply
from rd_hallucination.m3_analyze import analyze
from rd_hallucination.m3_common import read_json
from rd_hallucination.m3_project import MODEL, project, record_files
from rd_hallucination.metrics import assemble
from rd_hallucination.official import get_prediction
from rd_hallucination.p0 import prepare_claims, select_claim_samples
from rd_hallucination.tests.test_phase1 import fixture_population, mapped, response
from rd_hallucination.tests.test_m3_analysis import experiment


def tree_fixture(tmp_path):
    tmp_path.mkdir(parents=True, exist_ok=True)
    preds, maps, cross, gt = fixture_population(tmp_path)
    for p in preds:
        p['sample']['modality'] = 'image'
        write_json(tmp_path/'B/models'/MODEL/'img_editing'/(p['sample']['sample_id']+'.json'), p)
    # One handled invalid record, carrying a True claim, must remain byte-identical.
    maps[-1]['response'] = '{"Noise": True}\n[ERROR] handled synthetic'
    for i, m in enumerate(maps):
        write_json(tmp_path/'mapB'/(str(i)+'.json'), m)
    handled = [dict(task='img_editing', runner_sample_id='7', response_sha256=hashlib.sha256(maps[-1]['response'].encode()).hexdigest(),
                    resolution='Synthetic acknowledged invalid')]
    cross = [dict(r, batch='main') for r in cross]
    write_csv(tmp_path/'cross.csv', cross, list(cross[0]))
    fields = ['sample_path','task','label','group_id','split','eval_real']
    split = [dict(sample_path=r['sample_path'], task=r['task'], label=r['label'], group_id=str(i), split='val', eval_real=r['eval_real']) for i,r in enumerate(cross)]
    write_csv(tmp_path/'val.csv', split, fields)
    return preds, maps, cross, gt, handled


def test_project_source_checks_byte_identity_loaded_sets_and_val_prepare(tmp_path):
    preds, maps, cross, gt, handled = tree_fixture(tmp_path)
    # Extra full-run sample is excluded, even with an overlapping task.
    extra = response(sid='999')
    write_json(tmp_path/'B/models'/MODEL/'img_editing/999.json', extra)
    write_json(tmp_path/'mapB/999.json', mapped(extra, 'Noise'))
    out = tmp_path/'projected'
    provenance = project(tmp_path/'cross.csv', tmp_path/'B', tmp_path/'mapB', out, handled)
    assert len(provenance) == len(cross)*2
    assert len(input_records(out/'B/main/models'/MODEL)) == len(cross)
    assert len(input_records(out/'mapB/main')) == len(cross)
    projected = record_files(out/'mapB/main')
    original = record_files(tmp_path/'mapB')
    assert all(path.read_bytes() == original[k][0].read_bytes() for k,(path,_) in projected.items())
    prepare_claims(out/'crosswalk.csv', [out/'B/main/models'/MODEL], [out/'mapB/main'], gt, tmp_path/'claims',
                   handled, population='val', val_csv=tmp_path/'val.csv')
    samples = read_json(tmp_path/'claims/samples.json')
    assert len(samples) == len(cross)
    assert samples[-1]['validation_status'] == 'error' and samples[-1]['handled']
    # A source-path swap with unchanged identity sets must fail.
    file = next((tmp_path/'B').rglob('1.json'))
    row = read_json(file)
    row['sample']['relative_fake_path'] = cross[1]['sample_path']
    file.write_text(json.dumps(row))
    with pytest.raises(ValueError, match='source-path'):
        project(tmp_path/'cross.csv', tmp_path/'B', tmp_path/'mapB', tmp_path/'bad', handled)
    assert not (tmp_path/'bad').exists()


def test_projection_missing_duplicate_and_unhandled(tmp_path):
    preds, maps, cross, gt, handled = tree_fixture(tmp_path)
    with pytest.raises(ValueError, match='Unresolved'):
        project(tmp_path/'cross.csv', tmp_path/'B', tmp_path/'mapB', tmp_path/'bad')
    write_json(tmp_path/'mapB/duplicate.json', maps[0])
    with pytest.raises(ValueError, match='Duplicate'):
        project(tmp_path/'cross.csv', tmp_path/'B', tmp_path/'mapB', tmp_path/'dup', handled)
    (tmp_path/'mapB/duplicate.json').rename(tmp_path/'mapB/duplicate.saved')
    with pytest.raises(ValueError, match='Missing'):
        project(tmp_path/'cross.csv', tmp_path/'empty', tmp_path/'mapB', tmp_path/'missing', handled)


def test_category_application_preserves_handled_bytes_detector_and_converter_metadata(tmp_path):
    from inference.convert_mapping_result_to_eval_csv import _extract_source_metadata
    preds, maps, cross, gt, handled = tree_fixture(tmp_path)
    prepare_claims(tmp_path/'cross.csv', [tmp_path/'B/models'/MODEL], [tmp_path/'mapB'], gt, tmp_path/'claims',
                   handled, population='val', val_csv=tmp_path/'val.csv')
    rule = dict(schema='M3-frozen-r2', m3_allowed=False, category_allowed=True,
                selected_category=dict(policy=dict(family='category', rho=.5)),
                category_precision={'Noise': {'precision':0.}, 'Blurriness':{'precision':0.}})
    write_json(tmp_path/'rule.json', rule)
    before = {p: p.read_bytes() for p in (tmp_path/'B').rglob('*.json')}
    prov = apply(tmp_path/'rule.json', tmp_path/'claims/manifest.json', tmp_path/'claims/samples.json',
                 tmp_path/'mapB', tmp_path/'applied', 'category', handled=handled)
    source = record_files(tmp_path/'mapB')
    result = record_files(tmp_path/'applied/mapB/main')
    for key, (path, rec) in result.items():
        assert rec['sample'] == source[key][1]['sample']
        assert _extract_source_metadata(rec['sample']) == _extract_source_metadata(source[key][1]['sample'])
        detector = next(p for p in preds if p['sample']['sample_id'] == key[2])
        assert get_prediction({'response':rec['sample']['media_meta']['analysis_text']}) == get_prediction(detector)
    badkey = ('main','img_editing','7')
    assert result[badkey][0].read_bytes() == source[badkey][0].read_bytes()
    assert not next(r for r in prov if tuple(r['key']) == badkey)['eligible']
    assert all(p.read_bytes() == b for p,b in before.items())
    baseline = assemble(cross, preds, maps, gt, handled=handled)
    changed = assemble(cross, preds, [r for _,r in result.values()], gt, handled=handled)
    assert [r['prediction'] for r in baseline] == [r['prediction'] for r in changed]
    assert [r['detection_correct'] for r in baseline] == [r['detection_correct'] for r in changed]
    assert next(r for r in changed if r['runner_sample_id']=='1')['CHAIR'] == 1.
    with pytest.raises(ValueError, match='does not qualify'):
        apply(tmp_path/'rule.json', tmp_path/'claims/manifest.json', tmp_path/'claims/samples.json',
              tmp_path/'mapB', tmp_path/'forbidden_m3', 'm3')


def test_m3_apply_uses_evaluated_split_scores_and_random_matching(tmp_path, experiment):
    e = experiment
    frozen, _ = analyze(e['manifest'], e['samples'], e['runs'], e['groups'], e['inventory'], tmp_path/'analysis', 10)
    samples = read_json(e['samples'])
    for sample in samples:
        p = response(sid=sample['runner_sample_id'], path=sample['sample_path'])
        write_json(tmp_path/'maps'/(sample['runner_sample_id']+'.json'), mapped(p, *sample['mapped_artifacts']))
    args = (tmp_path/'analysis/frozen_rule.json', e['manifest'], e['samples'], tmp_path/'maps')
    prov = apply(*args, tmp_path/'m3', runs={k:e['runs'][k] for k in ('orig','blur')}, inventory=e['inventory'])
    random_prov = apply(*args, tmp_path/'random', 'random_matched', runs={k:e['runs'][k] for k in ('orig','blur')}, inventory=e['inventory'], seed=0)
    assert all(p['dropped'] == ['Blurriness'] for p in prov)
    assert all(len(a['dropped'])==len(b['dropped']) for a,b in zip(prov,random_prov))
    with pytest.raises(ValueError, match='required'):
        apply(*args, tmp_path/'missing_scores')
    # Same frozen rule, new split q_blur makes all contrasts zero; no train scores reused.
    for file in (e['runs']['blur']/'records').glob('*.json'):
        row = read_json(file)
        row['q'] = .9
        file.write_text(json.dumps(row))
    prov = apply(*args, tmp_path/'new_scores', runs={k:e['runs'][k] for k in ('orig','blur')}, inventory=e['inventory'])
    assert all(len(p['dropped'])==2 for p in prov)


def test_train_selection_disjoint_audit_and_val_population_errors(tmp_path):
    fields = ['sample_path','task','label','eval_real','group_id','split']
    train = dict(sample_path='img_editing/x.jpg', task='img_editing', label='fake', eval_real='0', group_id='g1', split='train')
    write_csv(tmp_path/'train_images.csv', [train], fields)
    for name in ('val','test_id','test_ood'):
        write_csv(tmp_path/(name+'.csv'), [dict(train, group_id='other', split=name)], fields)
    select_claim_samples(tmp_path/'train_images.csv', tmp_path/'ok', 1)
    assert read_json(tmp_path/'ok/selection.json')['group_overlap'] == dict(val=0,test_id=0,test_ood=0)
    file = tmp_path/'val.csv'
    file.write_text(file.read_text().replace('other','g1'))
    with pytest.raises(ValueError, match='group overlap'):
        select_claim_samples(tmp_path/'train_images.csv', tmp_path/'bad', 1)
    assert not (tmp_path/'bad').exists()
    _, maps, cross, gt, handled = tree_fixture(tmp_path/'validation')
    with pytest.raises(ValueError, match='with --val-csv'):
        prepare_claims(tmp_path/'validation/cross.csv', [], [], gt, tmp_path/'none', population='val')
    with pytest.raises(ValueError, match='Only train'):
        prepare_claims(tmp_path/'validation/cross.csv', [], [], gt, tmp_path/'wrong', train=tmp_path/'validation/val.csv')
