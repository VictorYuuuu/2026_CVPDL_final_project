"""Amendment 1: dual-column real collects and batch-aware identities."""
from pathlib import Path
import copy
import json
import subprocess
import sys

import pytest

from rd_hallucination.common import (ROOT, assert_same_sets, batch_of, identity, index_records,
                                     input_records, read_csv, records, write_csv)
from rd_hallucination import official  # disable bytecode before upstream imports
from rd_hallucination.tests.test_phase1 import response, mapped, mapping_text


def test_official_video_only_real_and_zero_fake(tmp_path):
    from inference.dataio.samples import resolve_media_column
    from inference.dataio.detection import load_detection_task_samples, DETECTION_PROMPTS
    assert resolve_media_column(['idx', 'real_image', 'real_video'], ('real',)) == ('image', 'real_image', 'real')
    assert resolve_media_column(['idx', 'real_video'], ('real',)) == ('video', 'real_video', 'real')
    task = tmp_path / 'vid_face_reenactment'
    task.mkdir()
    write_csv(task / 'fake_collect.csv', [], ['idx', 'fake_video'])
    write_csv(task / 'real_collect.csv', [dict(idx='007', real_video='sample.mp4')], ['idx', 'real_video'])
    (task / 'sample.mp4').write_bytes(b'synthetic video placeholder')
    loaded = load_detection_task_samples(task, verify_media=False)
    assert len(loaded) == 1
    assert loaded[0].sample_id == 'real-007' and loaded[0].label == 'real'
    assert loaded[0].modality == 'video'
    assert loaded[0].prompt == DETECTION_PROMPTS['video']
    assert loaded[0].relative_fake_path == 'vid_face_reenactment/sample.mp4'


@pytest.fixture
def dual(tmp_path):
    from rd_hallucination.manifest import build
    task = 'vid_face_reenactment'
    original = tmp_path / 'original' / task
    original.mkdir(parents=True)
    write_csv(original / 'collect.csv', [dict(idx='001', fake_video='fake.mp4')], ['idx', 'fake_video'])
    write_csv(original / 'real_collect.csv', [dict(idx='007', real_image=f'{task}/real.jpg', real_video=f'{task}/real.mp4'),
                                             dict(idx='999', real_image='excluded.jpg', real_video='excluded.mp4')],
              ['idx', 'real_image', 'real_video'])
    for name in ('fake.mp4', 'real.jpg', 'real.mp4'):
        (original / name).write_bytes(b'synthetic media; no decoding')
    val = tmp_path / 'val.csv'
    write_csv(val, [dict(sample_path=f'{task}/{n}', task=task, label=l, eval_real=e)
                    for n, l, e in [('real.mp4', 'real', '1'), ('fake.mp4', 'fake', '0'), ('real.jpg', 'real', '1')]],
              ['sample_path', 'task', 'label', 'eval_real'])
    out = tmp_path / 'manifest'
    source_before = {p.name: p.read_bytes() for p in original.glob('*.csv')}
    build(val, original.parent, out)
    assert source_before == {p.name: p.read_bytes() for p in original.glob('*.csv')}
    _, crosswalk = read_csv(out / 'crosswalk.csv')
    preds = [dict(response(task, '001', 'fake', 'Likely Manipulated', f'{task}/fake.mp4'), batch='main'),
             dict(response(task, 'real-007', 'real', 'Likely Authentic', f'{task}/real.jpg'), batch='main'),
             dict(response(task, 'real-007', 'real', 'Likely Manipulated', f'{task}/real.mp4'), batch='realvideo')]
    maps = [mapped(p, *arts) for p, arts in zip(preds, [('Blurriness',), ('Noise',), ()])]
    gt = tmp_path / 'gt'
    gt.mkdir()
    write_csv(gt / (task + '.csv'), [dict(question_id='001', sample_path=f'{task}/fake.mp4', Blurriness='detail', Noise='[]')],
              ['question_id', 'sample_path', 'Blurriness', 'Noise'])
    return dict(task=task, original=original, val=val, manifest=out, crosswalk=crosswalk,
                preds=preds, maps=maps, gt=gt, tmp=tmp_path)


def test_dual_collect_manifest_loader_and_a10_metadata(dual):
    from inference.dataio.detection import load_detection_task_samples, DETECTION_PROMPTS
    from rd_hallucination.acceptance import verify
    d = dual
    loaded = []
    for batch in ('main', 'realvideo'):
        folder = d['manifest'] / d['task'] if batch == 'main' else d['manifest'] / batch / d['task']
        samples = load_detection_task_samples(d['original'], verify_media=False,
                      collect_name=str(folder / 'fake_collect.csv'), real_collect_name=str(folder / 'real_collect.csv'))
        loaded += [dict(s.to_json(), batch=batch) for s in samples]
        if batch == 'realvideo':
            headers, rows = read_csv(folder / 'real_collect.csv')
            assert headers == ['idx', 'real_video'] and rows == [dict(idx='007', real_video='real.mp4')]
            assert not read_csv(folder / 'fake_collect.csv')[1]
            assert len(samples) == 1 and samples[0].prompt == DETECTION_PROMPTS['video']
        else:
            assert samples[1].modality == 'image' and samples[1].prompt == DETECTION_PROMPTS['image']
    assert len(index_records(d['preds'])) == 3
    assert {identity({'sample': r}) for r in loaded} == {identity(r) for r in d['preds']}
    assert_same_sets(crosswalk=[(r['batch'], r['sample_path']) for r in d['crosswalk']],
                     loaded=[(r['batch'], r['relative_fake_path']) for r in loaded])
    report = verify(d['val'], d['manifest'])
    assert report['type_b_N'] == 3 and report['type_a_N'] == 1 and report['missing_N'] == 0
    assert report['batch_counts']['realvideo']['fake_N'] == 0
    assert report['video_task_real_image_N'] == 1


def test_two_batch_a1_rejects_batch_and_path_swaps(dual):
    from rd_hallucination.check_sets import check
    d = dual
    loaded = [dict(p['sample'], batch=p['batch']) for p in d['preds']]
    report = check(d['val'], d['crosswalk'], loaded, d['preds'], d['maps'])
    assert report['N'] == 3 and report['sets_equal']
    assert check(d['val'], d['crosswalk'], loaded, d['preds'], d['maps'], view='official')['N'] == 2
    swapped = copy.deepcopy(d['maps'])
    swapped[1]['batch'], swapped[2]['batch'] = swapped[2]['batch'], swapped[1]['batch']
    with pytest.raises(ValueError):
        check(d['val'], d['crosswalk'], loaded, d['preds'], swapped)
    swapped = copy.deepcopy(d['maps'])
    for i, j in ((1, 2), (2, 1)):
        swapped[i]['sample']['media_meta']['source_relative_path'] = d['maps'][j]['sample']['media_meta']['source_relative_path']
    with pytest.raises(ValueError):
        check(d['val'], d['crosswalk'], loaded, d['preds'], swapped)


def test_merged_e2_and_both_accuracy_views(dual):
    from rd_hallucination.metrics import assemble, summarize
    from inference.eval_accuracy import evaluate_file
    d = dual
    rows = assemble(d['crosswalk'], d['preds'], d['maps'], d['gt'])
    report = summarize(rows, 'B')
    whole = [r for r in report if r.get('grouping', r['scope']) == 'all']
    acc = {r['view']: r for r in whole if r['metric'] == 'Acc'}
    assert acc['official-view (main only)']['N'] == 2 and acc['official-view (main only)']['Acc'] == 1
    assert acc['team-split view (main + realvideo)']['N'] == 3
    assert acc['team-split view (main + realvideo)']['Acc'] == pytest.approx(2/3)
    e2 = next(r for r in whole if r['metric'] == 'E2' and r['prediction'] == 'all')
    assert e2['N'] == 2 and e2['claim_rate'] == .5 and e2['mean_distinct_categories'] == .5
    assert whole[0]['detection_Acc'] == pytest.approx(2/3) and whole[0]['official_view_Acc'] == 1
    assert whole[0]['video_task_real_image_N'] == 1
    assert all(r['modality'] == 'video' for r in rows)
    assert next(r for r in rows if r['batch'] == 'realvideo')['gt_status'] == 'not-applicable'
    main = d['tmp'] / 'main_summary.json'
    main.write_text(json.dumps([p for p in d['preds'] if p['batch'] == 'main']))
    assert evaluate_file(main, strict=True)['accuracy'] == acc['official-view (main only)']['Acc']
    # Type-A stays main/fake only, and E1 explanatory metrics are unchanged.
    only_main = assemble([r for r in d['crosswalk'] if r['batch'] == 'main'], d['preds'][:2], d['maps'][:2], d['gt'])
    for metric in ('Cover', 'CHAIR', 'Hal', 'F0.5'):
        assert summarize(only_main, 'B')[0][metric] == whole[0][metric]


def test_two_batch_invalid_detection_counts_wrong(dual):
    from rd_hallucination.metrics import assemble, summarize
    d = dual
    d['preds'][2]['response'] = '[ERROR] invalid detection'
    rows = assemble(d['crosswalk'], d['preds'], d['maps'], d['gt'])
    acc = next(r for r in summarize(rows, 'B') if r['scope'] == 'all' and r['metric'] == 'Acc'
               and r['view'].startswith('team-split'))
    assert acc['Acc'] == pytest.approx(2/3) and acc['invalid_prediction_N'] == 1


def test_tagged_inputs_and_batch_bound_validation(dual):
    from rd_hallucination.validate import validate
    d = dual
    specs = []
    for batch in ('main', 'realvideo'):
        path = d['tmp'] / (batch + '.json')
        raw = [{k: v for k, v in p.items() if k != 'batch'} for p in d['maps'] if p['batch'] == batch]
        path.write_text(json.dumps(raw))
        specs.append(batch + '=' + str(path))
    loaded = input_records(specs)
    assert set(index_records(loaded)) == set(index_records(d['maps']))
    assert len(validate(loaded)) == 3
    for row in d['maps'][1:]:
        row['response'] = '[ERROR] identical failure'
    invalid = validate(d['maps'])
    main_failure = next(r for r in invalid if r['batch'] == 'main' and r['status'] == 'error')
    handled = [dict(main_failure, resolution='Handled main failure only')]
    result = validate(d['maps'], handled)
    assert next(r for r in result if r['batch'] == 'main' and r['status'] == 'error')['handled']
    assert not next(r for r in result if r['batch'] == 'realvideo')['handled']
    with pytest.raises(ValueError, match='conflict'):
        batch_of(dict(d['preds'][2], sample=dict(d['preds'][2]['sample'], batch='main')))


def test_batch_aware_repeatability_selection_and_audit(dual):
    from rd_hallucination.reliability import agreement, materialize_selection
    from rd_hallucination.audit import generate
    from openpyxl import load_workbook
    d = dual
    selected = materialize_selection(d['preds'], d['tmp'] / 'selection', n=3, by_label=True)
    assert len(selected) == 3 and len(index_records(records(d['tmp'] / 'selection'))) == 3
    assert (d['tmp'] / 'selection/main' / d['task'] / 'real-007.json').is_file()
    assert (d['tmp'] / 'selection/realvideo' / d['task'] / 'real-007.json').is_file()
    changed = copy.deepcopy(d['maps'])
    changed[2]['response'] = mapping_text('Noise')
    compared = agreement(d['maps'], changed)
    assert compared['N'] == 3 and compared['agreement'] == pytest.approx(80/81)
    assert compared['disagreements'][0]['batch'] == 'realvideo'
    file = d['tmp'] / 'audit.xlsx'
    assert len(generate(d['preds'], d['maps'], file, n=3)) == 3
    wb = load_workbook(file)
    reveal = wb['Mapper reveal']
    assert reveal.cell(1, 2).value == 'batch'
    assert {reveal.cell(i, 2).value for i in range(2, 5)} == {'main', 'realvideo'}
    assert reveal.sheet_state == 'hidden'
    swapped = copy.deepcopy(d['maps'])
    swapped[2]['sample']['media_meta']['source_relative_path'] = 'vid_face_reenactment/wrong.mp4'
    with pytest.raises(ValueError, match='path/identity'):
        agreement(d['maps'], swapped)


def test_batch_planners_separate_outputs_and_type_a(dual):
    from rd_hallucination.pipeline import commands
    d = dual
    planned = commands('detection', manifest=d['manifest'], run=d['tmp'] / 'run', cache_dir=d['tmp'] / 'cache')
    assert len(planned) == 2
    outputs = [Path(c[c.index('--output-root')+1]).name for c in planned]
    assert outputs == ['main', 'realvideo']
    rv = planned[1]
    assert '/realvideo/' in rv[rv.index('--real-collect-name')+1].replace('\\', '/')
    assert len(commands('type-a', manifest=d['manifest'], run=d['tmp'] / 'A', cache_dir=d['tmp'] / 'cache')) == 1
    with pytest.raises(ValueError, match='Type-A'):
        commands('type-a', manifest=d['manifest'], run=d['tmp'] / 'A', batch='realvideo', cache_dir=d['tmp'] / 'cache')
    for batch in ('main', 'realvideo'):
        mapper = commands('mapper', input_root='responses/' + batch, output='mapping', batch=batch, cache_dir=d['tmp'] / 'cache')[0]
        assert Path(mapper[mapper.index('--output-dir')+1]).name == batch
        converted = commands('convert', input_root='mapping/' + batch, output='eval', batch=batch)[0]
        assert Path(converted[converted.index('--output-root')+1]).name == batch
        assert '--prefer-source-id' in converted
    with pytest.raises(ValueError, match='main only'):
        commands('accuracy', input_root='rv', output='rv.csv', batch='realvideo')
    with pytest.raises(ValueError, match='Type-A'):
        commands('convert', input_root='rv', output='eval', kind='A', batch='realvideo')


def test_batch_cli_merge_metrics_and_a1(dual):
    d = dual
    pred_specs, map_specs, load_specs = [], [], []
    for batch in ('main', 'realvideo'):
        pred = d['tmp'] / (batch + '_preds.json')
        mapping = d['tmp'] / (batch + '_maps.json')
        loaded = d['tmp'] / ('loaded_' + batch)
        loaded.mkdir()
        selected = [p for p in d['preds'] if p['batch'] == batch]
        pred.write_text(json.dumps([{k: v for k, v in p.items() if k != 'batch'} for p in selected]))
        mapping.write_text(json.dumps([{k: v for k, v in p.items() if k != 'batch'} for p in d['maps'] if p['batch'] == batch]))
        (loaded / (d['task'] + '.json')).write_text(json.dumps([p['sample'] for p in selected]))
        pred_specs += ['--predictions', batch + '=' + str(pred)]
        map_specs += ['--mapping', batch + '=' + str(mapping)]
        load_specs += ['--loaded', batch + '=' + str(loaded)]
    result = subprocess.run([sys.executable, '-B', '-m', 'rd_hallucination.metrics', '--crosswalk',
                             str(d['manifest'] / 'crosswalk.csv'), *pred_specs, *map_specs, '--gt-root', str(d['gt']),
                             '--type', 'B', '--output', str(d['tmp'] / 'extra')], capture_output=True, text=True, cwd=ROOT)
    assert result.returncode == 0, result.stderr
    acc = json.loads((d['tmp'] / 'extra/accuracy_views.json').read_text())
    assert {r['N'] for r in acc if r['scope'] == 'all'} == {2, 3}
    result = subprocess.run([sys.executable, '-B', '-m', 'rd_hallucination.check_sets', '--val', str(d['val']),
                             '--crosswalk', str(d['manifest'] / 'crosswalk.csv'), *pred_specs, *map_specs, *load_specs,
                             '--output', str(d['tmp'] / 'A1.json')], capture_output=True, text=True, cwd=ROOT)
    assert result.returncode == 0, result.stderr
    assert json.loads((d['tmp'] / 'A1.json').read_text())['N'] == 3
