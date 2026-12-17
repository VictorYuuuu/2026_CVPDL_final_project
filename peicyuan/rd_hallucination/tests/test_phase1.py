import copy
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from rd_hallucination.common import ROOT, assert_same_sets, index_records, read_csv, records, write_csv
from rd_hallucination.manifest import build, select_val
from rd_hallucination.official import ARTIFACTS
from rd_hallucination.validate import classify, validate
from rd_hallucination.metrics import assemble, sample_scores, summarize
from rd_hallucination.reliability import agreement, stratified
from rd_hallucination.truncation import truncation_proxy
from rd_hallucination.pipeline import commands


def mapping_text(*positive):
    return json.dumps({k: k in positive for k in ARTIFACTS})


def response(task='img_editing', sid='007', label='fake', text='Likely Manipulated', path=None):
    return {'sample': {'task': task, 'sample_id': sid, 'label': label,
                       'relative_fake_path': path or f'{task}/{sid}.png'}, 'response': text}


def mapped(source, *positive):
    out = copy.deepcopy(source)
    out['sample']['media_meta'] = {'source_sample_task': source['sample']['task'],
                                  'source_sample_id': source['sample']['sample_id'],
                                  'source_relative_path': source['sample']['relative_fake_path'],
                                  'source_label': source['sample']['label'],
                                  'analysis_text': source['response']}
    out['sample']['sample_id'] = source['sample']['task'] + '__' + source['sample']['sample_id']
    out['response'] = mapping_text(*positive)
    return out


@pytest.mark.parametrize('task,column,real_column', [('img_editing', 'fake_image', 'real_image'),
                                                    ('vid_generation', 'fake_mp4', 'real_mp4'),
                                                    ('img_generation', 'fake_data', 'real_data')])
def test_manifest_official_loader_identity(tmp_path, task, column, real_column):
    from inference.dataio.detection import discover_detection_tasks, load_detection_samples
    from inference.dataio.perception import discover_perception_tasks, load_perception_samples
    media = tmp_path / 'original'
    task_dir = media / task
    task_dir.mkdir(parents=True)
    # Order differs from idx sort and val sort. One nested task prefix stays.
    write_csv(task_dir / 'fake_collect.csv', [
        {'idx': '009', column: f'{task}/z.bin', 'extra': 'keep'},
        {'idx': '100', column: 'excluded.bin', 'extra': 'skip'},
        {'idx': '002', column: f'{task}/{task}/a.bin', 'extra': 'keep2'}], ['idx', column, 'extra'])
    write_csv(task_dir / 'real_collect.csv', [
        {'idx': '009', real_column: f'{task}/r.bin'},
        {'idx': '003', real_column: 'not_eval.bin'}], ['idx', real_column])
    (task_dir / task).mkdir()
    for name in ('z.bin', 'r.bin', f'{task}/a.bin'):
        p = task_dir / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b'synthetic media placeholder; verification deliberately off')
    val = tmp_path / 'val.csv'
    write_csv(val, [dict(sample_path=f'{task}/{task}/a.bin', task=task, label='fake', eval_real='0'),
                    dict(sample_path=f'{task}/z.bin', task=task, label='fake', eval_real='0'),
                    dict(sample_path=f'{task}/r.bin', task=task, label='real', eval_real='1'),
                    dict(sample_path=f'{task}/not_eval.bin', task=task, label='real', eval_real='0')],
              ['sample_path', 'task', 'label', 'eval_real'])
    original = (task_dir / 'fake_collect.csv').read_bytes()
    out = tmp_path / 'filtered'
    report = build(val, media, out)
    _, filtered = read_csv(out / task / 'fake_collect.csv')
    assert [r['idx'] for r in filtered] == ['009', '002']
    assert [r[column] for r in filtered] == ['z.bin', f'{task}/a.bin']
    tasks = discover_detection_tasks(media)
    loaded_b = load_detection_samples(tasks, verify_media=False,
                                     collect_name=str(out / task / 'fake_collect.csv'),
                                     real_collect_name=str(out / task / 'real_collect.csv'))[task]
    loaded_a = load_perception_samples(discover_perception_tasks(media), verify_media=False,
                                      collect_name=str(out / task / 'fake_collect.csv'))[task]
    assert [s.sample_id for s in loaded_b] == ['009', '002', 'real-009']
    assert [s.sample_id for s in loaded_a] == ['009', '002']
    _, crosswalk = read_csv(out / 'crosswalk.csv')
    assert_same_sets(val=[r['sample_path'] for r in select_val(val)],
                     crosswalk=[r['sample_path'] for r in crosswalk],
                     loader=[s.relative_fake_path for s in loaded_b])
    assert {(r['task'], r['runner_sample_id']) for r in crosswalk} == {(s.task, s.sample_id) for s in loaded_b}
    assert sum(r['N'] for r in report) == 3
    assert (task_dir / 'fake_collect.csv').read_bytes() == original
    # Missing selected path must fail before creating any output.
    _, vals = read_csv(val)
    vals.append(dict(sample_path=f'{task}/missing.bin', task=task, label='fake', eval_real='0'))
    write_csv(tmp_path / 'bad_val.csv', vals, list(vals[0]))
    with pytest.raises(ValueError, match='not found'):
        build(tmp_path / 'bad_val.csv', media, tmp_path / 'bad_output')
    assert not (tmp_path / 'bad_output').exists()


def test_real_val_a1_population():
    selected = select_val(ROOT / 'baseline_data/splits/v1/val.csv')
    counts = Counter((r['task'][:3], r['label']) for r in selected)
    assert counts == {('img', 'fake'): 102, ('vid', 'fake'): 160, ('img', 'real'): 99, ('vid', 'real'): 181}
    assert len(selected) == 542
    assert sum(r['label'] == 'fake' for r in selected) == 262
    assert len({r['task'] for r in selected if r['task'].startswith('img_')}) == 5
    assert len({r['task'] for r in selected if r['task'].startswith('vid_')}) == 9


@pytest.mark.parametrize('text,status', [(mapping_text(), 'valid'),
    (json.dumps({ARTIFACTS[0]: False}), 'valid-equivalent'), ('[ERROR] synthetic', 'error'),
    ('', 'empty'), ('  ', 'empty'), ('{}', 'missing-keys'),
    (mapping_text() + '\n[ERROR] failed', 'error')],
    ids=['all-false', 'missing-key', 'error', 'empty', 'whitespace', 'empty-dict', 'error-with-complete-map'])
def test_validator_a3(text, status):
    assert classify(text)[0] == status


def test_validator_handled_is_specific():
    row = response(text='[ERROR] synthetic')
    assert not validate([row])[0]['handled']
    entry = dict(task='img_editing', runner_sample_id='007',
                 response_sha256=hashlib.sha256(row['response'].encode()).hexdigest(), resolution='Excluded and documented')
    assert validate([row], [entry])[0]['handled']
    entry['response_sha256'] = 'stale'
    assert not validate([row], [entry])[0]['handled']
    with pytest.raises(ValueError):
        validate([])


def test_metrics_hand_calculated_macro_empty_misclassification():
    a = sample_scores({'Blurriness'}, {'Blurriness', 'Noise'})
    assert a == {'Cover': .5, 'CHAIR': 0, 'Hal': 0, 'F0.5': pytest.approx(5/6)}
    b = sample_scores(set(), {'Noise'})
    assert b == {'Cover': 0, 'CHAIR': 1, 'Hal': 1, 'F0.5': 0}
    c = sample_scores({'Noise'}, {'Noise'}, classification_penalty=True)
    assert c == {'Cover': 1, 'CHAIR': 1, 'Hal': 1, 'F0.5': 0}
    assert all(v is None for v in sample_scores({'Noise'}, set()).values())
    assert summarize([], 'B')[0]['Cover'] is None
    assert summarize([], 'A')[0]['CHAIR'] is None


def fixture_population(tmp_path):
    preds = [response(sid='1'), response(sid='2'), response(sid='3', text='Likely Authentic'),
             response(sid='real-4', label='real', text='Likely Authentic'),
             response(sid='real-5', label='real', text='Likely Manipulated'),
             response(sid='6'), response(sid='7')]
    maps = [mapped(p, *arts) for p, arts in zip(preds, [('Blurriness',), (), ('Blurriness',), (), ('Noise', 'Blurriness'), (), ()])]
    cross = [dict(sample_path=p['sample']['relative_fake_path'], task='img_editing', modality='image',
                  runner_sample_id=p['sample']['sample_id'], label=p['sample']['label'],
                  eval_real='1' if p['sample']['label'] == 'real' else '0') for p in preds]
    gt = tmp_path / 'gt'
    gt.mkdir()
    write_csv(gt / 'img_editing.csv', [dict(question_id=sid, sample_path=f'img_editing/{sid}.png', Blurriness=bl, Noise=no)
                                      for sid, bl, no in [('1', 'detail', 'detail'), ('2', 'detail', '[]'), ('3', 'detail', '[]'), ('6', '[]', '[]')]],
              ['question_id', 'sample_path', 'Blurriness', 'Noise'])
    return preds, maps, cross, gt


def test_metrics_real_misclassified_gt_missing_empty(tmp_path):
    preds, maps, cross, gt = fixture_population(tmp_path)
    rows = assemble(cross, preds, maps, gt)
    summary = summarize(rows, 'B')
    e1 = summary[0]
    assert e1['subset_N'] == 4 and e1['N'] == 2
    assert e1['Cover'] == .25 and e1['CHAIR'] == .5 and e1['Hal'] == .5
    assert e1['F0.5'] == pytest.approx(5/12)
    assert e1['detection_Acc'] == pytest.approx(5/7)
    assert e1['gt_unmatched_N'] == 1 and e1['gt_zero_excluded_N'] == 1
    assert summary[1]['claim_rate'] == .5 and summary[1]['mean_distinct_categories'] == 1
    assert summary[2]['claim_rate'] == 0 and summary[3]['claim_rate'] == 1
    assert summary[4]['N'] == 0 and summary[4]['claim_rate'] is None
    assert rows[2]['CHAIR'] == 1  # Type-B false negative penalty
    fake_preds = [p for p in preds if p['sample']['label'] == 'fake']
    fake_maps = [m for m in maps if m['sample']['label'] == 'fake']
    rows_a = assemble(cross, fake_preds, fake_maps, gt, 'A')
    assert rows_a[2]['CHAIR'] == 0  # Type-A has no classification penalty
    assert summarize(rows_a, 'A')[0]['CHAIR'] == pytest.approx(1/3)
    maps[0]['response'] = '{}'
    with pytest.raises(ValueError, match='Unresolved'):
        assemble(cross, preds, maps, gt)


def test_a1_equal_counts_are_not_equal_sets():
    with pytest.raises(ValueError, match='missing'):
        assert_same_sets(val=['img_x/a'], mapping=['img_x/b'])
    with pytest.raises(ValueError, match='duplicate'):
        assert_same_sets(val=['img_x/a', 'img_x/a'])


def test_repeatability_sampling_and_one_cell_change():
    rows = [response(task=t, sid=str(i), label=l) for t in ('img_editing', 'vid_generation')
            for l in ('fake', 'real') for i in range(60)]
    # IDs must be unique within task, including fake/real IDs.
    for r in rows:
        if r['sample']['label'] == 'real':
            r['sample']['sample_id'] = 'real-' + r['sample']['sample_id']
    chosen = stratified(rows, 100)
    assert [r['sample']['sample_id'] for r in chosen] == [r['sample']['sample_id'] for r in stratified(list(reversed(rows)), 100)]
    audit = stratified(rows, 50, by_label=True)
    assert len({(r['sample']['task'], r['sample']['label']) for r in audit}) == 4
    a = [mapped(r) for r in chosen]
    b = copy.deepcopy(a)
    b[0]['response'] = mapping_text(ARTIFACTS[0])
    report = agreement(a, b)
    assert report['agreement'] == pytest.approx(2699/2700)
    assert len(report['disagreements']) == 1
    with pytest.raises(ValueError):
        agreement(a, b[:-1])


def test_truncation_proxy_fake_tokenizer():
    class Fake:
        def encode(self, text, add_special_tokens):
            assert add_special_tokens is False
            return text.split()
    assert not truncation_proxy('a ' * 250, Fake(), 256)['near_limit_proxy']
    assert truncation_proxy('a ' * 251, Fake(), 256)['near_limit_proxy']
    assert truncation_proxy('a ' * 507, Fake(), 512)['near_limit_proxy']


def test_audit_blind_and_reveal(tmp_path):
    from rd_hallucination.audit import generate
    from openpyxl import load_workbook
    preds = [response(sid=str(i), label='fake' if i % 2 else 'real', text='=not_a_formula') for i in range(60)]
    maps = [mapped(p, 'Noise') for p in preds]
    file = tmp_path / 'audit.xlsx'
    selected = generate(preds, maps, file)
    wb = load_workbook(file)
    assert len(selected) == 50
    assert wb['Blind audit'].max_row == 51
    assert wb['Mapper reveal'].sheet_state == 'hidden'
    assert wb['Definitions'].max_row == 30
    assert wb['Blind audit']['B2'].data_type == 's'
    assert all(wb['Blind audit'].cell(2, col).value is None for col in range(3, 30))
    assert wb['Mapper reveal'].cell(2, 8).value is True  # Noise; batch is now part of hidden identity
    assert len(wb['Blind audit'].data_validations.dataValidation) == 1


def test_official_converter_and_scorer_synthetic(tmp_path):
    from inference import convert_mapping_result_to_eval_csv as converter
    from inference.cal_score import CoverCalculator
    preds, maps, cross, gt = fixture_population(tmp_path)
    src = tmp_path / 'mapping'
    src.mkdir()
    for i, row in enumerate(maps):
        (src / f'{i}.json').write_text(json.dumps(row), encoding='utf-8')
    out = tmp_path / 'eval'
    cmd = [sys.executable, '-B', str(Path(converter.__file__)), '--input-root', str(src),
           '--output-root', str(out), '--model', 'synthetic', '--benchmark', 'typeb_oeq', '--prefer-source-id']
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    _, converted = read_csv(out / 'image/typeb_oeq/models/synthetic/img_editing.csv')
    assert_same_sets(crosswalk=[r['sample_path'] for r in cross], converted=[r['sample_path'] for r in converted])
    assert {r['question_id'] for r in converted} == {r['runner_sample_id'] for r in cross}
    official = CoverCalculator(out, gt).run()[0]
    rows = assemble(cross, preds, maps, gt)
    scored = [r for r in rows if r['CHAIR'] is not None]
    for actual, key in [('macro_cover', 'Cover'), ('macro_chair', 'CHAIR'), ('hal_rate', 'Hal'), ('macro_f_beta', 'F0.5')]:
        assert official[actual] == pytest.approx(sum(r[key] for r in scored)/len(scored))


def test_pipeline_frozen_flags_and_no_execution(tmp_path):
    (tmp_path / 'manifest_config.json').write_text(json.dumps({'benchmark_root': 'original', 'tasks': ['img_editing']}))
    b = commands('detection', manifest=tmp_path, run='new_run', cache_dir=tmp_path / 'cache')[0]
    a = commands('type-a', manifest=tmp_path, run='new_run_a', cache_dir=tmp_path / 'cache')[0]
    assert b[b.index('--max-new-tokens')+1] == '256'
    assert a[a.index('--max-new-tokens')+1] == '512'
    assert b[b.index('--seed')+1] == '42'
    assert b[b.index('--video-max-frames')+1] == '16'
    assert '--max-samples' not in b
    mapper = commands('mapper', input_root='preds', output='maps', cache_dir=tmp_path / 'cache')[0]
    assert mapper[mapper.index('--backend')+1] == 'local'
    assert mapper[mapper.index('--model-id')+1] == 'Qwen/Qwen3-8B'
    assert mapper[mapper.index('--analysis-field')+1] == 'response'
    assert '--prefer-source-id' in commands('convert', input_root='maps', output='eval')[0]
    acc = commands('accuracy', input_root='model_summaries', output='accuracy.csv')[0]
    assert '--strict' in acc and '--recursive' not in acc
    result = subprocess.run([sys.executable, '-B', '-m', 'rd_hallucination.run_mapper', '--dry-run',
                             '--input-root', 'preds', '--output', 'maps', '--cache-dir', str(tmp_path / 'cache')], capture_output=True, text=True, cwd=ROOT)
    assert result.returncode == 0 and 'Qwen/Qwen3-8B' in result.stdout


def test_validation_cli_exit_codes_and_handled(tmp_path):
    src = tmp_path / 'mapping.json'
    row = response(text='[ERROR] simulated failure')
    src.write_text(json.dumps([row]), encoding='utf-8')
    args = [sys.executable, '-B', '-m', 'rd_hallucination.validate', '--input', str(src)]
    result = subprocess.run(args + ['--output', str(tmp_path / 'invalid.json')], capture_output=True, text=True, cwd=ROOT)
    assert result.returncode == 1
    report = json.loads((tmp_path / 'invalid.json').read_text())
    assert report[0]['status'] == 'error'
    handled = tmp_path / 'handled.json'
    handled.write_text(json.dumps([dict(task='img_editing', runner_sample_id='007',
                                       response_sha256=report[0]['response_sha256'], resolution='Documented exclusion')]))
    result = subprocess.run(args + ['--output', str(tmp_path / 'handled_report.json'), '--handled-list', str(handled)],
                            capture_output=True, text=True, cwd=ROOT)
    assert result.returncode == 0, result.stderr
    row['response'] = mapping_text()
    src.write_text(json.dumps([row]))
    result = subprocess.run(args + ['--output', str(tmp_path / 'valid.json')], capture_output=True, text=True, cwd=ROOT)
    assert result.returncode == 0


def test_strict_record_reader_no_silent_drop_or_duplicates(tmp_path):
    row = response()
    (tmp_path / 'one.json').write_text(json.dumps(row))
    (tmp_path / 'img_editing.json').write_text(json.dumps([row]))
    (tmp_path / 'summary__img_editing.json').write_text(json.dumps([row]))
    assert records(tmp_path) == [row]
    assert records(tmp_path / 'img_editing.json') == [row]
    with pytest.raises(ValueError, match='Duplicate'):
        index_records([row, row])
    (tmp_path / 'malformed.json').write_text('{bad')
    with pytest.raises(json.JSONDecodeError):
        records(tmp_path)


def test_repeatability_selection_tree_and_cli_filter(tmp_path):
    from rd_hallucination.reliability import materialize_selection
    preds = [response(task=t, sid=str(i)) for t in ('img_editing', 'vid_generation') for i in range(60)]
    selected = materialize_selection(preds, tmp_path / 'selection', 100)
    assert len(records(tmp_path / 'selection')) == 100
    _, selection = read_csv(tmp_path / 'selection/selection.csv')
    assert {(r['batch'], r['task'], r['runner_sample_id']) for r in selection} == set(index_records(selected))
    first = tmp_path / 'first.json'
    second = tmp_path / 'second.json'
    first.write_text(json.dumps([mapped(r) for r in preds]))
    second.write_text(json.dumps([mapped(r) for r in selected]))
    result = subprocess.run([sys.executable, '-B', '-m', 'rd_hallucination.reliability', 'compare',
                             '--first', str(first), '--second', str(second),
                             '--selection', str(tmp_path / 'selection/selection.csv'),
                             '--output', str(tmp_path / 'agreement.json')], capture_output=True, text=True, cwd=ROOT)
    assert result.returncode == 0, result.stderr
    report = json.loads((tmp_path / 'agreement.json').read_text())
    assert report['N'] == 100 and report['agreement'] == 1
    with pytest.raises(ValueError, match='population'):
        stratified(preds[:3], 100)
    with pytest.raises(ValueError, match='stratum'):
        stratified(preds, 1)


def test_a1_full_identity_pairing(tmp_path):
    from rd_hallucination.check_sets import check
    preds, maps, cross, gt = fixture_population(tmp_path)
    val = tmp_path / 'val.csv'
    write_csv(val, [dict(sample_path=r['sample_path'], task=r['task'], label=r['label'], eval_real=r['eval_real']) for r in cross],
              ['sample_path', 'task', 'label', 'eval_real'])
    loaded = [p['sample'] for p in preds]
    assert check(val, cross, loaded, preds, maps)['N'] == 7
    # Swapped pairings have equal path sets and equal ID sets but must fail.
    swapped = copy.deepcopy(maps)
    for i, j in [(0, 1), (1, 0)]:
        swapped[i]['sample']['media_meta']['source_relative_path'] = maps[j]['sample']['media_meta']['source_relative_path']
    with pytest.raises(ValueError, match='pair'):
        check(val, cross, loaded, preds, swapped)
    with pytest.raises(ValueError, match='differ'):
        assemble(cross, preds[:-1], maps, gt)


def test_metrics_uses_only_shared_artifact_columns(tmp_path):
    gt = tmp_path / 'gt'
    gt.mkdir()
    pred = response()
    write_csv(gt / 'img_editing.csv', [dict(question_id='007', sample_path='img_editing/007.png',
                                           Blurriness='detail', unrecognized_metadata='not an artifact')],
              ['question_id', 'sample_path', 'Blurriness', 'unrecognized_metadata'])
    cross = [dict(task='img_editing', runner_sample_id='007', sample_path='img_editing/007.png',
                  label='fake', modality='image', eval_real='0')]
    row = assemble(cross, [pred], [mapped(pred, 'Blurriness', 'Noise')], gt)[0]
    assert row['gt_artifacts'] == ['Blurriness']
    assert row['Cover'] == 1 and row['CHAIR'] == 0


def test_metrics_cli_na_and_per_sample_csv(tmp_path):
    preds, maps, cross, gt = fixture_population(tmp_path)
    write_csv(tmp_path / 'crosswalk.csv', cross, list(cross[0]))
    (tmp_path / 'preds.json').write_text(json.dumps(preds))
    (tmp_path / 'maps.json').write_text(json.dumps(maps))
    result = subprocess.run([sys.executable, '-B', '-m', 'rd_hallucination.metrics',
                             '--crosswalk', str(tmp_path / 'crosswalk.csv'), '--predictions', str(tmp_path / 'preds.json'),
                             '--mapping', str(tmp_path / 'maps.json'), '--gt-root', str(gt), '--type', 'B',
                             '--output', str(tmp_path / 'extra')], capture_output=True, text=True, cwd=ROOT)
    assert result.returncode == 0, result.stderr
    _, summary = read_csv(tmp_path / 'extra/extra_metrics.csv')
    assert any(r['group'] == 'video' and r['Cover'] == 'N/A' for r in summary)
    _, per_sample = read_csv(tmp_path / 'extra/per_sample.csv')
    assert len(per_sample) == len(cross)
    assert json.loads(per_sample[0]['mapped_artifacts']) == ['Blurriness']


@pytest.mark.parametrize('idx', ['', '009'])
def test_manifest_refuses_unstable_or_duplicate_ids(tmp_path, idx):
    task_dir = tmp_path / 'original/img_editing'
    task_dir.mkdir(parents=True)
    write_csv(task_dir / 'fake_collect.csv', [dict(idx=idx, fake_image='a.png'), dict(idx=idx, fake_image='b.png')], ['idx', 'fake_image'])
    write_csv(tmp_path / 'val.csv', [dict(sample_path='img_editing/' + n, task='img_editing', label='fake', eval_real='0')
                                    for n in ('a.png', 'b.png')], ['sample_path', 'task', 'label', 'eval_real'])
    with pytest.raises(ValueError, match='idx missing' if not idx else 'Duplicate runner'):
        build(tmp_path / 'val.csv', tmp_path / 'original', tmp_path / 'filtered')
    assert not (tmp_path / 'filtered').exists()


@pytest.mark.parametrize('kind', ['A', 'B'])
def test_e1_e3_differential_official_scoring(tmp_path, kind):
    from inference.cal_score import CoverCalculator
    preds, maps, cross, gt = fixture_population(tmp_path)
    assembled = assemble(cross, preds, maps, gt)
    if kind == 'A':
        selected = [r for r in assembled if r['label'] == 'fake']
    else:
        selected = [r for r in assembled if r['label'] == 'fake' and r['prediction'] == 'Likely Manipulated']
    out = tmp_path / 'eval'
    task_file = out / f'image/type{kind.lower()}_oeq/models/synthetic/img_editing.csv'
    cols = ['question_id', 'sample_path', 'source_label', 'detection_prediction'] + list(ARTIFACTS)
    write_csv(task_file, [dict(question_id=r['runner_sample_id'], sample_path=r['sample_path'], source_label=r['label'],
                               detection_prediction=r['prediction'], **{k: str(k in r['mapped_artifacts']) for k in ARTIFACTS}) for r in selected], cols)
    official = CoverCalculator(out, gt).run()[0]
    pindex, mindex = index_records(preds), index_records(maps)
    rows = assemble(cross if kind == 'A' else [r for r in cross if (r['task'], r['runner_sample_id']) in
                    {(r['task'], r['runner_sample_id']) for r in selected}],
                    [pindex[('main', r['task'], r['runner_sample_id'])] for r in selected],
                    [mindex[('main', r['task'], r['runner_sample_id'])] for r in selected], gt, kind)
    extra = summarize(rows, kind)[0]
    assert extra['CHAIR'] == pytest.approx(official['macro_chair'])
    assert extra['Hal'] == pytest.approx(official['hal_rate'])
    if kind == 'B':
        assert extra['Cover'] == pytest.approx(official['macro_cover'])
        assert extra['F0.5'] == pytest.approx(official['macro_f_beta'])
