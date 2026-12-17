"""M2 aggregator: synthetic sampled runs, official parsers/converter/eval_accuracy on the output."""
import csv
import importlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from rd_hallucination import m2_aggregate as agg
from rd_hallucination.common import OFFICIAL, input_records
from rd_hallucination.m2_report import build_report
from rd_hallucination.official import ARTIFACTS, parse_artifact_map
from rd_hallucination.validate import validate

MODEL = 'Qwen3-VL-8B-Instruct'
FAKE, AUTH = 'Likely Manipulated.\nBody.', 'Likely Authentic.\nBody.'
A, B, C, D = ARTIFACTS[0], ARTIFACTS[1], ARTIFACTS[2], ARTIFACTS[3]


def checklist(*positive):
    return json.dumps({a: 'True' if a in positive else 'False' for a in ARTIFACTS})


def det(task, sid, text, label='fake', seed=1, sample_index=0):
    return {'model_id': 'Qwen/Qwen3-VL-8B-Instruct', 'latency_ms': 1.0, 'final_seed': seed, 'response': text,
            'm2_sampling': {'sample_index': sample_index, 'seed': seed, 'do_sample': True},
            'sample': {'task': task, 'sample_id': sid, 'modality': task[:3], 'label': label,
                       'relative_fake_path': f'{task}/{sid}.bin', 'fake_path': f'/media/{task}/{sid}.bin',
                       'media_meta': None}}


def mapped(d, text, path):
    s = d['sample']
    return {'model_id': 'Qwen/Qwen3-8B', 'response': text,
            'sample': {'task': s['task'], 'sample_id': f"{s['task']}__{s['sample_id']}", 'modality': 'text',
                       'label': 'analysis', 'fake_path': str(path), 'relative_fake_path': f"models/{MODEL}/{s['task']}/{s['sample_id']}.json",
                       'media_meta': {'source_sample_task': s['task'], 'source_sample_id': s['sample_id'],
                                      'source_label': s['label'], 'source_relative_path': s['relative_fake_path'],
                                      'analysis_text': d['response'], 'source_record_path': str(path)}}}


def put(root, batch, d, map_text):
    task, sid = d['sample']['task'], d['sample']['sample_id']
    dpath = root / 'B' / batch / 'models' / MODEL / task / f'{sid}.json'
    dpath.parent.mkdir(parents=True, exist_ok=True)
    dpath.write_text(json.dumps(d), encoding='utf-8')
    (dpath.parent.parent / f'{task}.json').write_text(json.dumps([d]), encoding='utf-8')  # summary list
    if map_text is not None:
        m = mapped(d, map_text, dpath)
        mpath = root / 'mapB' / batch / f'{task}__{sid}.json'
        mpath.parent.mkdir(parents=True, exist_ok=True)
        mpath.write_text(json.dumps(m), encoding='utf-8')


def build(tmp_path, per_sample, batch='main', task='img_editing', sid='007', label='fake'):
    """per_sample: list of (detection text, mapper text or None) -> sample dirs."""
    dirs = []
    for i, (text, map_text) in enumerate(per_sample):
        root = tmp_path / f's{i}'
        put(root, batch, det(task, sid, text, label, seed=1000 + i, sample_index=i), map_text)
        dirs.append(root)
    return dirs


def run(tmp_path, per_sample, k=2, **kw):
    dirs = build(tmp_path, per_sample, **kw)
    out = tmp_path / 'agg'
    report = agg.aggregate(dirs, out, k)
    return out, report


def only(out, kind, batch='main'):
    root = out / ('B' if kind == 'det' else 'mapB') / batch
    files = [f for f in root.rglob('*.json') if f.parent.name != 'models' and not f.name.startswith('summary__')
             and not isinstance(json.loads(f.read_text(encoding='utf-8')), list)]
    assert len(files) == 1
    return json.loads(files[0].read_text(encoding='utf-8'))


def kept_of(map_rec):
    parsed = parse_artifact_map(map_rec['response'])
    assert set(parsed) == set(ARTIFACTS)  # complete 27-key checklist
    return [a for a in ARTIFACTS if parsed[a]]


def test_majority_vote_and_artifact_threshold(tmp_path):
    out, _ = run(tmp_path, [(FAKE, checklist(A, B)), (FAKE, checklist(A, C)), (AUTH, checklist(A, B, C, D))], k=2)
    d, m = only(out, 'det'), only(out, 'map')
    assert agg.verdict_of(d['response']) == 'Likely Manipulated' and d['response'].startswith('Likely Manipulated.')
    # Authentic sample is not an artifact voter: B,C only have 1 vote; D 0; A has 2.
    assert kept_of(m) == [A]
    prov = d['m2_provenance']
    assert prov['N'] == 3 and prov['k'] == 2 and prov['n_eligible'] == 2
    assert prov['artifact_votes'] == {A: 2, B: 1, C: 1}
    assert [s['verdict'] for s in prov['samples']] == ['Likely Manipulated', 'Likely Manipulated', 'Likely Authentic']
    assert 'm2_sampling' not in d  # per-sample tags only live in provenance


def test_k_is_configurable(tmp_path):
    per = [(FAKE, checklist(A, B)), (FAKE, checklist(A, C)), (FAKE, checklist(A))]
    assert kept_of(only(run(tmp_path / 'k1', per, k=1)[0], 'map')) == [A, B, C]
    assert kept_of(only(run(tmp_path / 'k3', per, k=3)[0], 'map')) == [A]
    with pytest.raises(ValueError):
        agg.aggregate(build(tmp_path / 'bad', per), tmp_path / 'bad_out', 4)


def test_authentic_majority_gives_all_false(tmp_path):
    out, _ = run(tmp_path, [(AUTH, checklist()), (AUTH, checklist()), (FAKE, checklist(A, B, C))], k=1)
    d, m = only(out, 'det'), only(out, 'map')
    assert agg.verdict_of(d['response']) == 'Likely Authentic'
    assert kept_of(m) == []  # the lone Manipulated sample's artifacts are discarded
    assert set(parse_artifact_map(m['response'])) == set(ARTIFACTS)


def test_tie_goes_to_manipulated_and_invalid_does_not_vote(tmp_path):
    out, _ = run(tmp_path / 't', [(FAKE, checklist(A)), (AUTH, checklist())], k=1)
    assert agg.verdict_of(only(out, 'det')['response']) == 'Likely Manipulated'
    assert kept_of(only(out, 'map')) == [A]
    # one valid Authentic + two invalid -> Authentic (invalids neither vote nor force a tie)
    out2, _ = run(tmp_path / 'i', [(AUTH, checklist()), ('no verdict here', checklist(A)), ('', checklist(A))], k=1)
    d = only(out2, 'det')
    assert agg.verdict_of(d['response']) == 'Likely Authentic'
    assert d['m2_provenance']['n_valid_verdicts'] == 1
    assert agg.vote_verdict(['Likely Authentic', None, None, 'Likely Manipulated'])[0] == 'Likely Manipulated'
    assert agg.vote_verdict([None, None])[0] == agg.PRED_FAKE
    assert agg.vote_verdict([]) == (agg.PRED_FAKE, {})


def test_all_invalid_ties_to_fake_with_diagnostic(tmp_path):
    out, _ = run(tmp_path, [('garbage', checklist(A)), ('[ERROR] boom', checklist(A))], k=1)
    d, m = only(out, 'det'), only(out, 'map')
    assert agg.verdict_of(d['response']) == agg.PRED_FAKE
    assert d['m2_provenance']['voted_verdict'] == agg.PRED_FAKE
    assert d['m2_provenance']['n_valid_verdicts'] == 0
    assert d['m2_provenance']['all_invalid'] is True
    assert d['m2_provenance']['n_eligible'] == 0
    assert m['m2_provenance']['all_invalid'] is True
    assert kept_of(m) == []
    rows = list(csv.DictReader((out / 'm2_diagnostics.csv').open(encoding='utf-8')))
    assert rows[0]['voted_verdict'] == agg.PRED_FAKE
    assert rows[0]['n_valid_verdicts'] == '0'
    assert rows[0]['all_invalid'] == 'True'


def test_unacceptable_mapper_is_excluded_and_reported(tmp_path):
    out, report = run(tmp_path, [(FAKE, checklist(A)), (FAKE, '[ERROR] mapper died'), (FAKE, checklist(A))], k=2)
    prov = only(out, 'det')['m2_provenance']
    assert prov['n_eligible'] == 2 and prov['n_mapper_excluded'] == 1
    assert [s['mapper_status'] for s in prov['samples']] == ['valid', 'error', 'valid']
    assert kept_of(only(out, 'map')) == [A]
    assert report['overall']['mapper_excluded_samples'] == 1 and report['overall']['eligible_samples'] == 2


def test_voted_manipulated_without_k_votes_is_empty_checklist(tmp_path):
    out, _ = run(tmp_path, [(FAKE, checklist(A)), (FAKE, checklist(B)), (FAKE, checklist(C))], k=2)
    assert kept_of(only(out, 'map')) == []


def test_output_is_a_valid_official_run_pair(tmp_path):
    out, _ = run(tmp_path, [(FAKE, checklist(A, B)), (FAKE, checklist(A)), (AUTH, checklist())], k=2)
    d, m = only(out, 'det'), only(out, 'map')
    # identity fields from sample 0
    src = det('img_editing', '007', FAKE)
    for key in ('task', 'sample_id', 'label', 'relative_fake_path', 'fake_path'):
        assert d['sample'][key] == src['sample'][key]
    assert m['sample']['media_meta']['source_sample_id'] == '007'
    # converter verdict (mapper media_meta.analysis_text) == eval_accuracy verdict (detection response)
    convert = importlib.import_module('inference.convert_mapping_result_to_eval_csv')
    acc = importlib.import_module('inference.eval_accuracy')
    conv = convert._extract_source_metadata(m['sample'])
    assert conv['detection_prediction'] == acc.get_prediction(d) == 'Likely Manipulated'
    assert m['sample']['media_meta']['source_record_path'].replace('\\', '/').startswith(str(out).replace('\\', '/'))
    assert Path(m['sample']['media_meta']['source_record_path']).is_file()
    # validate (our fail-closed gate) accepts the mapper side
    report = validate(input_records([f'main={out / "mapB" / "main"}']))
    assert [r['status'] for r in report] == ['valid'] and report[0]['artifacts'] == [A]
    # official eval_accuracy --strict path reads the summary exactly like a normal run
    summary = out / 'B/main/models' / MODEL / 'img_editing.json'
    result = acc.evaluate_file(summary, strict=True)
    assert result['n_evaluated'] == 1 and result['n_correct'] == 1


def test_official_converter_end_to_end(tmp_path, monkeypatch):
    out, _ = run(tmp_path, [(FAKE, checklist(A, B)), (FAKE, checklist(A)), (FAKE, checklist(A, B))], k=2)
    convert = importlib.import_module('inference.convert_mapping_result_to_eval_csv')
    dest = tmp_path / 'csv'
    monkeypatch.setattr(sys, 'argv', ['convert', '--input-root', str(out / 'mapB' / 'main'), '--output-root', str(dest),
                                      '--model', MODEL, '--benchmark', 'typeb_oeq', '--modality', 'image', 'video',
                                      '--prefer-source-id'])
    convert.main()
    files = list(dest.rglob('*.csv'))
    assert len(files) == 1
    rows = list(csv.DictReader(files[0].open(encoding='utf-8')))
    assert len(rows) == 1 and rows[0]['detection_prediction'] == 'Likely Manipulated'
    assert [a for a in ARTIFACTS if rows[0][a] == 'True'] == [A, B]


def test_batches_stay_separate_even_with_identical_ids(tmp_path):
    dirs = []
    for i in range(2):
        root = tmp_path / f's{i}'
        put(root, 'main', det('vid_x', 'real-009', FAKE, 'real', seed=1000 + i, sample_index=i), checklist(A))
        put(root, 'realvideo', det('vid_x', 'real-009', AUTH, 'real', seed=1000 + i, sample_index=i), checklist())
        dirs.append(root)
    for root in dirs:
        (root / 'B/main/tasks').mkdir(parents=True)
        (root / 'B/main/tasks/vid_x.json').write_text('[]', encoding='utf-8')
    out = tmp_path / 'agg'
    agg.aggregate(dirs, out, 2)
    assert (out / 'B/main/tasks/vid_x.json').read_text(encoding='utf-8') == '[]'  # manifests carried over
    assert not (out / 'B/realvideo/tasks').exists()
    assert agg.verdict_of(only(out, 'det', 'main')['response']) == 'Likely Manipulated'
    assert agg.verdict_of(only(out, 'det', 'realvideo')['response']) == 'Likely Authentic'
    assert kept_of(only(out, 'map', 'main')) == [A] and kept_of(only(out, 'map', 'realvideo')) == []
    rows = list(csv.DictReader((out / 'm2_diagnostics.csv').open(encoding='utf-8')))
    assert sorted(r['batch'] for r in rows) == ['main', 'realvideo']
    for batch in ('main', 'realvideo'):  # per-batch validate on each output tree, as in step 0
        assert [r['status'] for r in validate(input_records([f'{batch}={out / "mapB" / batch}']))] == ['valid']


def test_aggregate_refuses_nonempty_output_and_missing_mapper(tmp_path):
    dirs = build(tmp_path, [(FAKE, None), (FAKE, None)])
    with pytest.raises(ValueError, match='no mapper record'):
        agg.aggregate(dirs, tmp_path / 'o1', 1)
    full = build(tmp_path / 'f', [(FAKE, checklist(A)), (FAKE, checklist(A))])
    (tmp_path / 'o2').mkdir()
    (tmp_path / 'o2' / 'x').write_text('x')
    with pytest.raises(FileExistsError):
        agg.aggregate(full, tmp_path / 'o2', 1)


def test_missing_record_in_one_sample_is_reported_not_voting(tmp_path):
    dirs = build(tmp_path, [(FAKE, checklist(A)), (FAKE, checklist(A)), (AUTH, checklist())])
    (dirs[2] / 'B/main/models' / MODEL / 'img_editing' / '007.json').unlink()
    out = tmp_path / 'agg'
    agg.aggregate(dirs, out, 2)
    cfg = json.loads((out / 'm2_aggregate_config.json').read_text(encoding='utf-8'))
    assert cfg['missing_records'] == [dict(batch='main', task='img_editing', sample_id='007', sample_index=2,
                                           missing='detection')]
    assert only(out, 'det')['m2_provenance']['samples'][2]['detection_missing'] is True


def test_diagnostics_and_diversity_report(tmp_path):
    dirs = []
    for i, (t_img, t_vid) in enumerate([((FAKE, checklist(A, B)), (FAKE, checklist(A))),
                                         ((FAKE, checklist(A)), (AUTH, checklist())),
                                         ((FAKE, checklist(A, B)), (FAKE, checklist(A)))]):
        root = tmp_path / f's{i}'
        put(root, 'main', det('img_editing', '1', t_img[0], seed=1000 + i, sample_index=i), t_img[1])
        put(root, 'main', det('vid_x', '2', t_vid[0], seed=1000 + i, sample_index=i), t_vid[1])
        dirs.append(root)
    out = tmp_path / 'agg'
    report = agg.aggregate(dirs, out, 2)
    rows = {r['task']: r for r in csv.DictReader((out / 'm2_diagnostics.csv').open(encoding='utf-8'))}
    img, vid = rows['img_editing'], rows['vid_x']
    assert img['verdict_disagreement'] == '0' and vid['verdict_disagreement'] == '1'
    assert img['verdicts'] == 'M|M|M' and vid['verdicts'] == 'M|A|M'
    # img sets {A,B},{A},{A,B}: pairs 1/2, 1, 1/2 -> 2/3
    assert float(img['mean_jaccard']) == pytest.approx(2 / 3, abs=1e-5)
    assert vid['n_eligible'] == '2' and float(vid['mean_jaccard']) == 1.0
    assert img['kept_artifacts'] == f'{A}|{B}' and img['kept_count'] == '2'
    by = report['by_modality']
    assert by['image']['verdict_disagreement_rate'] == 0.0 and by['video']['verdict_disagreement_rate'] == 1.0
    assert by['image']['mean_pairwise_jaccard'] == pytest.approx(2 / 3, abs=1e-5)
    assert report['overall']['n_records'] == 2
    assert build_report([], 3, 2)['overall']['verdict_disagreement_rate'] is None


def test_jaccard_helpers():
    assert agg.jaccard([], []) == 1.0 and agg.jaccard([A], [B]) == 0.0
    assert agg.mean_pairwise_jaccard([[A]]) is None

def rewrite_detection(directory, change):
    path = directory / 'B/main/models' / MODEL / 'img_editing/007.json'
    record = json.loads(path.read_text(encoding='utf-8'))
    change(record)
    path.write_text(json.dumps(record), encoding='utf-8')


@pytest.mark.parametrize('tag', [None, {},
    {'do_sample': False, 'seed': 1, 'sample_index': 0},
    {'do_sample': 1, 'seed': 1, 'sample_index': 0},
    {'do_sample': True, 'seed': True, 'sample_index': 0},
    {'do_sample': True, 'seed': 1.0, 'sample_index': 0},
    {'do_sample': True, 'seed': 1, 'sample_index': False},
    {'do_sample': True, 'seed': 1, 'sample_index': '0'},
])
def test_invalid_sampling_tag_fails_before_output(tmp_path, tag):
    dirs = build(tmp_path, [(FAKE, checklist(A))])
    def change(record):
        if tag is None:
            record.pop('m2_sampling')
        else:
            record['m2_sampling'] = tag
    rewrite_detection(dirs[0], change)
    out = tmp_path / 'agg'
    with pytest.raises(ValueError, match='m2_sampling requires'):
        agg.aggregate(dirs, out, 1)
    assert not out.exists()


@pytest.mark.parametrize('field', ['seed', 'sample_index'])
def test_inconsistent_sampling_within_directory(tmp_path, field):
    dirs = build(tmp_path, [(FAKE, checklist(A))])
    other = det('vid_x', '008', FAKE, seed=1000, sample_index=0)
    other['m2_sampling'][field] += 1
    put(dirs[0], 'realvideo', other, checklist(A))
    with pytest.raises(ValueError, match='inconsistent m2_sampling'):
        agg.aggregate(dirs, tmp_path / 'agg', 1)
    assert not (tmp_path / 'agg').exists()


@pytest.mark.parametrize('field,value', [('seed', 1000), ('sample_index', 0)])
def test_duplicate_sampling_identity_across_directories(tmp_path, field, value):
    dirs = build(tmp_path, [(FAKE, checklist(A)), (FAKE, checklist(A))])
    rewrite_detection(dirs[1], lambda r: r['m2_sampling'].update({field: value}))
    with pytest.raises(ValueError, match=f'Duplicate m2_sampling {field}'):
        agg.aggregate(dirs, tmp_path / 'agg', 2)
    assert not (tmp_path / 'agg').exists()


@pytest.mark.parametrize('equivalent', [False, True])
def test_duplicate_resolved_directory(tmp_path, equivalent):
    dirs = build(tmp_path, [(FAKE, checklist(A))])
    duplicate = str(dirs[0]) + '/./../s0' if equivalent else dirs[0]
    with pytest.raises(ValueError, match='Duplicate resolved sample directory'):
        agg.aggregate([dirs[0], duplicate], tmp_path / 'agg', 2)
    assert not (tmp_path / 'agg').exists()


def test_retry_final_seeds_do_not_define_sampling_identity(tmp_path):
    dirs = build(tmp_path, [(FAKE, checklist(A)), (FAKE, checklist(A))])
    for i, directory in enumerate(dirs):
        rewrite_detection(directory, lambda r: r.update(final_seed=9999))
        other = det('vid_x', '008', FAKE, seed=1000 + i, sample_index=i)
        other['final_seed'] = 10000 + i
        put(directory, 'main', other, checklist(A))
    assert agg.aggregate(dirs, tmp_path / 'agg', 2)['overall']['n_records'] == 2


@pytest.mark.parametrize('tag', [None, {'do_sample': False, 'seed': 1, 'sample_index': 0}])
def test_cli_rejects_invalid_provenance_nonzero(tmp_path, tag):
    dirs = build(tmp_path, [(FAKE, checklist(A))])
    rewrite_detection(dirs[0], lambda r: r.update(m2_sampling=tag))
    result = subprocess.run([sys.executable, '-B', '-m', 'rd_hallucination.m2_aggregate',
                             '--sample-dir', str(dirs[0]), '--output', str(tmp_path / 'agg'), '--k', '1'],
                            capture_output=True, text=True)
    assert result.returncode != 0
    assert 'm2_sampling requires' in result.stderr
    assert not (tmp_path / 'agg').exists()
