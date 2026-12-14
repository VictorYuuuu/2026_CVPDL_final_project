"""Frozen Amendment 3: synthetic CPU-only parser/consumer integration checks."""
import copy
import hashlib
import json
import subprocess
import sys

import pytest
from openpyxl import load_workbook

from rd_hallucination.audit import generate
from rd_hallucination.common import ROOT, read_csv, write_csv
from rd_hallucination.metrics import assemble, summarize
from rd_hallucination.official import ARTIFACTS, parse_artifact_map
from rd_hallucination.reliability import agreement
from rd_hallucination.validate import classify, lenient_parse, validate
from rd_hallucination.tests.test_phase1 import fixture_population, mapped, mapping_text, response


def acknowledgment(row, **overrides):
    meta = row['sample'].get('media_meta') or {}
    return dict(batch=row.get('batch', 'main'), task=meta.get('source_sample_task', row['sample']['task']),
                runner_sample_id=meta.get('source_sample_id', row['sample']['sample_id']),
                response_sha256=hashlib.sha256(row['response'].encode()).hexdigest(),
                resolution='Reviewed; official parser behaviour retained', **overrides)


def typo_false():
    values = {k: False for k in ARTIFACTS[1:]}
    values['Misspelled artifact'] = False
    return json.dumps(values)


@pytest.mark.parametrize('text,status', [
    (json.dumps({ARTIFACTS[0]: True}), 'valid-equivalent'),
    (typo_false(), 'valid-equivalent'),
    (repr({k: False for k in ARTIFACTS}), 'valid-equivalent'),
    (json.dumps({'Blurring': True}), 'missing-keys'),
    (json.dumps({ARTIFACTS[0]: True, ARTIFACTS[0].upper(): False}), 'missing-keys'),
    ('[ERROR] ' + json.dumps({ARTIFACTS[0]: True}), 'error'),
    ('', 'empty'),
], ids=['positive-only', 'typo-false', 'python-all-false', 'noncanon-true',
        'conflicting-normalized-duplicate', 'error', 'empty'])
def test_equivalence_categories(text, status):
    actual, parsed, missing = classify(text)
    assert actual == status
    assert parsed == parse_artifact_map(text)  # Never substitute the lenient map.
    if status == 'valid-equivalent':
        assert missing


@pytest.mark.parametrize('text,expected', [
    ('prefix\n{"Noise": true, "other": false}\nsuffix', {'Noise': True, 'other': False}),
    ("{'Noise': False, 7: ' true ', 'other': 1}", {'Noise': False, '7': True, 'other': False}),
    ('{"Noise": false}\n{"Noise": true}', {}),  # One first-to-last brace span; no partial recovery.
    ('not a dict\n - "Noise": "TrUe",\n* Other: FALSE', {'Noise': True, 'Other': False}),
    ('{}\nNoise: True', {}),  # A dict, even empty, returns immediately.
    ('["Noise", true]\nNoise: yes\n`Noise`: true', {'`Noise`': True}),
    ('nothing\nNoise = True\n**Noise**: yes', {}),
    ('{bad}\nNoise: True', {'Noise': True}),
], ids=['json-span', 'literal-value-semantics', 'first-last-span', 'line-fallback',
        'empty-dict-no-fallback', 'exact-regex', 'no-extra-heuristics', 'failed-literal-fallback'])
def test_lenient_parse_exact_definition(text, expected):
    assert lenient_parse(text) == expected


def test_equivalence_requires_official_values_and_preserves_valid():
    assert classify(repr({'Noise': True}))[0] == 'missing-keys'
    assert classify('Noise: True\nNOISE: False')[0] == 'missing-keys'
    assert classify('Noise: True\nNOISE: True')[0] == 'valid-equivalent'
    assert classify('{"Noise": 1}')[0] == 'missing-keys'  # Official True vs lenient False.
    assert classify(mapping_text() + '\n[ERROR]')[0] == 'error'
    assert classify('{}')[0] == 'missing-keys'
    assert classify(json.dumps(dict({k: False for k in ARTIFACTS}, Blurring=True)))[0] == 'valid'


def test_validation_equivalence_evidence_and_redundant_handling():
    row = response(text=typo_false())
    report = validate([row], [acknowledgment(row)])[0]
    assert report['status'] == 'valid-equivalent' and report['redundant'] and report['handled']
    assert report['non_taxonomy_false_keys'] == ['Misspelled artifact']
    assert report['missing_keys'] == [ARTIFACTS[0]]
    stale = acknowledgment(row)
    stale['response_sha256'] = 'stale'
    report = validate([row], [stale])[0]
    assert not report['handled'] and not report['redundant']
    row['response'] = '{"Blurring": true}'
    report = validate([row], [acknowledgment(row)])[0]
    assert report['status'] == 'missing-keys' and not report['redundant']


def test_validation_cli_equivalent_exit_and_status_counts(tmp_path):
    row = response(text=typo_false())
    src, handled = tmp_path / 'input.json', tmp_path / 'handled.json'
    src.write_text(json.dumps([row]), encoding='utf-8')
    handled.write_text(json.dumps([acknowledgment(row)]), encoding='utf-8')
    args = ['--input', str(src)]
    first = run_cli('validate', *args, '--output', str(tmp_path / 'first.json'))
    assert first.returncode == 0, first.stderr
    assert "'valid-equivalent': 1" in first.stdout and "'missing-keys': 0" in first.stdout
    second = run_cli('validate', *args, '--handled-list', str(handled), '--output', str(tmp_path / 'second.json'))
    assert second.returncode == 0, second.stderr
    assert "'redundant': 1" in second.stdout


@pytest.mark.parametrize('kind', ['A', 'B'])
def test_metrics_equivalents_exclusions_and_sensitivity(tmp_path, kind):
    preds, maps, cross, gt = fixture_population(tmp_path)
    maps[0]['response'] = '{"Blurriness": true}'
    maps[1]['response'] = '{"Blurring": true}'
    maps[3]['response'] = '{"Noise": true}'
    maps[4]['response'] = '{"Edge Haloing": true}'
    if kind == 'A':
        preds = [p for p in preds if p['sample']['label'] == 'fake']
        maps = [p for p in maps if p['sample']['label'] == 'fake']
    handled = [acknowledgment(m) for m in maps if classify(m['response'])[0] == 'missing-keys']
    rows = assemble(cross, preds, maps, gt, kind, handled)
    primary = summarize(rows, kind)
    e = primary[0]
    assert e['scope'] == 'valid_or_equivalent' and e['grouping'] == 'all'
    assert e['N'] == (2 if kind == 'A' else 1)
    assert e['valid_equivalent_N'] == 1 and e['handled_excluded_N'] == 1
    assert rows[0]['mapped_artifacts'] == ['Blurriness'] and rows[0]['CHAIR'] == 0
    assert rows[1]['CHAIR'] is None
    if kind == 'B':
        e2 = primary[1]
        assert e2['N'] == 1 and e2['valid_equivalent_N'] == 1 and e2['handled_excluded_N'] == 1
        assert e2['claim_rate'] == 1
        assert primary[2]['handled_excluded_N'] == 0 and primary[3]['handled_excluded_N'] == 1
    sensitive_rows = assemble(cross, preds, maps, gt, kind, handled, True)
    summary = summarize(sensitive_rows, kind, True)
    assert summary[:len(primary)] == primary  # Primary rows, including accuracy views, unchanged.
    extra = next(r for r in summary if r['scope'] == 'official_parse_all')
    assert extra['N'] == e['N'] + 1 and extra['handled_excluded_N'] == 0
    assert extra['valid_equivalent_N'] == 1
    if kind == 'B':
        e2 = next(r for r in summary if r['scope'] == 'official_parse_all' and r['metric'] == 'E2')
        assert e2['N'] == 2 and e2['claim_rate'] == .5
    with pytest.raises(ValueError, match='Unresolved'):
        assemble(cross, preds, maps, gt, kind, [], True)


def run_cli(module, *args):
    return subprocess.run([sys.executable, '-B', '-m', 'rd_hallucination.' + module, *args],
                          capture_output=True, text=True, cwd=ROOT)


def test_metrics_sensitivity_cli(tmp_path):
    preds, maps, cross, gt = fixture_population(tmp_path)
    maps[0]['response'] = '{"Blurriness": true}'
    maps[1]['response'] = '{"Blurring": true}'
    for name, obj in [('preds', preds), ('maps', maps), ('handled', [acknowledgment(maps[1])])]:
        (tmp_path / (name + '.json')).write_text(json.dumps(obj), encoding='utf-8')
    write_csv(tmp_path / 'cross.csv', cross, list(cross[0]))
    args = ['--crosswalk', str(tmp_path / 'cross.csv'), '--predictions', str(tmp_path / 'preds.json'),
            '--mapping', str(tmp_path / 'maps.json'), '--handled-list', str(tmp_path / 'handled.json'),
            '--gt-root', str(gt), '--type', 'B']
    for sensitive in (False, True):
        out = tmp_path / ('sensitive' if sensitive else 'primary')
        result = run_cli('metrics', *args, '--output', str(out),
                         *(['--include-handled-official-parse'] if sensitive else []))
        assert result.returncode == 0, result.stderr
        summary = json.loads((out / 'extra_metrics.json').read_text())
        scopes = {r['scope'] for r in summary if r['metric'] != 'Acc'}
        assert scopes == ({'valid_or_equivalent', 'official_parse_all'} if sensitive else {'valid_or_equivalent'})
        _, csv = read_csv(out / 'extra_metrics.csv')
        assert {r['scope'] for r in csv if r['metric'] != 'Acc'} == scopes
        assert summary[0]['N'] == 1 and summary[0]['valid_equivalent_N'] == 1
        if sensitive:
            extra = next(r for r in summary if r['scope'] == 'official_parse_all')
            assert extra['N'] == 2 and extra['CHAIR'] == .5


def test_reliability_equivalents_exclude_invalid_and_raw_text():
    first = [response(sid=str(i), text=text) for i, text in enumerate([
        '{"Noise": true}', mapping_text(), '{"Blurring": true}', '[ERROR] failed'])]
    second = copy.deepcopy(first)
    second[0]['response'] = mapping_text('Noise')
    second[2]['response'] = mapping_text()
    report = agreement(first, second)
    assert report['N'] == 4 and report['N_compared'] == 2 and report['N_excluded'] == 2
    assert report['response_identical_N'] == 2  # All four identity/path-checked pairs.
    assert report['agreement'] == 1 and report['cells_N'] == 2 * len(ARTIFACTS)
    assert all(v == 1 for v in report['per_artifact'].values())
    assert report['excluded_invalid'][0]['first_status'] == 'missing-keys'
    assert report['excluded_invalid'][0]['second_status'] == 'valid'
    second[3]['sample']['relative_fake_path'] = 'img_editing/wrong.png'
    with pytest.raises(ValueError, match='path/identity'):
        agreement(first, second)


def test_reliability_all_invalid_is_na():
    rows = [response(text='[ERROR] failed')]
    report = agreement(rows, rows)
    assert report['N_compared'] == 0 and report['N_excluded'] == 1
    assert report['agreement'] is None and report['response_identical_N'] == 1
    assert all(v is None for v in report['per_artifact'].values())


def test_audit_handled_invalid_and_equivalent_hidden_only(tmp_path):
    preds = [response(sid='1'), response(sid='real-2', label='real')]
    maps = [mapped(p) for p in preds]
    maps[0]['response'] = '{"Blurring": true}'
    maps[1]['response'] = '{"Noise": true}'
    output = tmp_path / 'audit.xlsx'
    with pytest.raises(ValueError, match='Invalid audit mapping'):
        generate(preds, maps, output, n=2)
    assert not output.exists()
    handled = [acknowledgment(maps[0])]
    generate(preds, maps, output, n=2, handled=handled)
    wb = load_workbook(output)
    blind, reveal = wb['Blind audit'], wb['Mapper reveal']
    assert reveal.sheet_state == 'hidden'
    assert 'validation_status' not in [c.value for c in blind[1]]
    headers = [c.value for c in reveal[1]]
    rows = [dict(zip(headers, values)) for values in reveal.iter_rows(min_row=2, values_only=True)]
    assert {r['validation_status'] for r in rows} == {'missing-keys', 'valid-equivalent'}
    assert all(not r[k] for r in rows if r['validation_status'] == 'missing-keys' for k in ARTIFACTS)
    assert next(r for r in rows if r['validation_status'] == 'valid-equivalent')['Noise'] is True
    assert all(blind.cell(i, j).value is None for i in (2, 3) for j in range(3, 3 + len(ARTIFACTS)))
    stale = copy.deepcopy(handled)
    stale[0]['response_sha256'] = 'stale'
    with pytest.raises(ValueError, match='Invalid audit mapping'):
        generate(preds, maps, tmp_path / 'stale.xlsx', n=2, handled=stale)
    wb.close()
    for name, obj in [('preds', preds), ('maps', maps), ('handled', handled)]:
        (tmp_path / (name + '.json')).write_text(json.dumps(obj), encoding='utf-8')
    args = ['--predictions', str(tmp_path / 'preds.json'), '--mapping', str(tmp_path / 'maps.json'), '--n', '2']
    failed = run_cli('audit', *args, '--output', str(tmp_path / 'no-handled.xlsx'))
    assert failed.returncode != 0 and 'Invalid audit mapping' in failed.stderr
    result = run_cli('audit', *args, '--handled-list', str(tmp_path / 'handled.json'),
                     '--output', str(tmp_path / 'cli.xlsx'))
    assert result.returncode == 0, result.stderr
