import copy
import json
from pathlib import Path
import random
from types import SimpleNamespace

import pytest

from rd_hallucination.common import crosswalk_identity, write_json, write_csv
from rd_hallucination.m3_analyze import analyze as analyze_m3
from rd_hallucination.m3_apply import apply
from rd_hallucination.m3_common import read_json, groups_for, sha256
from rd_hallucination.m3_project import record_files, project
from rd_hallucination.m4_agree import (MISSING, SCHEMA, analyze, auc_summary, category_kept, choose, claim_manifest,
    descriptives, external_evidence, failure_report, gate, load_frozen, permutation_report,
    permute_pairs, retain, score_claims, val_report, inference_bindings)
from rd_hallucination.m4_revision import assert_loaded, preflight
from rd_hallucination.m4_run import authorize_split, guarded_factory
from rd_hallucination.pipeline import commands
from rd_hallucination.tests.test_m3_analysis import experiment
from rd_hallucination.tests.test_m3_pipeline import tree_fixture
from rd_hallucination.tests.test_phase1 import response, mapped
from rd_hallucination.p0 import prepare_claims
from rd_hallucination.metrics import assemble


def external_tree(tmp_path, samples, artifact='Noise'):
    roots = {m: {k: tmp_path/m/k for k in ('detection', 'mapping')} for m in ('X1', 'X2')}
    for m in roots:
        for s in samples:
            pred = response(task=s['task'], sid=s['runner_sample_id'], path=s['sample_path'], label=s['label'])
            write_json(roots[m]['detection']/(s['runner_sample_id']+'.json'), pred)
            mapping = mapped(pred, artifact)
            # Official mapper records describe analysis, with the image's real
            # source label carried in media_meta (not the mapper task label).
            mapping['sample']['label'] = 'analysis'
            write_json(roots[m]['mapping']/(s['runner_sample_id']+'.json'), mapping)
    return roots


def frozen_rule():
    return dict(schema=SCHEMA, stage='train_frozen', missing_handling=MISSING, failure_limit=.10,
                gate=dict(passed=True), selected=dict(policy=dict(family='external_agree', m=2)),
                category_precision={'Noise': {'precision': 1.}, 'Blurriness': {'precision': 0.}},
                category_policy=dict(family='category', rho=.40))


@pytest.mark.parametrize('kind', ['detection', 'mapping'])
@pytest.mark.parametrize('failure', ['path', 'foreign', 'duplicate', 'label', 'batch'])
def test_external_identity_failures_stop_even_invalid(tmp_path, experiment, kind, failure):
    samples = read_json(experiment['samples'])
    roots = external_tree(tmp_path/'ext', samples)
    file = roots['X1'][kind]/'0.json'
    row = read_json(file)
    row['response'] = '[ERROR] invalid'
    if failure == 'path':
        row['sample']['relative_fake_path'] = 'img_editing/wrong.jpg'
        row['sample'].get('media_meta', {}).pop('source_relative_path', None)
    elif failure == 'foreign':
        row['sample']['sample_id'] = 'foreign'
        row['sample'].get('media_meta', {}).pop('source_sample_id', None)
    elif failure == 'duplicate':
        write_json(file.with_name('duplicate.json'), row)
    elif failure == 'label':
        row['sample'].setdefault('media_meta', {})['source_label'] = 'real'
    else:
        row['batch'] = 'realvideo'
    file.write_text(json.dumps(row))
    with pytest.raises(ValueError):
        external_evidence(samples, roots)


@pytest.mark.parametrize('bad', ['missing_detection', 'missing_mapping', 'empty', 'error', 'placeholder', 'invalid', 'no_response'])
def test_missing_evidence_abstention_effective_score_and_sensitivities(tmp_path, experiment, bad):
    samples = read_json(experiment['samples'])
    roots = external_tree(tmp_path/'ext', samples)
    det, mapping = roots['X1']['detection']/'0.json', roots['X1']['mapping']/'0.json'
    if bad.startswith('missing'):
        file = det if bad == 'missing_detection' else mapping
        file.rename(file.with_suffix('.saved'))
    else:
        file = mapping if bad == 'invalid' else det
        row = read_json(file)
        if bad == 'no_response':
            row.pop('response')
        else:
            row['response'] = dict(empty='', error='[ERROR] failed', placeholder='r', invalid='not a checklist')[bad]
        file.write_text(json.dumps(row))
    evidence, _ = external_evidence(samples, roots)
    key = crosswalk_identity(samples[0])
    assert not evidence['X1'][key]['valid']
    claims = score_claims(claim_manifest(experiment['manifest'], samples), evidence)
    affected = [r for r in claims if r['key'] == key]
    assert all(r['A'] is None and r['A_eff'] == 2 for r in affected)
    for m in (1, 2):
        assert retain(samples, claims, dict(family='external_agree', m=m))[key] == {'Noise', 'Blurriness'}
    assert retain(samples, claims, dict(family='external_agree', m=2), 'disagree')[key] == set()
    assert retain(samples, claims, dict(family='external_agree', m=1), 'agree')[key] == {'Noise', 'Blurriness'}
    failures = failure_report(samples, evidence)
    assert failures['operational_failure']
    assert failures['X1']['overall']['failed_images_N'] == 1
    assert failures['X1']['by_task']['img_editing']['claim_failure_rate'] == 1/6


def test_auc_identical_subset_and_universe(tmp_path, experiment):
    samples = read_json(experiment['samples'])
    roots = external_tree(tmp_path/'ext', samples)
    (roots['X1']['mapping']/'0.json').rename(roots['X1']['mapping']/'0.saved')
    evidence, _ = external_evidence(samples, roots)
    claims = score_claims(claim_manifest(experiment['manifest'], samples), evidence)
    for r in claims:
        r['q_orig'] = .5
    result = auc_summary(claims, groups_for(samples, experiment['groups']), 20)
    assert result['primary']['N'] == 12
    assert result['complete_evidence_raw_A']['N'] == 10
    assert result['complete_evidence_raw_A']['q_orig']['estimate'] == .5
    assert result['complete_evidence_raw_A']['score']['estimate'] == 1
    assert result['primary']['score']['groups_N'] == 3
    assert result['primary']['score']['represented_groups_N'] == 3


def test_gate_ties_and_single_model_cannot_select():
    best = dict(policy=dict(family='external_agree', m=2), feasible=True, deleted_N=1, CHAIR=.1)
    assert gate(.65, .01, best, dict(CHAIR=.2), dict(CHAIR=.5), .3)['passed']
    for change in ('auc', 'diff', 'deleted', 'feasible', 'baseline', 'q', 'random', 'failure'):
        args = [.65, .01, best, dict(CHAIR=.2), dict(CHAIR=.5), .3, False]
        if change == 'auc': args[0] = .649
        if change == 'diff': args[1] = 0
        if change == 'deleted': args[2] = dict(best, deleted_N=0)
        if change == 'feasible': args[2] = dict(best, feasible=False)
        if change == 'baseline': args[4] = dict(CHAIR=.1)
        if change == 'q': args[3] = dict(CHAIR=.1)
        if change == 'random': args[5] = .1
        if change == 'failure': args[6] = True
        assert not gate(*args)['passed']
    other = dict(best, policy=dict(family='external_agree', m=1))
    assert choose([other, best])['policy']['m'] == 2
    assert choose([dict(best, deleted_N=2), other])['policy']['m'] == 1
    assert choose([dict(best, feasible=False)]) is None
    assert choose([dict(best, policy=dict(family='single_model', model='X1'))]) is None


def test_permutation_feasibility_strata_pairing_and_frozen_policy(tmp_path, experiment):
    samples = read_json(experiment['samples'])
    roots = external_tree(tmp_path/'ext', samples)
    evidence, _ = external_evidence(samples, roots)
    evidence['X1'][crosswalk_identity(samples[0])]['valid'] = False
    groups = groups_for(samples, experiment['groups'])
    assignment, infeasible = permute_pairs(samples, groups, random.Random(42))
    assert not infeasible and set(assignment) == set(assignment.values())
    assert all(groups[k] != groups[v] and k[1] == v[1] for k, v in assignment.items())
    claims = score_claims(claim_manifest(experiment['manifest'], samples), evidence)
    report = permutation_report(samples, claims, evidence, groups, dict(family='external_agree', m=2))
    assert report['ran'] and report['replicates'] == 200 and report['reselection'] is False
    assert report == permutation_report(samples, claims, evidence, groups, dict(family='external_agree', m=2))
    badgroups = dict.fromkeys(groups, 'one')
    result = permutation_report(samples, claims, evidence, badgroups, dict(family='keep_all'))
    assert not result['ran'] and result['infeasible_strata'] and not result['image_specific']


def test_train_freeze_report_and_val_guard(tmp_path, experiment, monkeypatch):
    e = experiment
    analyze_m3(e['manifest'], e['samples'], e['runs'], e['groups'], e['inventory'], tmp_path/'m3', 5)
    samples = read_json(e['samples'])
    roots = external_tree(tmp_path/'ext', samples)
    selection = tmp_path/'selection.json'
    write_json(selection, dict(group_overlap=dict(val=0, test_id=0, test_ood=0)))
    args = (e['manifest'], e['samples'], roots, e['groups'], tmp_path/'m3/frozen_rule.json',
            {k: e['runs'][k] for k in ('orig', 'blur')}, e['inventory'], selection)
    from rd_hallucination import m4_agree
    writes = []
    def traced_write(path, payload):
        writes.append(Path(path).name)
        write_json(path, payload)
    monkeypatch.setattr(m4_agree, 'write_json', traced_write)
    frozen, report = analyze(*args, tmp_path/'m4', n=5, expected=None)
    assert writes == ['frozen_rule.json', 'report.json']
    assert frozen['gate']['passed']
    assert load_frozen(tmp_path/'m4/frozen_rule.json') == frozen
    assert frozen['selected']['policy']['m'] == 2
    assert len(report['random_matched']['seeds']) == 100
    assert len(report['single_model_ablations']) == 2
    assert report['permutation']['replicates'] == 200
    assert report['category_reference']['policy']['rho'] == .40
    assert authorize_split('val', tmp_path/'m4/frozen_rule.json') == frozen
    with pytest.raises(ValueError, match='BEFORE'):
        authorize_split('val', None)
    with pytest.raises(FileNotFoundError):
        load_frozen(tmp_path/'absent.json')
    with pytest.raises(ValueError, match='population'):
        analyze(*args, tmp_path/'wrong', n=1)
    assert not (tmp_path/'wrong').exists()
    # Val diagnostics cannot refit, and operational failure overrides metrics.
    fields, rows = __import__('rd_hallucination.common', fromlist=['read_csv']).read_csv(e['groups'])
    write_csv(tmp_path/'val.csv', [dict(r, split='val') for r in rows], fields)
    (roots['X1']['mapping']/'0.json').rename(roots['X1']['mapping']/'0.saved')
    val = val_report(tmp_path/'m4/frozen_rule.json', e['manifest'], e['samples'], roots,
                     tmp_path/'val.csv', tmp_path/'val_report', 5, expected=None)
    assert val['verdict'] == 'inconclusive (operational failure)' and not val['success']
    assert val['paired']['val_success'] is False


def test_apply_preserves_handled_bytes_and_acc_without_m3_runs(tmp_path):
    preds, maps, cross, gt, handled = tree_fixture(tmp_path/'base')
    base = tmp_path/'base'
    prepare_claims(base/'cross.csv', [base/'B/models/Qwen3-VL-8B-Instruct'], [base/'mapB'], gt,
                   tmp_path/'claims', handled, population='val', val_csv=base/'val.csv')
    samples = read_json(tmp_path/'claims/samples.json')
    roots = external_tree(tmp_path/'ext', samples)
    write_json(tmp_path/'rule.json', frozen_rule())
    apply(tmp_path/'rule.json', tmp_path/'claims/manifest.json', tmp_path/'claims/samples.json',
          base/'mapB', tmp_path/'applied', 'external_agree', handled=handled, external=roots)
    result, source = record_files(tmp_path/'applied/mapB/main'), record_files(base/'mapB')
    key = ('main', 'img_editing', '7')
    assert result[key][0].read_bytes() == source[key][0].read_bytes()
    for k in result:
        assert result[k][1]['sample'] == source[k][1]['sample']
    baseline = assemble(cross, preds, maps, gt, handled=handled)
    changed = assemble(cross, preds, [r for _, r in result.values()], gt, handled=handled)
    assert [r['detection_correct'] for r in baseline] == [r['detection_correct'] for r in changed]
    before = (tmp_path/'rule.json').read_bytes()
    random_prov = apply(tmp_path/'rule.json', tmp_path/'claims/manifest.json', tmp_path/'claims/samples.json',
          base/'mapB', tmp_path/'random', 'external_agree', handled=handled, external=roots, seed=0)
    assert (tmp_path/'rule.json').read_bytes() == before
    assert all(r['seed'] == 0 for r in random_prov)
    for comparator in ('category', 'category_matched'):
        apply(tmp_path/'rule.json', tmp_path/'claims/manifest.json', tmp_path/'claims/samples.json',
              base/'mapB', tmp_path/comparator, 'external_agree', handled=handled, external=roots,
              external_comparator=comparator)
        comp = record_files(tmp_path/comparator/'mapB/main')
        assert comp[key][0].read_bytes() == source[key][0].read_bytes()
        if comparator == 'category_matched':
            from rd_hallucination.validate import classify
            assert all(sum(classify(comp[k][1]['response'])[1].values()) ==
                       sum(classify(result[k][1]['response'])[1].values()) for k in comp)


def test_failure_boundary_and_empty_jaccard(tmp_path, experiment):
    samples = read_json(experiment['samples'])
    roots = external_tree(tmp_path/'ext', samples)
    evidence, _ = external_evidence(samples, roots)
    for m in evidence:
        for r in evidence[m].values():
            r['artifacts'] = []
            r['reason'] = 'valid_zero_claim'
    for s in samples:
        s['mapped_artifacts'] = []
    report = descriptives(samples, [], evidence, dict(family='keep_all'))
    assert all(r['mean'] == 1 for r in report['pairwise_Jaccard'].values())
    assert report['standalone']['X1']['valid_zero_claim_rate'] == 1
    assert not failure_report(samples, evidence)['operational_failure']
    assert retain(samples, [], dict(family='external_agree', m=2)) == {crosswalk_identity(s): set() for s in samples}


def test_failure_rule_strictly_greater_than_ten_percent(experiment):
    template = read_json(experiment['samples'])[0]
    samples = [dict(template, runner_sample_id=str(i), sample_path=f'img_editing/{i}.jpg') for i in range(10)]
    evidence = {m: {crosswalk_identity(s): dict(valid=i != 0, reason='valid_claims' if i else 'invalid_mapping')
                    for i, s in enumerate(samples)} for m in ('X1', 'X2')}
    result = failure_report(samples, evidence)
    assert not result['operational_failure']
    assert result['X1']['overall']['image_failure_rate'] == .10
    evidence['X2'][crosswalk_identity(samples[1])]['valid'] = False
    assert failure_report(samples, evidence)['operational_failure']


def test_category_comparison_matches_each_image_count_without_gt(experiment):
    samples = read_json(experiment['samples'])
    claims = claim_manifest(experiment['manifest'], samples)
    target = {crosswalk_identity(s): {'Blurriness'} for s in samples}
    rule = frozen_rule()
    retained = category_kept(samples, claims, rule, target)
    assert all(v == {'Noise'} for v in retained.values())
    for s in samples:
        s['gt_artifacts'] = ['Blurriness']
    assert retained == category_kept(samples, claims, rule, target)


def test_revision_wrong_cached_snapshot_fails_and_postload_mismatch(tmp_path, monkeypatch):
    monkeypatch.setenv('HF_HUB_OFFLINE', '1')
    sha, wrong = 'a'*40, 'b'*40
    files = {'config.json': '{}', 'model.safetensors': 'synthetic', 'tokenizer.json': '{}'}
    inventory = {}
    for name, content in files.items():
        p = tmp_path/'snapshots'/sha/name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
        inventory[name] = sha256(p)
        bad = tmp_path/'snapshots'/wrong/name
        bad.parent.mkdir(parents=True, exist_ok=True)
        bad.write_text(content)
    model = 'OpenGVLab/InternVL3_5-8B'
    log = tmp_path/'download.log'
    write_json(log, dict(schema='M4-revisions-v1', models={model: dict(revision=sha, files_sha256=inventory)}))
    def resolver(revision):
        return lambda model, filename, **kw: str(tmp_path/'snapshots'/revision/filename)
    localize = lambda model, cache: model
    result = preflight(log, model, tmp_path, resolver(sha), localize)
    assert result['tokenizer_processor_revision'] == sha
    with pytest.raises(ValueError, match='Wrong cached revision'):
        preflight(log, model, tmp_path, resolver(wrong), localize)
    with pytest.raises(ValueError, match='shadow'):
        preflight(log, model, tmp_path, resolver(sha), lambda *_: '/shadow/InternVL3_5-8B')
    wrapper = SimpleNamespace(model_id=model, model=SimpleNamespace(config=SimpleNamespace(_commit_hash=sha)))
    assert_loaded(wrapper, result)
    wrapper.model.config._commit_hash = wrong
    with pytest.raises(ValueError, match='Post-load'):
        assert_loaded(wrapper, result)
    # Wrong load fails in the factory, before generate could be called.
    wrapper.ensure_loaded = lambda: None
    called = []
    wrapper.generate = lambda _: called.append(True)
    with pytest.raises(ValueError, match='Post-load'):
        guarded_factory(lambda: wrapper, result, {}, SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)))()
    assert not called


def test_model_planner_and_projection_labels(tmp_path):
    preds, maps, cross, gt, handled = tree_fixture(tmp_path/'base')
    project(tmp_path/'base/cross.csv', tmp_path/'base/B', tmp_path/'base/mapB', tmp_path/'projected',
            handled, model_name='InternVL3_5-8B')
    assert (tmp_path/'projected/B/main/models/InternVL3_5-8B').is_dir()
    write_json(tmp_path/'manifest/manifest_config.json', dict(benchmark_root='/media', tasks=['img_editing']))
    cmd = commands('detection', manifest=tmp_path/'manifest', run=tmp_path/'B', cache_dir=tmp_path,
                   model_id='OpenGVLab/InternVL3_5-8B', batch='main')[0]
    assert cmd[cmd.index('--models')+1] == 'OpenGVLab/InternVL3_5-8B'
    cmd = commands('convert', input_root=tmp_path, output=tmp_path/'out', model_name='InternVL3_5-8B')[0]
    assert cmd[cmd.index('--model')+1] == 'InternVL3_5-8B'


def test_guarded_launcher_command_wiring_and_telemetry_cpu(tmp_path, monkeypatch):
    import sys
    from rd_hallucination import m4_run
    sha = 'a'*40
    model = 'OpenGVLab/InternVL3_5-8B'
    resolved = dict(model_id=model, resolved_id=model, revision=sha, log_sha256='log')
    monkeypatch.setenv('TRANSFORMERS_OFFLINE', '1')
    monkeypatch.setattr(m4_run, 'preflight', lambda *args: resolved)
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)))
    generated = []
    class Wrapper:
        model_id = model
        _torch_dtype = 'synthetic'
        max_new_tokens = 256
        tokenizer = SimpleNamespace(encode=lambda *a, **k: [1, 2])
        def __init__(self):
            self.model = SimpleNamespace(config=SimpleNamespace(_commit_hash=sha), dtype='synthetic')
        def ensure_loaded(self):
            pass
        def generate(self, sample):
            generated.append(sample.sample_id)
            return 'Likely Manipulated'
    owner = SimpleNamespace(build_model_wrapper=lambda *args, **kw: Wrapper())
    original = owner.build_model_wrapper
    def main():
        argv = sys.argv
        assert argv[0] == 'inference.cli.run_detection'
        assert argv[argv.index('--models')+1] == model
        assert argv[argv.index('--seed')+1] == '42'
        assert argv[argv.index('--max-new-tokens')+1] == '256'
        wrapper = owner.build_model_wrapper(model)
        sample = SimpleNamespace(sample_id='0', task='img_editing')
        answer = wrapper.generate(sample)
        row = response(sid='0', text=answer)
        row.update(final_seed=42, fallback_count=0, latency_ms=1)
        write_json(Path(argv[argv.index('--output-root')+1])/'models/InternVL3_5-8B/img_editing/0.json', row)
    modules = {'inference.runner.common': owner,
               'inference.cli.run_detection': SimpleNamespace(main=main)}
    real_import = m4_run.importlib.import_module
    monkeypatch.setattr(m4_run.importlib, 'import_module', lambda name, *args: modules[name] if name in modules else real_import(name, *args))
    write_json(tmp_path/'manifest/manifest_config.json', dict(benchmark_root='/media', tasks=['img_editing'],
                                                            batches=dict(main=['img_editing'])))
    report = m4_run.run('detection', 'train', model, 'log', tmp_path, tmp_path/'run', tmp_path/'manifest')
    assert generated == ['0'] and owner.build_model_wrapper is original
    assert report['records'][0]['final_seed'] == 42
    assert report['attempts'][0]['peak_vram_bytes'] == 0
    assert report['attempts'][0]['truncation_proxy'] is False
    assert report['resolved']['revision'] == sha
    assert read_json(tmp_path/'run/telemetry.json') == report


def test_inference_bindings_require_exact_split_rule_and_model(tmp_path):
    from rd_hallucination.m4_revision import EXTERNAL_IDS, MAPPER_ID
    roots = {}
    rule = tmp_path/'rule.json'
    write_json(rule, frozen_rule())
    for m, model_id in zip(('X1', 'X2'), EXTERNAL_IDS):
        roots[m] = dict(detection=tmp_path/m/'detection/B/main/models'/model_id.split('/')[-1],
                        mapping=tmp_path/m/'mapper/mapB/main')
        for stage in ('detection', 'mapper'):
            write_json(tmp_path/m/stage/'telemetry.json', dict(stage=stage, split='val', model_id=model_id,
                resolved=dict(model_id=model_id if stage == 'detection' else MAPPER_ID), rule_sha256=sha256(rule)))
    assert len(inference_bindings(roots, 'val', rule)) == 2
    with pytest.raises(ValueError, match='provenance'):
        inference_bindings(roots, 'train')
    rule.write_text(json.dumps(dict(frozen_rule(), extra='different hash')))
    with pytest.raises(ValueError, match='provenance'):
        inference_bindings(roots, 'val', rule)
