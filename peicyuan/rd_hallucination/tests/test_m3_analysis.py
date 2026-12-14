import copy
import json
from pathlib import Path
import random

import pytest
from PIL import Image

from rd_hallucination import m3_ablate
from rd_hallucination.common import OFFICIAL_COMMIT, crosswalk_identity, write_csv, write_json
from rd_hallucination.m3_analyze import (analyze, auc, auc_report, category_precision, choose, gate,
                                       join_runs, kept_claims)
from rd_hallucination.m3_common import (bootstrap, groups_for, macro, policy_scores, read_json,
                                      resample_clusters, scoring, sha256)
from rd_hallucination.m3_compare import compare, load, randomization_report
from rd_hallucination.p0 import digest
from rd_hallucination.verify import tf_prompt


@pytest.fixture
def experiment(tmp_path, monkeypatch):
    samples, items = [], []
    root = tmp_path/'original'
    (root/'img_editing').mkdir(parents=True)
    for i in range(6):
        sid = str(i)
        path = f'img_editing/{i}.jpg'
        Image.new('RGB', (64, 48), (i*10, 30, 90)).save(root/path)
        sample = dict(batch='main', task='img_editing', runner_sample_id=sid, sample_path=path,
                      label='fake', modality='image', validation_status='valid', handled=False,
                      gt_status='matched', gt_artifacts=['Noise'], mapped_artifacts=['Noise', 'Blurriness'],
                      evaluation_artifacts=['Noise', 'Blurriness'], prediction='Likely Manipulated', detection_correct=True)
        samples.append(sample)
        for a in sample['mapped_artifacts']:
            key = ['main', 'img_editing', sid]
            items.append(dict(id=digest(key+[a]), sample_key=key, artifact=a, sample_path=path, modality='image', primary=True))
    manifest, sample_path, groups = tmp_path/'manifest.json', tmp_path/'samples.json', tmp_path/'train.csv'
    write_json(manifest, items)
    write_json(sample_path, samples)
    rows = [dict(sample_path=s['sample_path'], task=s['task'], label=s['label'], group_id=str(i//2), split='train') for i, s in enumerate(samples)]
    write_csv(groups, rows, list(rows[0]))
    monkeypatch.setattr(m3_ablate, 'inspect_loader', lambda: {'orientation': 'synthetic audited no transpose'})
    m3_ablate.build(manifest, root, tmp_path/'media')
    inventory = tmp_path/'media/m3_inventory.json'
    runs = {}
    settings = dict(cache_dir='/cache', dtype='bf16', frames=16, max_new_tokens=512, seed=42, do_sample=False, temperature=0.0)
    for kind in ('orig', 'blur', 'gray', 'sham'):
        run = tmp_path/kind
        runs[kind] = run
        data = root if kind == 'orig' else tmp_path/'media'/kind
        binding = dict(manifest_sha256=digest(items), settings=settings, data_root=str(data.resolve()),
                       official_commit=OFFICIAL_COMMIT, question_variant='official', definition=None)
        if kind != 'orig':
            binding.update(m3_ablate.media_binding(data, items))
        write_json(run/'config.json', binding)
        for item in items:
            q = .9 if kind in ('orig', 'sham') else .5 if kind == 'gray' or item['artifact'] == 'Noise' else .9
            write_json(run/'records'/(digest(item['id'])+'.json'), dict(item=item, q=q, mass=.8, answer='yes',
                       token_decision={'mode': 'single_token_union'}, prompt=tf_prompt('image', item['artifact']),
                       system_hint='same synthetic system', question_variant='official', definition=None))
    return dict(manifest=manifest, samples=sample_path, groups=groups, inventory=inventory, runs=runs)


def test_analysis_full_four_run_gate_rules_grids_and_provenance(tmp_path, experiment):
    frozen, report = analyze(experiment['manifest'], experiment['samples'], experiment['runs'], experiment['groups'],
                             experiment['inventory'], tmp_path/'report', n=20)
    assert frozen['gate']['passed'] and frozen['category_allowed']
    assert frozen['selected_m3']['policy'] == {'family': 'm3', 'tau': .4}
    assert frozen['selected_category']['policy'] == {'family': 'category', 'rho': 1.0}
    assert report['baseline_R5']['CHAIR'] == .5
    assert report['selected']['m3']['CHAIR'] == 0
    assert len(report['policies']['m3']) == 22
    assert len(report['policies']['q_orig']) == len(report['policies']['category']) == 22
    assert len(report['policies']['m3_category']) == 484
    assert report['AUROCs']['pooled']['AUROC']['s_blur']['estimate'] == 1
    assert report['AUROCs']['pooled']['AUROC']['q_orig']['estimate'] == .5
    assert report['AUROCs']['pooled']['AUROC']['s_blur']['groups_N'] == 3
    assert len(report['random_matched']['seeds']) == 100
    assert report['random_matched']['summary']['CHAIR']['mean'] > 0
    assert 'randomization_range' in report['random_matched']['summary']['CHAIR']
    assert read_json(tmp_path/'report/frozen_rule.json') == frozen


@pytest.mark.parametrize('failure', ['duplicate_manifest', 'missing_record', 'extra_record', 'settings', 'prompt', 'token', 'primary', 'mass', 'inventory'])
def test_join_rejects_contract_mismatches(experiment, failure):
    e = experiment
    manifest = read_json(e['manifest'])
    samples = read_json(e['samples'])
    record_file = next((e['runs']['blur']/'records').glob('*.json'))
    if failure == 'duplicate_manifest':
        manifest.append(manifest[0])
        e['manifest'].write_text(json.dumps(manifest))
    elif failure == 'missing_record':
        # Rename is reversible and retains the fixture data; no production deletion.
        record_file.rename(record_file.with_suffix('.missing'))
    elif failure == 'extra_record':
        write_json(record_file.with_name('extra.json'), read_json(record_file))
    elif failure == 'settings':
        file = e['runs']['blur']/'config.json'
        b = read_json(file)
        b['settings']['seed'] = 3
        file.write_text(json.dumps(b))
    elif failure in ('prompt', 'token', 'mass'):
        row = read_json(record_file)
        row[dict(prompt='prompt', token='token_decision', mass='mass')[failure]] = dict(prompt='wrong', token={'x': 0}, mass=2.)[failure]
        record_file.write_text(json.dumps(row))
    elif failure == 'primary':
        samples[0]['validation_status'] = 'error'
    elif failure == 'inventory':
        file = e['runs']['blur']/'config.json'
        b = read_json(file)
        b['ablation_inventory_sha256'] = 'wrong'
        file.write_text(json.dumps(b))
    with pytest.raises(ValueError):
        join_runs(e['manifest'], samples, e['runs'], e['inventory'])


def test_r5_category_zero_claims_gt_exclusions_and_empty_penalty(experiment):
    samples = read_json(experiment['samples'])
    claims, _ = join_runs(experiment['manifest'], samples, experiment['runs'])
    samples[0]['gt_status'] = 'zero'
    samples[1]['gt_status'] = 'unmatched'
    samples[2]['validation_status'] = 'error'
    priors = category_precision(samples)
    assert priors['Noise'] == dict(supported=3, claimed=3, precision=1.)
    assert priors['Banding'] == dict(supported=0, claimed=0, precision=None)
    unseen = copy.deepcopy(samples[3])
    unseen['mapped_artifacts'] = ['Banding']
    unseen_claim = dict(key=crosswalk_identity(unseen), artifact='Banding')
    assert kept_claims([unseen], [unseen_claim], dict(family='category', rho=1.), priors)[crosswalk_identity(unseen)] == {'Banding'}
    kept = kept_claims(samples, claims, dict(family='category', rho=1), priors)
    assert kept[crosswalk_identity(samples[2])] == {'Noise', 'Blurriness'}
    assert len(policy_scores(samples, kept)) == 3
    empty = {k: set() for k in kept}
    assert macro(policy_scores(samples, empty)) == dict(Cover=0., CHAIR=1., **{'F0.5': 0.})
    samples[3]['prediction'] = 'Likely Authentic'
    assert policy_scores(samples, kept)[0]['CHAIR'] == 1


def test_per_sample_matched_random_seed_determinism_and_counts(experiment):
    samples = read_json(experiment['samples'])
    claims, _ = join_runs(experiment['manifest'], samples, experiment['runs'])
    target = kept_claims(samples, claims, dict(family='m3', tau=.2))
    outcomes = []
    for seed in range(100):
        kept = kept_claims(samples, claims, dict(family='random_matched'), seed=seed, matched=target)
        assert all(len(kept[k]) == len(target[k]) for k in target)
        assert kept == kept_claims(samples, list(reversed(claims)), dict(family='random_matched'), seed=seed, matched=target)
        outcomes.append(kept)
    assert any(outcomes[0] != result for result in outcomes[1:])
    with pytest.raises(ValueError):
        kept_claims(samples, claims, dict(family='random_matched'), seed=100, matched=target)


def test_gate_every_condition_and_category_independent():
    base = dict(CHAIR=.5)
    best = dict(feasible=True, deleted_N=1, CHAIR=.1)
    q = dict(CHAIR=.2)
    assert gate(.65, .01, best, q, base, .3)['passed']
    for args in [(.64, .01, best, q, base, .3), (.7, 0, best, q, base, .3),
                 (.7, .1, dict(best, deleted_N=0), q, base, .3),
                 (.7, .1, dict(best, feasible=False), q, base, .3),
                 (.7, .1, dict(best, CHAIR=.5), q, base, .6),
                 (.7, .1, best, dict(CHAIR=.1), base, .3), (.7, .1, best, q, base, .1)]:
        result = gate(*args)
        assert not result['passed'] and result['reasons']
        assert result['verdict'] == 'insufficient evidence under this protocol'


def test_ties_auc_within_artifact_and_cluster_carry():
    policies = [dict(feasible=True, CHAIR=.1, deleted_N=2, policy=dict(tau=.2)),
                dict(feasible=True, CHAIR=.1, deleted_N=1, policy=dict(tau=.1)),
                dict(feasible=True, CHAIR=.1, deleted_N=1, policy=dict(tau=.3))]
    assert choose(policies)['policy']['tau'] == .3
    assert choose([dict(policies[0], feasible=False)]) is None
    rows = [dict(supported=i<5, q_orig=.5, s_blur=float(i<5), artifact='Noise', scoring=True,
                 task='img_editing', key=('main','img_editing',str(i)), group=str(i//2)) for i in range(10)]
    assert auc(rows, 'q_orig') == .5 and auc(rows, 's_blur') == 1
    report = auc_report(rows, {r['key']: r['group'] for r in rows}, 10)
    assert report['within_artifact']['Noise']['AUROC']['s_blur']['estimate'] == 1
    sampled = resample_clusters(rows, lambda r:r['group'], random.Random(1))
    for group in {r['group'] for r in sampled}:
        subset = [r for r in sampled if r['group'] == group]
        assert len(subset) % 2 == 0
        assert {r['key'] for r in subset} == {r['key'] for r in rows if r['group'] == group}
    assert bootstrap(rows, lambda rs: len(rs), lambda r:r['group'], 10)['ci95'] == [10,10]
    # Split clusters with no claims/scoring rows still participate in draws.
    result = bootstrap(rows[:2], len, lambda r:r['group'], 100, group_universe=['0','empty'])
    assert result['groups_N'] == 2 and result['represented_groups_N'] == 1
    assert result['ci95'] == [0,4]


def test_compare_strict_population_group_and_row_intervals(experiment):
    samples = read_json(experiment['samples'])
    for s in samples:
        s.update(Cover=1., CHAIR=.5, **{'F0.5': 5/9})
    changed = copy.deepcopy(samples)
    for s in changed:
        s.update(CHAIR=0., **{'F0.5': 1.})
        s['mapped_artifacts'] = ['Noise']
    report = compare(samples, changed, experiment['groups'], 20)
    assert report['val_success']
    assert report['overall']['R5']['CHAIR']['group']['ci95'] == [-.5,-.5]
    assert report['overall']['R5']['CHAIR']['group']['groups_N'] == 3
    assert report['overall']['R5']['CHAIR']['row']['groups_N'] == 6
    assert report['overall']['Acc']['group']['estimate'] == 0
    for bad in (changed[:-1], changed+[changed[0]]):
        with pytest.raises(ValueError):
            compare(samples, bad, experiment['groups'], 10)
    for field, value in [('gt_status','zero'), ('validation_status','error'), ('Cover',None), ('sample_path','wrong')]:
        bad = copy.deepcopy(changed)
        bad[0][field] = value
        with pytest.raises(ValueError):
            compare(samples, bad, experiment['groups'], 10)


def test_randomization_val_summary_population_and_sample_matching(experiment, tmp_path):
    samples = read_json(experiment['samples'])
    for s in samples:
        s.update(Cover=1., CHAIR=.5, **{'F0.5':5/9})
    target = copy.deepcopy(samples)
    for s in target:
        s['mapped_artifacts'] = ['Noise']
        s.update(CHAIR=0., **{'F0.5':1.})
    random_policies = {i: copy.deepcopy(target) for i in range(100)}
    report = randomization_report(samples, target, random_policies, experiment['groups'])
    assert report['summary']['CHAIR'] == dict(mean=0., randomization_range=[0.,0.])
    with pytest.raises(ValueError, match='seeds'):
        randomization_report(samples, target, {0:target}, experiment['groups'])
    random_policies[0][0]['mapped_artifacts'] = []
    with pytest.raises(ValueError, match='every sample'):
        randomization_report(samples, target, random_policies, experiment['groups'])
    # Existing metrics CSV format is accepted without treating 'False' as true.
    row = dict(samples[0], mapped_artifacts=json.dumps(samples[0]['mapped_artifacts']),
               gt_artifacts=json.dumps(samples[0]['gt_artifacts']),
               evaluation_artifacts=json.dumps(samples[0]['evaluation_artifacts']), detection_correct='False')
    path = tmp_path/'sample.csv'
    write_csv(path, [row], list(row))
    assert load(path)[0]['detection_correct'] == 0.
    assert load(path)[0]['mapped_artifacts'] == ['Noise','Blurriness']
