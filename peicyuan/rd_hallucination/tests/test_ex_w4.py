"""EX r4 CPU contracts: W4 prompt, bundle binding, 512-token engine, keep-rate diagnostic."""
import json
import sys

import numpy as np
import pytest

from rd_hallucination import ex_region as R, ex_write as W, ex_analyze as A, ex_w4 as X
from rd_hallucination.m3_common import sha256
from rd_hallucination.tests.test_ex import bundle, fake_snapshot, FakeEngine, infer  # noqa: F401


class Engine4(FakeEngine):
    budgets = []

    def __init__(self, spec, cache, mode, max_new_tokens=None):
        super().__init__(spec, cache, mode)
        self.budgets.append((mode, max_new_tokens))


@pytest.fixture
def r4(bundle):
    b = bundle
    items3, writer3, mapper3 = infer(b)
    manifest = X.make_items(items3, b['ex'].parent/'ex4')
    return dict(b=b, source=items3, w3=writer3, m3=mapper3, ex4=b['ex'].parent/'ex4',
                items=b['ex'].parent/'ex4/DEV/items.json', manifest=manifest)


def infer4(r, prefix='dev', limit=None, factory=Engine4):
    out = r['ex4']
    writer, mapper = out/(prefix+'-writer'), out/(prefix+'-mapper')
    kw = dict(bundle_loader=X.load_w4_bundle, profile=X.PROFILE, factory=factory, snapshot_fn=fake_snapshot)
    W.run('write', r['items'], writer, 'cache', r['b']['media'], limit_images=limit, **kw)
    W.run('map', r['items'], mapper, 'cache', writer=writer, limit_images=limit, **kw)
    return writer, mapper


def test_w4_prompt_is_literal_and_items_keep_ids(r4):
    src, _ = R.load_bundle(r4['source'])
    before = sha256(r4['source'])
    m, p = X.load_w4_bundle(r4['items'])
    assert m['items'] == src['items'] and m['source_items_sha256'] == before
    row = m['items'][0]
    prompt = p['prompts'][row['item_id']]['W4']
    expected = (R.first_line(row['artifact'])+'Check these regions one by one: '+', '.join(row['prior'])+'.\n'
                'For each region, write one short sentence that names the region and says what looks wrong there. '
                'Describe only what you can see. If a region looks normal, or is not in the image, say so.\n'
                'After the description, write exactly one final line: Regions: [only the regions where you can see '
                'the artifact, chosen from: '+', '.join(R.REGIONS)+']. If you cannot see the artifact, leave the brackets empty.')
    assert prompt == expected and prompt.count('Regions:') == 1
    assert prompt.startswith(R.writer_prompt(row['artifact'], 'W1', [], []).split('\n')[0]+'\n')
    assert p['prompts'][row['item_id']]['W4-gray'] == prompt
    assert sha256(r4['source']) == before
    assert not (r4['source'].parent/'W4').exists()
    with pytest.raises(FileExistsError):
        X.make_items(r4['source'], r4['ex4'])
    with pytest.raises(ValueError, match='outside'):
        X.make_items(r4['source'], r4['source'].parent.parent/'inside')
    prompts = r4['items'].parent/'prompts.json'
    prompts.write_text(prompts.read_text()+' ', encoding='utf-8')
    with pytest.raises(ValueError, match='changed'):
        X.load_w4_bundle(r4['items'])


def test_r3_outputs_still_load_and_verify(r4):
    manifest, wc, mc, wr, mr = A.complete(r4['source'], r4['w3'], r4['m3'])
    assert len(wr) == 48 and 'profile' not in wc and wc['max_new_tokens'] == 256


def test_profile_budget_reaches_engine_and_config(r4):
    Engine4.budgets = []
    FakeEngine.calls = []
    writer, mapper = infer4(r4)
    assert Engine4.budgets == [('write', 512), ('map', None)]
    wc, wr = W.load_records(writer)
    mc, mr = W.load_records(mapper)
    assert wc['max_new_tokens'] == 512 and wc['profile'] == X.PROFILE and mc['max_new_tokens'] == 1024
    assert len(wr) == 24 and {w['condition'] for w in wr.values()} == set(X.CONDITIONS)
    gray = [c for c in FakeEngine.calls if c[0] == 'write' and 'gray' in c[2].parts]
    assert len(gray) == 12
    with pytest.raises(ValueError, match='conditions'):
        W.run('write', r4['items'], r4['ex4']/'bad', 'cache', r4['b']['media'], conditions=['W1'],
              bundle_loader=X.load_w4_bundle, profile=X.PROFILE, factory=Engine4, snapshot_fn=fake_snapshot)


@pytest.mark.parametrize('mode,passed,expected', [('write', 512, 512), ('write', None, 256), ('map', 512, 1024)])
def test_engine_uses_profile_max_new_tokens(monkeypatch, mode, passed, expected):
    import torch
    from types import SimpleNamespace
    from rd_hallucination import mapper_launch
    observed = {}
    def instantiate(model_id, **kwargs):
        observed.update(kwargs)
        class Wrapper:
            def ensure_loaded(self):
                pass
        return Wrapper()
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 1)
    monkeypatch.setitem(sys.modules, 'inference.runner.tf_eval', SimpleNamespace(instantiate_wrapper=instantiate))
    monkeypatch.setitem(sys.modules, 'inference.wrappers.qwen', SimpleNamespace(Qwen3TextWrapper=object))
    monkeypatch.setattr(mapper_launch, 'install_prompt_patch', lambda cls: None)
    W.Engine(dict(model='m', path='/p'), 'cache', mode, max_new_tokens=passed)
    assert observed['max_new_tokens'] == expected


def test_keep_rate_counts_and_difference():
    rows = [dict(prior=['Back', 'Object'], gt_regions=['Back']), dict(prior=['Back', 'Ear'], gt_regions=['Ear'])]
    weights = np.ones((5, 2))
    k = X.keep_rates(rows, [['Back'], ['Ear', 'Back']], weights)
    assert k['pairs'] == 4
    assert k['share_kept']['mean'] == .75
    assert k['keep_rate_hinted_in_GT'] == dict(mean=1., ci95=[1., 1.], N=2, valid_replicates=5)
    assert k['keep_rate_hinted_not_in_GT']['mean'] == .5 and k['keep_rate_hinted_not_in_GT']['N'] == 2
    assert k['keep_rate_difference_in_minus_not']['mean'] == .5
    none = X.keep_rates(rows, [[], []], weights)
    assert none['keep_rate_difference_in_minus_not']['mean'] == 0
    allin = X.keep_rates([dict(prior=['Back'], gt_regions=['Back'])], [['Back']], np.ones((5, 1)))
    assert allin['keep_rate_hinted_not_in_GT']['mean'] is None
    assert allin['keep_rate_difference_in_minus_not']['mean'] is None


def test_smoke_and_dev_reports_sealed_and_bound(r4):
    writer, mapper = infer4(r4, 'smoke', 5)
    out4 = r4['ex4']
    smoke = X.run('smoke-report', r4['items'], writer, mapper, out4/'smoke-report')
    assert smoke['format_failure_over_10_percent'] is False and smoke['images'] == 5
    assert 'format_failure_over_10_percent' in json.loads((out4/'smoke-report/report.json').read_text())
    with pytest.raises(ValueError, match='image limit|conditions'):
        X.run('dev', r4['items'], writer, mapper, out4/'x', r4['source'], r4['w3'], r4['m3'])
    writer, mapper = infer4(r4)
    report = X.run('dev', r4['items'], writer, mapper, out4/'dev-report', r4['source'], r4['w3'], r4['m3'])
    assert report['N'] == 12 and report['bootstrap'] == 2000
    assert report['source_items_file_sha256'] == sha256(r4['source'])
    R.checked(out4/'dev-report/report.json')
    all_ = report['metrics']['all']
    assert {'W4/line', 'W4/prose', 'W4-gray/line', 'W1/line', 'W3/prose', 'prior', 'all-12'} <= set(all_)
    assert set(report['contrasts']['all']) == {f'W4/{s} - {b}' + (f'/{s}' if b != 'prior' else '')
                                               for s in ('line', 'prose') for b in ('W3', 'prior', 'W4-gray')}
    assert all(report['keep_rates'][k]['pairs'] > 0 for k in ('W4/line', 'W4/prose', 'W4-gray/line', 'W4-gray/prose'))
    assert report['diagnostics']['W4']['mean_hint_size'] > 0
    text = (out4/'dev-report/report.md').read_text(encoding='utf-8')
    assert 'Keep rate of hinted regions' in text and 'exploratory' in text
    # Binding: another items file, or r3 dirs of the wrong scope, are rejected.
    other = r4['b']['ex']/'val-copy.json'
    other.write_bytes(r4['source'].read_bytes()+b' ')
    with pytest.raises(ValueError, match='not bound'):
        X.run('dev', r4['items'], writer, mapper, out4/'y', other, r4['w3'], r4['m3'])
    with pytest.raises(ValueError, match='dev needs'):
        X.run('dev', r4['items'], writer, mapper, out4/'z')


def test_r3_writer_from_other_items_is_rejected(r4):
    b = r4['b']
    items, writer, mapper = infer(b, prefix='smoke', limit=5)
    writer4, mapper4 = infer4(r4)
    with pytest.raises(ValueError, match='four-condition'):
        X.run('dev', r4['items'], writer4, mapper4, r4['ex4']/'bad', items, writer, mapper)


def test_cli_help_cpu(monkeypatch, capsys):
    monkeypatch.setattr(sys, 'argv', ['ex_w4', '--help'])
    with pytest.raises(SystemExit) as result:
        X.main()
    assert result.value.code == 0 and 'smoke-report' in capsys.readouterr().out
