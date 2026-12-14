"""CPU-only launcher contract tests. No runner/model inference is executed."""
import hashlib
import importlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap
from types import SimpleNamespace

import pytest

from rd_hallucination import mapper_launch
from rd_hallucination.common import MAPPER_DESCRIPTION, OFFICIAL, OFFICIAL_COMMIT, ROOT
from rd_hallucination.pipeline import commands


@pytest.fixture
def original_prompt():
    # Import definitions only; do not construct a model wrapper or call generate.
    if str(OFFICIAL) not in sys.path:
        sys.path.insert(0, str(OFFICIAL))
    return importlib.import_module('inference.wrappers.qwen').Qwen3TextWrapper._build_prompt


def fake_class(original):
    return type('FakeWrapper', (), {'_build_prompt': original})


class FakeTokenizer:
    def __init__(self, fail=False):
        self.calls = []
        self.fail = fail

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        if self.fail:
            raise ValueError('synthetic template failure')
        return json.dumps(messages)


@pytest.mark.parametrize('hint', [None, '  system hint  '])
def test_verified_template_call_only_adds_thinking_false(original_prompt, hint):
    source = textwrap.dedent(inspect.getsource(original_prompt)).replace('\r\n', '\n')
    assert hashlib.sha256(source.encode()).hexdigest() == mapper_launch.VERIFIED_PROMPT_SOURCE_SHA256
    wrapper = fake_class(original_prompt)
    old, new = FakeTokenizer(), FakeTokenizer()
    expected = original_prompt(SimpleNamespace(tokenizer=old, system_hint=hint), ' user text ')
    returned = mapper_launch.install_prompt_patch(wrapper)
    assert returned is original_prompt
    actual = wrapper._build_prompt(SimpleNamespace(tokenizer=new, system_hint=hint), ' user text ')
    assert actual == expected
    assert new.calls[0][0] == old.calls[0][0]
    assert new.calls[0][1] == dict(old.calls[0][1], enable_thinking=False)
    assert new.calls[0][1] == {'tokenize': False, 'add_generation_prompt': True, 'enable_thinking': False}


@pytest.mark.parametrize('tokenizer_kind', ['none', 'no-template', 'raises'])
@pytest.mark.parametrize('hint', [None, '  system hint  '])
def test_official_fallbacks_unchanged(original_prompt, tokenizer_kind, hint):
    tokenizer = {'none': None, 'no-template': object(), 'raises': FakeTokenizer(fail=True)}[tokenizer_kind]
    instance = SimpleNamespace(tokenizer=tokenizer, system_hint=hint)
    expected = original_prompt(instance, ' user text ')
    wrapper = fake_class(original_prompt)
    mapper_launch.install_prompt_patch(wrapper)
    assert wrapper._build_prompt(instance, ' user text ') == expected
    if tokenizer_kind == 'raises':
        assert tokenizer.calls[-1][1]['enable_thinking'] is False


def changed_signature(self, prompt: str, extra=None) -> str:
    return prompt


def changed_source(self, prompt: str) -> str:
    return 'unverified ' + prompt


@pytest.mark.parametrize('target,message', [(None, 'missing'), (SimpleNamespace(), 'missing'),
    (fake_class(changed_signature), 'signature differs'), (fake_class(changed_source), 'source differs')])
def test_patch_target_missing_or_changed_fails_closed(target, message):
    original = getattr(target, '_build_prompt', None)
    with pytest.raises(mapper_launch.PatchTargetError, match=message):
        mapper_launch.install_prompt_patch(target)
    assert getattr(target, '_build_prompt', None) is original


def test_unavailable_source_fails_closed(original_prompt, monkeypatch):
    wrapper = fake_class(original_prompt)
    def unavailable(_):
        raise OSError('source unavailable')
    monkeypatch.setattr(mapper_launch.inspect, 'getsource', unavailable)
    with pytest.raises(mapper_launch.PatchTargetError, match='Cannot verify'):
        mapper_launch.install_prompt_patch(wrapper)
    assert wrapper._build_prompt is original_prompt


def test_repeated_patch_fails_loudly(original_prompt):
    wrapper = fake_class(original_prompt)
    mapper_launch.install_prompt_patch(wrapper)
    with pytest.raises(mapper_launch.PatchTargetError, match='already patched'):
        mapper_launch.install_prompt_patch(wrapper)


@pytest.mark.parametrize('runner_raises', [False, True])
def test_launcher_unchanged_argv_and_restores_method(original_prompt, monkeypatch, capsys, runner_raises):
    wrapper = fake_class(original_prompt)
    argv = ['rd_hallucination.mapper_launch', '--backend', 'local', '--input-root', 'path with spaces',
            '--cache-dir', 'cache with spaces', '--max-new-tokens', '1024']
    monkeypatch.setattr(sys, 'argv', argv)
    snapshot = list(argv)
    imported = []
    def runner_main():
        assert sys.argv is argv and sys.argv == snapshot
        tokenizer = FakeTokenizer()
        wrapper._build_prompt(SimpleNamespace(tokenizer=tokenizer, system_hint=None), 'text')
        assert tokenizer.calls[0][1]['enable_thinking'] is False
        if runner_raises:
            raise RuntimeError('synthetic runner failure')
        return 73
    def import_fake(name):
        imported.append(name)
        if name == 'inference.wrappers.qwen':
            return SimpleNamespace(Qwen3TextWrapper=wrapper)
        if name == 'inference.runner.eval_hallucination_from_analysis_text':
            return SimpleNamespace(main=runner_main)
        raise AssertionError(name)
    monkeypatch.setattr(mapper_launch.importlib, 'import_module', import_fake)
    if runner_raises:
        with pytest.raises(RuntimeError, match='synthetic runner'):
            mapper_launch.main()
    else:
        assert mapper_launch.main() == 73
    assert imported == ['inference.wrappers.qwen', 'inference.runner.eval_hallucination_from_analysis_text']
    assert wrapper._build_prompt is original_prompt
    assert sys.argv == snapshot
    output = capsys.readouterr().out
    assert MAPPER_DESCRIPTION in output and OFFICIAL_COMMIT in output


def test_missing_target_exits_before_runner_import(monkeypatch, capsys):
    def import_fake(name):
        assert name == 'inference.wrappers.qwen'
        return SimpleNamespace()
    monkeypatch.setattr(mapper_launch.importlib, 'import_module', import_fake)
    with pytest.raises(SystemExit) as error:
        mapper_launch.main()
    assert error.value.code == 2
    output = capsys.readouterr()
    assert '[FATAL]' in output.err and 'was not started' in output.err
    assert not output.out


@pytest.mark.parametrize('stage', ['detection', 'type-a', 'mapper'])
def test_planning_requires_explicit_cache(stage, tmp_path):
    for cache in (None, '', '  '):
        with pytest.raises(ValueError, match='--cache-dir is required'):
            commands(stage, manifest=tmp_path, run='run', input_root='inputs', output='outputs', cache_dir=cache)


def test_planner_launcher_cache_and_frozen_args(tmp_path):
    (tmp_path / 'manifest_config.json').write_text(json.dumps({'benchmark_root': 'original', 'tasks': ['img_editing']}))
    cache = str((tmp_path / 'explicit cache').resolve())
    for stage in ('detection', 'type-a', 'mapper'):
        cmd = commands(stage, manifest=tmp_path, run='run', input_root='inputs', output='outputs', cache_dir=cache)[0]
        assert cmd[cmd.index('--cache-dir')+1] == cache
        assert '/project/aimm/benchmark/models' not in cmd
        expected_tokens = {'detection': '256', 'type-a': '512', 'mapper': '1024'}[stage]
        assert cmd[cmd.index('--max-new-tokens')+1] == expected_tokens
        if stage == 'mapper':
            assert cmd[:4] == [sys.executable, '-B', '-m', 'rd_hallucination.mapper_launch']
            assert cmd[cmd.index('--backend')+1] == 'local'
            assert cmd[cmd.index('--model-id')+1] == 'Qwen/Qwen3-8B'
            assert cmd[cmd.index('--analysis-field')+1] == 'response'
            assert cmd[cmd.index('--modalities')+1:cmd.index('--modalities')+3] == ['image', 'video']
        else:
            assert cmd[cmd.index('--seed')+1] == '42'
            assert cmd[cmd.index('--video-max-frames')+1] == '16'


@pytest.mark.parametrize('entry', [('rd_hallucination.run_mapper', []), ('rd_hallucination.pipeline', ['mapper'])])
def test_cli_mapper_plans_launcher_and_rejects_missing_cache(tmp_path, entry):
    module, positionals = entry
    base = [sys.executable, '-B', '-m', module, *positionals, '--dry-run', '--input-root', 'inputs', '--output', 'outputs']
    result = subprocess.run(base, cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 2 and '--cache-dir' in result.stderr
    result = subprocess.run(base + ['--cache-dir', str(tmp_path / 'cache')], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert 'rd_hallucination.mapper_launch' in result.stdout and '--cache-dir' in result.stdout
    assert f'PYTHONPATH must include package parent: {Path(__file__).resolve().parents[2]}' in result.stdout


def test_launcher_as_module_from_official_cwd_with_fake_runner(tmp_path):
    # Test the actual -m entry point, cwd and PYTHONPATH. Only the heavy official
    # runner is substituted; the real Qwen method is imported and source-verified.
    (tmp_path / 'sitecustomize.py').write_text(textwrap.dedent('''
        import json, sys
        from pathlib import Path
        from types import ModuleType
        runner = ModuleType('inference.runner.eval_hallucination_from_analysis_text')
        def main():
            from inference.wrappers.qwen import Qwen3TextWrapper
            class FakeTokenizer:
                def apply_chat_template(self, messages, **kwargs):
                    self.kwargs = kwargs
                    return 'fake template'
            wrapper = object.__new__(Qwen3TextWrapper)
            wrapper.tokenizer = FakeTokenizer()
            wrapper.system_hint = None
            assert wrapper._build_prompt('text') == 'fake template'
            print(json.dumps({'argv': sys.argv[1:], 'kwargs': wrapper.tokenizer.kwargs, 'cwd': str(Path.cwd())}))
        runner.main = main
        sys.modules[runner.__name__] = runner
    '''), encoding='utf-8')
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONPATH=os.pathsep.join((str(Path(__file__).resolve().parents[2]), str(tmp_path))),
               CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    args = ['--backend', 'local', '--model-id', 'Qwen/Qwen3-8B', '--analysis-field', 'response',
            '--max-new-tokens', '1024', '--cache-dir', str(tmp_path / 'fake cache')]
    result = subprocess.run([sys.executable, '-B', '-m', 'rd_hallucination.mapper_launch', *args],
                            cwd=OFFICIAL, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert MAPPER_DESCRIPTION in result.stdout and OFFICIAL_COMMIT in result.stdout
    payload = json.loads(result.stdout.splitlines()[-1])
    assert payload['argv'] == args
    assert payload['kwargs'] == dict(tokenize=False, add_generation_prompt=True, enable_thinking=False)
    assert Path(payload['cwd']) == OFFICIAL


def test_module_missing_target_nonzero_from_official_cwd(tmp_path):
    (tmp_path / 'sitecustomize.py').write_text(
        "import sys\nfrom types import ModuleType\nsys.modules['inference.wrappers.qwen'] = ModuleType('inference.wrappers.qwen')\n",
        encoding='utf-8')
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONPATH=os.pathsep.join((str(Path(__file__).resolve().parents[2]), str(tmp_path))))
    result = subprocess.run([sys.executable, '-B', '-m', 'rd_hallucination.mapper_launch', '--help'],
                            cwd=OFFICIAL, env=env, capture_output=True, text=True)
    assert result.returncode == 2 and '[FATAL]' in result.stderr and 'was not started' in result.stderr


def test_mapper_caption_in_generated_results(tmp_path):
    from rd_hallucination.metrics import summarize
    from rd_hallucination.reliability import agreement
    from rd_hallucination.audit import generate
    from rd_hallucination.tests.test_phase1 import response, mapped
    from openpyxl import load_workbook
    assert all(r['mapper_configuration'] == MAPPER_DESCRIPTION for r in summarize([], 'B'))
    pred = response()
    assert agreement([mapped(pred)], [mapped(pred)])['mapper_configuration'] == MAPPER_DESCRIPTION
    preds = [response(sid=str(i), label='fake' if i % 2 else 'real') for i in range(4)]
    output = tmp_path / 'audit.xlsx'
    generate(preds, [mapped(p) for p in preds], output, n=4)
    workbook = load_workbook(output)
    assert MAPPER_DESCRIPTION in workbook['Definitions']['B3'].value
    assert all(sheet.oddHeader.center.text == MAPPER_DESCRIPTION for sheet in workbook)
