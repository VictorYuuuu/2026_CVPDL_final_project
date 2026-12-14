"""Frozen P0-def amendment; CPU mocks only, including GPU monitoring."""
import json
import sys
from types import SimpleNamespace

import pytest

from rd_hallucination.common import write_json
from rd_hallucination.official import ARTIFACTS
from rd_hallucination.p0 import run_manifest
from rd_hallucination.p0_report import load_run, main as report_main
from rd_hallucination.verify import DEFINITIONS, parse_definitions, tf_prompt


@pytest.mark.parametrize('variant', ['official', 'definition'])
def test_verifier_variant_preserves_hint_scoring_and_tokens(tmp_path, variant):
    import torch
    from rd_hallucination.tests.test_p0 import Tokenizer
    from rd_hallucination.verify import Verifier, system_hint
    class Model:
        def generate(self, **kwargs):
            return SimpleNamespace(sequences=torch.tensor([[2, 0]]),
                                   logits=(torch.tensor([[2., 1., 0.]]),))
    class Wrapper:
        model = Model()
        processor = SimpleNamespace(tokenizer=Tokenizer())
        def ensure_loaded(self):
            pass
        def generate(self, sample):
            assert sample.prompt == tf_prompt('image', 'Noise', variant)
            self.model.generate(input_ids=torch.tensor([[2]]))
            return 'yes'
    result = Verifier(Wrapper(), variant)(tmp_path / 'media', 'image', 'Noise')
    assert result['question_variant'] == variant
    assert result['definition'] == (DEFINITIONS['Noise'] if variant == 'definition' else None)
    assert result['system_hint'] == system_hint()
    assert result['answer'] == 'yes'
    assert result['q'] == pytest.approx(.73105857863)
    assert result['mass'] == pytest.approx(.9099694268)
    assert result['token_decision']['token_ids'] == {'yes': [0], 'no': [1]}


@pytest.mark.parametrize('modality,artifact,definition', [
    ('image', 'Noise', 'Random, fine speckles or a sandy texture across the image.'),
    ('video', 'Flicker', 'Noticeable and often rapid variation in the overall brightness of the video.'),
])
def test_exact_definition_prompt(modality, artifact, definition):
    assert tf_prompt(modality, artifact, 'definition') == (
        f'<{modality}>\nIs there {artifact} in the {modality}? '
        f'Definition of {artifact}: {definition} '
        '(Answer yes if you think it is true, and answer no otherwise.)')


def test_definitions_complete_and_fail_loudly():
    from mapping_prompt import mapping_prompt
    assert len(DEFINITIONS) == len(ARTIFACTS) == 27
    assert set(DEFINITIONS) == set(ARTIFACTS)
    assert all(isinstance(d, str) and d.strip() for d in DEFINITIONS.values())
    assert parse_definitions(mapping_prompt) == DEFINITIONS
    with pytest.raises(ValueError, match='Missing official definitions'):
        parse_definitions(mapping_prompt.replace('* **Noise**', '* **Unknown**'))
    with pytest.raises(ValueError, match='Invalid official definition'):
        parse_definitions(mapping_prompt.replace('["Random, fine speckles or a sandy texture across the image."]', '[""]'))


@pytest.mark.parametrize('modality', ['image', 'video'])
def test_default_prompt_unchanged(modality):
    expected = (f'<{modality}>\nIs there Noise in the {modality}? '
                '(Answer yes if you think it is true, and answer no otherwise.)')
    assert tf_prompt(modality, 'Noise') == tf_prompt(modality, 'Noise', 'official') == expected
    with pytest.raises(ValueError, match='Unknown question variant'):
        tf_prompt(modality, 'Noise', 'other')


def setup_run(tmp_path, variant='official'):
    manifest = tmp_path / 'manifest.json'
    write_json(manifest, [dict(id='one', sample_path='media', modality='image', artifact='Noise', gt_answer=True)])
    write_json(tmp_path / 'selection.json', dict(strata=[]))
    (tmp_path / 'media').write_text('mock', encoding='utf-8')
    out = tmp_path / 'run'
    run_manifest(manifest, tmp_path, out,
                 lambda: lambda *args: dict(answer='yes', q=.8, mass=.5, token_decision={}),
                 question_variant=variant)
    return manifest, out


@pytest.mark.parametrize('variant', ['official', 'definition'])
def test_metadata_resume_and_report(tmp_path, monkeypatch, capsys, variant):
    manifest, out = setup_run(tmp_path, variant)
    config = json.loads((out / 'config.json').read_text(encoding='utf-8'))
    row = load_run(out, manifest)[0]
    definition = DEFINITIONS['Noise'] if variant == 'definition' else None
    assert config['question_variant'] == row['question_variant'] == variant
    assert row['definition'] == definition
    assert config['definition'] == ({'Noise': definition} if definition else None)
    factory = lambda: pytest.fail('resume must not load model')
    run_manifest(manifest, tmp_path, out, factory, resume=True, question_variant=variant)
    with pytest.raises(ValueError, match='configuration mismatch'):
        run_manifest(manifest, tmp_path, out, factory, resume=True,
                     question_variant='definition' if variant == 'official' else 'official')
    monkeypatch.setattr(sys, 'argv', ['p0_report', '--run', str(out), '--manifest', str(manifest),
                                    '--output', str(tmp_path / 'report')])
    report_main()
    assert json.loads(capsys.readouterr().out)['question_variant'] == variant
    # A record's variant must agree with the binding, even if all rows were tampered together.
    file = next((out / 'records').glob('*.json'))
    row['question_variant'] = 'definition' if variant == 'official' else 'official'
    file.write_text(json.dumps(row), encoding='utf-8')
    with pytest.raises(ValueError, match='variant'):
        run_manifest(manifest, tmp_path, out, factory, resume=True, question_variant=variant)
    with pytest.raises(ValueError, match='variant'):
        load_run(out, manifest)


def test_legacy_official_resume_and_report(tmp_path, monkeypatch, capsys):
    manifest, out = setup_run(tmp_path)
    for file in [out / 'config.json', *list((out / 'records').glob('*.json'))]:
        value = json.loads(file.read_text(encoding='utf-8'))
        value.pop('question_variant')
        value.pop('definition')
        file.write_text(json.dumps(value), encoding='utf-8')
    before = {p: p.read_bytes() for p in [out / 'config.json', *list((out / 'records').glob('*.json'))]}
    run_manifest(manifest, tmp_path, out, lambda: pytest.fail('already complete'), resume=True)
    assert all(p.read_bytes() == value for p, value in before.items())
    monkeypatch.setattr(sys, 'argv', ['p0_report', '--run', str(out), '--manifest', str(manifest),
                                    '--output', str(tmp_path / 'report')])
    report_main()
    assert json.loads(capsys.readouterr().out)['question_variant'] == 'official'


@pytest.mark.parametrize('visible,expected', [(None, '0'), ('3', '3'), ('2,5', '2'),
                                           (' GPU-abcd , GPU-efgh', 'GPU-abcd')])
def test_timed_gpu_selection_and_telemetry(tmp_path, monkeypatch, visible, expected):
    from rd_hallucination import p0_timed
    if visible is None:
        monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)
    else:
        monkeypatch.setenv('CUDA_VISIBLE_DEVICES', visible)
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(stdout='123\n')
    monkeypatch.setattr(p0_timed.subprocess, 'run', run)
    monkeypatch.setattr(p0_timed.subprocess, 'Popen',
                        lambda *args, **kwargs: SimpleNamespace(poll=lambda: 0))
    monkeypatch.setattr(sys, 'argv', ['p0_timed', '--output', str(tmp_path / 'timed'), '--', 'mock'])
    with pytest.raises(SystemExit) as exc:
        p0_timed.main()
    assert exc.value.code == 0
    assert calls == [['nvidia-smi', f'--id={expected}', '--query-gpu=memory.used',
                      '--format=csv,noheader,nounits']]
    telemetry = json.loads((tmp_path / 'timed/telemetry.json').read_text(encoding='utf-8'))
    assert telemetry['monitored_gpu_id'] == expected
    assert telemetry['peak_whole_GPU_used_MiB'] == 123
