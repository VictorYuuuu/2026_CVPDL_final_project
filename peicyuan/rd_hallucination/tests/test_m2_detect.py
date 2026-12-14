"""M2 sampling launcher: mocks only; no weights, no GPU."""
import importlib
import json
import sys
import types
from pathlib import Path

import pytest
import torch

from rd_hallucination import m2_detect
from rd_hallucination.common import OFFICIAL

if str(OFFICIAL) not in sys.path:
    sys.path.insert(0, str(OFFICIAL))
qwen = importlib.import_module('inference.wrappers.qwen')
common = importlib.import_module('inference.runner.common')
samples = importlib.import_module('inference.dataio.samples')


class FakeInputs(dict):
    def to(self, device=None):
        return self


class FakeProcessor:
    def apply_chat_template(self, messages, **kw):
        return 'prompt'

    def __call__(self, **kw):
        return FakeInputs(input_ids=torch.zeros(1, 3, dtype=torch.long))

    def batch_decode(self, ids, **kw):
        return ['Likely Manipulated.\nBlurriness near the edge.']


class FakeModel:
    device = 'cpu'

    def __init__(self):
        self.calls = []

    def generate(self, **kwargs):
        self.calls.append({k: v for k, v in kwargs.items() if k != 'input_ids'})
        return torch.zeros(1, 6, dtype=torch.long)


@pytest.fixture
def fake_qwen_wrapper(monkeypatch, tmp_path):
    utils = types.ModuleType('qwen_vl_utils')
    utils.process_vision_info = lambda messages: (None, None)
    monkeypatch.setitem(sys.modules, 'qwen_vl_utils', utils)
    wrapper = qwen.Qwen3VLWrapper(model_id='Qwen/Qwen3-VL-8B-Instruct', max_new_tokens=256)
    wrapper._loaded = True
    wrapper.processor, wrapper.model = FakeProcessor(), FakeModel()
    monkeypatch.setattr(common, 'build_model_wrapper', lambda *a, **k: wrapper)
    media = tmp_path / 'a.png'
    media.write_bytes(b'x')
    sample = samples.TaskSample(task='img_editing', sample_id='007', modality='image', prompt='<image>\nDescribe.',
                                fake_path=str(media), relative_fake_path='img_editing/a.png', label='fake')
    return wrapper, {'img_editing': [sample]}


def run_official_runner(tasks, out):
    common.run_model_inference(tasks, model_ids=['Qwen/Qwen3-VL-8B-Instruct'], output_root=out, max_new_tokens=256,
                               base_seed=1234, system_hint='hint')


def test_unpatched_official_runner_is_greedy_and_resets_plain_overrides(fake_qwen_wrapper, tmp_path):
    """Documents WHY the property is needed: a plain attribute is wiped per item (runner/common.py:175)."""
    wrapper, tasks = fake_qwen_wrapper
    wrapper.generation_overrides = {'do_sample': True, 'temperature': 0.7, 'top_p': 0.9}
    run_official_runner(tasks, tmp_path / 'out')
    call = wrapper.model.calls[0]
    assert call['do_sample'] is False and call['temperature'] == 0.0 and 'top_p' not in call


def test_sampling_survives_per_item_reset_and_reaches_generate(fake_qwen_wrapper, tmp_path):
    wrapper, tasks = fake_qwen_wrapper
    two = tasks['img_editing'] * 1
    two = two + [samples.TaskSample(**{**two[0].__dict__, 'sample_id': '008'})]
    undo = m2_detect.install_sampling(qwen.Qwen3VLWrapper, m2_detect.sampling_kwargs(0.7, 0.9))
    undo_tag = m2_detect.install_record_tagging(common, dict(sample_index=1, seed=1234, do_sample=True))
    try:
        run_official_runner({'img_editing': two}, tmp_path / 'out')
    finally:
        undo_tag()
        undo()
    assert len(wrapper.model.calls) == 2
    for call in wrapper.model.calls:  # BOTH items, i.e. survives the reset before each item
        assert call['do_sample'] is True and call['temperature'] == 0.7 and call['top_p'] == 0.9
        assert call['max_new_tokens'] == 256
    rec = json.loads((tmp_path / 'out/models/Qwen3-VL-8B-Instruct/img_editing/007.json').read_text(encoding='utf-8'))
    assert rec['m2_sampling'] == dict(sample_index=1, seed=1234, do_sample=True)
    assert rec['final_seed'] == 1234 and rec['response'].startswith('Likely Manipulated')
    summary = json.loads((tmp_path / 'out/models/Qwen3-VL-8B-Instruct/img_editing.json').read_text(encoding='utf-8'))
    assert all('m2_sampling' in r for r in summary)
    # undone: class is greedy again
    assert not isinstance(qwen.Qwen3VLWrapper.__dict__.get('generation_overrides'), property)


def test_top_k_only_when_explicit():
    assert 'top_k' not in m2_detect.sampling_kwargs(0.7, 0.9)
    assert m2_detect.sampling_kwargs(0.7, 0.9, 20)['top_k'] == 20
    with pytest.raises(ValueError):
        m2_detect.sampling_kwargs(0.0, 0.9)
    with pytest.raises(ValueError):
        m2_detect.sampling_kwargs(0.7, 1.5)


def test_install_fails_closed_if_official_generate_changed():
    class Other:
        def generate(self, sample):
            return 'x'
    with pytest.raises(m2_detect.SamplingPatchError):
        m2_detect.install_sampling(Other, {'do_sample': True})


def manifest(tmp_path):
    folder = tmp_path / 'man'
    for task in ('img_editing', 'vid_x'):
        (folder / task).mkdir(parents=True)
    (folder / 'realvideo' / 'vid_x').mkdir(parents=True)
    (folder / 'manifest_config.json').write_text(json.dumps(
        {'benchmark_root': str(tmp_path / 'media'), 'tasks': ['img_editing', 'vid_x'],
         'batches': {'main': ['img_editing', 'vid_x'], 'realvideo': ['vid_x']}}), encoding='utf-8')
    return folder


def test_plan_layout_seeds_and_step0_equivalence(tmp_path):
    man = manifest(tmp_path)
    plan = m2_detect.plan_commands(manifest=man, run_dir=tmp_path / 'run', cache_dir=tmp_path, n=3,
                                   temperature=0.8, gpus='0')
    det = [p for p in plan if p['stage'] == 'detect']
    mp = [p for p in plan if p['stage'] == 'mapper']
    assert len(det) == 3 * 3 and len(mp) == 3 * 2  # 3 task-batches, 2 batches
    assert sorted({p['seed'] for p in plan}) == [1000, 2000, 3000]
    assert [p['seed'] for p in plan if p['stage'] == 'detect' and p['sample'] == 2][0] == 3000
    for p in det:
        cmd = p['cmd']
        i = cmd.index('rd_hallucination.m2_detect')
        mine, official = cmd[i + 2:cmd.index('--')], cmd[cmd.index('--') + 1:]
        assert cmd[i + 1] == 'run' and mine[:4] == ['--sample-index', str(p['sample']), '--seed', str(p['seed'])]
        assert '--seed' not in official
        assert official[official.index('--max-new-tokens') + 1] == '256'
        assert official[official.index('--video-max-frames') + 1] == '16'
        assert official[official.index('--models') + 1] == 'Qwen/Qwen3-VL-8B-Instruct'
        out_root = Path(official[official.index('--output-root') + 1])
        assert out_root.parent == (tmp_path / 'run' / f"s{p['sample']}" / 'B').resolve()
    for p in mp:
        cmd = p['cmd']
        assert Path(cmd[cmd.index('--input-root') + 1]).as_posix().endswith(f"s{p['sample']}/B/{p['batch']}/models/Qwen3-VL-8B-Instruct")
        assert Path(cmd[cmd.index('--output-dir') + 1]).as_posix().endswith(f"s{p['sample']}/mapB/{p['batch']}")
        assert 'rd_hallucination.mapper_launch' in cmd
    empty = tmp_path / 'man_nort'
    empty.mkdir()
    (empty / 'manifest_config.json').write_text(json.dumps({'benchmark_root': 'x', 'tasks': ['img_editing'],
        'batches': {'main': ['img_editing'], 'realvideo': []}}), encoding='utf-8')
    (empty / 'img_editing').mkdir()
    no_rv = m2_detect.plan_commands(manifest=empty, run_dir=tmp_path / 'run', cache_dir=tmp_path, n=1)
    assert [p.get('batch') for p in no_rv if p['stage'] == 'mapper'] == ['main']  # no mapper for an empty batch
    only = m2_detect.plan_commands(manifest=man, run_dir=tmp_path / 'run', cache_dir=tmp_path, n=3, only_sample=1,
                                   stages=('detect',))
    assert {p['sample'] for p in only} == {1}
    with_gpu = m2_detect.plan_commands(manifest=man, run_dir=tmp_path / 'run', cache_dir=tmp_path, n=1, gpus='1',
                                       stages=('detect',))
    assert all(p['cmd'][p['cmd'].index('--gpus') + 1] == '1' for p in with_gpu)


def test_run_argument_contract(tmp_path):
    with pytest.raises(SystemExit):
        m2_detect.run(['--sample-index', '0', '--seed', '1'])  # no "--"
    with pytest.raises(SystemExit):
        m2_detect.run(['--sample-index', '0', '--seed', '1', '--', '--seed', '2', '--output-root', str(tmp_path)])


def test_run_config_written_outside_official_tree_and_rejects_changed_settings(tmp_path):
    official = ['--output-root', str(tmp_path / 'B' / 'main'), '--only-tasks', 'img_editing',
                '--models', 'Qwen/Qwen3-VL-8B-Instruct', '--max-new-tokens', '256']
    tag = dict(sample_index=0, seed=1000, do_sample=True, temperature=0.7, top_p=0.9)
    path = m2_detect.write_run_config(official, tag, dict(sampling=tag))
    assert path.parent == tmp_path / 'B' / 'm2_config'  # sibling of batch dir, not inside B/main
    assert json.loads(path.read_text(encoding='utf-8'))['sampling'] == tag
    assert m2_detect.write_run_config(official, tag, dict(sampling=tag)) == path  # identical resume OK
    with pytest.raises(SystemExit):
        m2_detect.write_run_config(official, dict(tag, seed=2000), dict(sampling=dict(tag, seed=2000)))

def test_plan_explicit_top_k_in_every_detection_command(tmp_path):
    plan = m2_detect.plan_commands(manifest=manifest(tmp_path), run_dir=tmp_path / 'run',
                                   cache_dir=tmp_path, n=3, top_k=20)
    detections = [p for p in plan if p['stage'] == 'detect']
    assert len(detections) == 9
    for item in detections:
        cmd = item['cmd']
        args = cmd[:cmd.index('--')]
        assert args[args.index('--top-k') + 1] == '20'
