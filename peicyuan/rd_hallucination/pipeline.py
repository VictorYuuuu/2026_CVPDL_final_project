"""Phase 2/3 command planners. Phase 1 permits --dry-run only."""
import argparse
import json
import shlex
import sys
from pathlib import Path
from .common import MAPPER_DESCRIPTION, OFFICIAL


def commands(stage, *, manifest=None, run=None, input_root=None, output=None, gt_root=None, kind='B', batch=None, cache_dir=None,
             model_id='Qwen/Qwen3-VL-8B-Instruct', model_name=None):
    py = sys.executable
    if stage in ('detection', 'type-a', 'mapper'):
        if cache_dir is None or not str(cache_dir).strip():
            raise ValueError('--cache-dir is required for detection, Type-A and mapper planning')
        cache_dir = str(Path(cache_dir).expanduser().resolve())
    def module(name, *args):
        name = name if name.startswith('rd_hallucination.') else 'inference.' + name
        return [py, '-B', '-m', name, *map(str, args)]
    if stage in ('detection', 'type-a'):
        manifest = Path(manifest).resolve()
        config = json.loads((manifest / 'manifest_config.json').read_text(encoding='utf-8'))
        cmds = []
        if stage == 'type-a' and batch == 'realvideo':
            raise ValueError('Type-A has no realvideo batch')
        selected_batches = ('main', 'realvideo') if batch in (None, 'all') and stage == 'detection' else (batch or 'main',)
        if stage == 'type-a':
            selected_batches = ('main',)
        batch_tasks = config.get('batches', {'main': config['tasks']})
        for selected in selected_batches:
            for task in batch_tasks.get(selected, []):
                folder = manifest / task if selected == 'main' else manifest / selected / task
                args = ['--benchmark-root', config['benchmark_root'], '--only-tasks', task,
                        '--collect-name', str(folder / 'fake_collect.csv'),
                        '--output-root', str(Path(run).resolve() / selected), '--models', model_id,
                        '--seed', '42', '--max-new-tokens', '256' if stage == 'detection' else '512',
                        '--video-max-frames', '16', '--gpus', '0', '--preview-policy', 'skip', '--cache-dir', cache_dir]
                if stage == 'detection':
                    args += ['--real-collect-name', str(folder / 'real_collect.csv')]
                cmds.append(module('cli.run_detection' if stage == 'detection' else 'cli.run_perception', *args))
        return cmds
    batch = batch or 'main'
    if batch == 'all':
        raise ValueError('Mapper/converter/scorer inputs must be planned separately per batch')
    if kind == 'A' and batch == 'realvideo':
        raise ValueError('Type-A has no realvideo batch')
    if batch == 'realvideo' and stage in ('score', 'accuracy'):
        raise ValueError('Official scoring/accuracy use main only; team-split Acc comes from batch-aware metrics')
    if stage == 'mapper':
        return [module('rd_hallucination.mapper_launch', '--input-root', Path(input_root).resolve(),
                       '--output-dir', Path(output).resolve() / batch, '--backend', 'local', '--model-id', 'Qwen/Qwen3-8B',
                       '--analysis-field', 'response', '--max-new-tokens', '1024', '--modalities', 'image', 'video',
                       '--cache-dir', cache_dir)]
    if stage == 'convert':
        return [module('convert_mapping_result_to_eval_csv', '--input-root', Path(input_root).resolve(),
                       '--output-root', Path(output).resolve() / batch, '--model', model_name or model_id.rstrip('/').split('/')[-1],
                       '--benchmark', 'typeb_oeq' if kind == 'B' else 'typea_oeq',
                       '--modality', 'image', 'video', '--prefer-source-id')]
    if stage == 'score':
        return [module('cal_score', '--eval-root', Path(input_root).resolve(), '--gt-root', Path(gt_root).resolve(),
                       '--benchmark-task', 'typeb_oeq' if kind == 'B' else 'typea_oeq', '--output', Path(output).resolve())]
    if stage == 'accuracy':
        # The official model directory has task summaries at top level, individual
        # records one level below. No --recursive: exactly one pass over summaries.
        return [module('eval_accuracy', Path(input_root).resolve(), '--strict', '--output', Path(output).resolve())]
    raise ValueError(stage)


def main(stage=None):
    p = argparse.ArgumentParser(description=__doc__)
    if stage is None:
        p.add_argument('stage', choices=('detection', 'type-a', 'mapper', 'convert', 'score', 'accuracy'))
    p.add_argument('--dry-run', action='store_true', required=True,
                   help='Required in Phase 1; prints commands without importing or executing inference')
    p.add_argument('--manifest')
    p.add_argument('--run')
    p.add_argument('--input-root')
    p.add_argument('--output')
    p.add_argument('--gt-root')
    p.add_argument('--cache-dir', help='Required explicit writable model cache for detection, Type-A and mapper')
    p.add_argument('--model-id', default='Qwen/Qwen3-VL-8B-Instruct')
    p.add_argument('--model-name', help='Converter output label; defaults to model-id basename')
    p.add_argument('--type', choices=('A', 'B'), default='B')
    p.add_argument('--batch', choices=('main', 'realvideo', 'all'),
                   help='Detection defaults to both batches; Type-A/main, mapper and converter run separately per batch')
    a = p.parse_args()
    stage = stage or a.stage
    required = {'detection': ('manifest', 'run', 'cache_dir'), 'type-a': ('manifest', 'run', 'cache_dir'),
                'mapper': ('input_root', 'output', 'cache_dir'), 'convert': ('input_root', 'output'),
                'score': ('input_root', 'output', 'gt_root'), 'accuracy': ('input_root', 'output')}[stage]
    for key in required:
        if getattr(a, key) is None:
            p.error('--' + key.replace('_', '-') + ' is required')
    print('cwd: ' + str(OFFICIAL))
    print('PYTHONPATH must include package parent: ' + str(Path(__file__).resolve().parent.parent))
    print('Environment: PYTHONDONTWRITEBYTECODE=1; CUDA_VISIBLE_DEVICES=0 (single GPU; phases run sequentially)')
    print('Batch: ' + str(a.batch or ('all' if stage == 'detection' else 'main')))
    if stage == 'mapper':
        print(MAPPER_DESCRIPTION)
    if stage == 'accuracy':
        print('Accuracy view: official-view (main batch only). Team-split view: use metrics with both batch inputs.')
    for cmd in commands(stage, manifest=a.manifest, run=a.run, input_root=a.input_root,
                        output=a.output, gt_root=a.gt_root, kind=a.type, batch=a.batch, cache_dir=a.cache_dir,
                        model_id=a.model_id, model_name=a.model_name):
        print('PowerShell: & ' + ' '.join("'" + str(v).replace("'", "''") + "'" for v in cmd))
        print('POSIX: ' + shlex.join(cmd))


if __name__ == '__main__':
    main()
