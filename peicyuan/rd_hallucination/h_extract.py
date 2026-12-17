"""H frozen r3 extraction; CPU membership and GPU-only offline server entry.

Port attribution: 吳朋員, rd_pengyuan/feature_extraction/extract_hidden.py and
rd_pengyuan/feature_extraction/tridf_vllm.py at
e9825f8c09713d856485dd6486abe9117321e2fe.
Preserved: messages, Likely prefix, decoder li-1 hooks, first-token candidate
IDs (including duplicates), processor default pixels, sdpa, logits_to_keep=1.
Deliberate deviation from source batching: every detection/artifact forward is
batch 1 without padding, preserving the source's single-sequence semantics.
The real-model r2 smoke found bf16 left-padding batch-composition differences
(states 1.0, logprobs 0.4998); hooks matched output_hidden_states exactly.
Changes: offline HF snapshot localization shared with verify; torch_dtype for
transformers 4.57.6; only det24/30 and art24 retained (no image means needed);
split/membership selection, immutable resumable chunks, failure telemetry and
smoke checks added for frozen H. No teammate files are imported or modified.
"""
import argparse
from collections import Counter
import hashlib
import os
from pathlib import Path
import time
import uuid

import numpy as np

from .common import canonical, read_csv, write_json
from .m3_common import new_output, read_json, sha256
from .p0 import digest

SOURCE_COMMIT = 'e9825f8c09713d856485dd6486abe9117321e2fe'
SCHEMA = 'H-extraction-r2'
TASKS = ['img_editing', 'img_face_swapping', 'img_facial_attribute',
         'img_generation', 'img_id_preserving_generation']
IMAGE_ARTIFACTS = [
    'Blurriness', 'Blockiness', 'Noise', 'Banding', 'Color Inconsistency', 'Blending Artifacts',
    'Lighting Inconsistency', 'Unnatural Texture', 'Reflection Inconsistency', 'Shadow Inconsistency',
    'Spatial & Contact Incoherence', 'Unrealistic Background', 'Anatomical Inconsistency',
    'Unnatural Expressions', 'Object Integrity Flaws', 'Unrecognizable Text',
]
TF_ART_TEMPLATE = 'Is there {art} in the image? (Answer yes if you think it is true, and answer no otherwise.)'


def signed(payload):
    return dict(payload, sha256=digest(payload))


def checked(path, schema=None):
    value = read_json(path)
    signature = value.pop('sha256', None)
    if signature != digest(value) or (schema and value.get('schema') != schema):
        raise ValueError(f'Invalid signature/schema: {path}')
    return dict(value, sha256=signature)


def eligible(csv, split):
    _, rows = read_csv(csv)
    if not rows or any(r['split'] != split for r in rows):
        raise ValueError(f'Expected explicit {split} split')
    result = []
    for r in rows:
        if r['task'] not in TASKS or not (r['label'] == 'fake' or str(r['eval_real']) == '1'):
            continue
        if r['label'] not in ('fake', 'real') or not r['group_id']:
            raise ValueError('Invalid split label/group')
        result.append({k: canonical(r[k]) if k == 'sample_path' else r[k]
                       for k in ('sample_path', 'task', 'label', 'group_id', 'eval_real', 'split')})
    if len({r['sample_path'] for r in result}) != len(result):
        raise ValueError('Duplicate split paths')
    return sorted(result, key=lambda r: r['sample_path'])


def counts(rows):
    return [dict(task=t, label=l, N=n) for (t, l), n in sorted(Counter((r['task'], r['label']) for r in rows).items())]


def build_membership(train, val, selection_csv, audit, output, expected=(200, 993, 201, 314, 177)):
    """No claims/samples JSON, GT store or artifact annotations are read here."""
    out = new_output(output)
    tr, va = eligible(train, 'train'), eligible(val, 'val')
    selected = eligible(selection_csv, 'train')
    audit_value = read_json(audit)
    if audit_value.get('group_overlap') != dict(val=0, test_id=0, test_ood=0):
        raise ValueError('M3 selection group-disjointness audit required')
    lookup = {r['sample_path']: r for r in tr}
    if any(lookup.get(r['sample_path']) != r for r in selected):
        raise ValueError('Selection must be unchanged split rows')
    dev_groups = {r['group_id'] for r in selected}
    ids = {r['sample_path'] for r in selected}
    fit = [r for r in tr if r['group_id'] not in dev_groups]
    excluded = [r for r in tr if r['group_id'] in dev_groups and r['sample_path'] not in ids]
    if {r['group_id'] for r in tr} & {r['group_id'] for r in va}:
        raise ValueError('Train/val group overlap')
    actual = len(selected), len(fit), len(va), len(excluded), len(dev_groups)
    if expected is not None and actual != expected:
        raise ValueError(f'Frozen membership counts mismatch: {actual} != {expected}')
    sets = dict(DEV=selected, FIT=fit, val=va, excluded=excluded)
    value = signed(dict(schema='H-membership-r2', sets=sets,
        counts={k: counts(v) for k, v in sets.items()},
        groups={k: sorted({r['group_id'] for r in v}) for k, v in sets.items()},
        ids={k: [r['sample_path'] for r in v] for k, v in sets.items()},
        inputs={k: dict(path=str(Path(p).resolve()), sha256=sha256(p)) for k, p in
                dict(train=train, val=val, selection=selection_csv, audit=audit).items()},
        GT_read=False, fallback=False))
    write_json(out/'membership.json', value)
    return value


def fallback_membership(membership, smoke, output):
    """Whole-group fallback is decided from smoke timing, never artifact labels."""
    out = new_output(output)
    m, s = checked(membership, 'H-membership-r2'), checked(smoke, 'H-smoke-r2')
    if s['membership_sha256'] != sha256(membership) or not s['passed']:
        raise ValueError('Passing smoke bound to this membership required')
    if s['projected_seconds_1394'] <= 3*3600:
        raise ValueError('Fallback permitted only for projection >3 h')
    fit, chosen = m['sets']['FIT'], []
    for g in sorted({r['group_id'] for r in fit}, key=lambda x: hashlib.sha256(x.encode()).hexdigest()):
        chosen.extend(r for r in fit if r['group_id'] == g)
        if len(chosen) >= 700:
            break
    m.pop('sha256')
    m['sets']['FIT'] = sorted(chosen, key=lambda r: r['sample_path'])
    m.update(fallback=True, original_membership_sha256=sha256(membership), smoke_sha256=sha256(smoke))
    m['ids']['FIT'] = [r['sample_path'] for r in m['sets']['FIT']]
    m['groups']['FIT'] = sorted({r['group_id'] for r in chosen})
    m['counts']['FIT'] = counts(chosen)
    if {r['label'] for r in chosen} != {'real', 'fake'}:
        raise ValueError('Fallback FIT requires both labels')
    write_json(out/'membership.json', signed(m))


def token_ids(tokenizer):
    # Faithful first-token rule, NOT P0's single-token union or sequence rule.
    def first(s):
        return tokenizer.encode(s, add_special_tokens=False)[0]
    result = dict(yes=[first('yes'), first('Yes')], no=[first('no'), first('No')],
                  auth=[first(' Authentic')], manip=[first(' Manipulated')])
    if result['auth'] == result['manip']:
        raise ValueError('Detection candidate token collision')
    return result


def messages(path, system, text):
    from . import official  # establish read-only upstream import path
    from inference.utils.text import strip_modality_tags
    m = []
    if system:
        m.append(dict(role='system', content=[dict(type='text', text=system.strip())]))
    m.append(dict(role='user', content=[dict(type='image', image=f'file://{Path(path).resolve()}'),
             dict(type='text', text=strip_modality_tags(text).strip())]))
    return m


def model_snapshot(cache):
    from . import official
    from .z_probe import cache_revision
    from inference.runner.common import maybe_localize
    os.environ['HF_HUB_OFFLINE'] = os.environ['TRANSFORMERS_OFFLINE'] = '1'
    revision = cache_revision(cache)
    resolved = maybe_localize('Qwen/Qwen3-VL-8B-Instruct', str(cache))
    if resolved == 'Qwen/Qwen3-VL-8B-Instruct':
        from huggingface_hub import try_to_load_from_cache
        resolved = Path(try_to_load_from_cache(resolved, 'config.json', cache_dir=str(cache))).absolute().parent
    return Path(resolved), revision


class Extractor:
    def __init__(self, cache, device='cuda:0', model=None, processor=None):
        import torch
        if model is None:
            from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
            path, self.revision = model_snapshot(cache)
            model = Qwen3VLForConditionalGeneration.from_pretrained(path, torch_dtype=torch.bfloat16,
                device_map={'': device}, attn_implementation='sdpa', local_files_only=True).eval()
            processor = AutoProcessor.from_pretrained(path, local_files_only=True)
        else:
            self.revision = dict(revision='synthetic')
        self.model, self.proc, self.dev = model, processor, device
        self.layers = [24, 30]
        processor.tokenizer.padding_side = 'left'
        self.tid = token_ids(processor.tokenizer)
        self.buf = {}
        self.image_token_id = model.config.image_token_id
        self.handles = [model.model.language_model.layers[li-1].register_forward_hook(self._hook(li))
                        for li in self.layers]

    def _hook(self, li):
        def hook(module, args, out):
            h = out[0] if isinstance(out, tuple) else out
            self.buf[li] = h[:, -1, :].float().cpu()
        return hook

    def run(self, msgs, prefixes, hidden_check=False):
        if len(msgs) != 1 or len(prefixes) != 1:
            raise ValueError('H forwards require batch 1 without padding')
        import torch
        from qwen_vl_utils import process_vision_info
        with torch.inference_mode():
            texts = [self.proc.apply_chat_template(m, tokenize=False, add_generation_prompt=True)+p
                     for m, p in zip(msgs, prefixes)]
            imgs = [process_vision_info(m)[0][0] for m in msgs]
            enc = self.proc(text=texts, images=imgs, padding=False, return_tensors='pt').to(self.dev)
            self.buf = {}
            out = self.model(**enc, logits_to_keep=1, use_cache=False, output_hidden_states=hidden_check)
            lp = torch.log_softmax(out.logits[:, -1, :].float(), -1).cpu()
            n_img = (enc['input_ids'] == self.image_token_id).sum(1).cpu().numpy()
            last = torch.stack([self.buf[li] for li in self.layers], 1).numpy()
            check = None
            if hidden_check:
                check = {str(li): float(np.max(np.abs(self.buf[li].numpy()-
                    out.hidden_states[li][:, -1, :].float().cpu().numpy()))) for li in self.layers}
            return lp, last, n_img, check


def extract_one(ex, row, media_root):
    from . import official
    from inference.dataio.detection import DETECTION_PROMPTS, DETECTION_SYSTEM_HINT
    from inference.cli.run_perception_tf_ver2 import SYSTEM_HINT
    path = Path(media_root)/row['sample_path']
    lp, last, nimg, _ = ex.run([messages(path, DETECTION_SYSTEM_HINT, DETECTION_PROMPTS['image'])], ['Likely'])
    def logs(lp, j, a, b):
        return [lp[j, ex.tid[k]].logsumexp(0).item() for k in (a, b)]
    result = dict(det_last=last[0].astype(np.float16), det_lp=np.array(logs(lp, 0, 'auth', 'manip')),
                  n_img=int(nimg[0]))
    alast, alp = [], []
    for art in IMAGE_ARTIFACTS:
        lp, last, _, _ = ex.run([messages(path, SYSTEM_HINT, TF_ART_TEMPLATE.format(art=art))], [''])
        alast.append(last[0, 0, :])
        alp.append(logs(lp, 0, 'yes', 'no'))
    result.update(art_last=np.asarray(alast, dtype=np.float16), art_lp=np.asarray(alp, dtype=np.float32))
    if not all(np.isfinite(v).all() for v in result.values()):
        raise ValueError('Nonfinite extracted features')
    return result


def save_chunk(path, rows, results):
    valid = [r for r in rows if r['sample_path'] in results]
    if not valid:
        return False
    values = [results[r['sample_path']] for r in valid]
    with Path(path).open('xb') as f:
        np.savez(f, ids=np.array([r['sample_path'] for r in valid]),
            task=np.array([r['task'] for r in valid]), label=np.array([r['label'] == 'fake' for r in valid], dtype=np.int8),
            group=np.array([r['group_id'] for r in valid]), layers=np.array([24, 30]),
            artifacts=np.array(IMAGE_ARTIFACTS), **{k: np.asarray([v[k] for v in values],
                dtype=np.float16 if k.endswith('last') else np.int64 if k == 'n_img' else np.float32)
                for k in ('det_last', 'art_last', 'det_lp', 'art_lp', 'n_img')})
    return True


def validate_arrays(z):
    n = len(z['ids'])
    if list(z['layers']) != [24, 30] or list(z['artifacts']) != IMAGE_ARTIFACTS:
        raise ValueError('Layer/artifact order mismatch')
    d = z['det_last'].shape[-1]
    shapes = dict(det_last=(n, 2, d), art_last=(n, 16, d), det_lp=(n, 2), art_lp=(n, 16, 2), n_img=(n,))
    for k, shape in shapes.items():
        if z[k].shape != shape or not np.isfinite(z[k]).all():
            raise ValueError(f'Invalid npz {k}')
    if z['det_last'].dtype != np.float16 or z['art_last'].dtype != np.float16:
        raise ValueError('Expected fp16 states')
    if any(len(z[k]) != n for k in ('task', 'label', 'group')) or len(set(z['ids'])) != n:
        raise ValueError('Invalid npz identities')


def load_features(root, membership, split):
    root = Path(root)
    config = read_json(root/'config.json')
    if config['membership_sha256'] != sha256(membership) or config['split'] != split:
        raise ValueError('Feature membership/split mismatch')
    inv = checked(root/'inventory.json', SCHEMA)
    if inv['config_sha256'] != sha256(root/'config.json'):
        raise ValueError('Feature config mismatch')
    expected = {r['sample_path']: r for r in checked(membership)['sets'][split]}
    if {r['id'] for r in inv['images']} != set(expected) or len(inv['images']) != len(expected):
        raise ValueError('Incomplete/duplicate feature inventory')
    arrays = []
    for item in inv['chunks']:
        path = root/item['file']
        if sha256(path) != item['sha256']:
            raise ValueError('Feature chunk changed')
        with np.load(path, allow_pickle=False) as z:
            validate_arrays(z)
            arrays.append({k: z[k].copy() for k in z.files})
    result = {k: np.concatenate([z[k] for z in arrays]) for k in arrays[0] if k not in ('layers', 'artifacts')} if arrays else {}
    ids = list(result.get('ids', []))
    valid = {r['id'] for r in inv['images'] if r['status'] == 'ok'}
    if len(ids) != len(set(ids)) or set(ids) != valid:
        raise ValueError('Chunk/inventory identities mismatch')
    for i, sid in enumerate(ids):
        row = expected[sid]
        if (result['task'][i] != row['task'] or result['group'][i] != row['group_id'] or
                result['label'][i] != int(row['label'] == 'fake')):
            raise ValueError('Feature row metadata mismatch')
    return result, inv, config


def extract(membership, split, media_root, cache, output, resume=False, chunk_size=20, factory=Extractor):
    m = checked(membership, 'H-membership-r2')
    rows = m['sets'][split]
    if chunk_size < 1:
        raise ValueError('Positive chunk size required')
    out = Path(output).resolve() if resume else new_output(output)
    snapshot, revision = model_snapshot(cache)
    config = dict(schema=SCHEMA, membership_sha256=sha256(membership), split=split,
        revision=revision, source_commit=SOURCE_COMMIT, code_sha256=sha256(__file__),
        media_root=str(Path(media_root).resolve()), batch=1, chunk_size=chunk_size)
    if resume:
        if read_json(out/'config.json') != config:
            raise ValueError('Resume config differs')
    else:
        write_json(out/'config.json', config)
    if (out/'inventory.json').exists():
        _, completed, _ = load_features(out, membership, split)
        for r in completed['images']:
            if r['media_sha256'] is not None and sha256(Path(media_root)/r['id']) != r['media_sha256']:
                raise ValueError('Resume media changed')
        return
    ex = None
    chunks, images = [], []
    for start in range(0, len(rows), chunk_size):
        part = rows[start:start+chunk_size]
        name = f'chunk_{start:05d}'
        meta_path, npz_path = out/(name+'.json'), out/(name+'.npz')
        if meta_path.exists():
            meta = checked(meta_path, SCHEMA)
            npz_path = out/meta['npz_file']
            if meta['ids'] != [r['sample_path'] for r in part] or meta['config_sha256'] != sha256(out/'config.json'):
                raise ValueError('Resume chunk mismatch')
            if meta['npz_sha256'] and sha256(npz_path) != meta['npz_sha256']:
                raise ValueError('Resume npz mismatch')
            for r in meta['images']:
                if r['media_sha256'] is not None and sha256(Path(media_root)/r['id']) != r['media_sha256']:
                    raise ValueError('Resume media changed')
        else:
            if npz_path.exists():
                # Preserve interrupted writes; publish a new attempt instead of overwriting.
                npz_path = out/(name+'_'+uuid.uuid4().hex+'.npz')
            if ex is None:
                ex = factory(cache)
            results, telemetry = {}, []
            for row in part:
                sid, t0 = row['sample_path'], time.perf_counter()
                media_hash = None
                try:
                    media_hash = sha256(Path(media_root)/sid)
                    result = extract_one(ex, row, media_root)
                    results[sid] = result
                    entry = dict(id=sid, status='ok', n_img=int(result['n_img']))
                except Exception as error:
                    entry = dict(id=sid, status='extraction_failed', n_img=None, error=type(error).__name__+': '+str(error))
                entry.update(media_sha256=media_hash, seconds=time.perf_counter()-t0)
                telemetry.append(entry)
                print(f"H {split} {sid}: {entry['status']} {entry['seconds']:.2f}s", flush=True)
            saved = save_chunk(npz_path, part, results)
            meta = signed(dict(schema=SCHEMA, config_sha256=sha256(out/'config.json'),
                ids=[r['sample_path'] for r in part], images=telemetry,
                npz_file=npz_path.name,
                npz_sha256=sha256(npz_path) if saved else None))
            write_json(meta_path, meta)
        images.extend(meta['images'])
        if meta['npz_sha256']:
            chunks.append(dict(file=npz_path.name, sha256=meta['npz_sha256']))
    write_json(out/'inventory.json', signed(dict(schema=SCHEMA, config_sha256=sha256(out/'config.json'),
        images=images, chunks=chunks, failures_N=sum(r['status'] != 'ok' for r in images),
        seconds=sum(r['seconds'] for r in images))))


def smoke(membership, media_root, cache, output, factory=Extractor):
    from PIL import Image
    from . import official
    from inference.dataio.detection import DETECTION_PROMPTS, DETECTION_SYSTEM_HINT
    out = new_output(output)
    m = checked(membership, 'H-membership-r2')
    train = sorted(m['sets']['DEV']+m['sets']['FIT']+m['sets']['excluded'], key=lambda r: r['sample_path'])
    pixels = {}
    for r in train:
        with Image.open(Path(media_root)/r['sample_path']) as im:
            pixels[r['sample_path']] = im.width*im.height
    largest = max(train, key=lambda r: (pixels[r['sample_path']], r['sample_path']))
    chosen = []
    for task in TASKS:
        a = largest if largest['task'] == task else next(r for r in train if r['task'] == task and r['label'] == 'fake')
        b = next(r for r in train if r['task'] == task and r['label'] != a['label'])
        chosen.extend([a, b])
    ex, results, timing, agreement = factory(cache), {}, [], []
    for row in chosen:
        t0 = time.perf_counter()
        results[row['sample_path']] = extract_one(ex, row, media_root)
        timing.append(dict(id=row['sample_path'], pixels=pixels[row['sample_path']], seconds=time.perf_counter()-t0))
    # Repeat the two largest selected images with identical unbatched forwards.
    pair = sorted(chosen, key=lambda r: pixels[r['sample_path']], reverse=True)[:2]
    for row in pair:
        one = extract_one(ex, row, media_root)
        first = results[row['sample_path']]
        agreement.append(dict(id=row['sample_path'],
            states_max_abs=max(float(np.max(np.abs(one[k].astype(float)-first[k]))) for k in ('det_last', 'art_last')),
            logprobs_max_abs=max(float(np.max(np.abs(one[k]-first[k]))) for k in ('det_lp', 'art_lp'))))
    msg = messages(Path(media_root)/pair[0]['sample_path'], DETECTION_SYSTEM_HINT, DETECTION_PROMPTS['image'])
    _, _, _, hooks = ex.run([msg], ['Likely'], hidden_check=True)
    passed = all(r['states_max_abs'] < .1 and r['logprobs_max_abs'] < .01 for r in agreement) and all(v < 1e-5 for v in hooks.values())
    out.mkdir(parents=True)
    save_chunk(out/'smoke.npz', chosen, results)
    seconds = sum(r['seconds'] for r in timing)/len(timing)
    write_json(out/'smoke.json', signed(dict(schema='H-smoke-r2', membership_sha256=sha256(membership),
        passed=passed, finite=True, images=timing, largest_train=largest['sample_path'],
        determinism=agreement,
        hook_vs_output_hidden_states=hooks, state_abs_tolerance=.1, logprob_abs_tolerance=.01,
        layer_norms={k: np.linalg.norm(np.stack([v[k] for v in results.values()]).astype(float), axis=-1).mean(axis=0).tolist()
                     for k in ('det_last', 'art_last')},
        seconds_per_image=seconds, projected_seconds_1394=seconds*1394, fallback_required=seconds*1394 > 10800,
        projected_seconds_1394_median=float(np.median([r['seconds'] for r in timing]))*1394,
        revision=ex.revision)))
    if not passed:
        raise ValueError('Smoke agreement failed; inspect smoke.json before extraction')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sp = p.add_subparsers(dest='command', required=True)
    q = sp.add_parser('membership')
    for k in ('train', 'val', 'selection-csv', 'audit', 'output'):
        q.add_argument('--'+k, required=True)
    q = sp.add_parser('fallback')
    for k in ('membership', 'smoke', 'output'):
        q.add_argument('--'+k, required=True)
    for cmd in ('smoke', 'extract'):
        q = sp.add_parser(cmd)
        for k in ('membership', 'media-root', 'cache-dir', 'output'):
            q.add_argument('--'+k, required=True)
        if cmd == 'extract':
            q.add_argument('--split', choices=('DEV', 'val', 'FIT'), required=True)
            q.add_argument('--resume', action='store_true')
            q.add_argument('--chunk-size', type=int, default=20)
    a = p.parse_args()
    if a.command == 'membership':
        build_membership(a.train, a.val, a.selection_csv, a.audit, a.output)
    elif a.command == 'fallback':
        fallback_membership(a.membership, a.smoke, a.output)
    elif a.command == 'smoke':
        smoke(a.membership, a.media_root, a.cache_dir, a.output)
    else:
        extract(a.membership, a.split, a.media_root, a.cache_dir, a.output, a.resume, a.chunk_size)


if __name__ == '__main__':
    main()
