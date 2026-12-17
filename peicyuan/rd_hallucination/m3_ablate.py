"""Lossless PNG-content ablations, preserving every original relative filename."""
import argparse
import importlib.metadata
import importlib.util
import re
from pathlib import Path
from PIL import Image, ImageStat
from PIL import __version__ as pillow_version

from .common import OFFICIAL, canonical, write_json
from .m3_common import new_output, read_json, sha256
from .p0 import digest


def inspect_loader():
    """Inspect installed source without importing torch, models, or the loader.

    Unknown/transposing implementations fail closed for human review. The known
    Qwen path uses PIL content sniffing and no EXIF transpose, then smart_resize.
    """
    wrapper = OFFICIAL / 'inference/wrappers/qwen.py'
    text = wrapper.read_text(encoding='utf-8')
    if 'from qwen_vl_utils import process_vision_info' not in text:
        raise ValueError('Official wrapper loader changed; review required')
    spec = importlib.util.find_spec('qwen_vl_utils')
    if spec is None or not spec.submodule_search_locations:
        raise ValueError('Installed qwen_vl_utils unavailable; loader orientation audit required on server')
    source = Path(next(iter(spec.submodule_search_locations))) / 'vision_process.py'
    text = source.read_text(encoding='utf-8')
    orientation_handling = re.search(
        r'exif|\bImage\s*\.\s*(?:Transpose\b|ROTATE_|FLIP_)'
        r'|\.\s*transpose\s*\(\s*(?:Image|PIL)\s*\.',
        text, re.IGNORECASE)
    if 'Image.open(' not in text or orientation_handling:
        raise ValueError('Unknown/transposing installed loader; stop for orientation review')
    return dict(orientation='no EXIF transposition', decoder='PIL.Image.open, content sniffing',
                qwen_vl_utils_version=importlib.metadata.version('qwen_vl_utils'),
                wrapper_sha256=sha256(wrapper), loader_source=str(source), loader_sha256=sha256(source),
                note='Qwen process_vision_info -> fetch_image; model-side smart_resize remains unchanged')


def decode_rgb(path):
    # No EXIF transpose. White alpha compositing matches Qwen convert_to_rgb.
    with Image.open(path) as image:
        if image.mode == 'RGBA':
            canvas = Image.new('RGB', image.size, (255, 255, 255))
            canvas.paste(image, mask=image.getchannel('A'))
            return canvas
        return image.convert('RGB')


def transform(image, kind):
    if kind == 'sham':
        return image.copy()
    if kind == 'gray':
        return Image.new('RGB', image.size, (128, 128, 128))
    if kind != 'blur':
        raise ValueError('Unknown ablation')
    w, h = image.size
    if min(w, h) <= 32:
        color = tuple(int(v + .5) for v in ImageStat.Stat(image).mean)
        return Image.new('RGB', image.size, color)
    size = (max(32, round(w * 32 / min(w, h))), max(32, round(h * 32 / min(w, h))))
    import cv2
    import numpy as np
    small = cv2.resize(np.asarray(image), size, interpolation=cv2.INTER_AREA)
    return Image.fromarray(small).resize((w, h), Image.Resampling.BICUBIC)


def build(manifest, data_root, output, kinds=('blur', 'gray', 'sham')):
    out = new_output(output)
    rows = read_json(manifest)
    if len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate claim IDs')
    if not kinds or len(set(kinds)) != len(kinds) or not set(kinds) <= {'blur', 'gray', 'sham'}:
        raise ValueError('Invalid ablation kinds')
    if any(r['modality'] != 'image' for r in rows):
        raise ValueError('M3 is images only')
    root = Path(data_root).resolve()
    paths = sorted({canonical(r['sample_path']) for r in rows})
    for path in paths:
        if not (root / path).resolve().is_relative_to(root) or not (root / path).is_file():
            raise ValueError(f'Missing/escaping source media: {path}')
    loader = inspect_loader()
    versions = dict(Pillow=pillow_version)
    if 'blur' in kinds:
        import cv2
        versions['OpenCV'] = cv2.__version__
    inventory = dict(schema='M3-media-v1', manifest_sha256=digest(rows), source_root=str(root), loader=loader,
                     versions=versions,
                     parameters=dict(kinds=list(kinds), encoding='PNG', mode='RGB', short_side=32,
                                     downsample='OpenCV INTER_AREA', upsample='PIL BICUBIC',
                                     tiny='short side <=32: per-channel mean rounded half up', gray=[128]*3), images=[])
    out.mkdir(parents=True)
    for kind in kinds:
        (out / kind).mkdir()
    for relative in paths:
        source = root / relative
        source_sha = sha256(source)
        image = decode_rgb(source)
        entry = dict(sample_path=relative, size=list(image.size), source_sha256=source_sha, outputs={})
        for kind in kinds:
            destination = out / kind / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open('xb') as stream:
                transform(image, kind).save(stream, format='PNG')
            entry['outputs'][kind] = sha256(destination)
        inventory['images'].append(entry)
    write_json(out / 'm3_inventory.json', inventory)
    return inventory


def media_binding(root, manifest):
    """Bind the inventory AND verify bytes before any verifier model is loaded."""
    root = Path(root).resolve()
    path = root.parent / 'm3_inventory.json'
    if not path.is_file():
        return {}
    inventory = read_json(path)
    if inventory['manifest_sha256'] != digest(manifest):
        raise ValueError('Ablation inventory manifest mismatch')
    for row in inventory['images']:
        expected = row['outputs'].get(root.name)
        if expected is None or sha256(root / canonical(row['sample_path'])) != expected:
            raise ValueError('Ablation inventory output hash mismatch')
    return dict(ablation_inventory_sha256=sha256(path), ablation_kind=root.name)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest', 'data-root', 'output'):
        p.add_argument('--' + name, required=True)
    p.add_argument('--kinds', nargs='+', choices=('blur', 'gray', 'sham'), default=['blur', 'gray', 'sham'])
    a = p.parse_args()
    build(a.manifest, a.data_root, a.output, a.kinds)


if __name__ == '__main__':
    main()
