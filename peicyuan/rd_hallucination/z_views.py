"""Frozen Z geometry and lossless view inventory (CPU only)."""
import argparse
import hashlib
import math
from pathlib import Path
import random

from PIL import Image, ImageDraw

from .common import write_json
from .m3_ablate import decode_rgb
from .m3_common import new_output, read_json, sha256, sample_index
from .p0 import digest


def pixel_box(box, width, height):
    x1, y1, x2, y2 = box
    result = (max(0, math.floor(x1)), max(0, math.floor(y1)),
              min(width, math.ceil(x2)), min(height, math.ceil(y2)))
    if result[2] <= result[0] or result[3] <= result[1]:
        raise ValueError('Degenerate pixel box')
    return result


def tiles(width, height):
    return [(x1, y1, x2, y2)
            for y1, y2 in ((0, (55*height+99)//100), ((45*height)//100, height))
            for x1, x2 in ((0, (55*width+99)//100), ((45*width)//100, width))]


def expand_box(box, width, height):
    x1, y1, x2, y2 = box
    cx, cy = (x1+x2)/2, (y1+y2)/2
    w = min(width, max(1.2*(x2-x1), .25*min(width, height)))
    h = min(height, max(1.2*(y2-y1), .25*min(width, height)))
    x, y = min(max(0, cx-w/2), width-w), min(max(0, cy-h/2), height-h)
    return pixel_box((x, y, x+w, y+h), width, height)


def iou(a, b):
    intersection = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    return intersection / ((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection)


def controls(box, width, height, claim_id):
    rng = random.Random(int.from_bytes(hashlib.sha256(claim_id.encode('utf-8')).digest(), 'big'))
    w, h = box[2]-box[0], box[3]-box[1]
    result = []
    for _ in range(4):
        for _ in range(1000):
            x, y = rng.randint(0, width-w), rng.randint(0, height-h)
            candidate = (x, y, x+w, y+h)
            if iou(box, candidate) < .1:
                result.append(candidate)
                break
        else:
            return None
    return result


def upscale_factor(box, width, height):
    return max(1., min(4., min(width, height)/min(box[2]-box[0], box[3]-box[1])))


def materialize(method, manifest, samples_path, media_root, output, m3_rule=None,
                detection=None, localization=None, split='train', rule=None, upscaled=False):
    from .z_analyze import authorize, eligible_pairs, load_m3
    frozen = authorize(method, split, rule)
    if upscaled and split != 'train':
        raise ValueError('Descriptive upscaled subsets are train only')
    out = new_output(output)
    samples, items = read_json(samples_path), read_json(manifest)
    from .m4_agree import claim_manifest
    claim_manifest(manifest, samples)
    index = sample_index(samples)
    if method == 'z2':
        prior = load_m3(m3_rule)
        units = eligible_pairs(samples, items, prior, detection)
        if upscaled:
            keys = sorted({tuple(u['sample_key']) for u in units}, key=lambda k: (k[2], k))[:50]
            units = [u for u in units if tuple(u['sample_key']) in keys]
        statuses = {}
    else:
        from .z_probe import load_records
        local = load_records(localization, items, kind='localize')
        config = read_json(Path(localization)/'config.json')
        if config['split'] != split or config['rule_sha256'] != (sha256(rule) if rule else None):
            raise ValueError('Localization split/freeze mismatch')
        if frozen and config['revision'] != frozen['training']['revision']:
            raise ValueError('Val localization revision differs from train')
        units = sorted(items, key=lambda u: u['id'])[:100] if upscaled else items
        statuses = {u['id']: local.get(u['id'], {}).get('status', 'invalid') for u in units}
    inventory = dict(schema='Z-media-r2', method=method, split=split, descriptive=upscaled,
                     manifest_sha256=digest(items), samples_sha256=sha256(samples_path),
                     rule_sha256=sha256(rule) if rule else None,
                     m3_rule_sha256=sha256(m3_rule) if m3_rule else None,
                     localization_config_sha256=sha256(Path(localization)/'config.json') if method == 'z1' else None,
                     source_root=str(Path(media_root).resolve()), units=[], views=[])
    root = Path(media_root).resolve()
    out.mkdir(parents=True)
    for u in units:
        source = (root/u['sample_path']).resolve()
        if not source.is_relative_to(root):
            raise ValueError('Escaping source path')
        image = decode_rgb(source)
        w, h = image.size
        unit = dict(u, status='eligible' if method == 'z2' else statuses[u['id']], source_sha256=sha256(source), source_size=[w, h])
        if method == 'z1' and config['source_sha256'][u['id']] != unit['source_sha256']:
            raise ValueError('Localization source bytes changed')
        boxes = [('full', (0, 0, w, h))]+[(f'tile{i}', b) for i, b in enumerate(tiles(w, h))] if method == 'z2' else []
        if method == 'z1' and unit['status'] == 'localized':
            from .z_localize import relative_to_pixels
            raw_box = relative_to_pixels(local[u['id']]['bbox_2d'], w, h)
            box = expand_box(raw_box, w, h)
            ctrl = controls(box, w, h, u['id'])
            unit.update(parsed_pixel_box=list(raw_box), claimed_box=list(box), box_area_fraction=(box[2]-box[0])*(box[3]-box[1])/(w*h))
            unit['status'] = 'localized' if ctrl is not None else 'nonlocal'
            boxes = [('claim', box)]+[(f'ctrl{i}', b) for i, b in enumerate(ctrl or [])]
        inventory['units'].append(unit)
        for role, box in boxes:
            factor = upscale_factor(box, w, h) if upscaled else 1.
            crop = image.crop(box)
            if factor != 1:
                crop = crop.resize((round(crop.width*factor), round(crop.height*factor)), Image.Resampling.BICUBIC)
            vid = digest([u['id'], role, upscaled])
            target = out/'images'/(vid+'.png')
            target.parent.mkdir(exist_ok=True)
            crop.save(target, format='PNG')
            inventory['views'].append(dict(id=vid, unit_id=u['id'], role=role, artifact=u['artifact'],
                sample_key=u['sample_key'], sample_path=u['sample_path'], box=list(box), f=factor,
                source_sha256=unit['source_sha256'], output_size=list(crop.size),
                path=str(target.resolve()), output_sha256=sha256(target)))
    write_json(out/'inventory.json', inventory)
    return inventory


def overlay(localization, manifest, media_root, output):
    from .z_probe import load_records
    from .z_localize import relative_to_pixels
    items = read_json(manifest)
    records = load_records(localization, items, kind='localize')
    out = new_output(output)
    out.mkdir(parents=True)
    for u in items:
        r = records.get(u['id'], {})
        image = decode_rgb(Path(media_root)/u['sample_path'])
        draw = ImageDraw.Draw(image)
        if r.get('status') == 'localized':
            box = relative_to_pixels(r['bbox_2d'], *image.size)
            draw.rectangle(box, outline='red', width=3)
            draw.rectangle(expand_box(box, *image.size), outline='yellow', width=2)
        draw.text((4, 4), u['artifact']+': '+r.get('status', 'missing'), fill='red')
        image.save(out/(digest(u['id'])+'.png'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=('z1', 'z2', 'overlay'))
    for k in ('manifest', 'media-root', 'output'):
        p.add_argument('--'+k, required=True)
    for k in ('samples', 'm3-rule', 'detection', 'localization', 'rule'):
        p.add_argument('--'+k)
    p.add_argument('--split', choices=('train', 'val'), default='train')
    p.add_argument('--upscaled', action='store_true')
    a = p.parse_args()
    if a.command == 'overlay':
        overlay(a.localization, a.manifest, a.media_root, a.output)
    else:
        materialize(a.command, a.manifest, a.samples, a.media_root, a.output, a.m3_rule,
                    a.detection, a.localization, a.split, a.rule, a.upscaled)


if __name__ == '__main__':
    main()
