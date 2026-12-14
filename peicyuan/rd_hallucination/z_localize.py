"""Frozen relative-coordinate Z1 localization; server inference is offline."""
import argparse
import json
import math
from pathlib import Path

from .m3_common import read_json
from .verify import DEFINITIONS
from .z_views import pixel_box

SYSTEM = 'You are a visual grounding assistant. Reply with JSON only.'
COORDINATES = 'relative_0_1000'


def prompt(category):
    return (f'This image may contain the visual artifact "{category}": {DEFINITIONS[category]}. '
            'Locate the single region where this artifact is most evident. '
            'Answer only with JSON {"bbox_2d": [x1, y1, x2, y2]} '
            'using coordinates normalized to 0-1000.')


def parse_box(text):
    """Parse the first JSON object; reject rather than repair bad coordinates."""
    try:
        start = text.index('{')
        obj, _ = json.JSONDecoder().raw_decode(text[start:])
        b = obj['bbox_2d']
        if (not isinstance(b, list) or len(b) != 4 or
                any(isinstance(x, bool) or not isinstance(x, (int, float)) or
                    not math.isfinite(x) or not 0 <= x <= 1000 for x in b) or
                b[2] <= b[0] or b[3] <= b[1]):
            return None
        return b
    except (ValueError, TypeError, KeyError, AttributeError):
        return None


def relative_to_pixels(box, width, height):
    if parse_box(json.dumps({'bbox_2d': box})) is None:
        raise ValueError('Invalid relative coordinates')
    return pixel_box([box[0]*width/1000, box[1]*height/1000,
                      box[2]*width/1000, box[3]*height/1000], width, height)


class Localizer:
    def __init__(self, wrapper):
        self.wrapper = wrapper

    def __call__(self, path, modality, artifact):
        from inference.dataio.samples import TaskSample
        from inference.runner.common import _set_all_seeds
        _set_all_seeds(42)
        w = self.wrapper
        saved = w.system_hint, w.user_prefix, w.max_new_tokens, w.generation_overrides
        try:
            w.system_hint, w.user_prefix, w.max_new_tokens = SYSTEM, None, 128
            w.generation_overrides = dict(do_sample=False)
            raw = w.generate(TaskSample(task='z1', sample_id='z1', modality='image',
                prompt=prompt(artifact), fake_path=str(path), relative_fake_path=str(path)))
        finally:
            w.system_hint, w.user_prefix, w.max_new_tokens, w.generation_overrides = saved
        box = parse_box(raw)
        return dict(raw_text=raw, bbox_2d=box, status='localized' if box else 'invalid',
                    prompt=prompt(artifact), system_hint=SYSTEM, coordinates=COORDINATES)


def load_localizer(cache_dir):
    from .verify import load_verifier
    return Localizer(load_verifier(cache_dir).wrapper)


def main():
    from .z_probe import run
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('manifest', 'media-root', 'cache-dir', 'output'):
        p.add_argument('--'+k, required=True)
    p.add_argument('--split', choices=('train', 'val'), required=True)
    p.add_argument('--rule')
    p.add_argument('--resume', action='store_true')
    a = p.parse_args()
    run(a.manifest, a.output, lambda: load_localizer(a.cache_dir), a.split, a.rule,
        a.resume, 'localize', a.media_root, a.cache_dir)


if __name__ == '__main__':
    main()
