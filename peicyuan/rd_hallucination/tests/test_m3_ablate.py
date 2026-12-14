import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from rd_hallucination.common import write_json
from rd_hallucination import m3_ablate as ablate
from rd_hallucination.m3_common import sha256
from rd_hallucination.p0 import digest


def jpeg_manifest(tmp_path):
    root = tmp_path/'media'
    (root/'img_editing').mkdir(parents=True)
    image = Image.new('RGB', (80, 48))
    image.putdata([(x*3 % 256, x*7 % 256, x*11 % 256) for x in range(80*48)])
    exif = Image.Exif()
    exif[274] = 6  # Loader must not rotate 80x48 into 48x80.
    image.save(root/'img_editing/x.jpg', exif=exif)
    rows = [dict(id=str(i), sample_path='img_editing/x.jpg', modality='image') for i in range(2)]
    manifest = tmp_path/'manifest.json'
    write_json(manifest, rows)
    return root, manifest


def test_png_content_jpeg_names_unique_orientation_hashes_and_loader_pil(tmp_path, monkeypatch):
    root, manifest = jpeg_manifest(tmp_path)
    monkeypatch.setattr(ablate, 'inspect_loader', lambda: {'orientation': 'synthetic audit: no transpose'})
    out = tmp_path/'ablated'
    inventory = ablate.build(manifest, root, out)
    assert len(inventory['images']) == 1
    source = ablate.decode_rgb(root/'img_editing/x.jpg')
    for kind in ('blur', 'gray', 'sham'):
        path = out/kind/'img_editing/x.jpg'
        assert path.read_bytes().startswith(b'\x89PNG')
        # PIL content sniffing is the official Qwen fetch_image decode operation.
        with Image.open(path) as image:
            assert image.size == source.size == (80, 48)
            assert image.mode == 'RGB'
        assert inventory['images'][0]['outputs'][kind] == sha256(path)
    assert ablate.decode_rgb(out/'sham/img_editing/x.jpg').tobytes() == source.tobytes()
    assert ablate.decode_rgb(out/'gray/img_editing/x.jpg').getextrema() == ((128,128),)*3
    binding = ablate.media_binding(out/'blur', __import__('json').loads(manifest.read_text()))
    assert binding['ablation_inventory_sha256'] == sha256(out/'m3_inventory.json')
    with pytest.raises(FileExistsError):
        ablate.build(manifest, root, out)
    with pytest.raises(ValueError, match='forbidden'):
        ablate.build(manifest, root, tmp_path/'TriDF'/'bad')
    (out/'blur/img_editing/x.jpg').write_bytes(b'tampered')
    with pytest.raises(ValueError, match='hash mismatch'):
        ablate.media_binding(out/'blur', __import__('json').loads(manifest.read_text()))


def test_tiny_mean_and_exact_area_bicubic():
    import cv2
    import numpy as np
    image = Image.new('RGB', (2, 1))
    image.putdata([(0, 100, 200), (100, 200, 0)])
    assert ablate.transform(image, 'blur').getextrema() == ((50,50), (150,150), (100,100))
    image = Image.fromarray(np.arange(67*109*3, dtype=np.uint8).reshape(67, 109, 3))
    expected = Image.fromarray(cv2.resize(np.asarray(image), (52, 32), interpolation=cv2.INTER_AREA)).resize(image.size, Image.Resampling.BICUBIC)
    assert ablate.transform(image, 'blur').tobytes() == expected.tobytes()
    with pytest.raises(ValueError):
        ablate.transform(image, 'unknown')


def test_unavailable_installed_loader_stops_before_writes(tmp_path, monkeypatch):
    root, manifest = jpeg_manifest(tmp_path)
    monkeypatch.setattr(ablate.importlib.util, 'find_spec', lambda name: None)
    with pytest.raises(ValueError, match='unavailable'):
        ablate.build(manifest, root, tmp_path/'out')
    assert not (tmp_path/'out').exists()


@pytest.fixture
def synthetic_loader(tmp_path, monkeypatch):
    wrapper = tmp_path/'inference/wrappers/qwen.py'
    wrapper.parent.mkdir(parents=True)
    wrapper.write_text('from qwen_vl_utils import process_vision_info\n', encoding='utf-8')
    source = tmp_path/'vision_process.py'
    monkeypatch.setattr(ablate, 'OFFICIAL', tmp_path)
    monkeypatch.setattr(ablate.importlib.util, 'find_spec',
                        lambda name: SimpleNamespace(submodule_search_locations=[str(tmp_path)]))
    def version(name):
        assert name == 'qwen_vl_utils'
        return '0.0.14'
    monkeypatch.setattr(ablate.importlib.metadata, 'version', version)
    return source


def test_loader_audit_allows_numpy_transpose_and_records_version(synthetic_loader):
    synthetic_loader.write_text(
        'image = Image.open(path)\n'
        'video = torch.from_numpy(np.array(image).transpose(2, 0, 1))\n', encoding='utf-8')
    audit = ablate.inspect_loader()
    assert audit['orientation'] == 'no EXIF transposition'
    assert audit['qwen_vl_utils_version'] == '0.0.14'
    assert audit['loader_source'] == str(synthetic_loader)
    assert audit['loader_sha256'] == sha256(synthetic_loader)


@pytest.mark.parametrize('operation', [
    'ImageOps.exif_transpose(image)', 'ImageOps.exif(image)',
    'image.getexif()', 'image._getexif()', 'image.getEXIF()',
    'image.transpose(Image.Transpose.ROTATE_90)',
    'image.transpose(Image.ROTATE_90)', 'image.transpose(Image.FLIP_LEFT_RIGHT)',
    'image.transpose(Image.custom_orientation)', 'image.transpose(PIL.Image.ROTATE_90)',
    'image.transpose ( Image.custom_orientation )',
])
def test_loader_audit_rejects_orientation_handling(synthetic_loader, operation):
    synthetic_loader.write_text('image = Image.open(path)\n' + operation + '\n', encoding='utf-8')
    with pytest.raises(ValueError, match='orientation review'):
        ablate.inspect_loader()


@pytest.mark.skipif(importlib.util.find_spec('qwen_vl_utils') is None,
                    reason='qwen_vl_utils absent locally; server installed-loader certification required')
def test_actual_installed_qwen_loader_jpeg_and_png_content(tmp_path):
    from qwen_vl_utils import process_vision_info
    root, manifest = jpeg_manifest(tmp_path)
    ablate.build(manifest, root, tmp_path/'ablated')
    images = []
    for media in (root, tmp_path/'ablated/sham', tmp_path/'ablated/blur'):
        uri = 'file://' + str((media/'img_editing/x.jpg').resolve())
        loaded, _ = process_vision_info([{'role': 'user', 'content': [{'type': 'image', 'image': uri}]}])
        images.append(loaded[0])
    assert len({i.size for i in images}) == 1
    assert images[0].tobytes() == images[1].tobytes()
