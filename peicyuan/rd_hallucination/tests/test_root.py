"""Checkout discovery works independently of the package's nesting depth."""
from pathlib import Path

import pytest

from rd_hallucination.common import OFFICIAL, ROOT, resolve_root


@pytest.mark.parametrize('relative_package', ['rd_hallucination', 'peicyuan/rd_hallucination'])
def test_root_layouts(tmp_path, relative_package):
    checkout = tmp_path / 'X'
    package = checkout / relative_package
    package.mkdir(parents=True)
    (checkout / 'TriDF' / '3_Benchmark').mkdir(parents=True)
    assert resolve_root(package) == checkout.resolve()


def test_root_prefers_nearest_complete_benchmark(tmp_path):
    (tmp_path / 'TriDF' / '3_Benchmark').mkdir(parents=True)
    checkout = tmp_path / 'nested'
    (checkout / 'TriDF' / '3_Benchmark').mkdir(parents=True)
    package = checkout / 'peicyuan' / 'rd_hallucination'
    package.mkdir(parents=True)
    # An incomplete, closer TriDF checkout must not shadow the complete one.
    (package.parent / 'TriDF').mkdir()
    assert resolve_root(package) == checkout.resolve()


def test_root_missing_benchmark_fails_clearly(tmp_path, monkeypatch):
    # tmp_path lives inside the real checkout, so hide all benchmark candidates.
    monkeypatch.setattr(Path, 'is_dir', lambda path: False)
    with pytest.raises(FileNotFoundError, match='no ancestor contains TriDF/3_Benchmark'):
        resolve_root(tmp_path / 'rd_hallucination')


def test_imported_root_and_official():
    assert ROOT == resolve_root(Path(__file__).resolve().parent.parent)
    assert OFFICIAL == ROOT / 'TriDF' / '3_Benchmark'
    assert OFFICIAL.is_dir()
