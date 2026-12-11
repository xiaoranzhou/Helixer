"""Unit & lightweight integration tests for cross-platform support and uncompressed streaming.

Covers:
  1. PEP 508 dependency resolution in pyproject.toml across Python 3.11-3.14, macOS arm64/Intel, Linux GPU.
  2. Keras AdamW weight_decay / learning_rate scaling parity with legacy tensorflow_addons.AdamW.
  3. Blosc(blocksize=262144) compression ratio on one-hot float16 DNA matrices (ARM64 regression guard).
  4. --compression none dataset creation (compression=None, shuffle=False) and exact data parity vs gzip.
  5. HelixerSequence streaming from uncompressed HDF5 vs in-memory compressed decoding (bit-identical).
  6. _print_model_info() resilience when git or md5sum are absent (minimal Docker / stock macOS).
"""
from __future__ import annotations

from pathlib import Path
import subprocess
from unittest import mock

import h5py
import numcodecs
import numpy as np
from packaging.requirements import Requirement
import pytest

try:
    import tomllib
except ImportError:  # Python 3.10 fallback
    tomllib = None

import helixer  # noqa: F401
from helixer.export.exporter import HelixerFastaToH5Controller
from helixer.prediction.HybridModel import HybridModel, HybridSequence

REPO_ROOT = Path(__file__).resolve().parents[2]


def _write_synthetic_fasta(path: Path, n_bp: int = 3000) -> Path:
    rng = np.random.default_rng(12345)
    bases = np.array(list('ACGT'))
    seq = ''.join(bases[rng.integers(0, 4, size=n_bp)])
    with path.open('w') as f:
        f.write('>chr1\n')
        for i in range(0, len(seq), 80):
            f.write(seq[i:i + 80] + '\n')
    return path


@pytest.mark.skipif(tomllib is None, reason='tomllib requires Python >= 3.11')
def test_pyproject_dependency_markers() -> None:
    """Verify pyproject.toml resolves cleanly without overlap across OS/arch/Python targets."""
    data = tomllib.loads((REPO_ROOT / 'pyproject.toml').read_text())
    deps = [Requirement(r) for r in data['project']['dependencies']]
    extras = {k: [Requirement(r) for r in v] for k, v in data['project']['optional-dependencies'].items()}

    def resolved(env: dict[str, str], extra: str) -> set[str]:
        return {
            r.name.lower()
            for r in (*deps, *extras[extra])
            if r.marker is None or r.marker.evaluate(env)
        }

    # macOS arm64 Py 3.11: TF 2.15 + Metal 1.1, no overlapping tensorflow-macos
    mac311 = resolved({'python_version': '3.11', 'sys_platform': 'darwin', 'platform_machine': 'arm64'}, 'metal')
    assert {'tensorflow', 'keras', 'tensorflow-metal'} <= mac311
    assert 'tensorflow-macos' not in mac311
    assert 'tf-keras' not in mac311

    # macOS arm64 Py 3.12: TF <2.19 + tf-keras + Metal 1.2
    mac312 = resolved({'python_version': '3.12', 'sys_platform': 'darwin', 'platform_machine': 'arm64'}, 'metal')
    assert {'tensorflow', 'tf-keras', 'tensorflow-metal'} <= mac312
    assert 'keras' not in mac312

    # macOS Intel Py 3.12 & macOS arm64 Py 3.14: CPU-only, Metal marker skipped
    mac_intel = resolved({'python_version': '3.12', 'sys_platform': 'darwin', 'platform_machine': 'x86_64'}, 'metal')
    mac314 = resolved({'python_version': '3.14', 'sys_platform': 'darwin', 'platform_machine': 'arm64'}, 'metal')
    assert 'tensorflow-metal' not in mac_intel
    assert 'tensorflow-metal' not in mac314

    # Linux GPU Py 3.11 & 3.12: no conflicting TF pins
    for pyv, expected_spec in (('3.11', '==2.15.1'), ('3.12', '>=2.16.2')):
        env = {'python_version': pyv, 'sys_platform': 'linux', 'platform_machine': 'x86_64'}
        tf_reqs = [str(r) for r in (*deps, *extras['gpu'])
                   if r.name.lower() == 'tensorflow' and (r.marker is None or r.marker.evaluate(env))]
        assert len(tf_reqs) == 2
        assert all(expected_spec in req for req in tf_reqs), f'Conflicting TF specs on Linux Py {pyv}: {tf_reqs}'


def test_adamw_weight_decay_scaling_and_train_step(tmp_path: Path) -> None:
    """Keras AdamW scales weight_decay by lr; verify effective decay matches legacy TFA AdamW."""
    lr, wd = 3e-4, 3.5e-5
    hm = HybridModel(cli_args=[
        '--data-dir', str(tmp_path),
        '--save-model-path', str(tmp_path / 'model.h5'),
        '--cnn-layers', '1', '--lstm-layers', '1', '--units', '8', '--filter-depth', '8',
        '--kernel-size', '5', '--pool-size', '9',
        '--learning-rate', str(lr), '--weight-decay', str(wd),
    ])
    hm.set_optimizer()
    eff_wd = float(hm.optimizer.weight_decay) * float(hm.learning_rate)
    assert eff_wd == pytest.approx(wd, rel=1e-5)

    model = hm.model()
    hm.compile_model(model)
    bx = np.zeros((2, 90, 4), dtype=np.float32)
    bx[:, :, 0] = 1.0
    by = np.zeros((2, 10, 9, 4), dtype=np.float32)
    by[:, :, :, 0] = 1.0
    sw = np.ones((2, 10), dtype=np.float32)
    loss = model.train_on_batch(bx, [by, by], sample_weight=[sw, sw])
    scalar_loss = float(loss[0] if isinstance(loss, (list, tuple)) else loss)
    assert np.isfinite(scalar_loss) and scalar_loss > 0.0


def test_blosc_blocksize_compression_ratio() -> None:
    """Guard against ARM64 c-blosc auto-blocksize regression (1.9x -> >10x on float16 DNA)."""
    rng = np.random.default_rng(42)
    x_dna = np.eye(4, dtype=np.float16)[rng.integers(0, 4, size=64152)]
    comp = numcodecs.blosc.Blosc(cname='blosclz', clevel=4, shuffle=2, blocksize=262144)
    encoded = comp.encode(x_dna)
    assert x_dna.nbytes / len(encoded) > 10.0


def test_uncompressed_export_and_streaming_sequence_parity(tmp_path: Path) -> None:
    """Verify --compression none disables HDF5 compression/shuffle and streams bit-identically."""
    fa = _write_synthetic_fasta(tmp_path / 'syn.fa', n_bp=3600)
    h5_none = tmp_path / 'syn_none.h5'
    h5_gzip = tmp_path / 'syn_gzip.h5'

    HelixerFastaToH5Controller(str(fa), str(h5_none)).export_fasta_to_h5(
        chunk_size=360, compression='none', species='syn', write_by=3600,
    )
    HelixerFastaToH5Controller(str(fa), str(h5_gzip)).export_fasta_to_h5(
        chunk_size=360, compression='gzip', species='syn', write_by=3600,
    )

    with h5py.File(h5_none, 'r') as fn, h5py.File(h5_gzip, 'r') as fg:
        assert fn['data/X'].compression is None
        assert fn['data/X'].shuffle is False
        assert fg['data/X'].compression == 'gzip'
        assert np.array_equal(fn['data/X'][:], fg['data/X'][:])
        assert np.array_equal(fn['data/start_ends'][:], fg['data/start_ends'][:])

        # Save a tiny genuine HybridModel .h5 so parse_args reads a real model_config
        model_path = tmp_path / 'tiny_model.h5'
        builder = HybridModel(cli_args=[
            '--data-dir', str(tmp_path), '--save-model-path', str(model_path),
            '--cnn-layers', '1', '--lstm-layers', '1', '--units', '8', '--filter-depth', '8',
            '--kernel-size', '5', '--pool-size', '9',
        ])
        builder.model().save(model_path)
        hm = HybridModel(cli_args=[
            '--load-model-path', str(model_path),
            '--test-data', str(h5_none),
            '--val-test-batch-size', '8',
            '--overlap', '--overlap-offset', '180', '--core-length', '270',
            '--compression', 'none',
        ])
        assert hm.compression is None

        seq_stream = HybridSequence(hm, [fn], mode='test', batch_size=8, shuffle=False)
        seq_mem = HybridSequence(hm, [fg], mode='test', batch_size=8, shuffle=False)
        assert seq_stream._stream_h5 is fn
        assert seq_mem._stream_h5 is None
        assert len(seq_stream) == len(seq_mem) > 0

        for idx in range(len(seq_stream)):
            assert np.array_equal(seq_stream[idx], seq_mem[idx])

        # Also test non-contiguous & duplicate indices directly in _decode_one
        probe_idx = np.array([3, 0, 3, 1], dtype=np.int64)
        dec_stream = seq_stream._decode_one('data/X', probe_idx)
        dec_mem = seq_mem._decode_one('data/X', probe_idx)
        assert len(dec_stream) == len(dec_mem) == len(probe_idx)
        for a, b in zip(dec_stream, dec_mem):
            assert np.array_equal(a, b)


def test_print_model_info_without_git_or_md5sum(tmp_path: Path) -> None:
    """_print_model_info must not crash when git or md5sum is missing (slim Docker / stock macOS)."""
    model_path = tmp_path / 'dummy.h5'
    with h5py.File(model_path, 'w'):
        pass
    hm = HybridModel(cli_args=[
        '--data-dir', str(tmp_path),
        '--save-model-path', str(model_path),
        '--cnn-layers', '1', '--lstm-layers', '1', '--units', '8', '--filter-depth', '8',
        '--kernel-size', '5', '--pool-size', '9',
    ])
    hm.load_model_path = str(model_path)
    model = hm.model()
    with mock.patch.object(subprocess, 'check_output', side_effect=FileNotFoundError('missing')):
        hm._print_model_info(model)
    assert hm.loaded_model_hash == 'error'
