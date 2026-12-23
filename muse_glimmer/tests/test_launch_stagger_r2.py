# SPDX-License-Identifier: Apache-2.0
"""Check the production launcher without network, hardware or a real Docker client."""

import os
from pathlib import Path
import subprocess

import pytest


@pytest.fixture
def launch(tmp_path):
    scripts = tmp_path / 'muse_glimmer/scripts'
    scripts.mkdir(parents=True)
    source = Path(__file__).resolve().parents[1] / 'scripts'
    for name in ('launch_prod_muse.sh', 'launch_stagger_r2.sh'):
        (scripts / name).symlink_to(source / name)
    csrc = tmp_path / 'muse_glimmer/csrc'
    (csrc / 'build').mkdir(parents=True)
    for lib in ('comm_muse', 'muse_attention', 'muse_mm', 'muse_vector', 'muse_rms_fast', 'muse_attention_overlap'):
        (csrc / 'build' / f'lib{lib}.so').write_bytes(b'x')
    (csrc / 'libdflash2_muse_ascendc_310p.so').write_bytes(b'x')
    (tmp_path / 'quant_model_description.json').write_text('{}')
    (tmp_path / 'model.safetensors').write_bytes(b'x')
    docker = tmp_path / 'docker'
    docker.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
    docker.chmod(0o700)

    def run(script='launch_stagger_r2.sh', **overrides):
        env = dict(PATH=f'{tmp_path}:/usr/bin:/bin', ROOT=str(tmp_path), CACHE=str(tmp_path / 'cache'),
                   MODEL=str(tmp_path), ASSISTANT=str(tmp_path), PORT='8000')
        env.update(overrides)
        return subprocess.run(['bash', os.fspath(scripts / script)], env=env, text=True,
                              capture_output=True, timeout=5)

    return run


@pytest.mark.parametrize('port', ['8000', '8004'])
def test_r2_preserves_production_profile(launch, port):
    result = launch(PORT=port)
    assert result.returncode == 0, result.stderr
    args = result.stdout.splitlines()
    for flag, value in {'--port': port, '--max-model-len': '172032', '--max-num-seqs': '4',
                        '--max-num-batched-tokens': '4096', '--kv-cache-memory-bytes': '5200000000',
                        '--restart': 'unless-stopped'}.items():
        assert args[args.index(flag) + 1] == value
    assert {'MUSE_PREFILL_MODE=stagger', 'MUSE_RMS_FAST=1', 'MUSE_OVERLAP_SWA=1',
            'MUSE_VIT_TP_MLP=1', 'MUSE_DFLASH2_BLOCK_SIZE=8', '--enable-prefix-caching'} <= set(args)
    assert 'muse_glimmer.csrc.prefill_pipeline' in result.stdout
    assert 'wave_runtime' not in result.stdout and 'profile_plugin' not in result.stdout


@pytest.mark.parametrize('flag', ['MUSE_WAVE_ROLE', 'MUSE_PROFILE_4K', 'SHM_HCCL_FUSED_TP4'])
def test_r2_rejects_lab_settings(launch, flag):
    result = launch(**{flag: 'A' if flag == 'MUSE_WAVE_ROLE' else '1'})
    assert result.returncode and 'single-host stagger' in result.stderr
    assert not result.stdout


@pytest.mark.parametrize('mode', ['post', 'pipeline', 'three', 'stagger'])
def test_unqualified_production_modes_fail_closed(launch, mode):
    result = launch('launch_prod_muse.sh', MUSE_PREFILL_MODE=mode)
    assert result.returncode and 'single-host stagger' in result.stderr
    assert not result.stdout
    result = launch('launch_prod_muse.sh', HOST='127.0.0.1', PORT='18004', MUSE_PREFILL_MODE=mode)
    assert result.returncode == 0 and 'muse_glimmer.csrc.prefill_pipeline' in result.stdout
