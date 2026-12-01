"""Train any hbot_pi05_config config with openpi's unchanged state/step/save code.

Sibling of the frozen tools/train_short.py (which stays untouched and is still the
only entry for the 3000-step C1 reproduction). Differences from it are limited to
the ones approved by the main supervisor on 11-06:

* number of steps and the final checkpoint path come from config.num_train_steps;
* the projected-duration cap is 36 hours instead of 6;
* the disk floor is 60 GiB, re-checked after every checkpoint save, and falling
  below it stops the run and writes the reason into the training receipt;
* supports --resume so an interrupted run continues from the latest checkpoint.

The config name is a required argument because this entry serves several configs.
"""

import argparse
import dataclasses
import functools
import hashlib
import importlib.util
import json
import logging
import math
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import jax
import numpy as np
import yaml

from openpi.training import checkpoints, data_loader, sharding
import hbot_pi05_config as hbot


def _load_config_module(name):
    """Resolve a sibling config module; the frozen default is imported above."""
    if name == 'hbot_pi05_config':
        return hbot
    path = Path(__file__).resolve().parent / f'{name}.py'
    assert path.is_file(), path
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


DISK_FLOOR_BYTES = 60 * 1024**3
DURATION_CAP_SECONDS = 36 * 3600


def stamp():
    return datetime.now().astimezone().isoformat()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True, help='config name from hbot_pi05_config')
    parser.add_argument('--batch-size', type=int, choices=(32, 16), default=32)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--config-module', default='hbot_pi05_config',
                        help='python module next to this file holding get_config')
    args = parser.parse_args()
    global hbot
    hbot = _load_config_module(args.config_module)
    assert os.environ['HF_HUB_OFFLINE'] == '1'
    assert os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] == 'false'
    assert shutil.disk_usage(hbot.BASE).free >= DISK_FLOOR_BYTES, 'Disk free below 60 GiB'
    config = dataclasses.replace(hbot.get_config(args.config),
                                 batch_size=args.batch_size, exp_name=f'bs{args.batch_size}')
    logs = hbot.BASE / 'logs' / config.name / config.exp_name
    logs.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO)
    source = hbot.BASE / 'openpi/scripts/train.py'
    spec = importlib.util.spec_from_file_location('openpi_train_frozen', source)
    upstream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)
    devices = jax.devices()
    assert len(devices) in (1, 2) and all(d.platform == 'gpu' for d in devices)
    mapping_path = hbot.BASE / 'tools/pi05_c1_3k.yaml'
    assert yaml.safe_load(mapping_path.read_text()) == {
        'camera_paths': hbot.CAMERA_PATHS, 'state_path': hbot.STATE_PATH,
        'prompt_path': hbot.PROMPT_PATH,
    }
    norm_dir = (Path(config.data.assets.assets_dir) if config.data.assets.assets_dir
                else config.assets_dirs)
    norm_path = norm_dir / (config.data.assets.asset_id or config.data.repo_id) / 'norm_stats.json'
    norm_sha = hashlib.sha256(norm_path.read_bytes()).hexdigest()
    receipt = {
        'started_at': stamp(), 'status': 'initializing', 'pid': os.getpid(),
        'name': config.name, 'exp_name': config.exp_name, 'seed': config.seed,
        'config_module': args.config_module,
        'global_batch_size': config.batch_size, 'data_parallel_devices': len(devices),
        'fsdp_devices': config.fsdp_devices, 'num_train_steps': config.num_train_steps,
        'model': dataclasses.asdict(config.model), 'freeze_filter': repr(config.freeze_filter),
        'ema_decay': config.ema_decay, 'lr_schedule': dataclasses.asdict(config.lr_schedule),
        'optimizer': dataclasses.asdict(config.optimizer), 'save_interval': config.save_interval,
        'keep_period': config.keep_period, 'checkpoint_dir': str(config.checkpoint_dir),
        'dataset_repo_id': config.data.repo_id, 'norm_stats_path': str(norm_path),
        'norm_stats_sha256': norm_sha, 'upstream_train': str(source),
        'upstream_train_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        'entry_sha256': hashlib.sha256(open(__file__, 'rb').read()).hexdigest(),
        'resume_requested': args.resume, 'disk_floor_bytes': DISK_FLOOR_BYTES,
        'duration_cap_seconds': DURATION_CAP_SECONDS,
    }
    receipt_path = logs / 'training_receipt.json'
    receipt_path.write_text(json.dumps(receipt, indent=2) + '\n')
    print('TRAIN_START', json.dumps(receipt), flush=True)
    jax.config.update('jax_compilation_cache_dir', str(hbot.BASE / 'uv_cache/jax'))
    train_rng, init_rng = jax.random.split(jax.random.key(config.seed))
    mesh = sharding.make_mesh(config.fsdp_devices)
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    manager, resuming = checkpoints.initialize_checkpoint_dir(
        config.checkpoint_dir, keep_period=config.keep_period,
        overwrite=False, resume=args.resume)
    if config.name == 'pi05_full_lora_task':
        # Balanced, task-uniform sampling. Only this config name takes this path;
        # pi05_full_lora keeps the plain openpi loader byte-for-byte.
        import balanced_sampler
        loader = balanced_sampler.create_balanced_data_loader(
            config, sharding=data_sharding, shuffle=True)
    elif config.name == 'pi05_full_lora_off':
        # Same balanced sampler, but weighted by g3_full's measured frame shares
        # so the two 10k groups see the same per-task mix. No other config
        # reaches this branch.
        import balanced_sampler
        loader = balanced_sampler.create_balanced_data_loader(
            config, sharding=data_sharding, shuffle=True,
            target_shares=balanced_sampler.TARGET_SHARES)
    elif config.name == 'pi05_g5_cont':
        # g5: open_drawer fixed at 10%, the other five by g5's actual frame ratio.
        import balanced_sampler
        loader = balanced_sampler.create_balanced_data_loader(
            config, sharding=data_sharding, shuffle=True,
            target_shares=balanced_sampler.g5_target_shares(balanced_sampler.G5_INDEX))
    elif config.name == 'pi05_g7_cont':
        # g7: g6's fixed shares, except six of stack's thirty points go to the
        # episodes that carry an expert takeover segment; the remaining stack frames
        # keep twenty-four. The other five tasks are unchanged. g6 never passes this.
        import balanced_sampler
        loader = balanced_sampler.create_balanced_data_loader(
            config, sharding=data_sharding, shuffle=True,
            target_shares=balanced_sampler.G6_TARGET_SHARES, takeover_share=0.06)
    elif config.name == 'pi05_g6_cont':
        # g6: fixed target shares (open_drawer 0.15 half G2 / half official).
        import balanced_sampler
        loader = balanced_sampler.create_balanced_data_loader(
            config, sharding=data_sharding, shuffle=True,
            target_shares=balanced_sampler.G6_TARGET_SHARES)
    else:
        loader = data_loader.create_data_loader(config, sharding=data_sharding, shuffle=True)
    iterator = iter(loader)
    state, state_sharding = upstream.init_train_state(config, init_rng, mesh, resume=resuming)
    jax.block_until_ready(state)
    if resuming:
        state = checkpoints.restore_state(manager, state, loader)
        jax.block_until_ready(state)
    start_step = int(state.step)
    metrics_path = logs / 'metrics.jsonl'
    receipt.update(resumed_from=start_step if resuming else None,
                   initialized_at=stamp(), status='training')
    receipt_path.write_text(json.dumps(receipt, indent=2) + '\n')
    print('TRAIN_RESUME_STATE', resuming, start_step, flush=True)
    step_fn = jax.jit(functools.partial(upstream.train_step, config),
                      in_shardings=(replicated, state_sharding, data_sharding),
                      out_shardings=(state_sharding, replicated), donate_argnums=(1,))
    losses, durations = [], []
    stopped_reason = 'finished'
    with metrics_path.open('a' if resuming else 'x') as metrics:
        for step in range(start_step + 1, config.num_train_steps + 1):
            begin = time.perf_counter()
            batch = next(iterator)
            with sharding.set_mesh(mesh):
                state, info = step_fn(train_rng, state, batch)
            info = jax.device_get(info)
            seconds = time.perf_counter() - begin
            values = {key: float(value) for key, value in info.items()}
            assert all(math.isfinite(value) for value in values.values()), ('Nonfinite metrics', step, values)
            losses.append(values['loss'])
            durations.append(seconds)
            event = {'time': stamp(), 'optimizer_steps': step, 'seconds': seconds, **values}
            if step % 100 == 0:
                if losses:
                    event['recent_mean_loss'] = float(np.mean(losses[-100:]))
                    event['recent_mean_seconds'] = float(np.mean(durations[-100:]))
                metrics.write(json.dumps(event) + '\n')
                metrics.flush()
                print('TRAIN_STEP', json.dumps(event), flush=True)
            if step == 100:
                mean_seconds = float(np.mean(durations))
                estimated_steps_seconds = mean_seconds * config.num_train_steps
                speed = {'time': stamp(), 'optimizer_steps': step,
                         'measurement': '100 synchronized updates including batch loading and first-step JIT',
                         'mean_step_seconds': mean_seconds, 'first_step_seconds': durations[0],
                         'steps_2_to_100_mean_seconds': float(np.mean(durations[1:])),
                         'estimated_total_step_seconds': estimated_steps_seconds,
                         'estimated_completion': (datetime.now().astimezone() + timedelta(
                             seconds=mean_seconds * (config.num_train_steps - step))).isoformat(),
                         'first_10_loss_mean': float(np.mean(losses[:10])),
                         'last_10_loss_mean': float(np.mean(losses[-10:])),
                         'nvidia_smi': subprocess.check_output(['nvidia-smi'], text=True)}
                (logs / 'first_100_steps.json').write_text(json.dumps(speed, indent=2) + '\n')
                print('FIRST_100_STEPS', json.dumps(speed), flush=True)
                assert estimated_steps_seconds <= DURATION_CAP_SECONDS, 'Projected duration exceeds 36 hours'
            if step % config.save_interval == 0:
                checkpoints.save_state(manager, state, loader, step)
                manager.wait_until_finished()
                print('CHECKPOINT_SAVED', step, str(config.checkpoint_dir / str(step)), flush=True)
                free = shutil.disk_usage(hbot.BASE).free
                if free < DISK_FLOOR_BYTES:
                    stopped_reason = 'low_disk'
                    receipt.update(status='stopped_low_disk', stopped_at=stamp(),
                                   stopped_step=step, disk_free_bytes=free,
                                   optimizer_steps=int(state.step))
                    receipt_path.write_text(json.dumps(receipt, indent=2) + '\n')
                    print('TRAIN_STOP low_disk', step, free, flush=True)
                    break
        manager.wait_until_finished()
    if stopped_reason == 'low_disk':
        return
    assert int(state.step) == config.num_train_steps, (int(state.step), config.num_train_steps)
    final_checkpoint = config.checkpoint_dir / str(config.num_train_steps)
    files = {}
    for path in sorted(final_checkpoint.rglob('*')):
        if path.is_file():
            with path.open('rb') as stream:
                files[str(path)] = {'bytes': path.stat().st_size,
                                    'sha256': hashlib.file_digest(stream, 'sha256').hexdigest()}
    receipt.update(status='completed', ended_at=stamp(), optimizer_steps=int(state.step),
                   final_loss=losses[-1] if losses else None,
                   last_100_loss_mean=float(np.mean(losses[-100:])) if losses else None,
                   final_checkpoint=str(final_checkpoint), checkpoint_files=files,
                   disk_free_bytes=shutil.disk_usage(hbot.BASE).free)
    receipt_path.write_text(json.dumps(receipt, indent=2) + '\n')
    print('TRAIN_EXIT=0', json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()
