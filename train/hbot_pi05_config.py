"""Approved H-Bot pi0.5 LoRA configuration, shared by training and the server."""

import dataclasses
import os
from pathlib import Path

import numpy as np

from openpi import transforms
from openpi.models.pi0_config import Pi0Config
from openpi.training import config, optimizer, weight_loaders
from openpi.shared.nnx_utils import PathRegex  # added 12:39 for the freeze probe
from robo_orchard_server.policy.pi05.adapter import parse_image


BASE = Path(os.environ['HBOT_DATA_ROOT'], 'pi05')
CONFIG_NAME = 'pi05_c1_3k'
CAMERA_PATHS = {
    'ext1_camera': ['observation', 'images', 'ext1'],
    'ext2_camera': ['observation', 'images', 'ext2'],
    'wrist_camera': ['observation', 'images', 'wrist'],
}
STATE_PATH = ['observation', 'state']
PROMPT_PATH = ['prompt']


@dataclasses.dataclass(frozen=True)
class HbotInputs(transforms.DataTransformFn):
    def __call__(self, data):
        observation = data['observation']
        state = np.asarray(observation['state'], dtype=np.float32)
        assert state.shape == (8,) and np.isfinite(state).all()
        images = observation['images']
        result = {
            'state': state,
            'image': {
                'base_0_rgb': parse_image(images['ext1']),
                'left_wrist_0_rgb': parse_image(images['wrist']),
                'right_wrist_0_rgb': parse_image(images['ext2']),
            },
            'image_mask': {name: np.True_ for name in
                           ('base_0_rgb', 'left_wrist_0_rgb', 'right_wrist_0_rgb')},
            'prompt': data['prompt'],
        }
        if 'actions' in data:
            result['actions'] = data['actions']
        return result


@dataclasses.dataclass(frozen=True)
class HbotOutputs(transforms.DataTransformFn):
    def __call__(self, data):
        return {'actions': np.asarray(data['actions'][..., :8])}


@dataclasses.dataclass(frozen=True)
class HbotDataConfig(config.DataConfigFactory):
    repo_id: str = 'hbot/g3_six'

    def create(self, assets_dirs, model_config):
        repack = transforms.Group(inputs=[transforms.RepackTransform({
            'observation': {
                'images': {'ext1': 'observation.images.ext1',
                           'ext2': 'observation.images.ext2',
                           'wrist': 'observation.images.wrist'},
                'state': 'observation.state',
            },
            'actions': 'action',
            'prompt': 'prompt',
        })])
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack,
            data_transforms=transforms.Group(inputs=[HbotInputs()], outputs=[HbotOutputs()]),
            model_transforms=config.ModelTransformFactory()(model_config),
            action_sequence_keys=('action',),
            prompt_from_task=True,
        )


def get_config(name):
    assert name == CONFIG_NAME, name
    model = Pi0Config(pi05=True, paligemma_variant='gemma_2b_lora',
                      action_expert_variant='gemma_300m_lora', action_horizon=50)
    return config.TrainConfig(
        name=CONFIG_NAME, project_name='hbot', exp_name='bs32',
        model=model,
        weight_loader=weight_loaders.CheckpointWeightLoader(
            str(BASE / 'openpi_cache/openpi-assets/checkpoints/pi05_base/params')),
        freeze_filter=model.get_freeze_filter(), ema_decay=None,
        data=HbotDataConfig(),
        assets_base_dir=str(BASE / 'tools/assets'),
        checkpoint_base_dir=str(BASE / 'openpi/checkpoints'),
        seed=42, batch_size=32, fsdp_devices=1,
        num_train_steps=3000, save_interval=1000, keep_period=1000,
        lr_schedule=optimizer.CosineDecaySchedule(warmup_steps=500, peak_lr=2.5e-5,
                                                  decay_steps=3000),
        wandb_enabled=False,
    )


# ---------------------------------------------------------------------------
# Appended 2026-11-06 for task (a), main supervisor approved A-class append.
# Every line above this block is untouched. Two full-dataset configs are added
# and the module-level get_config is extended at the very end so that the
# frozen callers (train_short.py, compute_hbot_norm_stats.py) can resolve the
# new names without editing any existing line.
# ---------------------------------------------------------------------------

FULL_REPO_ID = 'hbot/g3_full'


def _build_full_lora():
    model = Pi0Config(pi05=True, paligemma_variant='gemma_2b_lora',
                      action_expert_variant='gemma_300m_lora', action_horizon=50)
    return config.TrainConfig(
        name='pi05_full_lora', project_name='hbot', exp_name='bs32',
        model=model,
        weight_loader=weight_loaders.CheckpointWeightLoader(
            str(BASE / 'openpi_cache/openpi-assets/checkpoints/pi05_base/params')),
        freeze_filter=model.get_freeze_filter(), ema_decay=None,
        data=HbotDataConfig(repo_id=FULL_REPO_ID),
        assets_base_dir=str(BASE / 'tools/assets'),
        checkpoint_base_dir=str(BASE / 'openpi/checkpoints'),
        seed=42, batch_size=32, fsdp_devices=1,
        num_train_steps=30000, save_interval=5000, keep_period=5000,
        lr_schedule=optimizer.CosineDecaySchedule(
            warmup_steps=1000, peak_lr=5e-5, decay_steps=30000),
        wandb_enabled=False,
    )


def _build_full_ft():
    # Official pi05 full fine-tune form: no LoRA variants, no freeze_filter,
    # ema_decay left at the TrainConfig default (0.99).
    model = Pi0Config(pi05=True, paligemma_variant='gemma_2b',
                      action_expert_variant='gemma_300m', action_horizon=50)
    return config.TrainConfig(
        name='pi05_full_ft', project_name='hbot', exp_name='bs32',
        model=model,
        weight_loader=weight_loaders.CheckpointWeightLoader(
            str(BASE / 'openpi_cache/openpi-assets/checkpoints/pi05_base/params')),
        data=HbotDataConfig(repo_id=FULL_REPO_ID),
        assets_base_dir=str(BASE / 'tools/assets'),
        checkpoint_base_dir=str(BASE / 'openpi/checkpoints'),
        seed=42, batch_size=32, fsdp_devices=2,
        num_train_steps=30000, save_interval=5000, keep_period=5000,
        lr_schedule=optimizer.CosineDecaySchedule(
            warmup_steps=1000, peak_lr=2.5e-5, decay_steps=30000),
        wandb_enabled=False,
    )


_FULL_CONFIGS = {'pi05_full_lora': _build_full_lora(), 'pi05_full_ft': _build_full_ft()}
_c1_get_config = get_config


def get_config(name):
    if name in _FULL_CONFIGS:
        return _FULL_CONFIGS[name]
    return _c1_get_config(name)


# ---------------------------------------------------------------------------
# Appended 2026-11-06 (second append, main supervisor approved in the ruling on
# receipt #1, section 三.1). Probe-only config: memory/throughput measurement, no
# model is kept. Three differences from pi05_full_ft, nothing else: repo_id,
# norm-stats asset location, num_train_steps.
# ---------------------------------------------------------------------------


def _build_full_ft_probe():
    return config.TrainConfig(
        name='pi05_full_ft_probe', project_name='hbot', exp_name='bs32',
        model=Pi0Config(pi05=True, paligemma_variant='gemma_2b',
                        action_expert_variant='gemma_300m', action_horizon=50),
        weight_loader=weight_loaders.CheckpointWeightLoader(
            str(BASE / 'openpi_cache/openpi-assets/checkpoints/pi05_base/params')),
        data=HbotDataConfig(
            repo_id='hbot/g3_six',
            assets=config.AssetsConfig(
                assets_dir=str(BASE / 'tools/assets/pi05_c1_3k'),
                asset_id='hbot/g3_six'),
        ),
        assets_base_dir=str(BASE / 'tools/assets'),
        checkpoint_base_dir=str(BASE / 'openpi/checkpoints'),
        seed=42, batch_size=32, fsdp_devices=2,
        num_train_steps=30, save_interval=5000, keep_period=5000,
        lr_schedule=optimizer.CosineDecaySchedule(
            warmup_steps=1000, peak_lr=2.5e-5, decay_steps=30000),
        wandb_enabled=False,
    )


_FULL_CONFIGS['pi05_full_ft_probe'] = _build_full_ft_probe()


# ---------------------------------------------------------------------------
# Appended 2026-11-06 (third append, main supervisor ruling on receipt #2,
# section 三). Identical to pi05_full_lora in every field; the balanced sampling
# is switched on by train_full.py from the config name alone.
# ---------------------------------------------------------------------------

_FULL_CONFIGS['pi05_full_lora_task'] = dataclasses.replace(
    _build_full_lora(), name='pi05_full_lora_task')


# ---------------------------------------------------------------------------
# Appended 2026-11-06 (fourth append, main supervisor ruling #4, section 一.2).
# pi05_full_lora_off is field-for-field identical to pi05_full_lora (same LoRA
# variants, freeze filter, ema_decay=None, seed 42, batch 32, single device,
# 30000 steps, warmup 1000, peak_lr 5e-5, decay 30000, frame-mixed loader);
# only the dataset changes to hbot/g4_off: official rigid data for pick_color /
# pick_spatial / place_a2b, g3_full's synth stack_cubes, and g3_full's official
# open_drawer / joint_direction.
# ---------------------------------------------------------------------------

_FULL_CONFIGS['pi05_full_lora_off'] = dataclasses.replace(
    _build_full_lora(), name='pi05_full_lora_off',
    data=HbotDataConfig(repo_id='hbot/g4_off'))


# ---------------------------------------------------------------------------
# Appended 2026-11-07 09:40 for the 12:20 memory probe (main supervisor).
# pi05_full_ft_noema is _build_full_ft with exactly four changes: ema_decay=None,
# batch_size=16, num_train_steps=20 and save_interval=1000 (never reached, so no
# checkpoint is written). fsdp_devices stays 2.
# ---------------------------------------------------------------------------

_FULL_CONFIGS['pi05_full_ft_noema'] = dataclasses.replace(
    _build_full_ft(), name='pi05_full_ft_noema', ema_decay=None,
    batch_size=16, num_train_steps=20, save_interval=1000)

_FULL_CONFIGS['pi05_full_ft_noema_bs8'] = dataclasses.replace(
    _FULL_CONFIGS['pi05_full_ft_noema'], name='pi05_full_ft_noema_bs8', batch_size=8)

_FULL_CONFIGS['pi05_full_ft_frozenimg'] = dataclasses.replace(
    _FULL_CONFIGS['pi05_full_ft_noema'], name='pi05_full_ft_frozenimg',
    freeze_filter=PathRegex('.*img.*'))


# ---------------------------------------------------------------------------
# Appended 2026-11-07 for g5 (A-class append; existing lines untouched).
# pi05_g5_cont continues pi05_full_lora's 30000 WEIGHTS on hbot/g5 for 10000
# steps. Weights-only init: CheckpointWeightLoader points at the 30000 params/
# directory (model weights only), while train_full.py is launched WITHOUT
# --resume, so the optimizer state and step are created fresh (step starts 0).
# ---------------------------------------------------------------------------
_FULL_CONFIGS['pi05_g5_cont'] = dataclasses.replace(
    _build_full_lora(), name='pi05_g5_cont',
    data=HbotDataConfig(repo_id='hbot/g5'),
    weight_loader=weight_loaders.CheckpointWeightLoader(
        str(BASE / 'openpi/checkpoints/pi05_full_lora/bs32/30000/params')),
    num_train_steps=10000, save_interval=5000, keep_period=5000,
    lr_schedule=optimizer.CosineDecaySchedule(
        warmup_steps=500, peak_lr=2.5e-5, decay_steps=10000),
)
# ---------------------------------------------------------------------------
# Appended for g6 (A-class append; existing lines untouched).
# pi05_g6_cont = pi05_g5_cont but with hbot/g6 and the g6 target shares.
# Weights-only init from 30000/params; train_full.py launched WITHOUT --resume.
# ---------------------------------------------------------------------------
_FULL_CONFIGS['pi05_g6_cont'] = dataclasses.replace(
    _build_full_lora(), name='pi05_g6_cont',
    data=HbotDataConfig(repo_id='hbot/g6'),
    weight_loader=weight_loaders.CheckpointWeightLoader(
        str(BASE / 'openpi/checkpoints/pi05_full_lora/bs32/30000/params')),
    num_train_steps=10000, save_interval=1000, keep_period=1000,
    lr_schedule=optimizer.CosineDecaySchedule(
        warmup_steps=500, peak_lr=2.5e-5, decay_steps=10000),
)
_FULL_CONFIGS['pi05_g6_probe'] = dataclasses.replace(_FULL_CONFIGS['pi05_g6_cont'], name='pi05_g6_probe', num_train_steps=20, save_interval=1000)
