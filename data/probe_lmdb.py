"""Read the approved subset with the w6 reader; report action alignment first."""

import argparse
import ast
import hashlib
import json
import math
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np


W6 = Path(os.environ['HBOT_DATA_ROOT'], 'hbot/repos/RoboOrchardLab_w6')
SIM = Path(os.environ['HBOT_DATA_ROOT'], 'hbot/repos/RoboOrchardSim')
TASKS = ['pick_color', 'pick_spatial', 'place_a2b', 'stack_cubes',
         'open_drawer', 'joint_direction']
MANIFEST_SHA = '6c7f4d3f1df6105ec1c60ec0102c9aead6c301462ad3c6afc04186be12976582'
sys.dont_write_bytecode = True
sys.path.insert(0, str(W6))
from robo_orchard_lab.dataset.horizon_manipulation.horizon_manipulation_dataset import (  # noqa: E402
    HorizonManipulationLmdbDataset,
)


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_gripper_scale():
    path = SIM / 'robo_orchard_sim/orchard_env/embodiments/panda_droid/schema.py'
    values = [node.value for node in ast.walk(ast.parse(path.read_text()))
              if isinstance(node, ast.keyword) and node.arg == 'gripper_policy_scale']
    assert len(values) == 1
    scale = eval(compile(ast.Expression(values[0]), str(path), 'eval'),
                 {'__builtins__': {}, 'math': math})
    assert math.isclose(scale, 4 / math.pi, rel_tol=1e-9)
    return float(scale), path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    assert os.environ['HF_HUB_OFFLINE'] == '1'
    assert sha256(args.manifest) == MANIFEST_SHA
    manifest = json.loads(args.manifest.read_text())
    assert len(manifest['datasets']) == manifest['total_directories'] == 118
    assert sum(row['episodes'] for row in manifest['datasets']) == manifest['total_episodes'] == 1513
    marked = set(manifest['environment']['HBOT_OBS_GRIPPER_SCALE_DIRS'].split(','))
    selected = [row for task in TASKS
                for row in [item for item in manifest['datasets'] if item['task'] == task][:2]]
    assert len(selected) == 10
    scale, scale_source = read_gripper_scale()
    out = {'time': datetime.now().astimezone().isoformat(),
           'manifest': str(args.manifest), 'manifest_sha256': MANIFEST_SHA,
           'selection': 'first two directories per task in the G3 manifest; one for each articulated task',
           'directories': selected, 'total_episodes': sum(row['episodes'] for row in selected),
           'gripper_scale': scale, 'gripper_scale_source': str(scale_source),
           'source_sha256': {str(scale_source): sha256(scale_source),
                             str(Path(__file__)): sha256(__file__)},
           'samples': [], 'directory_checks': [],
           'action_rule': 'action[t] = master[min(t+1,T-1)]; no static skipping',
           'lag_definition': 'arm7 MAE(master[t], q[t+k]); t=10..T-11, k=-10..10 (11-05 audit convention)'}
    for rel in ('robo_orchard_lab/dataset/horizon_manipulation/horizon_manipulation_dataset.py',
                'robo_orchard_lab/dataset/horizon_manipulation/transforms.py',
                'robo_orchard_lab/dataset/lmdb/base_lmdb_dataset.py',
                'robo_orchard_lab/dataset/lmdb/lmdb_wrapper.py',
                'projects/holobrain_0_5/configs/data_configs/config_isaac_dataset.py'):
        path = W6 / rel
        out['source_sha256'][str(path)] = sha256(path)
    for path in (
        Path(os.environ['HBOT_DATA_ROOT'], 'hbot-scripts/pack_synth_lmdb.py'),
        SIM / 'robo_orchard_sim/orchard_env/embodiments/panda_droid/embodiment.py',
        SIM / 'robo_orchard_sim/ext/envs/manager_based_env.py',
        SIM / 'robo_orchard_sim/ext/envs/managers/observations/last_action.py',
        Path(os.environ['HBOT_DATA_ROOT'], 'hbot/repos/robo_orchard_core/robo_orchard_core/envs/managers/actions/action_manager.py'),
    ):
        out['source_sha256'][str(path)] = sha256(path)
    for task in TASKS:
        rows = [row for row in selected if row['task'] == task]
        total = sum(row['episodes'] for row in rows)
        wanted = {0, total // 2, total - 1}
        assert len(wanted) == 3
        offset = 0
        for row in rows:
            root = Path(row['directory'])
            assert sha256(root / 'index/data.mdb') == row['index_sha256']
            dataset = HorizonManipulationLmdbDataset(
                paths=str(root), load_image=False, load_depth=False,
                load_extrinsic=False, load_calibration=False, bgr2rgb=True)
            assert dataset.num_episode == row['episodes'], str(root)
            out['directory_checks'].append({'directory': str(root),
                                            'episodes': dataset.num_episode,
                                            'frames': len(dataset)})
            out['source_sha256'][str(root / 'index/data.mdb')] = row['index_sha256']
            out['source_sha256'][str(root / 'meta/data.mdb')] = sha256(root / 'meta/data.mdb')
            for episode in sorted(index - offset for index in wanted
                                  if offset <= index < offset + row['episodes']):
                start, end = dataset.get_episode_range(episode)
                sample = dataset[start]
                q = np.asarray(sample['joint_state'], dtype=np.float32)
                master = np.asarray(sample['master_joint_state'], dtype=np.float32)
                assert q.shape == master.shape == (end - start, 8)
                assert np.isfinite(q).all() and np.isfinite(master).all()
                assert isinstance(sample['text'], str) and sample['text'].strip()
                timestamp = np.asarray(dataset.meta_lmdbs[0][f"{sample['uuid']}/timestamp"], dtype=np.int64)
                assert timestamp.shape == (len(q),)
                delta_seconds = np.diff(timestamp).astype(np.float64) / 1e9
                assert np.all(delta_seconds > 0)
                state = q.copy()
                if str(root) in marked:
                    state[:, 7] *= np.float32(scale)
                action = np.concatenate((master[1:], master[-1:]))
                assert -0.01 <= state[:, 7].min() and state[:, 7].max() <= 1.05, (
                    str(root), sample['uuid'], 'state gripper', float(state[:, 7].min()), float(state[:, 7].max()))
                assert -0.01 <= action[:, 7].min() and action[:, 7].max() <= 1.05, (
                    str(root), sample['uuid'], 'action gripper', float(action[:, 7].min()), float(action[:, 7].max()))
                assert len(q) > 20
                lag_curve = {str(k): float(np.abs(master[10:-10, :7] -
                                                   q[10+k:len(q)-10+k, :7]).mean(dtype=np.float64))
                             for k in range(-10, 11)}
                difference = action[:-1] - state[1:]
                info = {'task': task, 'source_directory': str(root),
                        'source_episode_index': episode, 'uuid': sample['uuid'],
                        'instruction': sample['text'], 'frames': len(q),
                        'raw_instruction': dataset.meta_lmdbs[0][f"{sample['uuid']}/meta_data"]['instruction'],
                        'state_gripper_scaled': str(root) in marked,
                        'q_gripper_min_max': [float(q[:, 7].min()), float(q[:, 7].max())],
                        'master_gripper_min_max': [float(master[:, 7].min()), float(master[:, 7].max())],
                        'master_gripper_unique': np.unique(master[:, 7]).tolist(),
                        'state_gripper_min_max': [float(state[:, 7].min()), float(state[:, 7].max())],
                        'master_t_minus_q_next_arm7_mae': float(np.abs(master[:-1, :7] - q[1:, :7]).mean(dtype=np.float64)),
                        'master_next_minus_q_next_arm7_mae': float(np.abs(master[1:, :7] - q[1:, :7]).mean(dtype=np.float64)),
                        'action_minus_next_state_mean': difference.mean(axis=0, dtype=np.float64).tolist(),
                        'action_minus_next_state_mae': np.abs(difference).mean(axis=0, dtype=np.float64).tolist(),
                        'action_minus_next_state_max_abs': np.abs(difference).max(axis=0).tolist(),
                        'arm7_lag_mae': lag_curve, 'best_arm7_lag': int(min(lag_curve, key=lag_curve.get)),
                        'timestamp_path': f"{sample['uuid']}/timestamp",
                        'median_delta_seconds': float(np.median(delta_seconds)),
                        'median_hz': float(1 / np.median(delta_seconds)),
                        'nominal_fps_from_timestamp': round(float(1 / np.median(delta_seconds))),
                        'delta_seconds_min_max': [float(delta_seconds.min()), float(delta_seconds.max())]}
                out['samples'].append(info)
                print(json.dumps(info, ensure_ascii=False), flush=True)
            offset += row['episodes']
            dataset.close()
    assert len(out['samples']) == 18
    args.output.write_text(json.dumps(out, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('OUTPUT', str(args.output), 'SHA256', sha256(args.output))


if __name__ == '__main__':
    main()
