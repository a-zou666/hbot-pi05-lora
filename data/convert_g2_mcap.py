"""G2 recorded MCAP -> LeRobot (repo id hbot/g2_teacher). WRITE ONLY, not run.

Topic contract (from logs/audit_1106/g2_rollout_record_check.md):
  observation : /robot/joint_states (panda_joint1..7 + panda_joint8, radians)
                /observation/cameras/{ext1,ext2,wrist}_camera/color_image/image_raw
  action      : /action/robot_state/joint/joint_states (7 arm joints, radians)
                /action/robot_state/gripper/joint_states (1 value, radians)
  meta        : /meta_data.task_success must be 1.0

Gripper rule (same as the synth pipeline): MCAP stores radians, the policy space is
rad * 4/pi. Both observation.state[7] and action[7] are converted that way, so the
resulting dataset matches g3_full / g4_off, which are already in policy space.

Frame rule: the recorder writes (o_{t+1}, a_t); the dataset pairs a frame with the
action that produced the following state, i.e. action[t] = master[min(t+1, T-1)].

This file does not modify any existing converter and has no side effects unless run
with --manifest/--out. `--self-test` only exercises the field mapping on synthetic
arrays.
"""

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, os.path.join(os.environ['HBOT_DATA_ROOT'], 'pi05/tools'))

CAMERAS = ['ext1_camera', 'ext2_camera', 'wrist_camera']
IMAGE_KEYS = ['observation.images.ext1', 'observation.images.ext2', 'observation.images.wrist']
GRIPPER_SCALE = 4.0 / math.pi
TOPIC_ARM_STATE = '/robot/joint_states'
TOPIC_ARM_ACTION = '/action/robot_state/joint/joint_states'
TOPIC_GRIPPER_ACTION = '/action/robot_state/gripper/joint_states'
REPO_ID = 'hbot/g2_teacher'
FPS = 30
IMAGE_SIZE = 224


def map_episode(frames):
    """Pure mapping from decoded MCAP frames to LeRobot rows.

    frames: dict with
      'joint_state'      (T, 8) radians
      'arm_action'       (T, 7) radians
      'gripper_action'   (T, 1) radians
      'images'           (T, 3, H, W, 3) uint8
      'instruction'      str
      'task_success'     float
    """
    state = np.asarray(frames['joint_state'], dtype=np.float32).copy()
    arm = np.asarray(frames['arm_action'], dtype=np.float32)
    grip = np.asarray(frames['gripper_action'], dtype=np.float32)
    assert state.ndim == 2 and state.shape[1] == 8, state.shape
    assert arm.shape == (state.shape[0], 7), arm.shape
    assert grip.shape == (state.shape[0], 1), grip.shape
    frames_n = state.shape[0]
    assert frames_n >= 2

    state[:, 7] = state[:, 7] * GRIPPER_SCALE
    action = np.concatenate([arm, grip * GRIPPER_SCALE], axis=1)
    action = np.concatenate([action[1:], action[-1:]], axis=0)
    assert np.isfinite(state).all() and np.isfinite(action).all()
    assert -0.01 <= state[:, 7].min() and state[:, 7].max() <= 1.05
    assert -0.01 <= action[:, 7].min() and action[:, 7].max() <= 1.05
    images = np.asarray(frames['images'])
    assert images.shape[0] == frames_n and images.shape[1] == 3, images.shape
    return {'observation.state': state, 'action': action, 'images': images,
            'task': frames['instruction'], 'frames': frames_n}


def build_manifest(mcap_paths):
    """Only successful episodes enter the teacher set."""
    rows = []
    for path in mcap_paths:
        meta = read_meta(Path(path))
        if float(meta.get('task_success', 0.0)) != 1.0:
            continue
        rows.append({'mcap': str(path), 'instruction': meta.get('instruction'),
                     'task_success': 1.0, 'uuid': meta.get('uuid')})
    return {'repo_id': REPO_ID, 'fps': FPS, 'episodes': rows,
            'total_episodes': len(rows),
            'filter': '/meta_data.task_success == 1.0',
            'gripper_rule': 'radians * 4/pi for both state[7] and action[7]',
            'frame_rule': 'action[t] = action[min(t+1, T-1)]'}


def read_meta(path):
    from mcap.reader import make_reader
    from mcap_protobuf.decoder import DecoderFactory
    from google.protobuf.json_format import MessageToDict
    with path.open('rb') as fh:
        for schema, channel, message, decoded in make_reader(
                fh, decoder_factories=[DecoderFactory()]).iter_decoded_messages():
            if channel.topic == '/meta_data':
                return MessageToDict(decoded)
    return {}


def self_test():
    frames = 5
    rng = np.random.default_rng(0)
    data = {
        'joint_state': np.zeros((frames, 8), dtype=np.float32),
        'arm_action': rng.normal(0, 0.1, (frames, 7)).astype(np.float32),
        'gripper_action': np.linspace(0.0, math.pi / 4, frames).astype(np.float32)[:, None],
        'images': np.zeros((frames, 3, IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8),
        'instruction': 'Open the top drawer of the desktop drawer.',
        'task_success': 1.0,
    }
    data['joint_state'][:, 7] = np.linspace(0.0, math.pi / 4, frames)
    out = map_episode(data)
    assert out['observation.state'].shape == (frames, 8)
    assert out['action'].shape == (frames, 8)
    assert np.isclose(out['observation.state'][-1, 7], 1.0, atol=1e-5)
    assert np.isclose(out['action'][-2, 7], data['gripper_action'][-1, 0] * GRIPPER_SCALE,
                      atol=1e-6)
    assert out['task'].startswith('Open the top drawer')
    manifest = build_manifest([])
    assert manifest['total_episodes'] == 0 and manifest['repo_id'] == REPO_ID
    print('SELF_TEST_OK',
          json.dumps({'state_shape': list(out['observation.state'].shape),
                      'action_shape': list(out['action'].shape),
                      'state_gripper_last': float(out['observation.state'][-1, 7]),
                      'action_gripper_rule': 'action[t]=action[t+1], last repeats'}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--manifest-out', type=Path)
    parser.add_argument('--records-root', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    assert args.records_root and args.manifest_out, 'need --records-root and --manifest-out'
    paths = sorted(args.records_root.rglob('*.mcap'))
    manifest = build_manifest(paths)
    args.manifest_out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    print('MANIFEST', args.manifest_out, manifest['total_episodes'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
