"""qx_to_hbot.py - QiXiong-SkyXZ/HBotChallenge "Seen_1314" LeRobot -> our pi0.5 training format.

Source (11-22 checked): HBot_SixTask_Mixed_General_4409_PartialSubtask_20261120/
                        HBot_SixTask_Seen_1314_NoSubtask_20261026/lerobot/panda_droid-<task>-20261026
Only this 1314-episode set. The 3095 set uses unseen_instance / unseen_category assets: do not use it.

What differs from our hbot/g6 and how it is fixed (all measured on downloaded episodes, see
docs/CHECK_外部数据集_QX1314_1122.md):
  1. action timing: theirs action[t] = command[t] (RoboOrchardSim mcap_to_lerobot: nearest-
     neighbour sync on the action clock). Ours action[t] = command[t+1] (convert_g4_off /
     convert_g2_mcap). Evidence: gripper command onset vs state onset is +1 frame in ours
     (5/5 episodes), 0 in theirs (24/28). Fix: action <- concat(action[1:], action[-1:]).
  2. static frames: theirs keeps every recorded step (2 head, ~22 tail, 6-48 inner frames with
     no change in any action dim). The official data we train on has none (its packer drops
     static frames). Fix: after the shift, keep frame t only if action[t] != action[t-1]
     (max abs diff > 1e-4); frame 0 is kept. Result on 23 rigid samples: pick 135->105,
     place 279->239, stack 731->659 = exactly the official lengths. Turn off with --keep-static.
  3. images: theirs 640x360 h264 mp4 (image_scale 0.5) keyed observation.images.{ext1,ext2,wrist}_camera;
     ours 224x224 PNG in parquet keyed observation.images.{ext1,ext2,wrist}. Fix: decode, then
     openpi resize_with_pad(224, 224) exactly as convert_g4_off does for 1280x720 sources.
  4. task names: spatial_pick -> pick_spatial (episode_source_index 'task').
Unchanged (verified): state/action are 8-d [7 arm joints rad, gripper in policy space 0..1];
gripper on a stack cube closes to ~0.455 (theirs) vs ~0.465-0.47 (ours official + synth), so NO
4/pi rescaling; camera extrinsics / intrinsics are the same cameras; fps 30.

Runs in the openpi venv (lerobot 0.1.x writer like convert_g4_off, PyAV for decoding):
  python qx_to_hbot.py --src <download>/HBot_SixTask_Seen_1314_NoSubtask_20261026/lerobot \
      --out-root $HBOT_DATA_ROOT/pi05/lerobot/hbot/qx1314 [--tasks place_a2b,open_drawer] [--max-episodes N]
  python qx_to_hbot.py --src ... --check-only      # parquet only, prints the timing checks, writes nothing

Norm stats: keep g6's (see hbot_pi05_g8_config.py). On samples, 70% of open_drawer frames have
joint5 outside g6's q01..q99 and 30% of joint_direction frames have joint3 outside: their
articulated expert uses other arm poses. Values are not clipped by openpi, but check the
loss on those tasks; recomputing norm stats would change the #8 model's input scaling.
"""
from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np

TASK_DIRS = {
    'pick_color': 'panda_droid-pick_color-20261026',
    'pick_spatial': 'panda_droid-spatial_pick-20261026',
    'place_a2b': 'panda_droid-place_a2b-20261026',
    'stack_cubes': 'panda_droid-stack_cubes-20261026',
    'open_drawer': 'panda_droid-open_drawer-20261026',
    'joint_direction': 'panda_droid-joint_direction-20261026',
}
SRC_CAMS = ['observation.images.ext1_camera', 'observation.images.ext2_camera',
            'observation.images.wrist_camera']
IMAGE_KEYS = ['observation.images.ext1', 'observation.images.ext2', 'observation.images.wrist']
STATIC_EPS = 1e-4
DISK_FLOOR = 60 * 1024 ** 3


# ---------------------------------------------------------------- pure helpers (selfcheck)
def shift_action(action: np.ndarray) -> np.ndarray:
    """theirs action[t]=cmd[t]  ->  ours action[t]=cmd[t+1]; last frame repeats."""
    return np.concatenate([action[1:], action[-1:]], axis=0)


def static_keep_mask(action: np.ndarray, eps: float = STATIC_EPS) -> np.ndarray:
    """Keep frame 0 and every frame whose action differs from the previous frame's."""
    d = np.abs(np.diff(action, axis=0)).max(axis=1)
    return np.concatenate([[True], d > eps])


def onset_offset(state: np.ndarray, action: np.ndarray, thr: float = 0.01):
    """Frames between the first gripper command > thr and the first gripper state > thr."""
    if not (action[:, 7] > thr).any() or not (state[:, 7] > thr).any():
        return None
    return int(np.argmax(state[:, 7] > thr)) - int(np.argmax(action[:, 7] > thr))


def transform(state, action, keep_static=False):
    state = np.asarray(state, np.float32)
    action = shift_action(np.asarray(action, np.float32))
    if keep_static:
        keep = np.ones(len(action), bool)
    else:
        keep = static_keep_mask(action)
    assert state.shape[1] == action.shape[1] == 8
    assert np.isfinite(state).all() and np.isfinite(action).all()
    assert -0.01 <= state[:, 7].min() and state[:, 7].max() <= 1.05
    assert -0.01 <= action[:, 7].min() and action[:, 7].max() <= 1.05
    return state[keep], action[keep], keep


# ---------------------------------------------------------------- IO
def read_episode_table(path: Path):
    import pyarrow.parquet as pq
    t = pq.read_table(path, columns=['observation.state', 'action', 'frame_index', 'task_index'])
    order = np.argsort(np.asarray(t.column('frame_index').to_pylist()))
    state = np.asarray(t.column('observation.state').to_pylist(), np.float32)[order]
    action = np.asarray(t.column('action').to_pylist(), np.float32)[order]
    task_index = int(t.column('task_index').to_pylist()[0])
    return state, action, task_index


def decode_video(path: Path):
    import av
    from openpi_client.image_tools import resize_with_pad
    frames = []
    with av.open(str(path)) as c:
        for fr in c.decode(video=0):
            img = fr.to_ndarray(format='rgb24')
            frames.append(resize_with_pad(img, 224, 224))
    return np.stack(frames)


def load_meta(task_dir: Path):
    meta = task_dir / 'meta'
    info = json.loads((meta / 'info.json').read_text())
    tasks = {}
    for line in (meta / 'tasks.jsonl').read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            tasks[int(row['task_index'])] = row['task']
    episodes = [json.loads(x) for x in (meta / 'episodes.jsonl').read_text().splitlines() if x.strip()]
    return info, tasks, episodes


def episode_paths(task_dir: Path, info, ep: int):
    chunk = ep // int(info['chunks_size'])
    data = task_dir / info['data_path'].format(episode_chunk=chunk, episode_index=ep)
    vids = [task_dir / info['video_path'].format(episode_chunk=chunk, video_key=k, episode_index=ep)
            for k in SRC_CAMS]
    return data, vids


# ---------------------------------------------------------------- main
def check_only(src: Path, tasks, max_episodes):
    for task in tasks:
        d = src / TASK_DIRS[task]
        info, _, episodes = load_meta(d)
        rows = []
        for e in episodes[:max_episodes or 5]:
            data, _ = episode_paths(d, info, int(e['episode_index']))
            s, a, _ = read_episode_table(data)
            s2, a2, _ = transform(s, a)
            rows.append({'ep': e['episode_index'], 'T_in': len(s), 'T_out': len(s2),
                         'onset_in': onset_offset(s, a), 'onset_out': onset_offset(s2, a2)})
        print(task, json.dumps(rows))


def convert(src: Path, out_root: Path, tasks, max_episodes, keep_static, append=False):
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

    if append:
        return convert_append(src, out_root, tasks, max_episodes, keep_static)
    assert not out_root.exists(), f'{out_root} exists; refusing to overwrite'
    out_root.parent.mkdir(parents=True, exist_ok=True)
    assert shutil.disk_usage(out_root.parent).free >= DISK_FLOOR, 'disk free below 60 GiB'
    features = {k: {'dtype': 'image', 'shape': (224, 224, 3),
                    'names': ['height', 'width', 'channels']} for k in IMAGE_KEYS}
    names = [f'panda_joint{i}' for i in range(1, 8)] + ['gripper_policy']
    features.update({k: {'dtype': 'float32', 'shape': (8,), 'names': names}
                     for k in ('observation.state', 'action')})
    repo = 'hbot/' + out_root.name
    writer = LeRobotDataset.create(repo_id=repo, root=out_root, fps=30, features=features,
                                   use_videos=False, image_writer_processes=4,
                                   image_writer_threads=16)
    index = {'started_at': datetime.now().astimezone().isoformat(), 'repo_id': repo,
             'source': 'QiXiong-SkyXZ/HBotChallenge HBot_SixTask_Seen_1314_NoSubtask_20261026',
             'action_rule': 'theirs cmd[t] shifted to cmd[t+1]; last repeats',
             'static_rule': None if keep_static else f'drop frames with max|a[t]-a[t-1]| <= {STATIC_EPS}',
             'image_rule': 'mp4 640x360 -> resize_with_pad 224', 'gripper_rule': 'unchanged (policy space)',
             'episodes': []}
    offset = 0
    for task in tasks:
        d = src / TASK_DIRS[task]
        info, task_text, episodes = load_meta(d)
        for e in episodes[:max_episodes or None]:
            ep = int(e['episode_index'])
            data, vids = episode_paths(d, info, ep)
            state, action, ti = read_episode_table(data)
            imgs = [decode_video(v) for v in vids]
            assert all(len(x) == len(state) for x in imgs), (task, ep, len(state), [len(x) for x in imgs])
            s2, a2, keep = transform(state, action, keep_static)
            prompt = task_text[ti]
            for t, k in enumerate(np.where(keep)[0]):
                fr = {'observation.state': s2[t], 'action': a2[t], 'task': prompt}
                for key, im in zip(IMAGE_KEYS, imgs, strict=True):
                    fr[key] = im[k]
                writer.add_frame(fr)
            writer.save_episode()
            index['episodes'].append({'episode_index': len(index['episodes']), 'task': task,
                                      'instruction': prompt, 'data_source': 'qx1314',
                                      'source_episode': ep, 'frames': int(keep.sum()),
                                      'source_frames': int(len(state)),
                                      'frame_from': offset, 'frame_to': offset + int(keep.sum()),
                                      'expert_from_frame': None})
            offset += int(keep.sum())
            print(json.dumps(index['episodes'][-1], ensure_ascii=False), flush=True)
    index.update(ended_at=datetime.now().astimezone().isoformat(),
                 total_episodes=len(index['episodes']), total_frames=offset)
    (out_root / 'episode_source_index.json').write_text(
        json.dumps(index, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('DONE', repo, len(index['episodes']), 'episodes', offset, 'frames')


def _append_episodes(writer, src, tasks, max_episodes, keep_static, start_episode, start_frame):
    """Shared loop for append mode; writer is an open LeRobotDataset."""
    rows, offset = [], start_frame
    for task in tasks:
        d = src / TASK_DIRS[task]
        info, task_text, episodes = load_meta(d)
        for e in episodes[:max_episodes or None]:
            ep = int(e['episode_index'])
            data, vids = episode_paths(d, info, ep)
            state, action, ti = read_episode_table(data)
            imgs = [decode_video(v) for v in vids]
            assert all(len(x) == len(state) for x in imgs), (task, ep, len(state), [len(x) for x in imgs])
            s2, a2, keep = transform(state, action, keep_static)
            prompt = task_text[ti]
            for t, k in enumerate(np.where(keep)[0]):
                fr = {'observation.state': s2[t], 'action': a2[t], 'task': prompt}
                for key, im in zip(IMAGE_KEYS, imgs, strict=True):
                    fr[key] = im[k]
                writer.add_frame(fr)
            writer.save_episode()
            n = int(keep.sum())
            rows.append({'episode_index': start_episode + len(rows), 'task': task,
                         'instruction': prompt, 'data_source': 'qx1314',
                         'source_episode': ep, 'frames': n, 'source_frames': int(len(state)),
                         'frame_from': offset, 'frame_to': offset + n,
                         'expert_from_frame': None})
            offset += n
            print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    return rows, offset


def convert_append(src: Path, root: Path, tasks, max_episodes, keep_static):
    """Append qx1314 episodes to an EXISTING merged repo (e.g. hbot/g8 written by g8_convert).

    Same pattern as g7_convert.write(allow_existing=True): open the dataset, add frames,
    then rewrite episode_source_index.json with the new rows appended (a copy of the old
    index is kept next to it). Refuses to append qx1314 twice.
    """
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

    index_path = root / 'episode_source_index.json'
    assert index_path.exists(), f'{root} has no episode_source_index.json'
    assert shutil.disk_usage(root).free >= DISK_FLOOR, 'disk free below 60 GiB'
    index = json.loads(index_path.read_text())
    if any(r.get('data_source') == 'qx1314' for r in index['episodes']):
        raise SystemExit('qx1314 rows already present; refusing to append twice')
    backup = index_path.with_suffix('.before_qx1314.json')
    shutil.copy2(index_path, backup)
    repo = index.get('repo_id') or ('hbot/' + root.name)
    writer = LeRobotDataset(repo_id=repo, root=root)
    start_ep = writer.meta.total_episodes
    assert start_ep == index['total_episodes'], (start_ep, index['total_episodes'])
    rows, end_frame = _append_episodes(writer, src, tasks, max_episodes, keep_static,
                                       start_ep, int(index['total_frames']))
    index['episodes'].extend(rows)
    index.setdefault('appended', []).append({
        'source': 'qx1314', 'at': datetime.now().astimezone().isoformat(),
        'episodes': len(rows), 'frames': end_frame - int(index['total_frames']),
        'tasks': tasks, 'backup_index': str(backup)})
    index['total_episodes'] = start_ep + len(rows)
    index['total_frames'] = end_frame
    index_path.write_text(json.dumps(index, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('APPENDED', repo, len(rows), 'episodes; total', index['total_episodes'], index['total_frames'])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', type=Path, required=True, help='.../HBot_SixTask_Seen_1314_NoSubtask_20261026/lerobot')
    ap.add_argument('--out-root', type=Path)
    ap.add_argument('--tasks', default=','.join(TASK_DIRS))
    ap.add_argument('--max-episodes', type=int, default=0)
    ap.add_argument('--keep-static', action='store_true')
    ap.add_argument('--check-only', action='store_true')
    ap.add_argument('--append-to', type=Path, default=None,
                    help='append to an existing merged repo (e.g. .../lerobot/hbot/g8) instead of a new one')
    a = ap.parse_args()
    if 'Mixed_3095' in str(a.src):
        raise SystemExit('the 3095 set contains unseen-split assets; not allowed by our data rule')
    tl = [t for t in a.tasks.split(',') if t]
    if a.check_only:
        check_only(a.src, tl, a.max_episodes)
    elif a.append_to:
        convert(a.src, a.append_to, tl, a.max_episodes, a.keep_static, append=True)
    else:
        assert a.out_root, '--out-root or --append-to required'
        convert(a.src, a.out_root, tl, a.max_episodes, a.keep_static)
