"""Parallel version of convert_subset.py (approved A-class change, 11-06 16:35).

Frame mapping is copied line for line from the frozen single-process converter:
state = joint_state (gripper scaled when the directory is in the approved scale
list), action = master[min(t+1, T-1)] in all eight dimensions, three cameras
resized with resize_with_pad to 224. Only the execution structure changes:

* a multiprocessing Pool decodes episodes (LMDB read, mapping, resize) in
  parallel; each worker returns numpy arrays for one whole episode,
* the main process consumes the results in submission order (imap with
  chunksize=1) and calls add_frame / save_episode, so episode order,
  episode_index and episode_source_index.json stay identical,
* LeRobotDataset.create uses an asynchronous image writer
  (image_writer_threads=16, image_writer_processes=4); save_episode() calls
  _wait_image_writer() internally, so images are flushed before the table is
  written.

Fail-fast: every assert from the frozen converter is kept verbatim. There is no
retry and no parameter fallback.
"""

import argparse
import json
import multiprocessing as mp
import os
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
from openpi_client.image_tools import resize_with_pad

from probe_lmdb import MANIFEST_SHA, HorizonManipulationLmdbDataset, read_gripper_scale, sha256


BASE = Path(os.environ['HBOT_DATA_ROOT'], 'pi05')
ROOT = BASE / 'lerobot'
CAMERAS = ['ext1_camera', 'ext2_camera', 'wrist_camera']
IMAGE_KEYS = ['observation.images.ext1', 'observation.images.ext2', 'observation.images.wrist']
WORKERS = 16
WRITER_THREADS = 16
WRITER_PROCESSES = 4

_DATASETS = {}


def _dataset(directory):
    handle = _DATASETS.get(directory)
    if handle is None:
        handle = HorizonManipulationLmdbDataset(
            paths=directory, load_image=True, load_depth=False,
            load_extrinsic=False, load_calibration=False,
            cam_names=CAMERAS, bgr2rgb=True)
        _DATASETS[directory] = handle
    return handle


def convert_episode(job):
    """Worker: one episode in, numpy arrays out. Mapping code mirrors the frozen version."""
    directory, expected_episodes, episode, scaled, scale, fps = job
    dataset = _dataset(directory)
    assert dataset.num_episode == expected_episodes, directory
    start, end = dataset.get_episode_range(episode)
    sample = dataset[start]
    frames = end - start
    q = np.asarray(sample['joint_state'], dtype=np.float32)
    master = np.asarray(sample['master_joint_state'], dtype=np.float32)
    assert q.shape == master.shape == (frames, 8), (directory, sample['uuid'])
    assert np.isfinite(q).all() and np.isfinite(master).all(), sample['uuid']
    instruction = sample['text']
    assert isinstance(instruction, str) and instruction.strip(), sample['uuid']
    timestamps = np.asarray(dataset.meta_lmdbs[0][f"{sample['uuid']}/timestamp"], dtype=np.int64)
    assert timestamps.shape == (frames,)
    dt = np.diff(timestamps).astype(np.float64) / 1e9
    assert np.all(dt > 0), sample['uuid']
    observed_hz = float(1 / np.median(dt))
    assert round(observed_hz) == fps, (sample['uuid'], observed_hz, fps)
    state = q.copy()
    if scaled:
        state[:, 7] *= np.float32(scale)
    action = np.concatenate((master[1:], master[-1:]))
    assert -0.01 <= state[:, 7].min() and state[:, 7].max() <= 1.05, (
        sample['uuid'], 'state gripper', float(state[:, 7].min()), float(state[:, 7].max()))
    assert -0.01 <= action[:, 7].min() and action[:, 7].max() <= 1.05, (
        sample['uuid'], 'action gripper', float(action[:, 7].min()), float(action[:, 7].max()))
    images = np.empty((frames, len(CAMERAS), 224, 224, 3), dtype=np.uint8)
    for t in range(frames):
        decoded = dataset.get_images(0, dict(uuid=sample['uuid'], cam_names=CAMERAS,
                                             step_index=t))['imgs']
        for slot, image in enumerate(decoded):
            assert image.dtype == np.uint8 and image.ndim == 3 and image.shape[2] == 3
            image = resize_with_pad(image, 224, 224)
            assert image.dtype == np.uint8 and image.shape == (224, 224, 3)
            images[t, slot] = image
    return {'state': state, 'action': action, 'images': images, 'instruction': instruction,
            'frames': frames, 'source_uuid': sample['uuid'], 'median_source_hz': observed_hz,
            'source_lmdb_index_key': str(dataset.episode_indices[episode])}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--probe', type=Path, required=True)
    parser.add_argument('--repo-id', type=str, required=True)
    parser.add_argument('--only-directories', type=str, default='',
                        help='comma separated basenames; empty means the whole manifest')
    parser.add_argument('--workers', type=int, default=WORKERS)
    parser.add_argument('--run-record', type=Path,
                        default=BASE / 'logs' / 'convert_parallel_run.json')
    args = parser.parse_args()
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    assert os.environ['HF_HUB_OFFLINE'] == '1'
    assert os.environ['HF_LEROBOT_HOME'] == str(ROOT)
    assert sha256(args.manifest) == MANIFEST_SHA
    manifest = json.loads(args.manifest.read_text())
    probe = json.loads(args.probe.read_text())
    assert probe['manifest_sha256'] == MANIFEST_SHA
    assert len(probe['directories']) == 10 and len(probe['samples']) == 18
    assert all(row in manifest['datasets'] for row in probe['directories'])
    directories = manifest['datasets']
    only = [name for name in args.only_directories.split(',') if name]
    if only:
        selected = [row for row in directories
                    if Path(row['directory']).name in only]
        assert len(selected) == len(only), (only, [row['directory'] for row in selected])
        directories = selected
    subset = args.repo_id == 'hbot/g3_six'
    if subset:
        assert not only, 'g3_six must be converted from the frozen subset list'
        directories = probe['directories']
        root = ROOT
    else:
        root = ROOT / args.repo_id
    assert len(directories) > 0
    if not only:
        assert len(directories) == (10 if subset else 118), len(directories)
        assert sum(row['episodes'] for row in directories) == (503 if subset else 1513)
    assert args.workers > 0
    marked = {str(Path(p).resolve()) for p in
              manifest['environment']['HBOT_OBS_GRIPPER_SCALE_DIRS'].split(',')}
    scale, scale_source = read_gripper_scale()
    assert probe['gripper_scale'] == scale
    assert sha256(scale_source) == probe['source_sha256'][str(scale_source)]
    frequencies = {sample['nominal_fps_from_timestamp'] for sample in probe['samples']}
    assert len(frequencies) == 1, frequencies
    fps = frequencies.pop()
    assert fps > 0
    features = {key: {'dtype': 'image', 'shape': (224, 224, 3),
                      'names': ['height', 'width', 'channels']} for key in IMAGE_KEYS}
    names = [f'panda_joint{i}' for i in range(1, 8)] + ['gripper_policy']
    features.update({key: {'dtype': 'float32', 'shape': (8,), 'names': names}
                     for key in ('observation.state', 'action')})
    assert shutil.disk_usage(BASE).free >= 80 * 1024**3, 'Disk free below 80 GiB'
    writer = LeRobotDataset.create(repo_id=args.repo_id, root=root, fps=fps,
                                   features=features, use_videos=False,
                                   image_writer_processes=WRITER_PROCESSES,
                                   image_writer_threads=WRITER_THREADS)
    index = {'started_at': datetime.now().astimezone().isoformat(),
             'root': str(root), 'repo_id': args.repo_id, 'fps': fps,
             'manifest_path': str(args.manifest), 'manifest_sha256': MANIFEST_SHA,
             'probe_path': str(args.probe), 'probe_sha256': sha256(args.probe),
             'converter_sha256': sha256(__file__), 'gripper_scale': scale,
             'action_rule': 'master[min(t+1,T-1)] in all eight dimensions; no static skipping',
             'master_gripper': 'stored master value, already in policy space',
             'episodes': []}
    jobs = []
    layout = []
    for row in directories:
        source = Path(row['directory'])
        assert sha256(source / 'index/data.mdb') == row['index_sha256']
        dataset = HorizonManipulationLmdbDataset(
            paths=str(source), load_image=False, load_depth=False,
            load_extrinsic=False, load_calibration=False,
            cam_names=CAMERAS, bgr2rgb=True)
        assert dataset.num_episode == row['episodes'], str(source)
        dataset.close()
        scaled = str(source.resolve()) in marked
        for episode in range(row['episodes']):
            jobs.append((str(source), row['episodes'], episode, scaled, scale, fps))
            layout.append((row, source, scaled, episode))
    assert len(jobs) == sum(row['episodes'] for row in directories), len(jobs)
    settings = {'started_at': index['started_at'], 'repo_id': args.repo_id,
                'workers': args.workers, 'image_writer_threads': WRITER_THREADS,
                'image_writer_processes': WRITER_PROCESSES,
                'converter': str(Path(__file__).resolve()), 'converter_sha256': sha256(__file__),
                'jobs': len(jobs), 'directories': len(directories),
                'only_directories': only, 'fps': fps, 'gripper_scale': scale}
    args.run_record.write_text(json.dumps(settings, indent=2) + '\n')
    started = datetime.now()
    frame_offset = 0
    with mp.Pool(args.workers) as pool:
        for result, (row, source, scaled, episode) in zip(
                pool.imap(convert_episode, jobs, chunksize=1), layout, strict=True):
            assert shutil.disk_usage(BASE).free >= 80 * 1024**3, 'Disk free below 80 GiB'
            frames = result['frames']
            instruction = result['instruction']
            assert frames == int(result['images'].shape[0])
            episode_index = len(index['episodes'])
            for t in range(frames):
                frame = {'observation.state': result['state'][t].copy(),
                         'action': result['action'][t].copy(), 'task': instruction}
                for key, image in zip(IMAGE_KEYS, result['images'][t], strict=True):
                    frame[key] = image
                writer.add_frame(frame)
            writer.save_episode()
            item = {'episode_index': episode_index, 'task': row['task'],
                    'instruction': instruction, 'source_directory': str(source),
                    'source_episode_ordinal': episode,
                    'source_lmdb_index_key': result['source_lmdb_index_key'],
                    'source_uuid': result['source_uuid'], 'frames': frames,
                    'frame_from': frame_offset, 'frame_to': frame_offset + frames,
                    'state_gripper_scaled': scaled,
                    'median_source_hz': result['median_source_hz']}
            index['episodes'].append(item)
            frame_offset += frames
            print(json.dumps(item, ensure_ascii=False), flush=True)
    expected_episodes = sum(row['episodes'] for row in directories)
    assert len(index['episodes']) == writer.num_episodes == expected_episodes
    assert writer.num_frames == frame_offset
    index.update(ended_at=datetime.now().astimezone().isoformat(),
                 total_episodes=expected_episodes, total_frames=frame_offset)
    path = root / 'episode_source_index.json'
    path.write_text(json.dumps(index, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    elapsed = (datetime.now() - started).total_seconds()
    settings.update(ended_at=datetime.now().astimezone().isoformat(),
                    elapsed_seconds=elapsed, total_frames=frame_offset,
                    total_episodes=expected_episodes,
                    frames_per_minute=frame_offset / elapsed * 60 if elapsed else None,
                    index_path=str(path), index_sha256=sha256(path))
    args.run_record.write_text(json.dumps(settings, indent=2) + '\n')
    print('EPISODE_INDEX', path, 'SHA256', sha256(path), flush=True)
    print('THROUGHPUT frames_per_minute', settings['frames_per_minute'], flush=True)


if __name__ == '__main__':
    main()
