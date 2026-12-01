"""Task-balanced sampling for the hbot LeRobot datasets.

Default behaviour (unchanged): per-frame weight = 1 / (frames of the task that frame
belongs to), so the six tasks each carry exactly 1/6 of the total weight.

Optional target_shares: per-frame weight = target_shares[task] / (frames of that
task), so the six tasks carry the requested shares instead. This is what the
g4_off group uses: its shares are taken from g3_full's measured frame counts, so
the task mix of the two groups is identical and the only difference left is the
data source.

Task membership is read from the dataset's episode_source_index.json, never
inferred from the prompt text.

``pi05_full_lora_task`` uses the default (1/6 each); ``pi05_full_lora_off`` passes
TARGET_SHARES; the plain ``pi05_full_lora`` path keeps openpi's own loader.
"""

import json
import os
from pathlib import Path

import numpy as np
import torch

from openpi.training import data_loader as _data_loader


BASE = Path(os.environ['HBOT_DATA_ROOT'], 'pi05')
DEFAULT_INDEX = BASE / 'lerobot/hbot/g3_full/episode_source_index.json'
EXPECTED_TASKS = 6
EXPECTED_FRAMES = 448614

# g3_full measured frame counts (supervisor ruling, 21:40). The g4_off group is
# sampled with these shares so both groups see the same per-task mix.
G3_FULL_TASK_FRAME_COUNTS = {
    'joint_direction': 7655,
    'open_drawer': 15672,
    'pick_color': 29550,
    'pick_spatial': 26891,
    'place_a2b': 93027,
    'stack_cubes': 275819,
}
G3_FULL_TOTAL_FRAMES = 448614
assert sum(G3_FULL_TASK_FRAME_COUNTS.values()) == G3_FULL_TOTAL_FRAMES
TARGET_SHARES = {task: count / G3_FULL_TOTAL_FRAMES
                 for task, count in G3_FULL_TASK_FRAME_COUNTS.items()}


def load_frame_tasks(index_path=DEFAULT_INDEX):
    """Return (episode_index -> task) plus the per-episode frame counts, from the index only."""
    index = json.loads(Path(index_path).read_text())
    episodes = index['episodes']
    assert len(episodes) == index['total_episodes'], (len(episodes), index['total_episodes'])
    task_of_episode = {}
    frames_of_episode = {}
    for row in episodes:
        episode = int(row['episode_index'])
        task_of_episode[episode] = row['task']
        frames_of_episode[episode] = int(row['frames'])
    tasks = sorted(set(task_of_episode.values()))
    assert len(tasks) == EXPECTED_TASKS, tasks
    assert sum(frames_of_episode.values()) == index['total_frames'], (
        sum(frames_of_episode.values()), index['total_frames'])
    if Path(index_path) == DEFAULT_INDEX:
        assert len(episodes) == 1513 and index['total_frames'] == EXPECTED_FRAMES
    return task_of_episode, frames_of_episode, tasks, index


def task_frame_counts(task_of_episode, frames_of_episode, tasks):
    counts = {task: 0 for task in tasks}
    for episode, task in task_of_episode.items():
        counts[task] += frames_of_episode[episode]
    return counts


def load_takeover_episodes(index_path):
    """Episode indices of stack_cubes episodes that carry an expert takeover segment."""
    index = json.loads(Path(index_path).read_text())
    return {int(row['episode_index']) for row in index['episodes']
            if row['task'] == 'stack_cubes' and row.get('expert_from_frame') is not None}


def frame_weights(index_path=DEFAULT_INDEX, target_shares=None, takeover_share=None):
    """Per-frame sampling weight in dataset index order (episodes concatenated in order).

    takeover_share (default None, old behaviour) splits stack_cubes' target share in
    two: episodes with an expert takeover segment get takeover_share, the remaining
    stack frames get stack_cubes - takeover_share. The other five tasks are untouched.
    """
    task_of_episode, frames_of_episode, tasks, _ = load_frame_tasks(index_path)
    counts = task_frame_counts(task_of_episode, frames_of_episode, tasks)
    if target_shares is not None:
        assert set(target_shares) == set(tasks), (sorted(target_shares), tasks)
        total_share = sum(target_shares.values())
        assert abs(total_share - 1.0) < 1e-9, total_share
    takeover, takeover_frames, stack_rest = set(), 0, 0
    if takeover_share is not None:
        assert target_shares is not None, 'takeover_share requires target_shares'
        assert 0.0 < takeover_share < target_shares['stack_cubes'], takeover_share
        takeover = load_takeover_episodes(index_path)
        takeover_frames = sum(frames_of_episode[e] for e in takeover)
        assert takeover_frames > 0, 'no takeover frames in the index; refusing to fall back'
        stack_rest = counts['stack_cubes'] - takeover_frames
        assert stack_rest > 0, stack_rest
    total = sum(counts.values())
    weights = np.empty(total, dtype=np.float64)
    task_ids = np.empty(total, dtype=np.int64)
    task_index = {task: i for i, task in enumerate(tasks)}
    offset = 0
    for episode in sorted(task_of_episode):
        length = frames_of_episode[episode]
        task = task_of_episode[episode]
        if takeover_share is not None and task == 'stack_cubes':
            if episode in takeover:
                weights[offset:offset + length] = takeover_share / takeover_frames
            else:
                weights[offset:offset + length] = (
                    target_shares['stack_cubes'] - takeover_share) / stack_rest
        elif target_shares is None:
            weights[offset:offset + length] = 1.0 / counts[task]
        else:
            weights[offset:offset + length] = target_shares[task] / counts[task]
        task_ids[offset:offset + length] = task_index[task]
        offset += length
    assert offset == total, offset
    return weights, task_ids, tasks, counts


def _check_order(dataset, weights, index_path=DEFAULT_INDEX):
    """The weight vector is built from the index json, so prove the dataset is concatenated
    in episode order exactly as the index assumes."""
    _, frames_of_episode, _, _ = load_frame_tasks(index_path)
    # create_torch_dataset may wrap the LeRobot dataset (prompt_from_task), so unwrap.
    base = dataset
    while not hasattr(base, 'episode_data_index'):
        base = base._dataset
    bounds_from = np.asarray(base.episode_data_index['from'])
    bounds_to = np.asarray(base.episode_data_index['to'])
    assert len(bounds_from) == len(frames_of_episode), (len(bounds_from), len(frames_of_episode))
    lengths = (bounds_to - bounds_from).astype(np.int64)
    expected = np.array([frames_of_episode[episode] for episode in sorted(frames_of_episode)],
                        dtype=np.int64)
    assert np.array_equal(lengths, expected), 'dataset episode lengths differ from the index json'
    assert int(bounds_from[0]) == 0 and int(bounds_to[-1]) == len(weights)
    assert int(lengths.sum()) == len(weights)


def make_sampler(weights, seed, num_samples):
    generator = torch.Generator()
    generator.manual_seed(seed)
    return torch.utils.data.WeightedRandomSampler(
        weights=torch.as_tensor(weights, dtype=torch.double),
        num_samples=num_samples,
        replacement=True,
        generator=generator,
    )


def index_path_for(config):
    return BASE / 'lerobot' / config.data.repo_id / 'episode_source_index.json'


def create_balanced_data_loader(config, *, sharding, shuffle=True, target_shares=None,
                               takeover_share=None):
    """Same pipeline as openpi's create_torch_data_loader, with a task-balanced sampler."""
    data_config = config.data.create(config.assets_dirs, config.model)
    raw = _data_loader.create_torch_dataset(data_config, config.model.action_horizon, config.model)
    index_path = index_path_for(config)
    weights, task_ids, tasks, counts = frame_weights(index_path, target_shares, takeover_share)
    takeover_info = None
    if takeover_share is not None:
        takeover = load_takeover_episodes(index_path)
        frames = {int(row['episode_index']): int(row['frames'])
                  for row in json.loads(Path(index_path).read_text())['episodes']}
        takeover_info = {'episodes': len(takeover),
                         'frames': sum(frames[e] for e in takeover),
                         'share': takeover_share}
    _check_order(raw, weights, index_path)
    dataset = _data_loader.transform_dataset(raw, data_config)
    assert len(weights) == len(dataset), (len(weights), len(dataset))
    sampler = make_sampler(weights, config.seed, len(dataset))
    local_batch_size = config.batch_size // 1
    loader = _data_loader.TorchDataLoader(
        dataset,
        local_batch_size=local_batch_size,
        sharding=sharding,
        shuffle=False,
        sampler=sampler,
        num_workers=config.num_workers,
        seed=config.seed,
    )
    effective = target_shares or {task: 1 / len(tasks) for task in tasks}
    print('BALANCED_SAMPLER', json.dumps({
        'index': str(index_path), 'tasks': tasks, 'task_frame_counts': counts,
        'target_shares': target_shares, 'effective_share': effective,
        'takeover': takeover_info,
        'total_frames': int(len(weights)), 'seed': config.seed,
        'sampler': 'WeightedRandomSampler(replacement=True, num_samples=len(dataset))'}),
        flush=True)
    return _data_loader.DataLoaderImpl(data_config, loader)


# ---------------------------------------------------------------------------
# Appended 2026-11-07 for pi05_g5_cont (A-class append; existing lines untouched).
# ---------------------------------------------------------------------------
G5_INDEX = BASE / 'lerobot/hbot/g5/episode_source_index.json'


def g5_target_shares(index_path=G5_INDEX, open_drawer_share=0.10):
    """open_drawer fixed at open_drawer_share; the other five tasks split the
    remaining share in proportion to their actual frame counts in the index."""
    task_of_episode, frames_of_episode, tasks, _ = load_frame_tasks(index_path)
    counts = task_frame_counts(task_of_episode, frames_of_episode, tasks)
    rest = 1.0 - open_drawer_share
    others = [t for t in tasks if t != 'open_drawer']
    assert len(others) == len(tasks) - 1 == 5, tasks
    other_total = sum(counts[t] for t in others)
    shares = {t: rest * counts[t] / other_total for t in others}
    shares['open_drawer'] = open_drawer_share
    assert abs(sum(shares.values()) - 1.0) < 1e-9
    return shares
# g6 fixed target shares (supervisor 2026-11-08): open_drawer 0.15 is split
# half G2 (hbot/g2_drawer_1108) / half official at the DATA level (g6 index
# holds 51 G2 + 51 official open_drawer episodes).
G6_TARGET_SHARES = {
    'stack_cubes': 0.30,
    'place_a2b': 0.22,
    'open_drawer': 0.15,
    'pick_spatial': 0.13,
    'pick_color': 0.12,
    'joint_direction': 0.08,
}
assert abs(sum(G6_TARGET_SHARES.values()) - 1.0) < 1e-9

