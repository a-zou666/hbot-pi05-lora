# hbot-pi05-lora

Fine-tuning **pi0.5 (openpi, LoRA)** for the H-Bot Track 1 simulation benchmark
(RoboOrchardSim, Franka Panda, six tabletop tasks). This is a code snapshot of the
pipeline behind our preliminary-round submission, plus the lessons that cost us the most time.

用 openpi 的 pi0.5（LoRA 微调）参加 H-Bot 赛道一仿真评测的完整训练链路快照，附踩坑记录。

## Result (preliminary round, online simulation)

Average score **0.65**, average success rate 51.3% (one model, all six tasks, 25 actions executed per inference call).

| task | score | success |
| --- | --- | --- |
| joint_direction | 0.87 | 78% |
| pick_color | 0.80 | 70% |
| pick_spatial | 0.75 | 56% |
| open_drawer | 0.74 | 54% |
| stack_cubes | 0.43 | 32% |
| place_a2b | 0.31 | 18% |

## Training chain

```
pi05_base (openpi-assets)
  └─ pi05_full_lora   30k steps, bs32, peak lr 5e-5, cosine, on hbot/g3_full (official LMDB + synthesized episodes)
       └─ pi05_g6_cont   weights-only init from 30k/params, fresh optimizer,
                         8k steps (of a 10k cosine schedule), peak lr 2.5e-5, on hbot/g6
                         task-share sampling: stack .30 / place .22 / drawer .15 / spatial .13 / color .12 / joint .08
```

LoRA variants: `gemma_2b_lora` + `gemma_300m_lora`, action horizon 50, seed 42, single GPU.
All configs are in `train/hbot_pi05_config.py` (`pi05_full_lora`, `pi05_g6_cont`, and the other variants we tried).

## Files

| path | what it does |
| --- | --- |
| `data/convert_parallel.py` | official H-Bot LMDB → LeRobot (224×224, 3 cameras, 8-d state/action), multiprocess |
| `data/probe_lmdb.py` | LMDB reader setup and gripper-scale lookup used by the converter |
| `data/convert_g2_mcap.py` | recorded MCAP rollouts → LeRobot with the same frame/gripper rules (`--self-test` included) |
| `data/qx_to_hbot.py` | community dataset QiXiong-SkyXZ/HBotChallenge (Seen_1314 set) → our format |
| `train/hbot_pi05_config.py` | openpi `TrainConfig`s and input/output transforms |
| `train/train_full.py` | training entry (wraps openpi's own `scripts/train.py`, adds resume and task-share sampling) |
| `train/balanced_sampler.py` | per-frame weights so each task gets a fixed share of samples |
| `train/compute_hbot_norm_stats.py` | runs openpi's unchanged norm-stats script with our config |
| `train/pi05_c1_3k.yaml` | camera/state/prompt path mapping, shared with the policy server |
| `tools/avg_ckpt.py` | fold LoRA into base weights (einsum-correct) and average two checkpoints |
| `tools/selftest_fold.py` | numerical check that the folded model matches the LoRA model |

The policy server is the official `robo_orchard_server.policy.pi05` from RoboOrchardSim, unchanged
except for one warm-up inference at startup (see "Platform lessons").

## Pitfalls worth knowing

1. **Action is the next command.** In the official LMDB, the action paired with frame `t` must be
   `master_joint_state[min(t+1, T-1)]`. Using `master[t]` shifts the gripper by one frame.
2. **Gripper units.** The policy space is `rad × 4/π` (`gripper_policy_scale` in the panda_droid schema).
   LMDB master values are already in policy space; for the LMDB directories listed in
   `HBOT_OBS_GRIPPER_SCALE_DIRS` the converter also scales the state gripper. MCAP recordings store
   radians, so both state and action get the scale.
3. **Camera mapping into pi0.5 slots:** `ext1 → base_0_rgb`, `wrist → left_wrist_0_rgb`, `ext2 → right_wrist_0_rgb`,
   all resized with openpi's `resize_with_pad(224, 224)`.
4. **The community dataset is not drop-in.** Compared with the official data its actions are one frame
   earlier and it keeps static frames. After shifting and dropping static frames, episode lengths match
   the official ones exactly (pick 105, place 239, stack 659). Details in the `qx_to_hbot.py` docstring.
   Only the Seen_1314 subset uses seen objects; the 3095 subset contains unseen assets.
5. **Folding LoRA for einsum attention.** For the output projection `BTNH,NHD->BTD` the head axis is summed
   in both LoRA steps, so `delta[n,h,d] = Σ_l A[n,h,l] · (Σ_n B[n,l,d])`, not a per-head `A[n] @ B[n]`.
   `tools/avg_ckpt.py` documents every PaliGemma einsum case.

## Platform lessons (online evaluation)

- The 5-hour budget starts when the machine is assigned, minus ~5 min init and ~5 min reserve.
  With 25 executed actions per call, stack_cubes ran about 321 s per episode, which only just fit.
- Each request carried ~18.6 MB of observations; inference took ~0.14 s but requests arrived every ~2.5 s.
  Downlink bandwidth to the platform was the bottleneck, so measure it before renting a machine.
- The platform pings every 20 s and closes with 1006 after one minute without a reply. Keep the submission
  machine free of other transfers during a run.
- Run one dummy inference before connecting; the first real request otherwise pays ~33 s of JIT compilation.

## Using this code

This is a snapshot, not a packaged library. The scripts were run flat from one directory
(`$HBOT_DATA_ROOT/pi05/tools/`) and expect this layout:

```
$HBOT_DATA_ROOT/
  pi05/openpi/                                   openpi checkout (scripts/train.py, scripts/compute_norm_stats.py)
  pi05/openpi_cache/openpi-assets/checkpoints/pi05_base/params
  pi05/lerobot/hbot/<repo_id>/                   converted datasets
  pi05/tools/                                    these files + assets/ (norm stats)
  hbot/repos/{RoboOrchardSim,RoboOrchardLab_w6,robo_orchard_core}
```

Many asserts are deliberately strict and tied to our own data manifests (manifest sha256, episode
counts such as 118 directories / 1513 episodes, fixed repo ids). Adjust them for your data instead of
deleting them blindly. Every script fails fast; there are no silent fallbacks.

Environment we used: Python 3.11, jax 0.5.3, openpi 0.1.0, robo_orchard_server 0.2.3, lerobot (the version pinned by openpi).

Not included: model weights, datasets, simulator assets, and our scripted-expert data generators.

## License

MIT for the code in this repository. openpi, RoboOrchardSim and LeRobot keep their own licenses.
