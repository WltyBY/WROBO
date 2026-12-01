# Scripted Episode Collection (`record_episodes.py`)

This document describes the scripted data-collection pipeline in
[`record_episodes.py`](/wrobo/sim_envs/Aloha/record_episodes.py), which generates
demonstration episodes for the Aloha bi-manual simulation tasks and writes them to
per-episode HDF5 files consumed by the training dataloader
([`EpisodicDataset`](/wrobo/training/dataset/episodic_dataset.py)).

## Overview

Each episode is produced by a **two-stage** process that mirrors the original ACT/ALOHA
collection scheme:

1. **EE-space scripted rollout.** A hand-written end-effector policy
   ([`scripted_policy.py`](/wrobo/sim_envs/Aloha/utils/scripted_policy.py)) drives the
   mocap targets in the end-effector environment
   ([`sim_envs_ee.py`](/wrobo/sim_envs/Aloha/utils/sim_envs_ee.py)). This stage decides
   *what the demonstration looks like* and whether the attempt succeeds.
2. **Joint-space replay.** The joint trajectory recorded in stage 1 is replayed in the
   joint-control environment ([`sim_envs.py`](/wrobo/sim_envs/Aloha/utils/sim_envs.py)),
   which re-renders all cameras and records the observation/action stream that is
   actually saved to disk.

Splitting collection this way lets the scripted policy operate in the convenient
end-effector space while the saved data uses the joint-space action representation the
policy network is trained on. The two environments are kept consistent by transferring
the initial object configuration (`BOX_POSE`) — and, for the randomized stacking task,
the per-episode color order — from stage 1 into stage 2 before reset.

## Supported tasks

The collector dispatches on `--task_name` (see `make_sim_env` / `make_ee_sim_env`):

| Task name | Description | `max_reward` | Default `max_timesteps` |
| --- | --- | --- | --- |
| `sim_transfer_cube` | Right arm picks a cube, hands it to the left arm | 4 | 400 |
| `sim_insertion` | Insert the peg into the socket | 4 | 400 |
| `sim_transfer_stack_cube` | Pass and stack 3 cubes in fixed red→green→blue order | 9 | 2400 |
| `sim_transfer_stack_cube_rand` | Same as above but the stacking order is a **random** color permutation per episode | 9 | 2400 |

> Dispatch uses substring matching, and `sim_transfer_stack_cube_rand` contains
> `sim_transfer_stack_cube`, so the `_rand` branch is checked first. Keep this ordering
> when adding new variants whose names are superstrings of existing ones.

## How to run

```bash
# Fixed-order stacking, 50 episodes, two cameras, skip failed attempts.
PYTHONPATH=. python3 wrobo/sim_envs/Aloha/record_episodes.py \
  --dataset_dir Dataset/ACT_wrobo/sim_transfer_stack_cube \
  --task_name sim_transfer_stack_cube \
  --num_episodes 50 \
  --camera_names image_top image_angle \
  --skip_failure

# Randomized-order stacking with compressed JPEG images.
PYTHONPATH=. python3 wrobo/sim_envs/Aloha/record_episodes.py \
  --dataset_dir Dataset/ACT_wrobo/sim_transfer_stack_cube_rand \
  --task_name sim_transfer_stack_cube_rand \
  --num_episodes 50 \
  --camera_names image_top image_angle image_left_wrist image_right_wrist \
  --skip_failure --compress --image_encoding jpeg --jpeg_quality 95
```

### Command-line arguments

| Argument | Default | Description |
| --- | --- | --- |
| `--dataset_dir` | *(required)* | Output directory for the episode files. |
| `--task_name` | *(required)* | Task to collect (see table above). |
| `--max_timesteps` | `None` | Steps per episode; `None` uses the task's built-in value. Drives the env `time_limit` (`max_timesteps * DT`). |
| `--camera_names` | `["image_top"]` | Cameras to record. Valid: `image_top`, `image_angle`, `image_front_close`, `image_left_wrist`, `image_right_wrist`. |
| `--num_episodes` | `50` | Number of episodes to **save** (not attempts). |
| `--inject_noise` | off | Add small action noise in the scripted policy for trajectory diversity. |
| `--onscreen_render` | off | Live-render `--render_cam_name` during collection (debugging). |
| `--render_cam_name` | `image_angle` | Camera shown when `--onscreen_render` is set. |
| `--skip_failure` | off | Only save episodes that succeed in the replay phase. |
| `--seed` | `319` | Random seed for reproducibility. |
| `--compress` | off | Master switch for on-disk compression (see below). |
| `--image_encoding` | `png` | Image layout when `--compress` is set: `gzip` / `png` / `jpeg`. Ignored otherwise. |
| `--jpeg_quality` | `95` | JPEG quality in `[0, 100]`, only when `--compress` and `--image_encoding jpeg`. |

## Success handling

The same trajectory is scored twice. Stage 1 must reach the task's `max_reward` in the
EE environment, otherwise the attempt is discarded immediately (the replay is not even
run). Stage 2 re-scores the replayed trajectory in the joint environment; only this
`success_flag` is written to the file's `success` attribute.

With `--skip_failure`, attempts that fail the replay are not saved and the loop keeps
trying until `--num_episodes` successful files exist. Without it, every attempt is saved
(failures included) and the loop runs exactly `--num_episodes` times. The final log line
reports the saved success rate over the total number of attempts.

Both stages stop early when `max_reward` is hit and guard against stepping past the env
`time_limit` (which would trigger `dm_control`'s auto-reset and emit a `FIRST` timestep
with `reward=None`). The saved length is `min(actual_success_step, max_timesteps)`, and
the last state is dropped so that `num_states == num_actions`.

## On-disk compression

`--compress` is the master switch governing how the `.hdf5` is stored. It is wired
through to both the image datasets and the non-image (action / proprio) datasets.

| | `--compress` **off** (default) | `--compress` **on** |
| --- | --- | --- |
| Images | dense `(T, C, H, W)` `uint8` array, **no** filter (`raw`) | per `--image_encoding` (`gzip` / `png` / `jpeg`) |
| `action_abs`, `proprio_state`, `proprio_vel` | plain datasets, no gzip | gzip (level 1) + shuffle |

When `--compress` is off, `--image_encoding` is ignored and images are always stored as
the uncompressed dense `raw` array. This trades disk for the fastest possible write/read
and is useful for quick local debugging. When `--compress` is on, `--image_encoding`
selects the image layout:

| `--image_encoding` | On-disk image form | Lossless | Notes |
| --- | --- | --- | --- |
| `gzip` | dense `(T, C, H, W)` `uint8`, gzip + shuffle, 1 frame/chunk | yes | legacy dense layout |
| `png` | per-frame PNG byte strings (vlen), 1 frame/chunk | yes | ~2× smaller than `gzip` |
| `jpeg` | per-frame JPEG byte strings (vlen), 1 frame/chunk | no | smallest, fastest decode |

The chosen layout is tagged on each image dataset via the `img_encoding` attribute and
handled transparently by the codec ([`image_codec.py`](/wrobo/utils/image_codec.py)):
readers call `is_encoded()` and only decode the per-frame byte-string layouts
(`png` / `jpeg`); dense layouts (`raw` / `gzip`) are read directly. See
[`benchmark_image_codec.md`](/wrobo/documents/benchmark_image_codec.md) for a decode
throughput / storage comparison of the three compressed layouts.

> **Backward compatibility.** Older datasets tagged with the legacy `jpg` name are
> normalized to `jpeg` on read, and files with no `img_encoding` attribute are treated
> as the dense `gzip` layout. Existing datasets keep loading without modification.

## Saved HDF5 layout

Each episode is written to `dataset_dir/episode_{idx}.hdf5`:

```
episode_{idx}.hdf5
├── attrs
│   ├── dataset      = "Aloha"
│   ├── success      = bool                 # replay-phase success
│   ├── sim          = True
│   ├── seq_len      = T                     # saved length (== num actions)
│   ├── comment      = "Task_{task}_Img_{encoding}_{with|without}_action_noise"
│   └── instruction  = '{"episode":{"task_id":0,"params":{...}}}' # optional language metadata
├── observations (Group)
│   ├── image_top        # (T, C, H, W) uint8  OR  (T,) vlen byte strings
│   ├── image_angle      # ... (one dataset per --camera_names entry)
│   ├── proprio_state    # (T, 14) float32
│   └── proprio_vel      # (T, 14) float32
└── action_abs           # (T, 14) float32   absolute joint action
```

The `14`-dim proprio/action vectors are
`[left_arm_qpos(6), left_gripper(1), right_arm_qpos(6), right_gripper(1)]`, with gripper
entries normalized to `[0, 1]`.

## Randomized stacking order and language instructions

For `sim_transfer_stack_cube_rand`, the bottom→top color order is a random permutation
drawn each episode. It is sampled inside `randomize_target_objs` — the shared
randomization entry point used by **both** data collection and evaluation — so the order
is randomized along the same path that randomizes the block positions.

- During collection, the EE task exposes the order via the `stack_color_order`
  observation; the collector carries it into the replay env (so the replay reward
  matches) and records it as a whole-episode template reference, e.g.
  `{"episode":{"task_id":0,"params":{"c0":"red","c1":"green","c2":"blue"}}}`.
- The collector also writes a single
  `dataset_dir/instruction_library.json` once per run (only for tasks that expose a
  stacking order). It contains parameterized templates with `{c0}` / `{c1}` / `{c2}`
  slots (bottom / middle / top block colors), e.g. *"Stack the cubes from bottom to top:
  {c0}, {c1}, {c2}."*

This keeps each trajectory file minimal while the natural-language instruction is rendered
at training time from the shared templates plus the trajectory's parameters. The template
set can be expanded later without
re-collecting data.

How the dataloader consumes these templates and renders instructions at training time is
documented separately in
[`episodic_dataset.md`](/wrobo/documents/episodic_dataset.md).
