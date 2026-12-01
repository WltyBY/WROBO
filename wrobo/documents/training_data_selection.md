# Training data selection and statistics

Each dataset keeps its existing flat `dataset_split.json`. K-fold files contain
folds `"0"` through `"4"` with train/val lists. Fixed train/val/test splits repeat
the same train/val lists in all five folds and store test once. Training does not
consume test. `fold=all` combines fold 0 train and val in order, without duplicates.

## Selecting complete trajectories

Pass one task selection per `dataset_dir`, in the same order:

```bash
--dataset_dir /data/dataset_a /data/dataset_b \
--task_ids 0,2 all \
--instruction_mode episode_only frame_with_episode_fallback
```

Omitting `task_ids` selects all episodes from each source. Explicit selections
must match the number of sources; a selection is `all` or comma-separated
nonnegative task IDs. Repeated IDs are rejected. IDs are local to each source.

For LIBERO, add the following data arguments to the training command, with the
remaining method/configuration arguments unchanged:

```bash
--dataset_dir /media/data/wlty/RoBoDataset/wrobo/LIBERO/libero_spatial \
--task_ids 0
```

This selects whole task 0 from that suite. Do not use the parent LIBERO directory
as a dataset source: each suite has its own episodes, task IDs and split file.

A selected task needs a complete-trajectory mapping in that source's
`instruction_library.json`:

```json
{
  "0": {
    "name": "pick_up_the_cube",
    "type": "library",
    "instructions": ["Pick up the cube."],
    "episodes": ["episode_0", "episode_1"]
  }
}
```

For each split, keep the original fold's episode order and intersect its members
with the union of the selected tasks' episode lists. Overlapping selected task
mappings do not load an episode twice. Source split files are never rewritten by
task selection. An empty selected train or val split is an error; it does not
trigger automatic repartitioning. Per-task fold sizes are not guaranteed equal.

Selection is independent of `instruction_mode` and `data_keys`. It can be used
without language inputs or a tokenizer. Frame-only language entries need not have
`episodes`; selecting such an entry as a complete task is an error. `all` does not
read the library for filtering. The selection code never infers whole tasks from
frame annotations or crops trajectories into subtasks.

Direct Dataset construction takes normalized selections, one per source:
`task_ids=[[0, 2], None]`. Initialization resolves the instance's train or val
members and file mappings; arrays and images are read lazily by `__getitem__`.
Sampler indices range only over those resolved members. A sampled episode then
supplies the timestep, observation history and action chunk.

## One statistics collector

`get_norm_stats(episode_paths, ...)` accepts explicit HDF5 paths. It does not
scan directories, read split files, or infer tasks. All Trainers use this collector
on their selected train members, including PI05.

Before collection, the Trainer logs each dataset's selected train/val counts and
whether normalization is merged or separate. The collector shows a tqdm episode
progress bar with the source dataset and its collected/total episode count. Source
start/completion messages, numerical mean/std/q01/q99 computation, image mean/std
computation and elapsed time are written through the Trainer logger. Only the
calling process reports progress; worker processes do not print their own bars.
For merged statistics, source labels identify sample collection while the final
statistics still use the combined sample pool.

`show_progress=False` disables the collector's bar; `log_fn` controls its stage
messages. Valid cached statistics are explicitly logged as reused, without
collecting samples again.

Numerical `observations/proprio_*` and root `action_*` fields store genuine
`mean`, `std`, `q01` and `q99`. Image fields store per-channel `mean/std` on decoded
pixels divided by 255. Numerical aggregation uses float64; standard deviations
have a positive floor. Each episode contributes at most 1000 shared timestep
samples, and at most 200 of those frames contribute image pixels. Sampling is
seeded and identical in serial and multiprocessing modes. Invalid selected files
and non-finite vectors fail rather than being silently skipped.

For a numerical channel, the saved JSON entry has this shape (one-dimensional
example):

```json
{
  "proprio_joint": {
    "mean": [1.0],
    "std": [0.816496580927726],
    "q01": [0.02],
    "q99": [1.98]
  }
}
```

Each vector length matches the channel's actual feature dimension. Image entries
only need channel `mean/std`. A merged file contains channel entries directly;
a separate-statistics file is keyed by the exact dataset directory arguments,
with the same channel-entry structure inside each source group. A single-source
run writes the direct channel structure.

Separate normalization computes each source's selected train statistics.
`--merge_norm_stats` collects the combined episode paths and computes statistics
from their combined samples. It never averages precomputed quantile bounds.

`normalization_mode="standard"` uses `(x - mean) / std`.
PI05 sets `normalization_mode="quantile"` and uses:

```text
center = (q01 + q99) / 2
scale = max((q99 - q01) / 2, 1e-8)
normalized = (x - center) / scale
raw = normalized * scale + center
```

Mean/std always retain their actual statistical meaning. Constant quantile
dimensions map to zero. Neither mode clips values; images retain standard channel
normalization. Training and deployment use the same parameter helper and float32
input arithmetic.

## Run records and caches

Use a different `--method_name` for each dataset selection or experiment configuration.
Run names contain training, sampling and gradient accumulation settings, without a
dataset hash. `norm_stats_selection.json`, beside `norm_stats.json`,
records the new statistics format version, ordered sources, selected tasks, actual
train/val members, seed, fields, sample limits and normalization mode.

Training requires both files to reuse statistics. Changed selections/settings, missing
numerical channels or wrong cached widths raise errors. Checkpoints without their
statistics/selection record cannot silently acquire newly computed statistics.
Old pseudo-mean `quantiles_affine` statistics are rejected; regenerate statistics
for the new standard instead of converting or guessing their meaning.

The training snapshot records actual filtered members, task IDs and normalization
mode. Language-enabled runs copy the complete instruction libraries byte for byte,
preserving key order and formatting so frame/template references remain available.

Deployment loads the explicitly supplied statistics file; the selection record
is a training-cache requirement, not an extra deployment CLI input. Both the real
robot loader and Aloha evaluator use the same normalization parameter helper as
Dataset, including PI05's quantile mode.
