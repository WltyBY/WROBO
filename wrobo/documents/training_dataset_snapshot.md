# Training dataset snapshots

Each run saves `Config_and_Trainer/dataset_split.json` after constructing the
train and validation DataLoaders. This is a run snapshot, not the source
dataset's multi-fold split format.

```json
{
  "fold": "0",
  "normalization_mode": "standard",
  "datasets": [
    {
      "dataset_id": "dataset0",
      "source": "/path/to/dataset_a",
      "norm_stats_key": "./dataset_a",
      "task_ids": [0, 2],
      "instruction_mode": "episode_only",
      "instruction_library": "dataset0_instruction_library.json",
      "train": ["episode_0", "episode_1"],
      "val": ["episode_2"]
    }
  ]
}
```

Entries follow running-argument dataset order. Episode names are local to each
dataset; identical names from different datasets remain separate. Only actual
train/val membership is saved, preserving order and duplicates. Other folds and
test lists are omitted. For `fold=all`, the snapshot records the actual resolved
union used by each Dataset rather than inferring membership from the fold name.

`source` is the absolute training-host path; `norm_stats_key` preserves the
original dataset-directory argument exactly. For per-dataset normalization, this
is the exact group key in `norm_stats.json`; pass that value to deployment's
`--norm-stats-group` when selecting a group. Deployment does not automatically
translate `datasetN` aliases through this snapshot. Shared normalization does not
need a group; a sole statistics group can also be selected automatically.

When language is enabled, each dataset's complete source instruction library is
copied byte for byte as `datasetN_instruction_library.json`. Key order, indentation,
Unicode representation and line endings are preserved; the file is not rewritten
through JSON serialization. Task IDs are not renumbered and unused tasks are
retained. Even a single dataset uses
`dataset0_instruction_library.json`. With language disabled, no library is
written and both instruction fields in the manifest are null.

All trainers use the common training-start snapshot hook. Membership comes from
already-loaded episode lists without rereading source splits. Before copying a
library's original bytes, the hook checks that its JSON contents still match the
libraries loaded by both training and validation datasets. A changed or missing
source library is an error rather than a reason to serialize the in-memory dictionary.
Already-finished runs are not resnapshotted. Historical log directories are not
automatically cleaned or migrated.

Evaluation resolves a single library through this manifest. Runs containing
multiple instruction libraries require an explicit `--instruction` to avoid
guessing which dataset's task IDs apply.

This snapshot records membership and language sources, not frame samples,
sampler probabilities, or dataset contents. Resume still constructs datasets
from the configured source split files; it does not automatically restore
membership from this snapshot.

Task selections are per source (`null` means all). Actual members are saved after
whole-episode filtering, independently of language mode. Normalization mode is
saved even when language is disabled. The adjacent run's required
`norm_stats_selection.json` records the exact selection/statistics identity and
is checked before statistics or checkpoints are reused. See
[training_data_selection.md](training_data_selection.md).
