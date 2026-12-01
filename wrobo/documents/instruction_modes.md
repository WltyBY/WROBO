# Language annotation and training modes

Enable language with `instruction` in Config's `Training_settings.data_keys`.
Otherwise the dataset ignores instruction modes and does not load language
annotations, instruction providers, or a tokenizer. Explicit `--task_ids` filtering
can still read the instruction library as a complete-episode membership index.

Pass one mode per dataset in running args, in the same order:

```bash
--dataset_dir dataset_a dataset_b \
--instruction_mode episode_only episode_plus_frame
```

If omitted, every dataset uses `episode_only`. An explicit list must match the
number of datasets; a single supplied mode is not broadcast. Config does not
provide an instruction mode. Train and validation use the same mode list.

## Task selection is independent

`--task_ids` selects complete trajectories before sampling. `--instruction_mode`
selects which language annotation to render at the sampled timestep. One does not
infer or change the other. For example:

```bash
--dataset_dir dataset_a dataset_b \
--task_ids 0,2 all \
--instruction_mode episode_only frame_with_episode_fallback
```

Dataset A uses whole tasks 0 and 2. Dataset B uses all trajectories, including a
mixture of episode-only and frame annotations; its language mode reads the frame
instruction when covered and otherwise the episode instruction. A sample with
neither required annotation still raises an error. The split remains a list of
complete episode IDs; frame task IDs do not create separate folds or crops.
See [training_data_selection.md](training_data_selection.md).

## Stored annotations

HDF5 `attrs["instruction"]` is a JSON string containing independent annotations:

```json
{
  "episode": {"task_id": 0, "params": {"object": "blue cube"}},
  "frames": [
    {"start": 0, "end": 40, "task_id": 1},
    {"start": 41, "end": 100, "task_id": 2}
  ]
}
```

References resolve against the dataset's `instruction_library.json`. Both
episode and frame tasks can use templates with `params`. Bounds are inclusive;
frame ranges may have gaps but cannot overlap. Either annotation level may be
omitted. The JSON must contain at least one annotation.

Only the episode/frames JSON format is supported. Old scope-string annotations
are rejected and must be rewritten before language-enabled training. Existing
data is not automatically migrated. For example:

```bash
PYTHONPATH=. python3 wrobo/tools/add_hdf5_metadata.py \
  DATASET_DIR \
  --attr 'instruction={"episode":0,"frames":[{"start":0,"end":40,"task_id":1}]}' \
  --dry-run
```

Use `--attr KEY=VALUE` for every attribute, including `instruction`.
See [the HDF5 attribute guide](edit_hdf5_attrs.md) for other attribute types,
single-file updates, and selecting groups or datasets.

## Dataset outputs

| Mode | Selected text |
| --- | --- |
| `episode_only` | Episode task |
| `frame_only` | Task covering the sampled frame |
| `episode_plus_frame` | Both tasks independently |
| `frame_with_episode_fallback` | Frame task when covered, otherwise episode task |

Missing required annotations raise an error. `episode_plus_frame` requires both
levels at the sampled frame. Validation template choices are deterministic.

Language-enabled samples always have the following keys so mixed modes can be
batched without dropping fields:

- `instruction_episode`, `instruction_frame`: selected text processed separately by the method's `text_transform`.
- `instruction_episode_valid`, `instruction_frame_valid`: boolean scalar tensors.
  An unused channel contains the transformed empty text and has a false flag.
- `instruction`: model input processed by `text_transform`, joining episode and
  frame with one space when both are selected.

The same `text_transform` processes all three text fields. Token-based methods
use fixed-length padding so `BaseCollater` can stack tensors. PI05 preserves raw
strings here; `BaseCollater` keeps them as lists, and the policy tokenizes after
combining each instruction with its normalized state. In fallback mode only the
selected source's validity flag is true. Disabling language omits all these fields.

Training writes dataset/mode mapping, `data_keys`, `task_ids` and normalization
mode to `instruction_config.json` in the run directory. Full checkpoints also
carry the language `instruction_config`; weights-only files remain bare state
dictionaries. The required `norm_stats_selection.json` records and checks the
actual data membership and statistics settings for the run.
The fold's resolved train/val membership is recorded in
`Config_and_Trainer/dataset_split.json`, with separate
`datasetN_instruction_library.json` files for language-enabled datasets, copied
byte for byte from the source libraries to preserve their ordering and formatting.
See [training_dataset_snapshot.md](training_dataset_snapshot.md).
Resume arguments still determine the active modes; checkpoint metadata does
not automatically override them.
