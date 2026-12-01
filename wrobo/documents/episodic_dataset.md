# Training Dataloader (`EpisodicDataset`)

This document describes [`EpisodicDataset`](/wrobo/training/dataset/episodic_dataset.py),
the `torch.utils.data.Dataset` that reads the per-episode HDF5 files into training
samples, and the language-instruction layer built on top of it
([`instruction.py`](/wrobo/training/dataset/instruction.py)).

For the on-disk format this class consumes, see
[the dataset format guide](../dataset_format_convert/README.md); for how the data is produced,
see [`record_episodes.md`](/wrobo/documents/record_episodes.md).

## What a sample is

Each `__getitem__(idx)` picks one episode, samples a single timestep `t` within it, and
returns a dict containing, per requested key:

- **Observations** (`history_width` frames ending at `t`): images as
  `(history_width, C, H, W)` and proprio as `(history_width, D)`.
- **Actions** (`action_chunk_size` steps starting at `t`): `(action_chunk_size, D)`,
  plus an `is_pad` boolean mask.
- **Instruction** (optional): the trainer's `text_transform` output, usually token IDs;
  PI05 preserves raw strings and tokenizes later with the sampled state.

Sequences shorter than the window are zero-padded (actions) or edge-padded (observation
history repeats the first available frame); `is_pad` marks padded action steps.

## Constructor arguments

| Argument | Type | Description |
| --- | --- | --- |
| `dataset_dir` | str or list[str] | Dataset directory/directories containing `episodes/episode_*.hdf5`. |
| `split` | str | `"train"`, `"val"`, or `"test"`. |
| `fold` | str | Fold key (e.g. `"0"`), or `"all"` to merge train+val of fold `0`. |
| `data_keys` | list | Keys to return, e.g. `["observations/image_top", "observations/proprio_state", "action_abs", "instruction"]`. |
| `history_width` | int | Number of past frames per observation (including `t`). |
| `action_chunk_size` | int | Number of future action steps per sample. |
| `norm_stats` | dict | Genuine vector `mean/std/q01/q99`, image `mean/std`; merged or grouped by source. |
| `task_ids` | list or None | One complete-episode selection per source, e.g. `[[0, 2], None]`; None means all sources unfiltered. |
| `normalization_mode` | str | `standard` (default) uses mean/std; `quantile` uses q01/q99 center and half-width. Images always use standard channel stats. |
| `img_transforms` | callable | Optional per-frame image transform; if `None`, frames are `/255` then per-channel normalized with `norm_stats`. |
| `text_transform` | callable | Required when `"instruction"` is requested; normally a tokenizer, or PI05's raw-string adapter. |
| `biased_sample` | str or list[str] | Shared sampling mode, or one mode per dataset in `dataset_dir` order: `"uniform"` (default), `"early"`, `"late"`. A one-element list applies to all datasets. |
| `uniform_sample_prob` | float or list[float] | Probability of choosing uniform sampling instead of the selected `"early"`/`"late"` Beta distribution for each sample. Default `0.0`; one value applies to all datasets, or supply one per dataset in `dataset_dir` order. Each value must be finite and in `[0, 1]`. |

`data_keys` is the single switch that drives the whole sample: every key either resolves
to an HDF5 dataset (`observations/*`, `action_*`) or to the special `"instruction"` key.
Keys not listed are not read.

## Timestep sampling

A single timestep `t` is drawn per `__getitem__`:

- **Uniform** (`"uniform"`, default): `t ~ Uniform[0, episode_len)`.
- **Early** (`"early"`): `t = min(floor(u * episode_len), episode_len-1)`
  with `u ~ Beta(1, 2)`, biasing toward earlier timesteps.
- **Late** (`"late"`): the same mapping with `u ~ Beta(2, 1)`, biasing toward later timesteps.

For mixed datasets, each episode uses its source dataset's mode. For example,
`dataset_dir=["/data/a", "/data/b", "/data/c"]` with
`biased_sample=["uniform", "early", "late"]` configures each dataset independently.
A string such as `biased_sample="late"` or a one-element list such as `["late"]`
still applies the same mode to all datasets. Other list lengths and unknown modes
raise `ValueError` during initialization.

The shared training CLI accepts the same configuration:

```bash
--dataset_dir /data/a /data/b /data/c --biased_sample uniform early late
```

To randomize the choice of distribution on every `__getitem__`, set
`uniform_sample_prob`. With `biased_sample="early", uniform_sample_prob=0.5`,
each sample independently chooses uniform sampling with probability 50%, and
`Beta(1, 2)` sampling with probability 50%. This draws from a mixture; it does not
average two sampled timesteps. Use `biased_sample="late"` for the corresponding
uniform/`Beta(2, 1)` mixture.

```bash
# 50% uniform + 50% early sampling
--biased_sample early --uniform_sample_prob 0.5

# 50% uniform + 50% late sampling
--biased_sample late --uniform_sample_prob 0.5

# Configure the uniform probability separately for each dataset
--dataset_dir /data/a /data/b /data/c \
    --biased_sample uniform early late \
    --uniform_sample_prob 0 0.5 0.3
```

The default probability `0` preserves the original sampling behavior and random
number sequence. Probability `1` always chooses uniform sampling; the `"uniform"`
mode is uniform for every probability. Invalid values or list lengths fail during
initialization. The existing padding and `is_pad` behavior still apply to draws
near the start or end of an episode.

This controls the timestep drawn **within** an episode for all splits; episode
selection and the relative frequency of datasets are determined by the dataloader sampler.
The shared CLI forwards the same mixture settings to train and validation datasets.
For comparisons across sampling strategies, use a consistent validation sampling
configuration and compare rollout success rates. Direct `EpisodicDataset` callers
can set training and validation sampling separately.

## Return value

The returned dict has, for the example `data_keys` above:

| Key | Shape | Notes |
| --- | --- | --- |
| `proprio_state` | `(history_width, 14)` | normalized with `norm_stats["proprio_state"]` |
| `image_top`, `image_wrist`, etc. | `(history_width, C, H, W)` each | each requested camera keeps its own key |
| `action_abs` | `(action_chunk_size, 14)` | normalized with `norm_stats["action_abs"]` |
| `is_pad` | `(action_chunk_size,)` bool | `True` where the action chunk ran past episode end |
| `instruction` | Tensor or str | Token-based methods return `(text_max_len,)` LongTensor; PI05 returns raw text; only present when requested |

Dataset keeps separate camera keys after stripping `observations/`. `BaseCollater`
stacks each camera independently along the batch dimension. Each Trainer then
organizes camera tensors for its model; Dataset does not replace them with an
`image` list. Different cameras may have different resolutions.

## Normalization

Non-image observations and actions use `(x - mean) / std` in standard mode, or
`(x - center) / scale` in quantile mode, where `center=(q01+q99)/2` and
`scale=max((q99-q01)/2, 1e-8)`. Quantile mode does not clip. Images, when no `img_transforms` is given, are scaled to
`[0, 1]` and then per-channel normalized with the image key's `norm_stats` entry
(mirroring `ToTensor` + `Normalize`); when `img_transforms` is given, that transform is
applied per frame instead. Direct Dataset callers receive a warning for missing
statistics and the affected values remain unnormalized. The training bootstrap
rejects missing selected numerical channels and cached widths that do not match
the source data before building the loaders.

`norm_stats` is computed per training run and lives in the **log directory**, not the
dataset directory (see [`dataset_statistic.py`](/wrobo/utils/dataset_statistic.py)).

## Episode selection and file caching

- **Selection.** `episode_ids` come from `dataset_dir/dataset_split.json` keyed by
  `(fold, split)`, then are intersected with the selected complete-task episode
  mappings. `fold="all"` merges `train` + `val` of fold `0` in order without duplicates.
  This is independent of language modes and does not preload arrays or images. See
  [the dataset format guide](../dataset_format_convert/README.md) for the split-file shapes.
- **Image decoding.** Image datasets stored as per-frame byte strings (`png` / `jpeg`)
  are decoded on read via the codec; dense layouts (`raw` / `gzip`) are read directly.
  The branch is driven by `is_encoded(get_encoding(ds))`, never by comparing the tag to
  a single literal.
- **Caching.** Open HDF5 handles are kept in an LRU cache (up to `min(len, 64)` files,
  16 MiB chunk cache each) so repeated reads of the same episode avoid re-opening.

## Language-instruction layer

The instruction channel is **opt-in and non-intrusive**: it is active only when
`"instruction"` is in `data_keys`. When absent, `instruction_providers` is `None`;
Dataset does not parse episode/frame language or require a tokenizer. Explicit
`task_ids` filtering can still read `instruction_library.json` for complete-episode
membership, independently of language rendering.

When active, `EpisodicDataset` builds a `UnifiedInstructionProvider` via
`build_instruction_provider(dataset_dir)`. The provider returns raw text, and Dataset
applies the required model-specific `text_transform`. Token-based methods return
model-ready tensors; the trainer owns tokenizer choice, maximum length, vocabulary
and special IDs. PI05 instead returns raw strings, then adds normalized state and
tokenizes inside its policy after batching.

### Tokenizer special ids

Project-built vocabularies reserve `<pad>=0` and `<unk>=1`, but manually supplied
`vocab_file` ids are loaded as-is. The trainer resolves special ids in this order:

1. if a vocab is loaded and contains `pad_token` / `unk_token`, use those ids;
2. otherwise fall back to `pad_id` / `unk_id` from the Policy config;
3. otherwise use the project defaults `pad_id=0`, `unk_id=1`.

The same resolved `pad_id` is used for tokenizer right-padding, `nn.Embedding.padding_idx`,
and the packed-GRU length mask. In hash mode there is no unknown token; CRC32 buckets are
assigned over the full id range excluding `pad_id`.

### Provider abstraction

`build_instruction_provider(dataset_dir)` loads the required
`instruction_library.json`. `UnifiedInstructionProvider.get_channels(...)` then:

1. parses the JSON string in `attrs["instruction"]` into independent episode/frame annotations;
2. selects channels according to this dataset's `instruction_mode`;
3. resolves task references using the library and renders template parameters.

The whole-episode form is `{"episode":0}`. A combined example is
`{"episode":0,"frames":[{"start":0,"end":99,"task_id":1}]}`.
Only this JSON format is accepted. See [instruction_modes.md](instruction_modes.md)
for mode selection, separate tokenized channels, validity flags, and errors.

### Train vs. val/test selection

The dataset calls the provider with `pick_random = (self.split == "train")`:

- **Train**: one valid wording is chosen at random each `__getitem__` — a random
  template or a random sentence in the referenced task. This is language
  augmentation: the same trajectory can be described many ways across epochs.
- **Val / test**: the choice is stable per episode via a CRC32 hash of the episode id —
  reproducible across runs and epochs, while still varying wording across different
  episodes.

The provider interface keeps parsing/rendering separate from tokenization. New task
libraries can add task IDs and wording without changing `EpisodicDataset`.

See [training_data_selection.md](training_data_selection.md) for task mappings,
shared statistics and the required run cache records.
