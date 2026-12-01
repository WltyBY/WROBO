# Training Base Classes

The trainer is split into a shared training lifecycle and the implemented
`torch.distributed` (DDP) backend:

- [`ABCTrainer`](/wrobo/training/trainer/abc_trainer.py) — **engine-agnostic**. Owns the
  full training lifecycle (epoch loop, hooks, checkpoint orchestration, logging, split /
  norm-stats bootstrap, seeding, AMP, gradient accumulation and optimizer updates) and
  the abstract method contract. Every place that
  would touch a distributed backend instead calls a **backend primitive**.
- [`DDPABCTrainer`](/wrobo/training/trainer/ddp_abc_trainer.py) — the `torch.distributed`
  (DDP) backend. Implements the primitives with `dist.*` / `DistributedDataParallel`.
Other future backends must adapt their gradient-reduction and optimizer/AMP semantics
to the shared update loop. Implementing the current primitives alone does not establish
DeepSpeed or other engine support.

Method trainers (e.g. [`ACTTrainer`](/wrobo/methods/ACT/ACTTrainer.py)) subclass a backend
(`class ACTTrainer(DDPABCTrainer)`) and inherit its constructor, model initialization,
dataset/dataloader factories, input binding, validation and optimizer-update loop.
Method hooks supply architecture, preprocessing, losses and optional artifacts/adapters.

> **Compatibility.** [`wrobo/training/trainer/ABCTrainer.py`](/wrobo/training/trainer/ABCTrainer.py) is now
> a thin shim re-exporting both classes, so `from wrobo.training.trainer.ABCTrainer import
> DDPABCTrainer` keeps working unchanged.

## Backend primitives

`ABCTrainer` delegates every distributed touch-point to these abstract methods, which the
DDP backend implements (and which degrade to single-process no-ops when not launched under
`torchrun`):

| Primitive | Role |
| --- | --- |
| `setup_distributed()` | Detect/init the backend; set `is_ddp` / `rank` / `world_size`; return device. |
| `barrier()` | Cross-process sync (used by `sync_processes`). |
| `wrap_network(net)` | DDP / SyncBatchNorm wrapping. |
| `unwrap_network(net)` | Strip DDP/compile wrappers for state_dict save/load. |
| `reduce_scalar(sum, count)` | All-reduce a loss `(sum, count)` to a global mean. |
| `sum_across_processes(tensor)` | Sum accumulation counts and loss contributions over all ranks. |
| `gradient_sync_context(sync)` | Use DDP `no_sync` for non-final micro-batches, including their forward passes. |
| `broadcast_checkpoint(load_fn)` | Rank-0 load + broadcast on resume. |
| `set_sampler_epoch(epoch)` | `DistributedSampler.set_epoch` for shuffling. |
| `seed_offset()` / `worker_seed_offset(wid)` | Per-rank / per-worker seed offsets. |
| `teardown_distributed()` | Destroy the process group at the end. |

## What the engine-agnostic base provides

- **Device & distribution.** `get_device()` calls `setup_distributed()`; the DDP backend
  detects DDP purely from `torchrun` (`WORLD_SIZE > 1`), sets the local-rank device, and
  initializes the process group. `--gpu` controls `CUDA_VISIBLE_DEVICES` (`all` / `-1` for
  CPU / explicit ids). Rank-aware helpers (`is_main_process`, `rank`, `world_size`) gate
  all logging and file writes to rank 0.
- **Run directory.** A per-run folder is created under
  `log_dir/method_name/<task-general>/<hyperparams>/fold_<fold>/`. The config file, this
  complete Trainer inheritance chain and loss contract are copied into
  `Config_and_Trainer/`; after loaders are built, a
  snapshot records the actual filtered train/val members. The run name includes
  batch size (`BS`), gradient accumulation count (`GA`), epochs, seed
  and sampling settings, in that order. `GA` immediately follows `BS`.
  Dataset selection remains in the statistics manifest and
  snapshot; use distinct `method_name` values for different experiments.
- **Dataset split.** `check_dataset_split()` creates `dataset_dir/dataset_split.json` on
  first use (5-fold by default, verified non-overlapping) if it does not exist.
- **Task selection.** `--task_ids` supplies one selection per source (`all`, `0`,
  or `0,2`). Dataset and statistics use the same complete-episode filtering rule,
  independently of language modes. See [training_data_selection.md](training_data_selection.md).
- **Norm stats.** `check_norm_stats()` computes `norm_stats.json` from the *training*
  cases of the selected fold after task filtering and writes it into the **run directory**.
  All methods share the numerical mean/std/q01/q99 collector; PI05 selects quantile
  normalization at consumption. Required `norm_stats_selection.json` validates the
  source/task/member identity before cached statistics or checkpoints are reused.
  Dataset counts and merged/separate mode are logged before collection; rank zero
  displays episode progress by source, computation stages and elapsed time.
  Cached-statistics reuse is logged explicitly instead of starting collection again.
- **AMP and updates.** BF16 when supported (no grad scaler); otherwise FP16 with a
  `GradScaler`. The base owns gradient clearing, backward, accumulation, clipping and
  optimizer/scaler updates; CPU training stays float32 without autocast. Method
  trainers compute loss terms inside `autocast_context()`.
- **Data loading.** Shared factories forward source-bound `task_ids`, instruction
  modes, timestep sampling, normalization mode and the method's text transform to
  both splits. `--num_workers 0` runs loading in the main process without persistent
  workers or prefetching. Under DDP the global micro-batch is divided by world size.
- **Input binding.** Configuration must select exactly one `observations/proprio_*`
  field and one `action_*` field. `prepare_inputs()` returns images, camera names,
  the selected state/actions, padding mask and optional instruction. Tensor inputs
  move to the device; raw instruction strings remain strings for PI05 prompts.
- **Validation.** The shared `validation_step()` calls the same loss hook inside
  inference mode and reports each original component plus its weighted total.
  `masked_action_loss()` excludes padded action elements in both training and validation.
- **Checkpointing.** `checkpoint_latest.pth` (periodic), `checkpoint_best.pth` (best EMA
  val loss), `checkpoint_final.pth` (end of training). Checkpoints store model + optimizer
  + scheduler + grad-scaler + logger state + epoch + best-EMA, and unwrap DDP/compile
  wrappers before saving. Full training checkpoints also record the batch size, world
  size and accumulation count. Resume validates those values before restoring training
  state; changing them requires starting a new run.
- **Resume.** `--c` (or `--continue_train`) loads `checkpoint_latest.pth` and ignores the
  command-line `--pretrained_weight`. Use `--pretrained_weight FILE` to initialize a new
  fine-tuning run. If `checkpoint_final.pth` already exists, training is skipped.

## Method contract and hooks

| Method | Responsibility |
| --- | --- |
| `get_custom_training_args(args)` | Read method-specific CLI args. |
| `get_policy(policy_config)` | Construct the network module. |
| `get_optimizers()` | Return `(optimizer, lr_scheduler)`. |
| `get_training_img_transforms()` / `get_validation_img_transforms()` | Per-frame image transforms (`[C, H, W]`). |
| `compute_training_loss(batch)` | Forward and return differentiable `LossTerm` components; no backward or optimizer calls. |

The constructor is inherited; do not copy it into a new Trainer. Optional hooks are:

| Hook | Default and purpose |
| --- | --- |
| `get_hyperparameters_name()` | `"default"`; select the method's run-directory segment. |
| `setup_method()` | Lightweight setup after statistics load, such as a tokenizer. |
| `_validate_norm_stats()` | Optional method-specific width checks after common statistics validation. |
| `build_training_policy()` | `get_policy()` plus configured checkpoint weights; override for artifacts or LoRA and return an unwrapped policy. |
| `initialize_loss()` | Initialize any unreduced criteria needed by the loss hook. |
| `get_text_transform()` | `None`; language methods provide tokenization or PI05's raw-string transform. |
| `_action_chunk_size()` | Top-level `Policy.action_chunk_size`; wVLA reads its nested expert configuration. |

`initialize()` is concrete and runs once: seed/check configuration, derive camera names,
build the policy, place/log/wrap it, optionally compile, create optimizer/scheduler,
then initialize loss functions. The base also provides datasets/loaders and validation;
the DDP backend provides the infinite distributed or local sampler.

Training compilation is disabled by default. Pass `--compile` to enable
compilation through the shared Trainer for every method, including PI0 and PI05;
model constructors do not compile themselves. The Trainer first calls
`torch.set_float32_matmul_precision("high")`, then `torch.compile` with
`options={"inplace_buffers": False}`. `high` is a process-wide setting that allows
TF32 or other supported reduced internal precision for FP32 matrix multiplication;
it does not change parameter storage dtypes or disable AMP. The Inductor option
disables in-place buffer optimization for each compiled network without changing
global compiler configuration. Deployment compilation remains independently
controlled by the explicit `ModelOptions.compile` setting; it is not inferred
from the training argument.

The failure was reproduced with SmolVLA AP LoRA rank 32, batch 32, BF16, PyTorch
2.11.0+cu130 and an RTX 3090: a finite first-batch loss was followed by extremely
large compiled gradients and an overflowing norm. Disabling in-place buffers
removed the failure in the fixed-batch comparison while preserving the compiled
forward loss. The protection is shared rather than restricted to that method.
Compilation remains enabled, and AMP, learning rate, batch size, rank and gradient
clipping are unchanged. Avoiding these buffer aliases can require more activation
memory; memory and throughput costs need measurement for the actual configuration.
The shared finite-value checks remain active before optimizer updates.

Method loss hooks leave `autocast_context()` before the shared backward pass.
Compiled training therefore traces backward with
`torch._functorch.config.backward_pass_autocast="off"`, applied locally around
the lazy compiled forward/backward and restored afterwards. This matches
[PyTorch's compiled-autograd guidance](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/torch.compiler_backward.html).
It does not disable BF16/FP16 autocast during the forward pass.

## Training lifecycle

`run_training()` is the entry point. It runs a fixed number of **update groups per
epoch** (`tr_iterations_per_epoch`) and validation batches (`val_iterations_per_epoch`)
rather than a full pass over the dataset, pulling batches from an infinite sampler.
Each update group consumes `gradient_accumulation_steps` micro-batches and counts
as one training step. On FP16 gradient overflow, GradScaler skips the parameter
update and lowers the scale. That group still counts toward training progress.

```
run_training
├── train_start            # initialize(), build dataloaders, skip if final ckpt exists
├── for epoch in [current, num_epoch):
│   ├── epoch_start         # DDP sampler.set_epoch, log timestamps
│   ├── train_epoch_start   # iter(train loader), network.train(), set or preview LR
│   ├── tr_iterations_per_epoch × train_step(first_batch)
│   │   └── K × compute_training_loss + backward, then clip + optimizer/scaler update
│   ├── train_epoch_end     # collate + DDP all-reduce loss, log Train/*
│   ├── validation_epoch_start / × validation_step / validation_epoch_end
│   └── epoch_end           # log losses, periodic + best-EMA checkpointing
└── train_end              # save final ckpt, shut down workers, close logger
```

Hooks like `epoch_start` / `epoch_end` / `*_epoch_start` / `*_epoch_end` are concrete and
can be overridden if a method needs extra per-epoch behavior. Loss values are averaged
across ranks via `all_reduce` (sum of per-rank sums / sum of counts) before logging.

The **best** checkpoint tracks an EMA of validation loss (`ema_decay`, default `0.9`), so
a single noisy epoch does not overwrite the best model.

`--lr_scheduler_interval epoch` (the default) selects the learning rate at the
start of each epoch. For example, with `--warmup_epoch 4` and `base_lr=1e-4`,
the first five epochs use `1e-7`, `2.5e-5`, `5e-5`, `7.5e-5`, and `1e-4`.
`--lr_scheduler_interval step` advances the same curve after each training
step, including a group where GradScaler skips the parameter update. The first
group uses scheduler index zero. The schedule length is
`num_epoch * tr_iterations_per_epoch`, and the warmup length is
`warmup_epoch * tr_iterations_per_epoch`.

TensorBoard records `LR/<group>` on the selected axis. In both modes, `Train/*`
and `Val/*` contain epoch averages. `Train_step/*` records the loss from every
training group, including the finite forward loss of a group with a gradient
overflow. `Val_step/*` records one point per validation batch. Both series start
at zero and continue across epochs. Validation runs once per epoch.
The text log shows each parameter group's LR at the start of each epoch.
In step mode it shows the LRs for the first and last training groups of that epoch.

Step-mode runs have `__LR_INTERVAL_step` in the run directory name. Full
checkpoints store the chosen interval, scheduler state, completed training
group count (`training_steps`) and validation batch count (`validation_batches`).
The scheduler uses `last_step` for its position in
both modes. Full resume requires these fields and the same interval.
Weights-only initialization starts a new schedule.

## Gradient accumulation

The shared running argument `--gradient_accumulation_steps K` accepts a positive integer
and defaults to `1`. ACT, wVLA, SmolVLA, PI0 and PI05 use the same base implementation.
`--batch_size B` remains the global batch size for one forward/backward pass:

```text
per-rank micro-batch = B / world_size
samples per update group = B * K
```

For example, on one GPU `--batch_size 2 --gradient_accumulation_steps 16` gives an
effective batch of 32. Do not multiply by the GPU count again. `B` must be divisible
by `world_size`. At 250 update groups per epoch, 120 epochs still mean 30,000 update
groups, now consuming `30,000 * K` micro-batches. Validation evaluates each
batch independently. The scheduler counts epochs or training groups according
to `--lr_scheduler_interval`.

`train_step(first_batch)` is provided by `ABCTrainer`: it obtains the remaining `K-1`
batches from `self.train_iter`, calculates the group's normalization counts, clears
gradients, and runs each micro-batch through `compute_training_loss`. The hook returns
a dictionary of `LossTerm(value, normalization="valid_steps", weight=1.0)` objects
from `wrobo.training.trainer.loss`:

- `value` is a differentiable scalar mean, not a detached logging value.
- `normalization="valid_steps"` weights the term by non-padded action timesteps.
- `normalization="samples"` weights the term by batch samples.
- `weight` is the coefficient in the final training objective.

PI0, PI05, SmolVLA and wVLA each return one masked action-loss term. ACT returns
`L1_loss` normalized by valid steps and `KL_loss` normalized by samples, with
`weight=w_KL` for the KL term. Counts are combined over the entire accumulation
group and all ranks. This preserves the large-batch objective when micro-batches
have different padding, instead of averaging independently normalized losses.
Logged component values retain their original scale; the logged total includes each
component's coefficient.

This matches loss weighting for the combined batch. BatchNorm still uses each
micro-batch's statistics, and stochastic layers can draw different random numbers;
accumulation does not guarantee numerically identical training to one large forward pass.

In DDP, the first `K-1` forward/backward passes run inside `no_sync`; the last pass
synchronizes the accumulated gradients. Gradient unscaling (FP16), clipping,
`optimizer.step`/`GradScaler.step` and scaler updates happen only after the group
has finished. Checkpoints are saved at epoch boundaries after complete groups,
so partially accumulated gradients do not need serialization.

Non-finite loss components or combined losses stop training before backward.
Without a GradScaler (BF16/FP32), the total gradient norm is checked before
clipping or updating parameters. Failures report up to five affected gradient
parameter names; if all elements are finite but the norm overflows, the message
distinguishes that case. These checks are synchronized across ranks, so one
rank's bad values stop all ranks at the same stage. The normal path computes
the norm once and does not inspect every parameter individually on the CPU.
FP16 GradScaler overflow handling keeps its normal skipped-update and reduced-scale
behavior. Validation losses, epoch aggregates and best/EMA metrics must also be
finite before they are logged or saved as a best checkpoint. NaN values are not
replaced or silently discarded.

The CPU batches for a group are collected before its first backward pass to determine
the normalization counts. Only one micro-batch and its computation graph are processed
on the GPU at a time; CPU batch storage grows with `K`. Accumulation reduces the
activation memory needed for a given effective batch, but does not remove model,
gradient or optimizer-state memory. If a micro-batch of one does not fit, increasing
`K` will not solve that problem. Gradient checkpointing and LoRA remain separate
controls.

The run name places `GA` immediately after `BS` (for example, `__BS_1__GA_32__EPOCH_120`).
The training text log records world size, global and per-rank micro-batch sizes,
gradient accumulation steps, and effective global batch size. Full checkpoints
store the batch configuration and validate it on resume. A weights-only checkpoint
initializes a new run.

## Determinism and seeding

- The default base random seed is `319` for training, dataset splitting, statistics
  sampling and word-embedding initialization. LIBERO evaluation and dataset replay
  also use `319` by default. Entries that expose `--seed` still accept an explicit
  override.
- `--no_deterministic` maps to `self.deterministic`. When set, `cudnn.deterministic=True`
  and `benchmark=False`; otherwise `benchmark=True` for speed.
- Each training process starts with `seed + rank`. Retrainable checkpoints store the
  Python, NumPy, PyTorch CPU and training-device CUDA generator states for every rank.
  `--continue_train` restores them at the next epoch boundary, after loader setup.
- The shared episodic loaders derive each worker's augmentation seed from the run seed,
  rank, train/validation split, epoch and worker ID. With the same seed and effective
  worker count, restarting workers reproduces the next epoch's samples and augmentations.
- For a custom DDP training loop, call `save_checkpoint` on every rank when saving a
  training checkpoint so the trainer can gather every random stream. Rank zero writes the file.

## Logging

A `TensorBoardLogger` (rank 0 only) records per-epoch train/val losses, per-group learning
rates, epoch timing, and the val-loss EMA. The logger state is saved into the checkpoint
so resuming continues the same curves. A human-readable `Train_Log_*.txt` mirrors the key
messages via `print_to_log_file`.

SmolVLA startup also reports total, trainable and frozen parameter counts separately
for Vision, Language, Action and Projection. Each parameter, including a LoRA adapter,
is counted once in its owning part; the final action-related language input norm and
K/V belong to Language.

For SmolVLA Language LoRA, earlier active language layers adapt Q/V and the last
layer consumed by the Action Expert adapts K/V. Standard LoRA trains only the
selected low-rank matrix adapters; all base parameters, including norms, remain
frozen. The final action-related input norm is still counted in Language but is
not trained in LoRA mode. AP LoRA does not add Language adapters.
