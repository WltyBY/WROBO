# 裁剪已有 wrobo 数据集的首尾静态帧

入口：`wrobo/tools/trim_wrobo_dataset.py`。输入目录应包含 `episodes/*.hdf5`，每条轨迹有 `action_abs[T,D]` 和根属性 `seq_len`。

在仓库根目录运行，先预览（不写文件）：

```bash
python -m wrobo.tools.trim_wrobo_dataset \
  --src Dataset/SO101/blue_cube_pick_place_blue_white_paper_tray \
  --dry-run
```

确认后输出到新目录：

```bash
python -m wrobo.tools.trim_wrobo_dataset \
  --src Dataset/SO101/blue_cube_pick_place_blue_white_paper_tray \
  --dst Dataset/SO101/blue_cube_pick_place_blue_white_paper_tray_trimmed
```

也支持直接运行 `python wrobo/tools/trim_wrobo_dataset.py ...`。

## 裁剪规则

裁剪算法和命令行入口统一位于 `wrobo/tools/trim_wrobo_dataset.py`。`convert_Lerobot2wrobo.py` 也从 `wrobo.tools.trim_wrobo_dataset` 导入并复用这些函数：按相邻 `action_abs` 的 L2 变化量判断运动，只裁剪首尾，不移除轨迹内部的静止阶段。

- `--trim-threshold auto`：默认使用整个数据集非零平滑变化量的第 5 百分位估计阈值；也可以指定数值，例如 `--trim-threshold 0.01`。数值含义取决于动作单位与维度。
- `--percentile 5`：自动阈值的百分位。
- `--trim-window-size 3`：变化量平滑窗口。
- `--trim-min-frames 5`：裁剪后的最少保留帧数；原本更短的轨迹保持不变。
- 完全静止、没有检测到运动的轨迹保留原样，不删除。

自动阈值不保证适合所有任务，建议先预览，并检查实际视频与动作后决定是否调整。

## 数据与元信息

- 输入数据不修改，输出目录必须不存在，且不能与输入目录互相嵌套。保留原轨迹文件名。
- 动作、观测图像、关节状态、逐帧指标按同一区间裁剪，更新 `seq_len`，保留其他属性。
- PNG/JPEG 直接复制保留帧的编码字节，不重新编码；raw/gzip 图像按块处理。`--block-frames 16` 控制每次处理的原始帧数。
- 默认将首维等于原 `seq_len` 的数据集视为逐帧数据；`observations/`、`metrics/` 等时序字段长度不匹配会报错。非时序元数据可用 `--static-keys calibration,observations/intrinsics` 指定数据集或分组路径，避免误裁剪。
- 普通文本 `instruction` 原样保留；结构化 JSON 中逐帧指令与保留区间取交集、平移帧号，轨迹级指令保持不变。如果裁剪会丢失所有仅有的逐帧指令，提前报错。
- 原样复制已有 `dataset_split.json`、`instruction_library.json`，不生成或修改数据集划分。其他旁路文件和旧归一化统计缓存不复制；训练时应重新计算统计量。
- 输出 `trim_report.json` 记录各轨迹保留区间（start 包含、end 不包含）和裁剪统计。
- 不支持 HDF5 外部链接、软链接、硬链接别名、虚拟数据集等特殊存储形式，遇到这些情况提前报错。
- 中途失败或 Ctrl+C 会保留已完成的输出供检查，原数据不受影响。重新运行时请选择新的输出目录。

## 语言标注脚本位置

`add_hdf5_metadata.py` 位于 `wrobo/tools/`，语言标注和其他 HDF5 属性统一使用 `--attr KEY=VALUE`。用法见 [添加或修改 HDF5 属性](edit_hdf5_attrs.md)：

```bash
python -m wrobo.tools.add_hdf5_metadata Dataset/my_dataset \
  --attr 'instruction={"episode":1}' --dry-run
```
