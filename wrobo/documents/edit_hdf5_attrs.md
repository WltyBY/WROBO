# 添加、修改或删除 HDF5 属性

`wrobo/tools/add_hdf5_metadata.py` 通过统一的 `--attr KEY=VALUE` 参数添加或修改 HDF5 属性，语言标注也使用同一写法。在仓库根目录运行：

```bash
python -m wrobo.tools.add_hdf5_metadata Dataset/my_dataset \
  --attr 'task_name=pick and place' \
  --attr 'fps=30' \
  --attr 'success=true' \
  --dry-run
```

去掉 `--dry-run` 后原地写入。已有同名属性会替换，包括类型和形状；其他属性与数据集内容保持不变。一次可以重复传入多个 `--attr KEY=VALUE`，也可以通过 `--remove-attr KEY` 删除属性；不存在的属性会跳过。至少提供一个 `--attr` 或 `--remove-attr`。

## 选择文件与对象

第一个参数可以是单个 `.h5` / `.hdf5` 文件、包含 `episodes/` 的数据集根目录，或直接包含 HDF5 文件的目录。目录默认处理其中所有轨迹，可以按文件名末尾的轨迹编号筛选：

```bash
python -m wrobo.tools.add_hdf5_metadata Dataset/my_dataset \
  --episodes 0,1,2 \
  --attr 'split=train'
```

例如 `--episodes 0,1` 选择 `episode_0.hdf5` 和 `episode_1.hdf5`。该选项用于目录输入。

默认修改文件根节点的 `attrs`。通过 `--object` 修改已有 group 或 dataset 的属性，例如给关节观测添加单位：

```bash
python -m wrobo.tools.add_hdf5_metadata Dataset/my_dataset/episodes/episode_0.hdf5 \
  --object /observations/qpos \
  --attr 'units=degrees' \
  --attr 'joint_names=["shoulder_pan","shoulder_lift","elbow_flex"]'
```

`--object` 指向的对象必须已经存在；脚本不会创建 group 或 dataset。

## 属性值类型

值优先按 JSON 解析，不能解析为 JSON 时按普通文本保存：

| 写法 | 保存类型 |
| --- | --- |
| `--attr 'fps=30'` | 整数 |
| `--attr 'scale=0.5'` | 浮点数 |
| `--attr 'success=true'` | 布尔值 |
| `--attr 'task_name=pick and place'` | 字符串 |
| `--attr 'code="123"'` | 字符串 `123` |
| `--attr 'bounds=[-1,1]'` | 数值数组 |
| `--attr 'joint_names=["joint_1","joint_2"]'` | UTF-8 字符串数组 |
| `--attr 'settings={"fps":30,"units":"degrees"}'` | JSON 字符串 |

JSON 对象保存为文本，可通过 `json.loads()` 读取。`null` 不能保存为属性值。赋值只在第一个 `=` 处分割，因此 `--attr 'description=a=b'` 会保存文本 `a=b`。以上示例使用 Bash 单引号，避免 shell 改写 JSON。

脚本会先校验所有属性值、所选文件和目标对象，再开始写入；`--dry-run` 只读取并展示各属性的旧值、新值及待删除属性。新增或替换的属性名不能以单引号或双引号开头、结尾，以便及时发现命令行引号写法错误。

## macOS、Ubuntu 与 Windows CMD 的引号

macOS 的 Bash / Zsh 和 Ubuntu 的 Bash 可以用单引号包住整个参数，JSON 内保留双引号：

```bash
python -m wrobo.tools.add_hdf5_metadata Dataset/my_dataset/episodes/episode_0.hdf5 \
  --attr 'instruction={"episode":{"task_id":0,"params":{"object":"yellow cube"}}}' \
  --attr 'success=true' \
  --dry-run
```

Windows `cmd.exe` 必须用双引号包住参数，并将 JSON 内的双引号写为 `\"`：

```cmd
python -m wrobo.tools.add_hdf5_metadata Dataset/my_dataset/episodes/episode_0.hdf5 --attr "instruction={\"episode\":{\"task_id\":0,\"params\":{\"object\":\"yellow cube\"}}}" --attr "success=true" --dry-run
```

这条单行双引号命令也适用于 macOS 的 Bash / Zsh 和 Ubuntu 的 Bash。多行命令的续行符不同：CMD 使用 `^`，Bash / Zsh 使用 `\`；以上 CMD 示例不代表 PowerShell 的写法。

CMD 不会把单引号当作参数的边界。照搬 Bash 示例会把 `'instruction`、`'success` 写成带单引号的属性名，还可能丢失 JSON 中的双引号。新版会在写入前拒绝这种属性名，遥操作也会在连接硬件前拒绝；它无法恢复 shell 已经丢掉的 JSON 引号。旧文件中的 `success=true` 可能只是保存器的默认值，不能说明错误的 `'success` 参数被正确解析。

## 修复已有的引号错误

先确认轨迹实际对应的任务及成功标注。下面示例仅针对确认属于 `yellow cube`、成功标注为 `true` 的单个文件，补写正确属性并删除错误属性名：

```bash
python -m wrobo.tools.add_hdf5_metadata Dataset/my_dataset/episodes/episode_0.hdf5 \
  --attr 'instruction={"episode":{"task_id":0,"params":{"object":"yellow cube"}}}' \
  --attr 'success=true' \
  --remove-attr "'instruction" \
  --remove-attr "'success" \
  --dry-run
```

同一操作在 Windows CMD 中使用：

```cmd
python -m wrobo.tools.add_hdf5_metadata Dataset/my_dataset/episodes/episode_0.hdf5 --attr "instruction={\"episode\":{\"task_id\":0,\"params\":{\"object\":\"yellow cube\"}}}" --attr "success=true" --remove-attr "'instruction" --remove-attr "'success" --dry-run
```

确认预览结果后，去掉 `--dry-run` 才会写入。将文件路径改成数据集根目录或 `episodes/` 目录会处理该目录中的所有轨迹；只有这些轨迹使用相同标注时才应这样做，也可以通过 `--episodes` 缩小范围。删除引号错误的属性名不会自动恢复语言标注，必须同时提供正确的 `instruction`。

## 批量修复已采集数据

针对本次 Windows CMD 引号错误，可直接使用 `repair_hdf5_metadata`，无需逐个填写 `--attr`。先只读预览：

```bash
python -m wrobo.tools.repair_hdf5_metadata Dataset/SO101_pre --dry-run
```

确认预览后，去掉 `--dry-run` 直接修改原文件，不创建备份：

```bash
python -m wrobo.tools.repair_hdf5_metadata Dataset/SO101_pre
```

以上单行命令适用于 macOS、Ubuntu 和 Windows CMD。目标也可以是单个 HDF5 文件、包含 `episodes/` 的数据集目录，或 `episodes/` 目录；传入 `Dataset/SO101_pre` 会查找其中嵌套的 `episodes/`。

脚本从带引号的错误属性原值恢复任务编号、`object` 和成功标注，不根据目录名推断；已正确保存的蓝色方块轨迹会跳过。例如黄色方块的结果为：

```text
instruction = {"episode":{"task_id":0,"params":{"object":"yellow cube"}},"frames":[]}
success = true  （HDF5 布尔值）
```

修复后删除错误属性名 `'instruction`、`'success`。脚本先检查全部目标文件；遇到不支持的错误格式，或恢复的指令与已有 `instruction` 冲突时，会在写入任何文件前报错。错误的 `'success` 原值用于恢复布尔标注，覆盖采集器可能自动写入的默认值。脚本仅修改相关属性，图像、动作及其他轨迹数据保持不变。

## 与语言标注一起使用

语言标注通过 `--attr 'instruction=JSON'` 写入，可以与其他属性一起修改：

```bash
python -m wrobo.tools.add_hdf5_metadata Dataset/my_dataset \
  --attr 'instruction={"episode":1}' \
  --attr 'task_name=pick and place' \
  --attr 'success=true'
```

整条轨迹和逐帧标注也可以同时写入：

```bash
python -m wrobo.tools.add_hdf5_metadata Dataset/my_dataset \
  --attr 'instruction={"episode":1,"frames":[{"start":0,"end":40,"task_id":2}]}' \
  --attr 'fps=30' \
  --dry-run
```

`instruction` 仍按原有语言标注格式校验和规范化，覆盖整个属性。`episode` 表示整条轨迹的任务，`frames` 表示逐帧标注，帧区间包含起止帧；任务编号和模板参数应对应数据集的 `instruction_library.json`。普通文本不能作为 `instruction`。训练时如何选择标注仍由训练参数 `--instruction_mode` 控制。

完整参数可通过 `python -m wrobo.tools.add_hdf5_metadata --help` 查看；也支持直接运行 `python wrobo/tools/add_hdf5_metadata.py ...`。
