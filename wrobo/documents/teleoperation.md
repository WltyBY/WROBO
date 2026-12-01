# 主从臂遥操作与 HDF5 采集

在项目根目录、安装了 LeRobot 的 `wrobo` conda 环境中运行。先按
[真机设置与校准](hardware_setup.md)分别完成主臂、从臂的配置导出和校准。
两份 YAML 分别包含 `teleop`、`robot` 段，并指向各自的校准目录。

wrobo 负责读取这些设置、组织采集流程和保存自己的 HDF5 格式。
设备创建、连接、关节读写、动作处理、运动限幅和相机读取使用环境中安装的 LeRobot。
项目里的 `lerobot/` 仅供参考，不需要加入 `PYTHONPATH`。

## 只运行遥操作

```bash
conda activate wrobo
python -m wrobo.real_envs.teleoperate \
  --robot.config RobotConfig/follower_right_desk.local.yaml \
  --teleop.config RobotConfig/leader_right_desk.local.yaml \
  --fps 30
```

连接后，主臂的关节目标持续发送给从臂。此模式不创建轨迹文件，也不要求方向键监听可用。
按 `Ctrl+C` 退出并释放设备。

运行时保留从臂 YAML 中的相机配置；设置和校准阶段清空临时相机配置的行为不影响这里。
校准文件由 LeRobot 根据 YAML 中的 `calibration_dir` 和设备 `id` 加载。
相对校准目录仍按各自 YAML 所在目录解析。

只遥操作并实时预览相机，不采集数据：

```bash
python -m wrobo.real_envs.teleoperate \
  --robot.config RobotConfig/follower_right_desk.local.yaml \
  --teleop.config RobotConfig/leader_right_desk.local.yaml \
  --fps 30 \
  --preview
```

`--preview` 将从臂配置中的全部相机画面合并在一个 OpenCV 窗口中，按最多两列排列。
每路画面使用相同的 640×480 显示区域；不同分辨率的图像按比例缩放，并用黑边补齐。
各画面的右上角显示相机名称、设备编号或路径、旋转角度、配置 FPS，以及缩放前的图像尺寸。
预览直接使用本次遥操作读取的观测图像，不额外连接或打开相机。
显示用的缩放和文字叠加不修改源图像；采集时保存的图像尺寸和内容仍来自相机配置。

预览需要本机桌面显示和带 GUI 的 `opencv-python`，安装方法见
[环境与设备配置](real_robot_deployment.md#环境与设备配置)。
按 `q`、Esc、Ctrl+C，或关闭预览窗口，都会结束整个遥操作并释放设备。
不添加 `--preview` 时沿用原有行为，不显示相机窗口。

连接时关闭自动校准，校准缺失或与设备不匹配会停止运行，不会在遥操作中进入校准流程。
主从设备的动作名称、位置单位必须匹配；例如 SO101 两份配置的 `use_degrees` 应一致。
单臂和双臂沿用 setup 支持的驱动映射，双臂的关节前缀和动作路由由 LeRobot 处理。

出现 `Calibration is missing or does not match the motors` 时，程序在开始遥操作前停止。
报错会列出未通过检查的从臂/主臂、`id`、串口，以及校准 JSON 的实际路径和
`missing` / `exists` 状态；SO101 还会显示运行时加载的校准条目数。
加载了文件但仍不匹配时，还会读回电机参数，列出每个不同字段的 `JSON=...` 与
`motor=...`，例如 `elbow_flex.range_max: JSON=4157, motor=4095`。
这里的数值只是格式示例，实际差值以终端输出为准；支持的寄存器还会显示扭矩、
参数锁定与反馈模式状态。诊断不修改校准 JSON 或电机参数。
`initialization.is_calibrated: true` 是上次校准的记录，不能替代本次对电机的检查。

先核对两份 YAML 的 `port` 是否分别连到正确的从臂和主臂，再确认文件存在：
从臂是 `calibration_dir/follower_right_desk.json`，主臂是
`calibration_dir/leader_right_desk.json`；这里的文件名必须与各自的 `id` 一致。
相对目录从 YAML 所在目录计算，例如 YAML 在 `RobotConfig/` 中时，
`calibration_dir: calibrations/robot/so101` 指向
`RobotConfig/calibrations/robot/so101/`，不要再重复加一层 `RobotConfig/`。

如果文件确实存在，SO101 的检查还要求 JSON 中的关节名称、量程上下限及
`homing_offset` 与电机寄存器一致。确认当前串口对应这份 JSON 的同一条臂后，
可用以下命令复用已有校准：

```cmd
python -m wrobo.real_envs.setup calibrate --config RobotConfig/follower_right_desk.local.yaml --allow-existing
python -m wrobo.real_envs.setup calibrate --config RobotConfig/leader_right_desk.local.yaml --allow-existing
```

驱动提示 `Press ENTER to use provided calibration file ...` 时，直接按 Enter 将已加载
的校准参数写回电机，不重新测量量程；输入 `c` 再回车才开始重新校准。
如果没有加载到校准文件，会直接进入新校准流程，应先检查目录和文件。
如果复用后仍不匹配，校准命令会报 `Calibration write-back verification failed` 并打印
上述逐关节差值，只有最终输出 `is_calibrated: true` 才表示通过匹配检查。
正常重启程序或断电通常不需要重新校准，当前机械臂姿态也不参与此校验。

## 同时采集数据

在同一个命令中添加 `--record` 和 `--dataset-dir`：

```bash
python -m wrobo.real_envs.teleoperate \
  --robot.config RobotConfig/follower_right_desk.local.yaml \
  --teleop.config RobotConfig/leader_right_desk.local.yaml \
  --fps 30 \
  --preview \
  --record \
  --dataset-dir Dataset/SO101_pre/stack_red_blue_yellow \
  --img-encoding jpeg \
  --attr 'instruction={"episode":{"task_id":0,"params":{"c0":"red","c1":"blue","c2":"yellow"}}}' \
  --attr 'success=true'
```


需要边采集边查看相机时，在同一命令中再添加 `--preview`。等待开始、正在记录、确认和
环境复位阶段都显示预览，方向键的采集控制保持不变。

上面的多行命令适用于 Bash。Windows `cmd.exe` 用 `^` 续行，并用双引号包住
`--attr` 的整个参数；JSON 内的双引号写成 `\"`。不要将 Bash 的单引号原样复制到 cmd：

```cmd
python -m wrobo.real_envs.teleoperate ^
  --robot.config RobotConfig/follower_right_desk.local.yaml ^
  --teleop.config RobotConfig/leader_right_desk.local.yaml ^
  --fps 30 --preview --record ^
  --dataset-dir Dataset/SO101/yellow_cube --img-encoding jpeg ^
  --attr "instruction={\"episode\":{\"task_id\":0,\"params\":{\"object\":\"yellow cube\"}}}" ^
  --attr "success=true"
```

双引号包住参数、内部 JSON 双引号写为 `\"` 的形式也适用于 macOS 的 Bash / Zsh 和
Ubuntu 的 Bash；CMD 的 `^` 续行符需要换成 `\`，或将命令写成一行。此处说明的是
`cmd.exe`，不要据此推断 PowerShell 的转义规则。

cmd 不会把单引号作为参数引号移除，可能把 `'instruction`、`'success` 当作属性名称，
并丢失 JSON 中的双引号。新版在连接硬件前拒绝这种属性名，无法恢复已经丢失的 JSON 引号。
旧文件中另一个正常命名的 `success=true` 可能来自保存器默认值，不能说明错误参数被正确解析。
已有文件可按[修改 HDF5 属性](edit_hdf5_attrs.md#修复已有的引号错误)先预览再修复。
转义规则见
[Microsoft 命令行参数说明](https://learn.microsoft.com/en-us/cpp/c-language/parsing-c-command-line-arguments)。

`--record` 使采集流程可用，不会在连接后立即记录。使用已有 `ArrowKeys` 的方向键控制：

| 当前阶段 | 按键 | 结果 |
| --- | --- | --- |
| 初始化结束、等待开始 | 右方向键 | 开始记录一条轨迹 |
| 正在记录 | 右方向键 | 结束记录，进入确认和环境复位阶段 |
| 确认和环境复位 | 右方向键 | 确认保存，回到等待开始 |
| 确认和环境复位 | 左方向键 | 丢弃本条轨迹，回到等待开始 |
| 任意阶段 | `Ctrl+C` | 退出并释放设备 |

等待、确认和复位阶段仍保持遥操作，但不记录数据。环境和机械臂的复位由操作者完成；
程序不会自动移回某个姿态。确认保存后，需要再按一次右方向键才能开始下一条轨迹。
没有按时长、步数或轨迹数量自动结束的参数。

每次阶段切换需要一次新的按下：按住方向键产生的系统自动重复不会开始、结束或保存
下一条。macOS 按原生事件的自动重复标记过滤，X11 按原生事件时间识别重复的松开/按下
配对，不使用回调之间的时间间隔判断。

如果确认保存后没有操作却出现额外文件，在原采集命令中加 `--keyboard-debug`。
终端会打印方向键的按下/松开、重复事件是否被忽略，以及
`waiting -> recording -> review -> waiting` 阶段变化。该选项需要 `--record`，
不需要 `--preview`；日志只包含方向键，不记录其他输入。正常保存后停在 `waiting`，
不会再出现 `accepted` 或新的阶段切换；这些日志可用于区分输入事件异常与录制流程异常。

方向键控制需要本机可工作的 `pynput` 图形会话。当前 `ArrowKeys` 不提供纯 SSH 终端或
Wayland 输入支持；仅运行遥操作时可以继续使用 `Ctrl+C` 退出。

在 macOS 上，出现 `This process is not trusted` 或 `Keyboard capture permission denied`
表示采集用的方向键监听没有获得系统权限，此时尚未连接机械臂。

1. 打开“系统设置 → 隐私与安全 → 辅助功能”，启用实际运行命令的应用：例如 Terminal、
   iTerm 或 VS Code。列表中没有该应用时，使用 `+` 添加。
2. 在“隐私与安全 → 输入监控”（部分版本显示为“输入监视”）中也检查该应用的权限。
3. 完全退出并重新打开该应用，执行 `conda activate wrobo`，然后重跑采集命令。

如果仍被拒绝，在同一终端执行 `python -c 'import sys; print(sys.executable)'`，
检查该 Python 可执行文件是否也需要加入权限列表。仅更换终端时也应检查新终端的权限。
具体说明见 [Apple 辅助功能权限](https://support.apple.com/zh-cn/guide/mac-help/mh43185/mac)、
[Apple 输入监视权限](https://support.apple.com/zh-cn/guide/mac-help/mchl4cedafb6/mac)和
[pynput 的 macOS 限制](https://pynput.readthedocs.io/en/latest/limitations.html#macos)。

按下结束记录后，文件尚未成为正式轨迹。只有确认阶段按右方向键才会发布到 `episodes/`。
中断或异常退出时，尚未确认的非空记录留在 `_incomplete/`，其 `success` 为 `false`，
不会自动加入训练轨迹。空记录会删除。
开启预览时，按 `q`、Esc 或关闭预览窗口退出，也按同样的规则处理尚未确认的记录。

## 采集参数与属性

| 参数 | 用途 |
| --- | --- |
| `--robot.config` | 从臂的 wrobo 硬件 YAML |
| `--teleop.config` | 主臂的 wrobo 硬件 YAML |
| `--fps` | 遥操作和采集的目标频率 |
| `--preview` | 在一个 OpenCV 窗口中预览全部相机，可单独使用或与 `--record` 一起使用 |
| `--record` | 启用手动采集流程 |
| `--keyboard-debug` | 打印方向键原生事件与采集阶段变化，用于排查意外开始/保存；需要 `--record` |
| `--dataset-dir` | 数据集保存目录，仅采集时使用 |
| `--img-encoding` | 图像保存编码，默认 `jpeg` |
| `--jpeg-quality` | 使用 `jpeg` 时的质量，默认 `95` |
| `--writer-queue-size` | 后台图像写入队列最多容纳的帧数，默认 `30`，必须为正整数 |
| `--writer-batch-size` | 后台写入每批最多处理的帧数，默认 `8`，必须为正整数 |
| `--attr KEY=VALUE` | 添加每条轨迹的根节点属性，可重复指定 |

例如使用 JPEG：

```bash
python -m wrobo.real_envs.teleoperate \
  --robot.config Config/hardware_follower.local.yaml \
  --teleop.config Config/hardware_leader.local.yaml \
  --fps 30 \
  --record \
  --dataset-dir Dataset/SO101_pick \
  --img-encoding jpeg \
  --jpeg-quality 95 \
  --attr 'comment=JPEG collection'
```

采集属性统一使用 `--attr`，与 `wrobo/tools/add_hdf5_metadata.py` 的语法一致。
值优先按 JSON 解析，其他值作为文本保存；数字和布尔值保留类型，数值或字符串列表保存为原生数组，字典保存为 JSON 文本。
语言标注也是普通入口：`--attr 'instruction={"episode":1}'`，其内容仍按语言标注格式校验。
不传 `instruction` 时不会自动添加语言指令。

默认业务属性是 `success=true`、`comment=""`、`sim=false`。
`success` 是人工提供的标注，程序不判断任务是否完成；应按实际任务结果设置或在采集后修改。
命令中的自定义属性作用于本次运行保存的所有轨迹。`--attr` 需要和 `--record` 一起使用。
`seq_len`、`FPS` 等格式字段由保存器维护，不能用自定义属性覆盖。
`state_keys`、`action_keys`、`robot_config`、`teleop_config` 统一放在数据集描述文件中，
也不能通过 `--attr` 添加到每条轨迹。

采集当前只接受 RGB、三通道、`uint8` 相机图像。相机配置使用 `color_mode: RGB`。
BGR 和深度流会在采集前拒绝，避免通道错误或深度精度丢失。
相机名称直接沿用 LeRobot 观测名称，包括双臂的 `left_`、`right_` 前缀。

## 保存格式

正式轨迹位于：

```text
Dataset/SO101_pick/
├── data_description.json
├── episodes/
│   ├── episode_0.hdf5
│   └── episode_1.hdf5
└── _incomplete/
    └── episode_<随机名称>.hdf5
```

保存会续用现有最大轨迹编号之后的编号，不覆盖已有文件。
保存前会等待图像写完、关闭 HDF5，再以不会截断内容的 `r+b` 模式同步文件到磁盘。
Windows 的刷盘接口要求句柄具有写权限，旧版使用只读 `rb` 同步可能在确认保存时
出现 `Error: [Errno 9] Bad file descriptor`；更新 `utils/trajectory.py` 后重启采集。
此处失败时，轨迹保留在日志指向的 `_incomplete/` 文件中，尚未发布到 `episodes/`。
接口要求见 [Microsoft FlushFileBuffers](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-flushfilebuffers)。

`data_description.json` 在首次开始采集时创建，统一保存这一目录内轨迹的列定义和硬件配置：

```json
{
  "state_keys": ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"],
  "action_keys": ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"],
  "robot_config": {"robot": {"type": "so101", "id": "follower1", "port": "/dev/ttyACM0"}},
  "teleop_config": {"teleop": {"type": "so101", "id": "leader1", "port": "/dev/ttyACM1"}}
}
```

上例的配置仅展示部分字段；文件中保存完整的 wrobo 配置快照。
列名使用 JSON 数组，配置使用 JSON 对象，不再嵌套为 JSON 字符串。
继续向同一目录采集时，程序会在连接设备前检查描述是否一致；一致时复用原文件，
不一致时停止，并提示使用其他目标目录，避免同一数据集混入不同列定义或硬件配置。

这些字段是 wrobo 的描述格式。安装版 LeRobot 的公共描述位于 `meta/info.json`，
其中 `features` 保存特征名称、形状和列名，另有 `fps`、`robot_type` 等信息；
上述四个字段不是 LeRobot 默认的逐轨迹 HDF5 属性。

每帧的状态、动作和时间戳先保存在内存中；RGB 图像复制到有容量上限的队列，
由一个后台线程完成图像编码并按批次追加到临时 HDF5 文件。
确认保存时，程序等待队列写完、保存数值数组，然后原子发布为正式文件。

队列满时采集会等待后台写入，不丢帧，因此写入持续跟不上时实际采集频率会降低。
图像内存由队列、当前写入批次和正在处理的帧占用，不随整条轨迹无限增长；
状态、动作和时间戳的内存仍随轨迹长度增长，但每帧的数据量通常远小于图像。
`--writer-queue-size` 和 `--writer-batch-size` 调整缓冲与批量写入，不限制轨迹长度。

丢弃轨迹时取消尚未写入的帧并删除临时文件。
`Ctrl+C` 退出时等待已接收的帧写完，并将数值数组保存到 `_incomplete/` 文件。
后台写入失败时不会发布正式轨迹；关闭时保留已经完整写入的帧，并使状态、动作、
图像和时间戳的长度一致。如果错误首次发生在退出收尾阶段，程序会报告错误和完整帧数量；
没有完整帧时删除空文件。

| HDF5 数据路径 | 内容 |
| --- | --- |
| `/observations/proprio_state` | `float32`，形状 `(T, Dstate)`，从臂状态 |
| `/action_abs` | `float32`，形状 `(T, Daction)`，实际发送的绝对目标 |
| `/observations/image_<相机名>` | 各相机对应的图像序列 |
| `/timestamp` | `float64`，形状 `(T,)`，轨迹内经过的秒数 |

每帧先读取从臂状态和图像，再读取主臂并发送动作，保存这一组对应数据。
`action_abs` 来自原生 `send_action()` 的返回值，包含驱动对目标进行的安全限幅。
不会为了采集绕过 `max_relative_target` 等原生限制。
时间戳使用单调软件时钟，不表示各设备经过硬件同步；`FPS` 记录目标频率，实际帧间隔见时间戳。

图像未编码时使用 RGB、CHW 排列，序列形状为 `(T, 3, H, W)`。
`png`、`jpeg` 使用形状 `(T,)` 的可变长度字节数组保存每帧编码结果，
并在图像数据集属性中记录 `img_encoding`、`frame_shape_chw`；JPEG 另记录 `jpeg_quality`。

通过遥操作入口采集时，HDF5 文件根节点保存以下属性：

| 属性 | 内容 |
| --- | --- |
| `dataset` | 数据集名称，默认使用目标目录名，可通过 `--attr` 指定 |
| `success` | 人工提供的任务成功标注，正式保存默认 `true`；中断记录为 `false` |
| `comment` | 备注文本，默认空字符串 |
| `sim` | 是否为仿真数据，真机采集默认 `false` |
| `seq_len` | 文件内完整帧的数量 |
| `FPS` | 命令行设置的目标采集频率，命令行参数仍为 `--fps` |
| 自定义 `--attr` | 例如显式传入的 `instruction` 或其他采集标注 |

`instruction` 只有通过 `--attr` 指定时才会保存，不自动创建语言库文件。
每个图像数据集另有 `img_encoding`、`frame_shape_chw` 属性，JPEG 还有 `jpeg_quality`；
`/timestamp` 数据集有 `unit="seconds"` 属性。

这些属性附在对应的数据集上，供读取程序解释数据，不是 HDF5 文件根节点的属性：

| 数据集属性 | 含义 | 示例 |
| --- | --- | --- |
| 图像的 `img_encoding` | 保存图像的方式，用于选择解码方法 | `png`、`jpeg`、`raw` 或 `gzip` |
| 图像的 `frame_shape_chw` | 每帧解码后按通道、高度、宽度排列的形状 | `[3, 480, 640]` 表示三通道、480 像素高、640 像素宽 |
| JPEG 图像的 `jpeg_quality` | JPEG 编码时设置的质量参数 | `95`，不是图像尺寸，也不是采集频率 |
| 时间戳的 `unit` | 时间数值的单位 | `seconds`，数值 `1.5` 表示本条轨迹开始后经过 1.5 秒 |

`raw` 直接保存像素数组；`gzip` 对像素数组使用 HDF5 的无损压缩；
`png` 和 `jpeg` 保存每帧编码后的字节，因此读取时需要对应解码。

关节顺序以原生驱动的特征定义为准，保存键名使轨迹可以恢复各列含义。
不生成驱动未提供的速度、力矩或其他观测值。

该入口保存轨迹及共享的 `data_description.json`，不自动创建 `dataset_split.json`、统计信息或 `instruction_library.json`。
采集后使用已有数据拆分、统计和语言库工具按训练需求处理。
也可以用统一属性工具补充或修改标注：

```bash
python -m wrobo.tools.add_hdf5_metadata \
  Dataset/SO101_pick/episodes/episode_0.hdf5 \
  --attr 'success=true' \
  --attr 'comment=completed pick'
```

## 验证范围

主从臂设置与校准已由用户完成真机验证。
新增遥操作与 HDF5 采集通过模拟设备和临时文件验证流程、实际动作记录及资源释放，
尚未由本次实现连接真机验证。

```bash
python -m wrobo.real_envs.teleoperate --help
python -B -m unittest discover -s wrobo/real_envs/tests -p 'test_*.py' -v
```
