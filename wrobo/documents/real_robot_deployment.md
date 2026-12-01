# 训练模型的真机部署

`python -m wrobo.real_envs.deploy` 读取已经由 `setup` 导出的机器人 YAML。wrobo 负责
模型加载、观测输入、动作块调度和数据保存；动作经过原生 processor 后交给 LeRobot
`robot.send_action()`。串口、电机控制、运动限幅和相机读取由 LeRobot 完成，部署入口
按 YAML 选择驱动，不绑定 SO101。

模型通过 `wrobo.methods.registry` 选择 Trainer，复用 Trainer 的构建、图像处理和输入
转换，再调用 `wrobo.utils.load_model_weights` 加载 `.pth`。输入契约为 RGB 图像、
`observations/proprio_state` 和绝对目标 `action_abs`，可选语言指令；输出为动作块。
注册 Trainer 不表示其所有输入输出形式均已通过真机部署验证。

公共模型加载器按训练 YAML 的 `data_keys` 解析唯一的 `observations/proprio_*`
和 `action_*`，对应的维度、归一化统计及动作逆归一化使用相同字段。加载器可用于
`proprio_ee/action_rel` 等仿真输入输出；真机 `deploy` 仍只执行 `action_abs`，
在构造硬件驱动前拒绝相对动作或缺失动作类型的模型。LIBERO 仿真使用
[`wrobo.sim_envs.LIBERO.eval`](../sim_envs/LIBERO/README.md)，不通过真机部署入口执行。

硬件设置和遥操作采集已由用户完成真机验证。部署回放使用 SO-101 的双相机和六轴记录、
完整 muSmolVLA 检查点与模拟设备驱动。本地同步和本机 gRPC 异步各执行两轮，
模型输出经逆归一化后与模拟驱动收到的动作逐轴匹配。实际机器人执行与公网部署仍待验证。

## 环境与设备配置

在项目根目录、已安装 LeRobot 的 `wrobo` conda 环境中运行：

```bash
conda activate wrobo
python -m wrobo.real_envs.deploy --help
python -m wrobo.real_envs.policy_server --help
```

硬件设置见[真机设置与校准](hardware_setup.md)。部署的 YAML 包含 `robot` 段，通过
`calibration_dir` 和设备 `id` 找到校准 JSON。连接使用 `calibrate=False`，缺失或
不匹配的校准会停止运行。退出时沿用原生 `disable_torque_on_disconnect` 等硬件设置。

`--preview` 使用已有观测显示 OpenCV 窗口，不重复连接相机。预览需要桌面显示和支持
窗口的 OpenCV；方向键监听也需要可用的图形会话。预览与键盘环境说明见
[遥操作文档](teleoperation.md)。部署没有开启预览时仍通过方向键开始和停止回合。

## 训练产物与模型参数

模型端显式提供权重、训练 YAML 和归一化统计 JSON 三个文件路径。
它们可以放在不同目录，例如：

```text
/path/to/
├── weights/
│   └── checkpoint_best.pth
├── statistics/
│   └── norm_stats.json
└── Config_and_Trainer/
    ├── train.yaml
    └── ...                     # 该方法构建模型所需的其他训练产物
```

| 参数 | 读取规则 |
| --- | --- |
| `--method` | 必填，使用 `wrobo.methods.registry` 中注册的方法名；模型端和远程客户端都要指定 |
| `--checkpoint` | 模型端必填，权重 `.pth` 文件路径 |
| `--config-file` | 模型端必填，训练 YAML 文件路径 |
| `--norm-stats-key` | 模型端必填，归一化统计 JSON 文件路径 |
| `--norm-stats-group` | 可选，统计 JSON 中具体分组的准确键名 |
| `--data-description` | 可选，显式训练描述文件路径，用于明确状态／动作列名和训练硬件设置 |
| `--instruction` | 语言条件模型的任务文本；服务端可设置默认值 |
| `--compile` | 启用 `torch.compile`，默认关闭 |
| `--amp` | 启用混合精度，默认关闭，仅支持 CUDA |

数值通道的统一统计文件保存真实 `mean/std/q01/q99`。普通方法使用
mean/std；PI05 从 q01/q99 计算中心和半宽，训练与部署使用同一公式，
不额外截断。缺少分位数字段或旧 `quantiles_affine` 格式会明确报错，
不会用 mean/std 代替 PI05 分位数缩放。图像统计仍为通道 mean/std。
`norm_stats_selection.json` 用于训练缓存校验，不是额外的部署参数。
详见 [训练数据选择与统计](training_data_selection.md)。

上述模型文件的相对路径都相对命令执行时的当前工作目录，不查找默认目录或猜测文件名。
`--norm-stats-key` 是文件路径；文件包含多个数据集统计量时，使用独立的
`--norm-stats-group` 选择准确的 JSON 键。共享的 `proprio_state`／`action_abs` 统计量或
唯一统计分组可以直接使用。不会通过数据集快照把别名映射到其他键。
状态按训练统计量归一化，预测动作反归一化后再交给原生驱动。

部分方法还需要 tokenizer、语言模型配置、LoRA 等构建产物。这些方法通过 Trainer
接口从 `--config-file` 所在目录读取辅助文件，因此将对应产物与训练 YAML 放在一起。
权重文件和统计 JSON 的位置不受这个辅助目录约束。

描述文件可选，仅在显式传入 `--data-description` 时读取。未提供时，列顺序使用注册的
LeRobot robot 的数值 feature 顺序，与当前 wrobo 采集代码一致，并检查维数。
训练时另行重排列的模型需要提供
对应描述文件；有训练机器人配置时还会检查 `use_degrees` 是否一致。

模型相机名来自训练 YAML 的 `Training_settings.data_keys`，例如
`observations/image_wrist` 默认映射到原生相机 `wrist`，去掉一个 `image_` 前缀。
名称不同可以重复指定 `--camera-map MODEL=NATIVE`：

```bash
--camera-map image_wrist=wrist_camera --camera-map image_angle=front_camera
```

模型相机必须存在，且分别映射到不同相机。摄像头输出须为 RGB；图像内容和关节单位
应与训练数据对应。

## 本地推理

将以下三个模型文件和硬件配置替换成实际路径：

```bash
python -m wrobo.real_envs.deploy \
  --robot.config RobotConfig/follower_right_desk.local.yaml \
  --method ACT \
  --checkpoint Logs/SO101_200cases/ACT_blue_500/checkpoint_final.pth \
  --config-file Logs/SO101_200cases/ACT_SO101_red/Config_and_Trainer/ACT_lerobot_so101_ResNet50.yaml \
  --norm-stats-key Logs/SO101_200cases/ACT_blue_500/norm_stats.json \
  --device mps \
  --mode async \
  --control-fps 30 \
  --async.prefetch-threshold 0.6 \
  --async.new_action_fuse aggregate \
  --async.new-action-weight 0.7 \
  --reset-on-touch \
  --save-video \
  --video-dir ./video/ACT_red

python -m wrobo.real_envs.deploy \
  --robot.config RobotConfig/follower_right_desk.local.yaml \
  --method SmolVLA \
  --checkpoint Logs/checkpoint_final.pth \
  --config-file Logs/SO101_200cases/SmolVLA/Config_and_Trainer/SmolVLA_SO101_LoRA.yaml \
  --norm-stats-key Logs/SO101_200cases/SmolVLA/norm_stats.json \
  --instruction "Grasp the red cube and put it into the paper tray." \
  --device mps \
  --mode async \
  --control-fps 30 \
  --async.prefetch-threshold 0.6 \
  --async.new_action_fuse aggregate \
  --async.new-action-weight 0.7 \
  --reset-on-touch \
  --save-video \
  --video-dir ./video/SmolVLA_100case
```

通过 `--checkpoint /path/to/weights/checkpoint_final.pth` 或 `checkpoint_best.pth` 选择部署权重。语言条件模型加
`--instruction "Pick up the blue cube and place it on the tray."`；缺少必需任务文本时在
连接机器人前报错。模型仅在训练的 `data_keys` 含 `instruction` 时读取任务文本。
SmolVLA、PI0、PI05 及其 muVLA 版本在省略该通道时使用空任务文本。PI05 仍将本体状态编码到提示中。

本地 `--device auto` 优先 CUDA、其次 MPS、最后 CPU；也支持 `cpu`、`mps`、`cuda` 和
`cuda:N`。`cuda` 等价于 `cuda:0`，显式请求不可用设备会报错。

### muVLA 部署

使用 `--method muVLA` 选择带记忆的策略。将 `RUN_DIR` 指向包含 checkpoint、
`norm_stats.json` 和 `Config_and_Trainer/` 的训练输出目录。加载器从
`Config_and_Trainer/muvla_config.json` 读取 PI0、PI05 或 SmolVLA 骨干和记忆 token 数，
再按该次训练的配置重建模型及预处理。下面以 SO101 的六维绝对动作模型为例，
将配置文件名替换为该次训练保存的 YAML。

```bash
python -m wrobo.real_envs.deploy \
  --robot.config RobotConfig/follower_right_desk.local.yaml \
  --method muVLA --device cuda:0 \
  --checkpoint "$RUN_DIR/checkpoint_best.pth" \
  --config-file "$RUN_DIR/Config_and_Trainer/SmolVLA_SO101.yaml" \
  --norm-stats-key "$RUN_DIR/norm_stats.json" \
  --instruction "Pick up the blue cube and place it on the tray." \
  --mode sync --sync.chunk-steps 4
```

muVLA 返回完整动作块。上例每次查询执行前四步；改为 `--sync.chunk-steps 1`
时每个执行步都重新查询，省略时使用模型的整个块。每次新观测实际进入模型时更新一次
记忆，消费队列中的动作会沿用已有记忆。异步模式由 `--async.chunk-steps` 与预取参数
决定下一次查询时机。每个控制回合的第一次查询都使用模型训练得到的初始记忆。

## 同步和异步动作块

两种模式均适用于本地和远程推理：

| 模式 | 行为 |
| --- | --- |
| `--mode sync`（默认） | 队列空时同步预测一块，逐周期执行；耗尽后再预测 |
| `--mode async` | 一个后台线程预取动作块，控制循环执行已有目标；按控制周期索引对齐新块，跳过过期前缀，并按所选策略更新重叠目标 |

异步模式初始结果未就绪或队列为空时，不发送新目标，设备保留已有目标。停止会清空
动作队列，新回合重新建立观测历史，上一回合的迟到结果被丢弃。同步调用期间按下停止键，程序
会在调用返回后、发送动作前再次检查该事件。

使用 `--async.chunk-steps 1` 时，后台查询一次产生一个待执行目标；该目标发送后，
调度器在下一个观测上查询下一块。等待结果期间设备保持现有目标。多步异步模式则按控制
周期对齐新旧动作块并处理重叠。

| 参数 | 含义 |
| --- | --- |
| `--control-fps` | 目标控制频率，默认 `30`，应与训练数据采样频率一致；相机刷新率由硬件 YAML 配置 |
| `--sync.chunk-steps` | 同步模式每次仅使用前 N 个动作；默认整个块，不能超过模型块长 |
| `--async.chunk-steps` | 异步模式每次仅使用前 N 个动作；默认整个块，不能超过模型块长 |
| `--async.prefetch-threshold` | 异步队列剩余比例降至此值时预取，默认 `0.5` |
| `--async.new_action_fuse` | 新动作块的更新策略：`latest` 用新预测替换重叠的旧目标；`aggregate` 融合新旧目标，默认 `aggregate` |
| `--async.new-action-weight` | `aggregate` 策略中重叠目标的新预测权重，默认 `0.7`，即 `0.3 × 旧目标 + 0.7 × 新目标` |

模式参数统一使用 `--<mode>.<param>`，只能传入当前 `--mode` 对应的参数。例如
`--mode sync --sync.chunk-steps 20` 或 `--mode async --async.chunk-steps 20`；
在同步模式传入 `--async.*` 或在异步模式传入 `--sync.*` 都会报错。

两种异步策略都会先按控制周期对齐新预测，并跳过已经过期的前缀；`latest` 直接采用
重叠位置的新目标，`aggregate` 使用 `(1 - w) × 旧目标 + w × 新目标`，其中 `w` 来自
`--async.new-action-weight`。默认的 `aggregate` 保持原有融合行为。

旧部署参数 `--fps`、`--chunk-steps`、`--prefetch-threshold` 和 `--new-action-weight`
已由上述参数替换；相机调试和遥操作入口的 `--fps` 保持原含义。

当前提供普通异步预取及上述动作块更新策略，未实现模型生成阶段施加前缀约束的 RTC 或 ACT 全历史
时间融合。回合没有最大时间、步数或数量限制，不自动复位环境。

## 远程推理

在计算服务器上启动配套服务。模型和构建该方法所需的训练产物均放在服务器：

```bash
python -m wrobo.real_envs.policy_server \
  --method ACT \
  --checkpoint /server/weights/checkpoint_best.pth \
  --config-file /server/Config_and_Trainer/train.yaml \
  --norm-stats-key /server/statistics/norm_stats.json \
  --device 0.0.0.0:8080:cuda
```

机器人端不加载模型，提供硬件配置和地址：

```bash
python -m wrobo.real_envs.deploy \
  --robot.config Config/hardware_follower.local.yaml \
  --method ACT \
  --device 192.168.1.8:8080:cuda \
  --mode async \
  --control-fps 30
```

推理服务器必须显式提供 `--device HOST:PORT:DEVICE`。服务端的 `HOST` 是监听地址，
上面的 `0.0.0.0:8080:cuda` 在所有 IPv4 网卡上监听 8080 端口并使用 CUDA。
客户端的 `HOST` 是实际可连接的服务器地址，例如 `192.168.1.8`，不能用 `0.0.0.0`
作为服务器地址。

最后一段指定服务端推理设备，握手必须与其实际设备一致；服务器为 `cuda:1` 时，
两端设备字符串都以 `:cuda:1` 结尾。IPv6 用方括号，如 `[::1]:8080:cpu`。
服务器和远程客户端均不支持 `auto`；`auto`、`cpu`、`cuda` 等本地设备形式只用于
机器人电脑上的本地部署。

远程客户端也必须指定 `--method`，并检查服务器实际加载的方法是否一致。
`--checkpoint`、`--config-file`、`--norm-stats-key`、`--norm-stats-group`、
`--data-description`、`--compile` 和 `--amp` 只放在服务端；远程客户端传入这些模型文件或
加载选项会报错。`--instruction` 可以由机器人客户端提供，或使用服务器设置的默认文本。

远程 muVLA 在服务器和机器人两端都指定 `--method muVLA`。机器人端配置执行步数。
服务器为每个客户端维护独立记忆，回合开始时重置，客户端关闭时释放。
异常断开遗留的会话默认在空闲 24 小时后回收，下一回合会重新建立会话。

两端复用安装版 LeRobot protobuf 和分块工具，使用配套的 `wrobo.PolicyInference` 协议，
不能直接连接原生 LeRobot `PolicyServer`。数值 NPZ 与 JSON 载荷包含原始 RGB 历史和
状态，不使用 pickle；服务端完成预处理、归一化、推理和反归一化，返回实际单位的动作块。
模型推理串行执行，动作队列和下发留在机器人端。

`--rpc-timeout` 默认 `30` 秒，限制握手和每次 RPC 的等待，不限制回合长度。超时或
网络失败会终止当前运行并清理资源。停止回合会取消客户端的旧请求；服务端已经开始的
推理可能仍需完成，但结果不会作为新回合目标执行。退出时取消未完成的 RPC。

## 回合控制与记录

初始化完成后等待，不立即发送模型动作：

| 当前阶段 | 按键 | 结果 |
| --- | --- | --- |
| 等待开始 | 右方向键 | 开始模型控制，并开启已启用的 HDF5 采集和视频录制 |
| 正在控制 | 右方向键 | 停止下发新目标并保存已录视频；HDF5 采集模式进入确认，否则回到等待 |
| 确认与环境复位 | 右方向键 | 保存当前轨迹，回到等待 |
| 确认与环境复位 | 左方向键 | 舍弃当前轨迹，回到等待 |
| 任意阶段 | `Ctrl+C` | 完成当前非空视频并退出，释放机器人、模型和网络资源 |

停止后继续读取观测并显示已启用的预览，不自动移动机械臂。环境由操作者复位，保存／
舍弃后需要再次按右键开始下一回合。预览的 `q`、Esc 或关闭窗口同样退出。
`--keyboard-debug` 可打印方向键原生事件时间戳、重复／过期事件的过滤原因和阶段变化。
macOS 会按方向键分别过滤重复或较旧时间戳的事件，下一回合需要新鲜的按下事件。
若停止后闲置仍出现额外回合，在原部署命令末尾加 `--keyboard-debug`，保留停止至退出
这段日志，重点查看 `accepted`、`waiting -> running` 和 `Model control started`。

### 手动施力复位

加上 `--reset-on-touch`，停止回合后可以手动解锁并复位。此选项默认关闭，目前支持
SO100／SO101 标准六关节布局、Feetech STS／SMS 协议版本 `0` 的原生电机总线，
也支持由这些机械臂组成的双臂设备；其他电机布局或硬件开启时会在连接前报错。

右方向键停止后，程序读取最新位置并锁定五个机械臂关节，夹爪继续保持最后下发的
夹持目标。先等待 `0.5` 秒，再在负载稳定后采集 `0.5` 秒、至少三个样本建立基线；
控制台提示检测已就绪后，再轻推需要释放的部位：

- 机械臂任一关节达到触发条件，只释放五个机械臂关节，夹爪继续夹持。
- 夹爪达到自己的触发条件，只释放夹爪，机械臂保持原来的锁定或释放状态。

两组独立检测，可以先托住机械臂、轻推使其解锁，调整姿态后再轻推夹爪并取下物品，
也可以先释放夹爪。机械臂解锁后会受重力影响，操作时须托住；不要大力扳动仍锁定的
关节。保存或舍弃轨迹不会重新锁定已释放的电机。准备好初始姿态后，再按一次右键
开始下一回合：程序先读取所有已释放电机的当前位置和实际 `Min_Position_Limit`／
`Max_Position_Limit`，确认目标处于电机允许范围内，再写入目标、严格读回核对，
并检查所有已释放电机的报警状态；全部正常后才恢复力矩并开始推理，
避免恢复力矩时跳回上轮目标。手动复位期间继续预览，但不记录数据。

手动复位可能稍微越过电机位置限制。例如实测位置为 `682`、电机最小限制为 `694`，
下发 `682` 后电机可能把目标限制为 `694`，导致读回不一致。程序允许最多 `20` 个
原始位置刻度的轻微越界，将目标调整到最近的边界后再验证；这个固定范围与
`--reset-position-threshold` 的施力检测阈值无关。越界更大时，已释放关节继续保持
无力矩状态，程序停留在等待阶段，不创建下一轮记录；把对应关节移回允许范围后
再次按右键即可重试。位置限制无效、读取失败或目标读回仍不一致时会停止运行。

触发条件是相对基线的负载变化或原始位置变化，持续达到 `--reset-load-duration`。
负载来自 `Present_Load`，属于电机 PWM 输出的反馈量，不能换算成施加的力或牛顿；
飞特对 STS3215 的说明中，满量程 `1000` 对应 `100%` 输出。见
[飞特 STS3215 反馈说明](https://www.feetechrc.com/20210430-56680.html)。

| 参数 | 默认值与作用 |
| --- | --- |
| `--reset-on-touch` | 默认关闭；开启停止后的分组解锁检测，本地和远程部署均适用 |
| `--reset-arm-load-threshold` | `100`；机械臂任一关节相对基线的负载变化阈值 |
| `--reset-gripper-load-threshold` | `100`；夹爪相对自身基线的负载变化阈值 |
| `--reset-load-duration` | `0.15` 秒；负载或位置变化需要持续的时间，两组共用 |
| `--reset-position-threshold` | `20` 个舵机原始位置刻度；两组共用的位置变化阈值，独立于 YAML 的关节单位 |

这些默认值是尚未经过真机验证的起始设置。负载阈值过低可能把正常负载变化识别为
手动施力；阈值过高可能不易触发。应在托住机械臂时轻推验证，并根据实际反馈调整
对应组的阈值。夹爪不易触发时，不要加大扳动力度；应适当调低
`--reset-gripper-load-threshold` 后重新验证。读取电机反馈失败会停止运行，不会把
读取失败当成解锁条件；复位目标写入后读回不一致或仍有报警时，也不会恢复任何
已释放关节的力矩。

释放和退出清理时，程序会直接尝试关闭力矩，并逐个读回 `Torque_Enable` 和 `Lock`；
只有通信成功、报警状态为正常或仅过载、两项均为 `0` 时，才确认释放成功。舵机
返回过载时仍会打印提示；驱动异常文字为空也按实际通信结果和读回值核对。
这不会修改电机的保护参数。其他报警、通信超时或无法确认已关闭力矩仍会停止运行。
开始下一轮前先移除外力或卡住夹爪的物品；程序写入允许范围内的当前位置目标
后再检查报警，仍有报警则拒绝恢复力矩。飞特 STS3215 规格书说明重新发送位置指令
会清除过载保护标志，见
[规格书第 5 页](https://www.feetechrc.com/Data/feetechrc/upload/file/20200611/6372749961523760249976542.pdf)。

`--record --dataset-dir` 保存 HDF5，`--save-video --video-dir` 保存各相机的 MP4。
两个开关独立，默认均关闭，可以任选其一或同时开启：

```bash
python -m wrobo.real_envs.deploy \
  --robot.config Config/hardware_follower.local.yaml \
  --method ACT \
  --checkpoint /path/to/weights/checkpoint_best.pth \
  --config-file /path/to/Config_and_Trainer/train.yaml \
  --norm-stats-key /path/to/statistics/norm_stats.json \
  --device cuda \
  --mode async \
  --control-fps 30 \
  --preview \
  --reset-on-touch \
  --record \
  --dataset-dir /path/to/deployment_recordings \
  --save-video \
  --video-dir /path/to/deployment_videos \
  --img-encoding jpeg \
  --jpeg-quality 95 \
  --attr 'comment=model deployment'
```

HDF5 只在实际发送动作的周期记录状态、原生驱动返回的实际动作、图像和相对时间戳。
等待推理、等待开始和确认阶段不采集 HDF5。复用遥操作 HDF5 保存器，根属性为 `dataset`、
`success`、`comment`、`sim`、`seq_len`、`FPS` 和显式自定义属性，没有 `interrupted`。
图像保留编码属性，时间戳保留 `unit="seconds"`。列名和机器人配置存入目标目录的
`data_description.json`，部署记录的 `teleop_config` 为 `null`。

| 参数 | 含义 |
| --- | --- |
| `--record` | 默认关闭，配合 `--dataset-dir` 采集实际发送动作的周期，确认保存后发布 HDF5 |
| `--dataset-dir` | HDF5 数据集输出目录，启用 `--record` 时必填 |
| `--save-video` | 默认关闭，配合 `--video-dir` 录制运行回合中所有控制周期的原生相机帧 |
| `--video-dir` | MP4 输出目录，启用 `--save-video` 时必填 |

在上述部署命令中选择以下参数即可切换四种组合：

| 输出 | 参数示例 |
| --- | --- |
| 不保存 | `--record` 和 `--save-video` 均不传 |
| 仅 HDF5 | `--record --dataset-dir /path/to/deployment_recordings` |
| 仅视频 | `--save-video --video-dir /path/to/deployment_videos` |
| HDF5 和视频 | `--record --dataset-dir /path/to/deployment_recordings --save-video --video-dir /path/to/deployment_videos` |

两种输出的目录和回合编号分别管理：

```text
deployment_recordings/
├── data_description.json
└── episodes/
    └── episode_N.hdf5

deployment_videos/
└── episode_N/
    ├── wrist.mp4                # 原生相机名示例
    └── front.mp4
```

视频保存到 `<video-dir>/episode_N/<camera>.mp4`，`<camera>` 使用原生相机名称，
`N` 从视频目录已有的 `episode_N` 递增，与 HDF5 编号互不依赖。视频 FPS 使用
`--control-fps`，覆盖运行回合中的全部控制周期，包括异步初始推理和动作尚未就绪的
周期，因此视频帧数可能多于 HDF5 轨迹帧数。仅保存视频时不会创建 HDF5。

右键停止回合时自动完成视频保存，无需等待 HDF5 保存确认；`Ctrl+C` 等退出也会完成
当前已有帧的视频。之后左键舍弃 HDF5 不会删除已经保存的视频。视频编码使用独立
后台线程，同步／异步、本地／远程部署均支持。启用 `--save-video` 时缺少
`--video-dir` 或机器人没有相机，会在部署运行前报错。

`--instruction` 供模型推理使用；轨迹需要语言标注时另用普通属性入口
`--attr 'instruction={"episode":1}'`。`success` 默认 `true`，是人工标注，程序不判断成功。
只有确认保存才发布到 `episodes/`，退出时未确认的非空记录留在 `_incomplete/`。
不会创建数据划分、统计量或 `instruction_library.json`。图像编码、后台队列和属性格式
见[遥操作与 HDF5 采集](teleoperation.md)。
