# 真机设置与校准

在项目根目录、已安装 LeRobot 的 `wrobo` conda 环境中使用：

```bash
conda activate wrobo
python -m wrobo.real_envs.setup export-config \
  --robot.type so101 \
  --robot.id follower1 \
  --robot.port /dev/ttyACM0 \
  --output Config/hardware_follower.local.yaml
```

wrobo 负责命令行、配置 YAML 和校准目录的选择。机械臂连接、电机 ID/波特率设置、
校准算法、校准 JSON 的读写以及断开连接直接使用环境中安装的 LeRobot 实现。
已在 `wrobo` 环境的 LeRobot 0.6.1 上验证配置导出，主从臂设置与校准已由用户完成真机验证。
项目中的 `lerobot/` 是代码参考，不需要把它放进 `PYTHONPATH`，也不需要安装这个本地目录。

setup 的公共流程不写死关节和电机型号；它根据 wrobo 配置中的 `type` 在内部选择对应的
LeRobot 驱动。已有驱动支持的机械臂不需要在 wrobo 中再实现机器人操作层。

## 导出设置

列出 wrobo 支持的设备名称：

```bash
python -m wrobo.real_envs.setup types
python -m wrobo.real_envs.setup --help
```

从臂等机器人使用 `--robot.*`，主臂等遥操作设备使用 `--teleop.*`。
一次导出只能选择其中一组，不能混用。入口根据参数前缀确定设备类别，
例如 `so101` 在这两组参数下分别选择从臂和主臂驱动。
也兼容 `so101_follower`、`so101_leader` 等对应驱动名称。

下面按 SO101 从臂的配置导出完整参数，并补全驱动默认值：

```bash
python -m wrobo.real_envs.setup export-config \
  --robot.type so101 \
  --robot.id follower1 \
  --robot.port /dev/ttyACM0 \
  --robot.use_degrees true \
  --robot.max_relative_target 2.0 \
  --output Config/hardware_follower.local.yaml
```

- `--robot.type`：wrobo 设备名称，可用 `types` 查看内部驱动映射。
- `--robot.id`：该设备的名称，也是校准 JSON 的文件名。
- `--robot.port`：所选驱动使用的串口路径。
- `--robot.calibration_dir`：校准 JSON 的保存目录。默认在输出 YAML 同级的 `calibrations/robot/TYPE` 下。
- `--robot.字段名`：附加硬件参数，使用驱动支持的字段名，按 YAML 解析值；支持数字、布尔、列表、字典和嵌套键。网络或 CAN 参数也使用这种形式。
- `--output`：wrobo 配置 YAML 的位置。
- `--force`：允许替换已有配置文件，默认保护已有文件。

主臂将设备参数的 `--robot.` 前缀换成 `--teleop.`，默认校准目录也相应为
`calibrations/teleop/TYPE`。`--output`、`--force` 等流程参数不带设备前缀。
参数可以写成 `--robot.type so101` 或 `--robot.type=so101`。

`create-config` 是 `export-config` 的别名。导出只校验配置并补全默认值，不创建机器人对象、
不打开电机总线、不执行校准。完整输出包含所选驱动的串口、相机、单位、PID 等配置字段。
不同版本或驱动支持的字段可能不同，驱动不接受的参数会在导出时报告错误。

添加相机的例子：

```bash
python -m wrobo.real_envs.setup export-config \
  --robot.type so101 \
  --robot.id follower_right_desk \
  --robot.port /dev/cu.usbmodem5C4C1260131 \
  --robot.cameras.wrist '{type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}' \
  --robot.cameras.angle '{type: opencv, index_or_path: 1, width: 640, height: 480, fps: 30}' \
  --output RobotConfig/follower_right_desk.local.yaml
```

也可以逐个设置嵌套字段，例如 `--robot.cameras.wrist.fps 30`。
包含空格的 YAML 字典或列表应加引号。

主臂使用同一个入口：

```bash
python -m wrobo.real_envs.setup export-config \
  --teleop.type so101 \
  --teleop.id leader_right_desk \
  --teleop.port /dev/cu.usbmodem5C4C1266131 \
  --output RobotConfig/leader_right_desk.local.yaml
```

## 发现串口和相机

```bash
# 列出串口、USB 信息和 Linux 稳定设备路径，不打开电机总线。
python -m wrobo.real_envs.setup ports

# 比较拔线前后的串口，识别待设置设备。
python -m wrobo.real_envs.setup ports --identify

# 由 LeRobot 的相机后端发现设备。
python -m wrobo.real_envs.setup cameras --backend opencv
python -m wrobo.real_envs.setup cameras --backend realsense

# 发现 OpenCV 相机，并在原生窗口中实时预览，便于调整安装位置和方向。
python -m wrobo.real_envs.setup cameras --backend opencv --debug
```

`--identify` 开始前连接 USB；出现提示后拔掉待识别设备的线，回车确认。
只有一个端口消失时返回识别结果，继续设置或校准前需要重新插回 USB。
有 `/dev/serial/by-id/...` 稳定链接时，可以把它作为 `--robot.port` 或 `--teleop.port` 写入配置。
OpenCV 相机发现会短暂打开候选摄像头，读取参数后释放。

`--debug` 默认预览发现的全部相机，所有画面合并在一个 OpenCV 窗口中，按最多两列排列。
每路画面使用相同的 640×480 显示区域；不同分辨率的图像按比例缩放，剩余区域用黑边补齐。
各画面的右上角显示相机名称、设备编号或路径、旋转角度、配置 FPS，以及缩放前的图像尺寸。
显示用的缩放和文字叠加不改变相机输出图像，也不修改 YAML 中的尺寸。
需在有桌面显示的环境中运行，并安装带 GUI 的 `opencv-python`，安装步骤见
[环境与设备配置](real_robot_deployment.md#环境与设备配置)。运行前退出占用相机的其他程序。
按 `q`、Esc、Ctrl+C，或关闭预览窗口，都会结束预览并释放全部相机。

已知设备编号或路径时，可以跳过设备发现，直接打开指定相机：

```bash
python -m wrobo.real_envs.setup cameras --backend opencv --debug --camera 0
python -m wrobo.real_envs.setup cameras --backend opencv --debug --camera /dev/video0
```

## 摄像头方向不正确时

先确认是哪种问题：画面拍不到工作区或拍摄角度不合适，需要调整相机的安装位置、朝向；
`wrist` 与 `angle` 的画面接反，需要修正各自的 `index_or_path`。
如果视角正确，但画面倒置或侧转，可以在从臂 YAML 的 `robot.cameras.<相机名>` 下设置
`rotation`，每路相机独立调整。这里只改变图像方向，不需要重新校准机械臂。

当前使用的 LeRobot 0.6.1 的 OpenCV、RealSense 相机支持以下数值，方向指对原始画面施加的旋转：

| `rotation` | 图像处理 |
| --- | --- |
| `0` | 不旋转（默认） |
| `90` | 顺时针旋转 90° |
| `180` | 旋转 180°，适合画面倒置 |
| `-90` | 逆时针旋转 90° |

逆时针 90° 使用 `-90`，不要填 `270`。左右镜像与旋转不同；这些相机配置没有 `flip`
字段。如果画面文字左右反了，先检查相机或查看软件的镜像设置，确认采集图像是否也被镜像。

例如腕部相机画面倒置时，修改已有 YAML 中对应字段，保留其他硬件和初始化设置：

```yaml
robot:
  # 保留已有的 type、id、port、calibration_dir 等字段
  cameras:
    wrist:
      type: opencv
      index_or_path: 0
      width: 640
      height: 480
      fps: 30
      rotation: 180
    angle:
      type: opencv
      index_or_path: 1
      width: 640
      height: 480
      fps: 30
      rotation: 0
```

首次导出时也可以在前面的 `export-config` 命令中添加
`--robot.cameras.wrist.rotation 180`。已有配置直接编辑对应字段即可；
`export-config --force` 会重新生成整份配置，不是只更新这个字段。

`width`、`height` 表示旋转后的输出尺寸。旋转 180° 不改变宽高；旋转 ±90° 时，驱动会
交换向相机请求的采集宽高。例如相机原始采集为 640×480，旋转 90° 后应填写
`width: 480`、`height: 640`，输出数组形状为 `(640, 480, 3)`。
如果仍填 640×480，驱动会尝试请求原始 480×640，设备不支持时可能连接失败。

修改后先检查实际输出，再开始遥操作或采集。使用已有从臂 YAML 打开实时预览，
可以核对配置中的相机名称、方向、颜色和尺寸：

```bash
python -m wrobo.real_envs.setup cameras --backend opencv --debug \
  --config RobotConfig/follower_right_desk.local.yaml

# 临时预览倒置修正，确认后再把 rotation 写入 YAML。
python -m wrobo.real_envs.setup cameras --backend opencv --debug \
  --config RobotConfig/follower_right_desk.local.yaml --rotation 180

# 原始采集 640×480，旋转为竖向输出 480×640。
python -m wrobo.real_envs.setup cameras --backend opencv --debug \
  --camera 0 --rotation 90 --width 480 --height 640 --fps 30
```

`--config` 读取 `robot` 段中的相机配置，也支持递归读取双臂等复合机器人的子设备；
只连接 `--backend` 指定的相机，不连接机械臂或电机总线，也不探测配置以外的设备。
`--camera` 与 `--config` 不能同时使用。
`--rotation`（`0`、`90`、`180`、`-90`）、`--width`、`--height`、`--fps` 仅覆盖本次
调试的相机参数，不修改 YAML。宽高必须一起指定，表示旋转后的输出尺寸。
命令行覆盖会作用于本次选择的全部相机；需要分别设置时，修改 YAML 中各相机的字段。

仅覆盖旋转、未指定宽高时，命令会在横向与竖向旋转之间切换时自动交换输出宽高，
保留原始采集尺寸。例如配置原为 `rotation: 0`、640×480，使用 `--rotation 90` 后
输出变为 480×640。确认画面后，将相应旋转和输出宽高写回 YAML 才会用于正式采集；
仅调整安装位置则无需改参数。

正式采集会使用同一份相机配置，保存的也是旋转后的图像；采集与部署时应保持相同的
视角、方向和分辨率。修改相机配置后继续采集，应使用新的数据集目录，已有目录的
`data_description.json` 会检查硬件配置是否一致，详见[主从臂遥操作与 HDF5 采集](teleoperation.md)。

## 电机设置和校准

新装配电机需要设置 ID/波特率时，调用 LeRobot 驱动的交互式流程：

```bash
python -m wrobo.real_envs.setup setup-motors \
  --config Config/hardware_follower.local.yaml
```

按驱动提示连接相应电机。该命令调用 `setup_motors()`，不会先连接整台机器人。
电机 ID 和总线波特率由驱动设置；不支持此操作的驱动会明确报错。

随后校准：

```bash
python -m wrobo.real_envs.setup calibrate \
  --config RobotConfig/follower_right_desk.local.yaml
```

主臂则使用上面导出的主臂配置：

```bash
python -m wrobo.real_envs.setup calibrate \
  --config RobotConfig/leader_right_desk.local.yaml
```

`setup-motors` 和 `calibrate` 根据 YAML 中的 `robot` 或 `teleop` 段选择设备类别，
不需要重复传入类型、串口和名称。

入口调用驱动的 `connect(calibrate=False)`、`calibrate()`，最后断开连接。
校准时的临时驱动配置会清空相机字段，因此不会连接相机；保存的 YAML 仍保留完整相机设置。
`calibrate=False` 关闭连接时的自动校准，驱动连接过程仍可能设置控制模式或写入 PID。
移动关节、记录范围和零点的提示直接来自 LeRobot，按它的交互步骤完成。

已有校准文件时默认停止。明确允许驱动复用或重写已有文件：

```bash
python -m wrobo.real_envs.setup calibrate \
  --config Config/hardware_follower.local.yaml \
  --allow-existing
```

`--allow-existing` 允许继续进入驱动流程，复用还是重新校准由驱动的提示决定。
复合机器人可能给多个子设备保存校准文件，入口也会检查这些文件。

SO101 已加载已有 JSON 时，驱动会提示 `Press ENTER to use provided calibration file ...`：
直接按 Enter 将已有文件的校准参数写回电机；输入 `c` 再回车才重新记录中位与量程。
先确认 YAML 的串口确实连接到这份 JSON 对应的同一条臂。
显式校准前，wrobo 会关闭各电机总线的扭矩并解除参数锁定，避免从臂连接时重新开启
扭矩和锁定后直接复用校准。开始前将机械臂放在稳定支撑的位置，校准期间保持扭矩关闭。
仅修改目录不能保证加载成功：驱动按 `calibration_dir/<id>.json` 查找文件，
换电脑时需要复制对应 JSON；相对目录从 YAML 所在目录计算。
遥操作时校准报错的逐项检查见[主从臂遥操作与 HDF5 采集](teleoperation.md)。

校准命令完成前会读回检查 `is_calibrated`。只有为 `true` 才返回成功并更新 YAML 的
初始化记录；如果仍为 `false`，会报 `Calibration write-back verification failed`，
列出 JSON 与电机读回的量程/零点差值，释放设备并保留原 YAML 初始化记录。
终端显示过“写入校准”不代表最终匹配验证已通过。

成功后保存：

1. LeRobot 写入校准 JSON，例如 `calibrations/robot/so101/follower1.json`，记录各电机的校准值。
2. wrobo 更新同一份 YAML 的 `initialization` 段，记录驱动、动作和观测字段、校准状态及实际保存的校准文件。

校准失败不会覆盖 YAML 中原有的初始化记录。异常或中断时，入口尝试释放已经连接的总线、相机和子设备。

完成主从臂校准后，可以用这两份 YAML 运行
[主从臂遥操作与 HDF5 采集](teleoperation.md)。统一入口为
`python -m wrobo.real_envs.teleoperate --robot.config 从臂.yaml --teleop.config 主臂.yaml`；
添加 `--preview` 可以在遥操作时查看同样的合并相机预览，无需采集数据；
添加 `--record --dataset-dir 数据集目录` 后，通过方向键手动开始、结束和确认保存轨迹。

## 配置文件

wrobo 配置只需声明设备类型和参数，不需要用户指定 Python 驱动模块。
最小示例（导出时会包含更多驱动默认值）：

```yaml
robot:
  type: so101
  id: follower1
  port: /dev/ttyACM0
  calibration_dir: calibrations/robot/so101
```

主臂把 `robot` 改成 `teleop`。同一份初始化文件必须包含一个 `robot` 或 `teleop`。
相对 `calibration_dir` 按 YAML 所在目录解析，不受运行命令的工作目录影响。
导出命令默认写入绝对路径，也可以手工填写相对路径。

查看配置无需加载 LeRobot 或连接设备：

```bash
python -m wrobo.real_envs.setup show-config \
  --config Config/hardware_follower.local.yaml
```

其他顶层 YAML 段（例如部署参数）会被保留。硬件段采用所选 LeRobot 驱动支持的参数，
这份文件不直接等同于旧版 SO101 的 `robot/cameras/policy/control` 部署配置。

## 无硬件测试

```bash
conda activate wrobo
python -B -m unittest discover -s wrobo/real_envs/tests -p 'test_*.py' -v
```

摄像头调试测试使用模拟相机和临时 YAML，覆盖发现命令兼容性、调试参数分发、配置读取、
旋转尺寸、颜色转换，以及退出和异常时的资源清理。测试无需连接硬件或打开真实窗口。
