# 真机使用指南

在项目根目录、已经安装 LeRobot 的 `wrobo` conda 环境中运行。wrobo 管理命令行、硬件
配置和校准路径、模型输入输出，以及 HDF5 保存；设备连接、相机与关节读取、电机动作
执行使用环境中安装的 LeRobot。仓库里的 `lerobot/` 只用于代码参考。

| 工作 | 统一入口 | 详细说明 |
| --- | --- | --- |
| 发现设备、导出硬件 YAML、设置电机和校准 | `python -m wrobo.real_envs.setup` | [真机设置与校准](hardware_setup.md) |
| 主从臂遥操作，可选 HDF5 采集 | `python -m wrobo.real_envs.teleoperate` | [遥操作与采集](teleoperation.md) |
| 模型本地／远程推理与真机执行，可选 HDF5 采集 | `python -m wrobo.real_envs.deploy` | [模型部署](real_robot_deployment.md) |
| 计算服务器加载模型并提供推理服务 | `python -m wrobo.real_envs.policy_server` | [远程推理](real_robot_deployment.md#远程推理) |

硬件设置和主从臂采集已经由用户完成真机验证；模型部署目前经过模拟设备、假模型和
本机 gRPC 回环测试，尚未进行真机模型执行或公网推理验证。

## 遥操作和数据采集

主臂使用 `teleop` YAML，从臂使用 `robot` YAML。以下配置路径是示例，请替换为实际文件：

```bash
conda activate wrobo
python -m wrobo.real_envs.teleoperate \
  --robot.config Config/hardware_follower.local.yaml \
  --teleop.config Config/hardware_leader.local.yaml \
  --fps 30
```

采集时加 `--record --dataset-dir /path/to/collection`。初始化后右方向键开始，再按右键
结束；复位环境后，右键保存、左键舍弃。保存或舍弃后等待下一次右键开始。完整采集格式、
属性和相机预览说明见[遥操作文档](teleoperation.md)。

## 模型部署

部署只需要机器人配置，不需要主臂配置。以训练好的 ACT 为例：

```bash
python -m wrobo.real_envs.deploy \
  --robot.config Config/hardware_follower.local.yaml \
  --method ACT \
  --checkpoint /path/to/weights/checkpoint_best.pth \
  --config-file /path/to/Config_and_Trainer/train.yaml \
  --norm-stats-key /path/to/statistics/norm_stats.json \
  --device cuda \
  --mode sync \
  --control-fps 30
```

权重、训练 YAML 和归一化统计 JSON 都显式指定真实文件路径，可以位于不同目录。
`--norm-stats-key` 在这里是统计 JSON 文件路径；多个统计分组使用可选
`--norm-stats-group` 选择。初始化后等待右方向键开始模型控制，右键停止当前回合，
`Ctrl+C` 退出。

`--mode async` 在后台预取动作块，控制循环继续执行已有目标。加
`--record --dataset-dir /path/to/deployment_recordings` 可按右键保存／左键舍弃流程记录
实际执行轨迹。语言模型使用 `--instruction` 提供任务文本。

部署控制频率使用 `--control-fps`，相机刷新率由硬件 YAML 配置。模式参数使用当前
模式的前缀，例如 `--sync.chunk-steps 20`、`--async.prefetch-threshold 0.4`。
异步模式可通过 `--async.new_action_fuse latest` 用新预测替换重叠目标，或使用默认的
`aggregate` 融合新旧目标，并由 `--async.new-action-weight` 设置新预测权重。

远程模式的三个模型文件路径放在 `policy_server`，机器人端通过 `--method` 和
`--device HOST:PORT:DEVICE` 指定方法与服务器。服务端也使用同一个 `--device` 格式，
例如 `0.0.0.0:8080:cuda` 表示监听地址、端口和推理设备；机器人端使用服务器实际 IP，
例如 `192.168.1.8:8080:cuda`。完整的两端命令、关节顺序和相机映射规则见
[模型部署文档](real_robot_deployment.md)。
