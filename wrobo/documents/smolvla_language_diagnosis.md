# SmolVLA 颜色指令排查与对照实验

本次保留 `--fold all`。该选项是有意使用全部数据训练的设置，不作为选错颜色的原因，也没有修改数据划分。

实际检查点的完整结果、图表与原始 JSON 位于 `Logs/SO101_200cases/diagnostics/README.md`。目前的配对观测支持：全量微调明显使用语言，LoRA 换色引起的动作变化较弱；不能把二者都概括为语言输入失效。

## 先核对实际部署

当前 `Logs/checkpoint_final.pth` 与 `Logs/SO101_200cases/SmolVLA/checkpoint_final.pth` 的 ZIP 权重项名称、大小、CRC 全部一致。用户提供的命令评估的是全量微调 final。测试 LoRA 时需要同时使用 `SmolVLA-LoRA` 目录下的 checkpoint、配置和 norm_stats。

实际文本 `Grasp the red cube and put it into the paper tray.` 对应训练指令模板。离线诊断会保存最终 token，并验证训练的定长 token 路径与部署字符串路径是否一致。

第一项实机对照只把异步融合方式从 `aggregate` 改为 `latest`，保留 50 步预测、30Hz 配置与 0.6 预取阈值，以便单独判断旧轨迹混合的影响：

```bash
python -m wrobo.real_envs.deploy \
  --robot.config RobotConfig/follower_right_desk.local.yaml \
  --method SmolVLA \
  --checkpoint Logs/SO101_200cases/SmolVLA/checkpoint_final.pth \
  --config-file Logs/SO101_200cases/SmolVLA/Config_and_Trainer/SmolVLA_SO101_LoRA.yaml \
  --norm-stats-key Logs/SO101_200cases/SmolVLA/norm_stats.json \
  --instruction "Grasp the red cube and put it into the paper tray." \
  --device mps \
  --mode async \
  --control-fps 30 \
  --async.prefetch-threshold 0.6 \
  --async.new_action_fuse latest \
  --reset-on-touch \
  --save-video \
  --video-dir ./video/SmolVLA_latest
```

`aggregate` 的原设置会混合 30% 旧动作与 70% 新动作，可能减弱后续方向修正，但无法解释第一个 chunk 就选错目标。确认 `latest` 的效果后，可再单独比较预取阈值 0.8。

先测推理耗时再缩短异步执行步数。若实际控制达到 30Hz，50 步覆盖约 1.67 秒，阈值 0.6 留约 1 秒预取窗口；10 步、阈值 0.8 只留约 0.267 秒。耗时过长会使队列断续，甚至让新结果的所有动作过期。配置的 30Hz 是上限，实际相机读取与机器人通信也会影响控制周期。

## 重现离线指令对照

从工作区根目录运行；本机可使用 `/opt/anaconda3/envs/wrobo/bin/python`。不连接机器人，不下载模型，不写回现有权重或数据。

```bash
python -m wrobo.methods.SmolVLA.diagnose_language \
  --run-dir Logs/SO101_200cases/SmolVLA \
  --checkpoint-name checkpoint_final.pth \
  --dataset-dir \
    Dataset/SO101/pick_blue_cube_and_place_blue_tray \
    Dataset/SO101/pick_red_cube_and_place_blue_tray \
    Dataset/SO101/pick_yellow_cube_and_place_blue_tray \
  --episode-ids 0 25 \
  --frame-fraction 0.1 \
  --prompt-template 'Grasp the {object} and put it into the paper tray.' \
  --device mps \
  --output Logs/SO101_200cases/diagnostics/SmolVLA_final_deploy_prompt_mps.json
```

将 `--run-dir` 改为 `SmolVLA-LoRA` 目录、同时修改输出名，即可测 LoRA。CPU 上可用 `--device cpu --num-threads 4`。需要更稳定的噪声统计时增加 `--noise-repeats 3`；省时可用 `--loss-only`，此时没有动作生成与生成耗时数据。

每个观测分别使用正确颜色、两个错误颜色和空文本，配对复用同一完整 32 维噪声。只计算真实 6 维动作，剔除 episode 尾部补齐步；FM 时间分别为 0.1、0.5、0.9。报告包括：

- 真实输入句子、token IDs，以及训练与推理有效 token 是否一致。
- 分时间的 FM 误差与配对的 `mse_minus_matched`。
- 从噪声生成的完整 50 步动作、对示范动作的误差、逐时刻和逐关节的换指令差异。
- 首样本同输入重复计算的数值自检、同指令不同噪声的参照。
- 同步后的模型生成耗时 p50/p95；这只计模型调用，不含预处理、tokenization、CPU 回传与控制队列，不能代替部署端到端测速。

错误颜色的汇总分别只覆盖其他颜色的样本子集，因此应比较配对差值，或同一行的 `paired_matched_mean_mse`；不要直接与全体 matched 的均值相减。`frame-fraction` 只是时间位置，不自动识别抓取阶段。起步时共同抬臂，以及接近目标后由姿态即可判断意图的帧，都可能掩盖语言影响；需结合视频看选择发生的阶段。

这些指标测量条件利用和模仿误差，不能当作选色准确率或闭环任务成功率。
