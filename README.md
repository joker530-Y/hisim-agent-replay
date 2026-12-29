# HiSim Agent Replay

面向魔搭 AI 公开赛 2027 课题 3.2 的 SGLang KV 缓存命中率仿真与验证工具。通过纯 CPU 回放预测并发 Agent 的前缀复用情况，另用物理 GPU 独立采集对照数据。

支持 LRU、SLRU、TLRU 和 Priority，支持多轮、子任务依赖、分支并发、父会话恢复、分块预填充和驱逐事件追踪。

## 快速验证

Linux 或 WSL Ubuntu，Python 3.12。在仓库根目录执行。以下命令不需要模型、数据集或 GPU。

```bash
python3 -m unittest -q
python3 complex_agentic.py complex_example.json
```

已有 SGLang 聊天服务时，运行 `python3 complex_agentic.py complex_example.json --port 30000 --output 8 --out /tmp/agentic.json`。标准 agentic-trace 输入按轮回填 assistant 回复。示例中可选字段 x_replay 为跨会话依赖扩展。

## 纯 CPU 仿真

本项目使用 [SGLang](https://github.com/sgl-project/sglang) 固定版本的 HiSim。默认工作目录为 `~/modelscope_2027`，可用 HISIM_HOME 覆盖。下列命令面向新 Linux 环境，需要 Git、uv、Python 3.12 和网络。依赖快照来自本地实验，尚未在全新机器上验证安装。

```bash
project=$PWD
export HISIM_HOME="$HOME/modelscope_2027"
mkdir -p "$HISIM_HOME"
cd "$HISIM_HOME"
uv venv --python 3.12 .venv
git clone --filter=blob:none https://github.com/sgl-project/sglang.git
git -C sglang checkout --detach 0103c5ed1ac25c24fd8507c853c458c278a78306
uv pip install --no-deps --default-index https://download.pytorch.org/whl/cpu torch==2.14.0+cpu torchvision==0.29.0+cpu
uv pip install -r "$project/hisim-cpu.lock.txt"
uv pip install --no-deps -e sglang/tools/sglang-simulator
cd "$project"
bash run-hisim.sh
```

完整服务器回放需将 [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B) 模型目录放在 `$HISIM_HOME/Qwen2.5-0.5B` 下。[AgentX Weka](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126) 数据由用户本地获取，约 1.85 GB，下载完成后校验摘要。请遵守各上游项目的使用条款。

```bash
python3 fetch_weka.py
python3 weka_data.py
python3 visibility_cpu.py presets/4060 lru 81920 --roots b699b717 04dba6fe --dest runs/demo
```

输出目录须为新目录。预测器用三次 CPU 仿真生成一份固定结果。匿名哈希块映射为合成 token，保留全部请求和块顺序。4060 预设将每个 64-token 块缩至 13 token，输出量除以 64 后向上取整，等待间隔乘 0.02 并封顶 0.35 秒。该缩放适配 32K 上下文。GPU 只用于另行验证，依赖快照见 sglang-gpu.lock.txt。

## 跨负载回归与极端压力

[完整复测报告](results/shift.md) 覆盖 11 组历史复杂负载、2 组未见负载与 2 组生成压力场景，共 480 次 CPU 回放、600 次真机复测。综合额外误差 0.2187 个百分点，区间覆盖率 96.00%，严格通过 0/70，独立盲测通过 7/70。运行 `python3 shift_regression.py` 离线复核并查看逐负载结果，`bash run-shift.sh cpu` 可运行四种子 CPU 预测。

## TLRU 与多种子调度分歧预测

[新盲测与历史压力复核](results/prop.md) 在 49,152 token 下对两组未见复杂负载进行四策略、十轮真机验证。每份预测使用 4 次 CPU 回放，8 个调度种子构成的 70 个组合全部达标。综合额外误差 0.0796 个百分点，区间覆盖率 100%。新负载波动较小，历史高波动复核只有 3/20 组通过。运行 `python3 verify_prop_results.py` 离线复算，或在准备好环境后运行 `bash run-prop.sh cpu`。

## 49,152 token 高压力专项

[连续驱逐与恢复概率盲测报告](results/streak.md) 包含 40 次 CPU 回放和 80 次真机复测。风险感知主方案覆盖率 95%，相对样本内中位数下界的额外误差为 0.2280 个百分点，未达到 0.2 目标。固定 4 次对照为 0.1898 个百分点、覆盖率 97.5%，但对样本选择敏感。运行 `python3 verify_streak_results.py` 可离线复核。准备好数据和 CPU 环境后，可用 `bash run-streak.sh cpu` 或 `bash run-streak.sh four` 运行对应方案。本轮每个匿名块映射为 9 个 token。

## 多分支调度与连续前缀存活预测

[新负载十轮盲测与消融](results/joint.md) 覆盖 94 次 CPU 回放和 160 次真机复测。主方案相对样本内中位数下界的额外误差为 0.3902 个百分点，覆盖率 89.38%，未达标。非对称区间比对称区间更窄且多覆盖 7 次。限制在 3 或 5 次采样的对照比固定 5 次节省 12.2% 回放时间。运行 `python3 verify_joint_results.py` 可离线复核，运行 `bash run-joint.sh cpu` 可用本轮 12-token 块映射进行纯 CPU 自适应预测。

## 自然并发新负载盲测

[自适应预测区间和大规模驱逐建模报告](results/tail.md) 包含四棵新请求树、四策略、两档容量及十轮复测。限宽模型平均误差 0.5149 个百分点，95% 预测区间覆盖 139/160 次，平均宽度 1.8924 个百分点。长会话组达到两项目标，多分支组未达标。运行 `python3 verify_tail_results.py` 可离线复核。

## 确定性调度对照

**[十轮真机对照报告](results/ordered.md)**　9 个高压力组合分别运行固定顺序和自然并发各 10 次。固定组 8,530 个请求的命中 token 数全部一致，区间退化为单点。自然组平均误差 0.4012 个百分点，预测区间覆盖率 86.67%，尚未达到 90%。运行 `python3 verify_ordered_results.py` 可离线复核汇总指标。

运行 `bash run-ordered.sh cpu` 生成两种模式的 CPU 预测。使用 `bash run-ordered.sh new` 会在 CPU 结果封存后另行启动 GPU 复测。需要独立的 GPU Python 环境 `$HISIM_HOME/gpu`。长时间实验可用 `bash run-ordered.sh resume 实验目录` 接续完整对照。

两种模式共用相同的请求内容、优先级和前置依赖。固定组根据依赖图分批，客户端按序发送，在临时 SGLang 副本中等待同批到齐后按预定顺序交给调度器，批间等待全部返回。自然组维持原始客户端闭环，无额外屏障。固定组同时控制请求顺序和批次边界，无法单独归因于排序。实验控制代码不会修改上游检出目录。

预测器从 CPU 记录提取部分前缀存活深度，保留同轮请求的关联性。固定组用原始经验区间，自然组使用单独开发负载校准的区间。预设只含开发阶段的聚合残差和参数。评分分别报告覆盖率、区间宽度、真机组内方差和仿真相对真机均值的偏差。

## 实验结果与边界

在两组独立复杂负载、四策略、三容量、三轮 RTX 4060 Laptop 真机对照中，固定完整模型的综合绝对误差为 0.3121 个百分点，最差 2.7795，逐请求加权绝对误差为 0.8386。三次 CPU 中位数基线的综合误差为 0.3080。以上为缩放轨迹的本机结果，未经赛事评测。

- [按策略和容量查看结果](results/cells.csv)
- [查看消融实验](results/ablation.csv)
- [闭环回放器](complex_replay.py) · [预测模型](visibility_model.py) · [独立 CPU 入口](visibility_cpu.py) · [评分及审计](visibility_score.py)

开发阶段的批量复现实验脚本会引用本地 runs 目录中的历史封存记录。仓库发布源码、测试、预设和汇总结果，不含原始轨迹、模型权重、真机逐请求日志或本地运行目录。
