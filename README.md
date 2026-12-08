# MXF · MotrixSim 基准适配与原生对照

MXF 在同一任务、初态和评测协议下对照 MotrixSim 与基准的原生引擎。每个基准拥有自己的场景转换、观测与动作适配、评分和诊断。源码、资产、权重、Python 解释器和依赖包都位于当前 checkout。

| 基准 | 原生引擎 | 配对条件 | 对照模式 |
| --- | --- | --- | --- |
| LIBERO | MuJoCo | 套件、任务、场景与评分目标、官方初态、关节与控制器复位状态、家具位姿、π0.5 权重和随机种子 | 独立闭环、原生动作回放 |
| RoboCasa | MuJoCo | 任务、split、种子、厨房 XML、原生关节位置和速度、执行器命令与控制器复位状态 | 独立闭环、双引擎初态预览 |
| RoboTwin | SAPIEN | 任务配置、种子、机器人关节顺序与初态、驱动目标、夹爪命令、物体位姿与铰接关节初态，策略运行使用同一次原生专家筛选 | 独立闭环、关节目标回放、初态预览 |
| RoboDojo | Isaac Sim | Verified 发布版、训练种子对应的权重、官方布局队列序号、布局内容、原任务评分器 | 独立闭环、双引擎初态预览、井字棋应答 |

LIBERO 只将双方都记录了场景和复位摘要的回合计入配对成绩。RoboCasa 加载缺少独立复位记录的旧场景时，会用原生 MuJoCo 环境复核初态。

## 克隆后准备环境

在 Linux x86-64 上进入仓库，执行一次下列命令。安装入口需要 Bash、Python 3.12 或更新版本、Git 和 C/C++ 构建工具。图形仿真和 GPU 策略还需要宿主机上的 NVIDIA 驱动和 Vulkan/EGL。cuRobo 编译所需的 CUDA 工具链由安装器按锁定版本准备。

```bash
bash bootstrap.sh
```

这个命令准备四个基准、兼容各引擎的 Python 环境，以及策略对应的权重。直接下载的文件支持断点续传。Git 源固定到提交，权重与资产按内容校验。RoboDojo 的三个训练种子分别锁定。仅权重约 70 GiB，另需资产、运行环境和解包空间。

安装器也会准备 MotrixSim 离屏渲染所需的 CUDA 运行库，以及 RoboDojo 使用的两个 Isaac Sim Kit 扩展。首次启动 Isaac Sim 时按 NVIDIA 的提示确认许可。RoboDojo 发布版的相机支架引用了未随资产发布的 `Image_0.png`，场景导出会在 `scene.unresolved.json` 中记录这项缺失。

已有本工程的资源时，可以在断网状态核验。这个入口也会检查环境中的包版本，并生成可随仓库搬动的规划器配置。缺项写入 `.runtime/missing.txt`，进程返回非零。

```bash
bash bootstrap.sh --offline
```

## 运行对照

从仓库根目录运行。默认写入新的 `runs/` 子目录，也可通过 `--output` 指定一个尚不存在的目录。每个原生引擎和策略进程都会使用项目为它准备的解释器。

通过 wheel 安装的 `mxf compare` 也可以从工程的子目录运行。LIBERO 配对报告会把缺少初态指纹的旧回合列入 `unverified_reset_cases`，把缺少场景资产指纹的回合列入 `unverified_scene_cases`。重新运行两侧评测即可生成可核验的配对成绩。动作回放需要原始轨迹和含步数、动作哈希的 `result.json`。RoboTwin 场景包含动态物体时，旧记录需要重新采样初始速度才能配对。

大场景和策略进程使用 Linux cgroup v2 控制内存。桌面上由用户会话的 `systemd-run` 建立运行范围，已有相应内存和交换空间上限的批处理作业也可直接运行。

```bash
python3 -m mxf compare libero --suite libero_spatial --task 0 --episodes 1
python3 -m mxf compare robocasa --task OpenDrawer --split pretrain --seed 7
python3 -m mxf compare robotwin --task handover_block --configuration clean --seed 100000 --mode policy
python3 -m mxf compare robodojo --task stack_bowls --seed 0 --layout 0 --mode policy
```

`comparison.json` 记录配对标识和该模式的结果。闭环模式下两侧分别渲染观测、调用策略和推进物理。预览模式核对初态，不产生成功率。LIBERO 的 `--max-steps` 可以缩短工程检查，正式评测使用默认套件时限。RoboTwin 专家拒绝的种子和 RoboDojo 原生稳定性检查剔除的布局会显式报出。

## 目录

```text
bootstrap.sh
locks/                         固定的源码提交、依赖版本、下载地址与文件校验值
mxf/
  benchmarks/
    libero/                    MuJoCo 导出、MotrixSim、π0.5、回放与诊断
    robocasa/                  厨房、控制器、相机、原生评分与策略
    robotwin/                  SAPIEN 采样、MotrixSim 场景、逐步记录与策略
    robodojo/                  Isaac 场景、USD 导入、布局、材质与原任务奖励
  runtime/                     环境构建、子进程、资源限制和策略通信
resources/                     RoboCasa 资产来源说明、RoboDojo 烘焙材质与校验记录
tests/                         场景、控制、评分、离线构建和路径可迁移性回归
upstream/                      按提交重建的第三方源码
assets/                        按发布清单重建的场景与机器人资产
weights/                       本工程使用的策略权重和分词器
.runtime/                      本工程的解释器、SDK、工具及下载缓存
runs/                          本次评测的场景、轨迹、日志和配对结果
```

安装器在当前 checkout 中生成 `upstream/`、`assets/`、`weights/` 和 `.runtime/`。评测默认写入 `runs/`，根目录的 `results/` 可用于本机归档，两个目录均由 Git 忽略。LIBERO 的批量评测和重试工具见[基准脚本目录](mxf/benchmarks/libero/scripts/)。

已有的 LIBERO 场景和轨迹可以用接触、惯量和渲染工具复查。RoboCasa 提供抽屉动作回放和控制器诊断，各模块的 `--help` 列出所需输入。[LIBERO 诊断](mxf/benchmarks/libero/diagnostics/) · [RoboCasa 诊断](mxf/benchmarks/robocasa/diagnostics/)

提交 `b679411` 归档了已发布的 2,000 个 LIBERO 配对回合及跨基准历史验收记录。[LIBERO 报告](https://github.com/agtaguero/mxf/blob/b679411c8dc173f685f16c87ff3c69fdc08cb785/results/libero-pi05/report.md) · [历史验收摘要](https://github.com/agtaguero/mxf/blob/b679411c8dc173f685f16c87ff3c69fdc08cb785/results/README.md)

完整 LIBERO 对照可把四组输出放在同一个活动目录。以下命令会运行两侧各 2,000 个回合，完成后生成逐回合明细和汇总。

```bash
for suite in libero_spatial libero_object libero_goal libero_10; do
    python3 -m mxf compare libero --suite "$suite" --task {0..9} --episodes 50 \
        --output "runs/libero-full/$suite"
done
.runtime/envs/motrix/bin/python -m mxf.full_report \
    runs/libero-full runs/libero-full runs/libero-full runs/libero-report
```
