# MXF · MotrixSim 基准适配与原生对照

MXF 在同一任务、初态和评测协议下对照 MotrixSim 与基准的原生引擎。每个基准拥有自己的场景转换、观测与动作适配、评分和诊断。源码、资产、权重、Python 解释器和依赖包都位于当前 checkout。

| 基准 | 原生引擎 | 配对条件 | 对照模式 |
| --- | --- | --- | --- |
| LIBERO | MuJoCo | 套件、任务、场景与评分目标、官方初态、关节与控制器复位状态、家具位姿、π0.5 权重和随机种子 | 独立闭环、原生动作回放 |
| RoboCasa | MuJoCo | 任务、split、种子、厨房 XML、原生关节位置和速度、执行器命令与控制器复位状态 | 独立闭环、双引擎初态预览 |
| RoboTwin | SAPIEN | 任务配置、种子、机器人关节顺序与初态、驱动目标、夹爪命令、物体位姿与铰接关节初态，策略运行使用同一次原生专家筛选 | 独立闭环、关节目标回放、初态预览 |
| RoboDojo | Isaac Sim | Verified 发布版、训练种子对应的权重、官方布局队列序号、布局内容、原任务评分器 | 独立闭环、双引擎初态预览、井字棋应答 |

LIBERO 只将双方都记录了场景和复位摘要的回合计入配对成绩。RoboCasa 加载缺少独立复位记录的旧场景时，会用原生 MuJoCo 环境复核初态。

## 接入方案

`mxf compare <基准>` 调用该基准的 `run.py`，先运行原生任务，再运行 MotrixSim 适配器。在 `policy` 模式下，两侧分别把本引擎的相机图像、机器人状态和同一条任务指令送入该基准锁定的策略，再执行返回的动作。LIBERO 和 RoboTwin 还支持 `replay`，可让 MotrixSim 逐步执行原生侧记录的动作或关节驱动目标，对照相同输入下的运动差异。

- **LIBERO** 从 MuJoCo 导出场景 XML（MJCF）、引用的资产和 BDDL 任务目标。MotrixSim 恢复该回合的关节和操作空间控制器状态，用场景相机和腕部相机向 π0.5 提供图像，执行末端位姿增量和夹爪命令，再根据位置、接触和关节状态判断任务目标是否满足。[场景导出](mxf/benchmarks/libero/native.py) · [目标判定](mxf/benchmarks/libero/goals.py)
- **RoboCasa** 按任务、split 和种子从 MuJoCo 导出厨房 MJCF。MotrixSim 恢复 PandaOmron 的关节状态和控制器初值，按原生接口提供三路相机观测并执行 12 维动作。每个控制步都把关节位置、速度和接触对交给原生厨房任务，由 `_post_action` 更新任务状态，再由 `_check_success` 判定成功。[观测与动作](mxf/benchmarks/robocasa/io.py) · [原生评分](mxf/benchmarks/robocasa/scoring.py)
- **RoboTwin** 用相同配置和种子运行 SAPIEN 任务生成器，从复位后的场景读取物体、铰接关节和相机，结合 Aloha 双臂的 URDF 在 MotrixSim 中重建场景。策略输出 14 维双臂和夹爪目标，适配器把运动后的状态同步回原任务，由其 `check_success` 判定成功。[场景重建](mxf/benchmarks/robotwin/scene.py) · [任务执行](mxf/benchmarks/robotwin/episode.py)
- **RoboDojo** 用 Isaac Sim 加载 Verified 发布版的指定布局，导出 USD 场景 `scene.usdc`，并在 `native.json` 中保存驱动参数和任务奖励规则。MotrixSim 导入场景并执行对应训练种子的双臂策略，将物体位姿、关节和接触数据交给上游 `RewardManager` 计算阶段得分和成功标志。[场景导入](mxf/benchmarks/robodojo/rigid.py) · [奖励适配](mxf/benchmarks/robodojo/reward.py)

新增基准时，用 `locks/` 固定源码、资产、策略权重和运行环境，并把名称加入 `mxf/resources.py` 的 `BENCHMARKS`。`mxf/benchmarks/<名称>/run.py` 提供两个函数。`configure(parser)` 声明参数，`execute(args, folder)` 调度两侧进程、校验配对字段并返回结果字典。命令行入口将结果写入 `comparison.json`。[命令行入口](mxf/__main__.py) · [RoboCasa 接入示例](mxf/benchmarks/robocasa/run.py)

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

首次接入可用 RoboCasa 的抽屉任务核对初态。

```bash
python3 -m mxf compare robocasa --task OpenDrawer --split pretrain --seed 7 --mode preview
```

命令最后一行给出 `comparison.json` 的路径。其 `case` 中的 `xml_sha256` 和 `reset_state_sha256` 是两侧已核对的场景和复位摘要。同一输出目录中的 `native/initial.jpg` 和 `motrixsim/initial.jpg` 可并排检查三路相机的视角。

四个基准的策略闭环可分别用以下命令运行。

```bash
python3 -m mxf compare libero --suite libero_spatial --task 0 --episodes 1
python3 -m mxf compare robocasa --task OpenDrawer --split pretrain --seed 7
python3 -m mxf compare robotwin --task handover_block --configuration clean --seed 100000 --mode policy
python3 -m mxf compare robodojo --task stack_bowls --seed 0 --layout 0 --mode policy
```

`comparison.json` 记录配对标识和该模式的结果。闭环模式下两侧分别渲染观测、调用策略和推进物理。预览模式核对初态，不产生成功率。LIBERO 的 `--max-steps` 可以缩短工程检查，正式评测使用默认套件时限。RoboTwin 专家拒绝的种子和 RoboDojo 原生稳定性检查剔除的布局会显式报出。

## 按官方协议批量评测

`python3 -m mxf protocol <基准>` 默认按下表的任务、顺序和配额运行原生引擎与 MotrixSim，各自使用本引擎的观测调用锁定策略。加 `--plan` 可以在安装仿真环境前查看任务组、回合数和已知的适配缺口。

| 基准 | 默认范围 | 每个引擎的有效回合 | 评测口径 |
| --- | --- | ---: | --- |
| LIBERO | 4 套件 × 10 任务 × 50 官方初态 | 2,000 | 每个初态先稳定 10 步，按套件时限运行，输出任务和套件成功率 |
| RoboCasa | `target50` 的 3 个任务集，`pretrain` split，每任务 50 回合 | 2,500 | 每个任务连续重置同一个 Gym，两侧核对每个厨房初态，按任务集汇总 |
| RoboTwin | 50 任务 × clean、randomized × 100 个原生侧接纳的种子 | 10,000 | 每个任务和配置默认从 100000 递增，两侧复用同一份有序 seed 清单，按任务和配置汇总 |
| RoboDojo Verified | 54 个任务变体 × 3 个训练种子，每组 25 或 50 回合 | 6,300 | 两侧分别沿数字布局队列补足配额，记录成功率和阶段分，再用发布版脚本合并 25+25、汇总五个维度 |

LIBERO 的协议入口沿用 OpenPI 的环境种子 7 和策略初始随机键 0。以下示例分别只跑一个任务。移除任务、套件、配置、种子和回合数筛选，即可运行该基准的默认计划。缩小回合数仍使用原任务时限，报告中的 `full_protocol` 标明是否覆盖默认范围。

```bash
python3 -m mxf protocol libero --suite libero_spatial --task 0 --episodes 1 --output runs/libero-check
python3 -m mxf protocol robocasa --task OpenDrawer --episodes 2 --output runs/robocasa-check
python3 -m mxf protocol robotwin --task handover_block --configuration clean --episodes 1 --output runs/robotwin-check
python3 -m mxf protocol robodojo --task stack_bowls --seed 0 --episodes 1 --output runs/robodojo-check
```

RoboTwin 的 `--seed N` 指定候选起点 `100000 × (1 + N)`。每个任务的 clean 和 randomized 配置各自产生一份清单。原生 SAPIEN 专家需要同时通过 `plan_success` 和 `check_success()`。遇到原生回合复位异常或首个动作完成前的回合异常时，上游串行评测器会在同一序号尝试下一个 seed。只有原生侧作出这些取舍。MotrixSim 使用已接纳的 seed、序号和指令，复位失败时保留该回合等待续跑。达到步数上限仍未成功，或首个动作完成后出现回合异常，都计失败。每个动作前刷新观测，两个引擎分别延续自己的策略随机流。[上游串行评测](upstream/robotwin/scripts/eval_policy_xpolicylab.py)

RoboTwin 在同一个 SAPIEN 任务实例上依次运行专家和原生策略，沿用上游的 cuRobo 规划器。达到配额后，先写入整组的 `candidates/native-sequence.json`，再启动 MotrixSim。`group.json` 保存 `accepted_seeds`、逐个被剔除候选的 `rejected` 记录和两侧成绩，每对回合带有同一个 `expert_sha256`。使用 `--keep-details` 时还可检查各个 `candidates/seed-*/admission.json`。

RoboCasa 也支持 `--task-set all` 选择锁定注册表中有官方时限的 317 个任务。协议入口记录原生 Gym 构造及每次复位时实际返回的台面候选区域顺序，评分进程按记录重现并核对场景和初态。RoboDojo 使用发布版客户端支持的单环境顺序评测，每个任务和训练种子保留一条连续的策略随机流。上游 shell 脚本默认并行 10 个环境，随机采样顺序会随并行度变化。可用 `--engine native` 或 `--engine motrixsim` 单独运行 RoboDojo 一侧。

当前 MotrixSim 在 `fold_clothes`、`fold_clothes_random`、`pour_by_language`、`pour_liquid_into_cup` 和 `pour_liquid_into_cup_random` 上缺少粒子与夹爪或容器接触后向相机及奖励函数提供实时状态的适配。锁定的 GPU SDK 对布料、平面和可动夹指方块的组合只生成 `vbd_triangle_plane` 接触响应，现有 MPM 适配使用固定共旋弹性材料。这 5 个变体合计每侧 450 回合。双引擎评测会记录缺口并继续其余独立任务，最终报告未完成并返回非零。[粒子适配与验证](mxf/benchmarks/robodojo/deformable.py)

每次评测写入 `plan.json`，完成的任务组写入 `group.json`。RoboDojo 默认仍会运行上述 5 个变体的 Isaac 回合，将成绩写入 `partial.json`，续跑时可复用。全部所选组完成后，`summary.json` 给出各引擎的分母和成绩。RoboDojo 在 `leaderboard/` 保存三路相机视频、上游格式的 `_result.json` 和 `_summary.md`。Isaac 在已分配布局上遇到普通回合异常时，按上游规则记录错误和零分并继续队列，这类失败回合可能没有视频。原榜单只填入达到相应配额的成绩。使用 `--keep-details` 可额外保留成功组的中间场景、日志和轨迹。

中断后，在相同命令和输出目录后加 `--resume` 可复用相同协议版本的已完成组。LIBERO 会逐对核验原始回合的任务、初态、场景和终止条件，再重算每个任务的成功率。RoboCasa 协议 v3 将原生水龙头的可见性和水柱半径同步到下一帧策略观测。v2 活动需要使用新输出目录重新评测。v3 续跑时会恢复上一组的随机状态，目标侧中断时复用本组已完成的原生厨房序列。

RoboTwin 原生清单冻结前发生中断时，续跑会从组起始随机状态重跑该组，在同一个任务实例中重建 cuRobo 规划历史。连续五次在首个动作完成前出错时，续跑保留前四次剔除记录，从第五个候选出错前的随机状态重试。旧版未冻结组缺少组起始状态时会重新采样整组。清单冻结后，目标侧可直接从清单继续。LIBERO、RoboTwin 和 RoboDojo 支持 `--keep-going` 继续运行独立组，未完成项记入 `progress.json`，进程返回非零。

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
