# Simulation 2. 寻找隐藏的红色方块

[中文](README.md) · [English](README_EN.md)

## 一、作业目标

用 DQN 控制 UR5e 机械臂，在 90 个绿块中找到红块并送进蓝色托盘。每局开始时，红块随机藏在至少三层绿块下，俯视相机完全看不见它。桌面上有 24 个绿块放置位，每局最多尝试 100 次抓取。

先从零训练课程基线，再设计自己的奖励函数并重新训练，比较两种策略找到红块的表现。课程提供完整 DQN 源码，基线和个人策略的权重均由本人训练生成。

---

## 二、环境安装

在 Windows 10/11 上打开 Anaconda PowerShell Prompt，进入本目录并运行以下命令。训练和物理仿真使用 CPU，实时窗口需要 OpenGL。

```powershell
conda env create -f environment.yml
conda activate air5058_simulation2
```

以后每次打开新终端，进入本目录并重新激活 `air5058_simulation2` 即可。

### 主要文件

| 文件 | 用途 |
| --- | --- |
| [my_policy/reward.py](my_policy/reward.py) | **在这里编写自己的奖励函数**，为每次抓取的结果打分。 |
| [my_policy/policy.py](my_policy/policy.py) | 个人 DQN 入口，默认复用基线网络。想调整网络时，在这里实现自己的版本。 |
| [baseline/policy.py](baseline/policy.py)、[baseline/reward.py](baseline/reward.py) | 课程基线的 DQN 网络与学习算法、参考奖励函数，供训练基线和对照实验使用。 |
| [train.py](train.py)、[validate.py](validate.py) | 前者训练并保存权重，后者加载权重，在 MuJoCo 窗口中验证策略。 |
| [api.py](api.py)、[environment.py](environment.py) | 前者提供公共参数和抓取规划接口，后者负责生成观测、执行抓取和判定每局结果。 |

---

## 三、作业流程

### 第一步　训练并观察基线

基线 DQN 根据单帧 RGB-D 图像提取的候选特征和机器人状态，为每个候选估计一个 Q 值。训练时通过探索和经验回放更新网络，验证时选择 Q 值最高的可选方块。基线奖励鼓励它先移走堆顶绿块，看到红色后清理红块周围的障碍，夹爪有空间时再抓红块。

```powershell
python train.py --policy baseline --envs 8 --steps 300 --seed 0
python validate.py --episodes 3
```

训练会生成 `runs/baseline.pt`。第二条命令加载这份权重，在 MuJoCo 窗口中运行三局。

### 第二步　设计自己的奖励函数

修改 `my_policy/reward.py` 中的 `reward` 函数。只比较奖励时，沿用基线 DQN 即可。设计奖励时，可以考虑一次动作是否让红块首次露出、是否成功送达，以及空夹或耗时较长的动作应得到多少奖励。

### 第三步　重新训练并比较结果

```powershell
python train.py --policy my_policy --envs 8 --steps 300 --seed 0 --window
python validate.py --policy my_policy --weights runs/policy.pt --episodes 3
```

训练参数 `--seed` 控制网络初始化和探索，每局的红块藏位仍随机生成。用相同的验证局数比较两种策略，记录送达率，以及每局的抓取次数、仿真用时、碰撞次数和空夹次数。窗口左上角分别用 **Time、Picks、Collisions、Empty grasps** 显示用时和三项计数。

**优化提示**　想进一步缩短用时，可以尝试调整搬运绿块到指定放置位的策略。

---

## 四、策略接口

- **观测与动作**　策略可以使用单个俯视相机的 RGB-D 图像、由图像生成的候选，以及关节角、夹爪开度和剩余放置位等状态。`act(obs)` 在每个场景返回一个当前可选的候选编号，没有可选候选时返回 `-1`。每次抓取后，候选会重新编号。
- **抓取与放置**　策略选定编号后，框架才将候选像素匹配到 MuJoCo 中的方块，利用实际位姿调用公共规划器和执行器完成抓放。
- **奖励反馈**　`reward(before, actions, info, after)` 为每个并行场景返回一个奖励值。`info` 包含抓取、移走绿块、首次露红、送达、本次用时等反馈。`outcome` 可区分空夹（`empty_grasp`）与碰撞停手（`collision_stop`）。结果名称和公共参数见 [api.py](api.py)。

---

## 五、规则

1. **一次只能搬一个方块。严禁让机械臂把方块堆撞散**，必须逐块搬运、逐步露出红色方块。
2. 学生策略通过 `act()` 返回的当前帧候选编号控制抓取。**不得修改或绕过公共规划器、执行器和关节限速。** UR5e 六个关节各自的角速度上限为 **54°/s**，角加速度上限为 **40°/s²**。
3. **不得更改任何场景设置**，包括方块数量与藏位、相机、放置格、托盘和物理参数。不得修改公共框架代码。策略只能使用第四节列出的信息和接口，**不得读取仿真器内部状态、红块编号或场景种子**，不得联网，不得读写本目录以外的文件。违反者按作弊处理。
4. 本局在以下情况结束：红块进托盘；方块掉下桌面；红块被放到方块堆以外却没进托盘；没有看得见的方块；达到夹取上限；24 个空位放满且看不到红块，或放满后又去夹绿块。
5. 正式评测中单次决策超过 60 秒、动作形状错误或程序出错，该批场景记 0 分。
6. 助教使用原版公共框架加载你的 `my_policy/` 和权重进行评测，并审阅提交的代码。

---

## 六、评分（满分 100 分）

**跑完基线可得 60 分。** 本人从随机初始化训练课程基线，用训练出的权重完成验证，并提交该权重和可复现的训练命令，即可获得这 60 分。

其余 **40 分** 综合考察以下内容。**正式成绩由助教在统一的隐藏场景上评测**，具体计分办法不公开。

- 是否找到红色方块并把它放进托盘；
- **夹取次数**：越少越好；
- **总用时**（仿真时间）：越短越好；
- **夹爪碰到其他方块的次数**：越少越好；
- **空夹次数（Empty grasps）**：夹爪闭合后未夹住方块的次数越少，得分越高；
- 提交内容是否完整、`commands.txt` 能否原样运行、报告质量。

---

## 七、常用命令

激活课程环境后，在 `train.py` 所在目录运行。验证前先训练对应的策略。

| 用途 | 命令 | 说明 |
| --- | --- | --- |
| 快速检查安装 | `python train.py --policy baseline --envs 2 --steps 2 --out runs/smoke.pt` | 并行启动 2 个场景，只训练 2 轮，测试权重单独保存。 |
| 从零训练基线 | `python train.py --policy baseline` | 默认用 8 个场景训练 300 轮，保存到 `runs/baseline.pt`。 |
| 验证基线 | `python validate.py --episodes 3` | 加载基线权重，在窗口中连续运行 3 局。 |
| 从零训练个人策略 | `python train.py --policy my_policy --window` | 使用自己的奖励函数，打开训练窗口，保存到 `runs/policy.pt`。 |
| 继续训练个人策略 | `python train.py --policy my_policy --weights runs/policy.pt --steps 100` | 读取已有权重，再训练 100 轮并更新同一文件。 |
| 验证个人策略 | `python validate.py --policy my_policy --episodes 3` | 加载 `runs/policy.pt`，在窗口中连续运行 3 局。 |

训练时按 `v` 开关窗口，`p` 暂停或继续，`q` 停止并保存。**录制提交用的 demo 时，验证命令必须带 `--speed 1`。** 可另加 `--exit-when-done`，在最后一局结束后自动关闭窗口。

---

## 八、提交内容

以下三项缺一不可：

1. **源文件包（`.zip`）**：整个课程目录，包含全部代码、自己训练的基线权重（`runs/baseline.pt`）、自己设计奖励后训练的权重（`runs/policy.pt`）以及 `commands.txt`。在 `commands.txt` 中分别记录两次训练的命令（含随机种子与全部参数）和打开 MuJoCo 窗口的命令。不要放入 `__pycache__` 等无关文件。**助教会按 `commands.txt` 原样运行，命令行无法运行将受到相应处罚**，提交前请在全新解压的目录里完整运行一遍。
2. **英文报告（`report.pdf`）**：正文不少于 **500 个英文单词**，简要说明方法、**奖励函数是如何设计的**、超参数和训练过程，以及实验结果（与基线比较，并分析至少一个失败案例）。
3. **demo 视频（`demo.mp4`）**：**必须全程以 1 倍速录制并以原速提交，禁止在录制或后期剪辑时加速任何片段。** 使用 `--speed 1` 运行 `validate.py`，录制从开局到结束的完整一局。窗口左上角的四项数字必须清晰可见。

`commands.txt` 模板（按你实际使用的参数改写）：

```powershell
conda activate air5058_simulation2
python train.py --policy baseline --envs 8 --steps 300 --seed 0 --out runs/baseline.pt
python validate.py --policy baseline --weights runs/baseline.pt --episodes 1 --speed 1 --exit-when-done
python train.py --policy my_policy --envs 8 --steps 300 --seed 0 --out runs/policy.pt --window --show 8
python validate.py --policy my_policy --weights runs/policy.pt --episodes 1 --speed 1 --exit-when-done
```

**报告、视频、源文件包和权重必须是同一个版本。**
