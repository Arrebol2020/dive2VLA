# 第二章：强化学习基础

> 强化学习是具身智能的理论基石。本章从零掌握 RL 核心概念，并在经典环境中实践。

## 硬件需求
- ✅ 本章所有实验均可在本地运行（RTX 1050 / 甚至纯 CPU）

## 2.1 马尔可夫决策过程 (MDP)

强化学习的数学框架是 MDP，定义为五元组 (S, A, P, R, γ)：

- **S** — 状态空间 (State Space)
- **A** — 动作空间 (Action Space)
- **P(s'|s,a)** — 状态转移概率
- **R(s,a)** — 奖励函数
- **γ** — 折扣因子 (0 < γ ≤ 1)

目标：找到策略 π(a|s)，最大化期望累计回报：

```
J(π) = E[Σ γ^t · R(s_t, a_t)]
```

### 关键概念

| 概念 | 定义 | 直觉 |
|------|------|------|
| 价值函数 V(s) | 从状态 s 出发的期望回报 | "这个状态有多好" |
| 动作价值 Q(s,a) | 在 s 执行 a 后的期望回报 | "这个动作有多好" |
| 优势函数 A(s,a) | Q(s,a) - V(s) | "这个动作比平均好多少" |
| 策略 π(a\|s) | 状态到动作的映射 | "该怎么做" |

## 2.2 价值方法

### Q-Learning
- 离散动作空间的经典算法
- 核心更新：`Q(s,a) ← Q(s,a) + α[r + γ·max_a' Q(s',a') - Q(s,a)]`
- **实验**: `notebooks/01_q_learning.ipynb`

### DQN (Deep Q-Network)
- 用神经网络近似 Q 函数
- 关键技术：经验回放、目标网络
- 适用于高维离散动作空间

## 2.3 策略梯度方法

### REINFORCE
- 直接优化策略的方法
- 梯度：`∇J ≈ E[∇log π(a|s) · G_t]`
- 简单但方差大
- **实验**: `notebooks/02_reinforce.ipynb`

### PPO (Proximal Policy Optimization)
- 当前最常用的 RL 算法
- 核心思想：限制策略更新幅度，保证稳定训练
- 目标函数：clip(ratio, 1-ε, 1+ε) · A(s,a)
- **实验**: `notebooks/03_ppo.ipynb`

## 2.4 模仿学习

> 模仿学习是 VLA 模型训练的核心方法！

### Behavior Cloning (BC)
- 将 RL 问题转化为监督学习
- 从专家演示 {(s_i, a_i)} 中学习策略
- 简单有效，但有**分布偏移**问题
- **实验**: `notebooks/04_behavior_cloning.ipynb`

### DAgger (Dataset Aggregation)
- 解决 BC 的分布偏移问题
- 迭代地收集专家标注数据
- 在实际机器人中常用

### 为什么 VLA 选择模仿学习？
1. 机器人的奖励函数难以设计
2. 人类演示数据容易获取（遥操作）
3. 预训练 VLM 提供了强大的先验知识
4. 可扩展到大规模数据

## 2.5 从 RL 到 VLA 的桥梁

```
         传统 RL                          VLA
    ┌──────────────┐              ┌──────────────────┐
    │ 状态: 数值向量 │              │ 状态: RGB图像+语言 │
    │ 动作: 离散/连续│    →→→→     │ 动作: 连续关节指令  │
    │ 奖励: 手动设计 │              │ 奖励: 演示数据隐含  │
    │ 策略: MLP/CNN │              │ 策略: Transformer  │
    └──────────────┘              └──────────────────┘
```

## 实验列表

| 实验 | 文件 | 硬件 | 时间 |
|------|------|------|------|
| Q-Learning (FrozenLake) | `notebooks/01_q_learning.ipynb` | CPU | 30 min |
| REINFORCE (CartPole) | `notebooks/02_reinforce.ipynb` | CPU | 45 min |
| PPO (Pendulum) | `notebooks/03_ppo.ipynb` | CPU/GPU | 1 hour |
| Behavior Cloning | `notebooks/04_behavior_cloning.ipynb` | CPU | 45 min |
| RL vs BC 对比实验 | `notebooks/05_rl_vs_bc.ipynb` | CPU/GPU | 1 hour |

## 阅读材料

### 必读
1. [Spinning Up in Deep RL](https://spinningup.openai.com/) — OpenAI RL 教程 (强烈推荐)
2. Sutton & Barto《Reinforcement Learning: An Introduction》Ch1-3

### 推荐
3. [PPO 原始论文](https://arxiv.org/abs/1707.06347)
4. [DAgger 论文](https://arxiv.org/abs/1011.0686)
5. [动手学强化学习](https://hrl.boyuai.com/) — 中文教材
