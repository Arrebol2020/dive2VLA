# 第一章：具身智能导论

> 理解具身智能的核心思想：智能不仅是思考，更是与物理世界的交互。

## 1.1 什么是具身智能？

**具身智能 (Embodied Intelligence/Embodied AI)** 是指拥有物理身体、能够在真实世界中感知和行动的智能系统。

与传统 AI 的关键区别：

| 维度 | 传统 AI (Disembodied) | 具身 AI (Embodied) |
|------|----------------------|-------------------|
| 交互 | 数字世界（文本、图像） | 物理世界（力、接触、运动） |
| 反馈 | 即时、精确 | 延迟、噪声、不可逆 |
| 感知 | 给定的结构化数据 | 自主从传感器获取 |
| 动作 | 离散选择 | 连续控制（关节力矩、速度） |
| 安全性 | 错误可回退 | 错误可能造成物理损坏 |

## 1.2 发展历程

```
1966  Shakey (SRI) — 第一个移动机器人，规划+感知
  │
1980s  基于模型的机器人控制（经典控制论）
  │
2000s  概率机器人学 (SLAM, 粒子滤波)
  │
2013  Deep RL 兴起 (DQN, Atari)
  │
2018  Sim-to-Real (OpenAI 魔方, 灵巧手操作)
  │
2022  SayCan — LLM + 机器人 (Google)
  │
2023  RT-2 — 第一个 VLA 模型 (Google DeepMind)
  │
2024  OpenVLA (Stanford) / π0 (Physical Intelligence)
  │
2025  SmolVLA (HuggingFace) / π0.5 / Octo
  │
2026  VLA Foundry / Green-VLA / OmniVLA-RL
       多模态、多机器人、通用策略
```

## 1.3 核心概念：感知-决策-执行

具身智能的核心循环：

```
环境 → [感知] → 状态表示 → [决策] → 动作指令 → [执行] → 环境变化
  ↑                                                          │
  └──────────────────── 反馈回路 ────────────────────────────┘
```

### 感知 (Perception)
- **视觉**: RGB 相机、深度相机 (RGB-D)、点云
- **本体感知**: 关节角度、力矩、IMU
- **触觉**: 力传感器、触觉皮肤
- **语言**: 自然语言指令

### 决策 (Decision Making)
- **经典方法**: 运动规划 (RRT, A*)、任务规划 (STRIPS, PDDL)
- **学习方法**: 强化学习、模仿学习
- **VLA 方法**: 端到端视觉-语言-动作模型 ← 本课程重点

### 执行 (Actuation)
- **关节控制**: 位置控制、速度控制、力矩控制
- **末端执行器**: 夹爪、灵巧手
- **全身控制**: 平衡、步态

## 1.4 VLA 模型全景图

**Vision-Language-Action (VLA)** 模型是当前具身智能最热门的方向，核心思想是将视觉感知、语言理解、动作生成统一到一个模型中。

### 关键模型对比

| 模型 | 参数量 | 动作生成方式 | 开源 | 训练数据 |
|------|--------|-------------|------|----------|
| RT-2 | 55B | 动作离散化为 token | ❌ | Google 内部数据 |
| OpenVLA | 7B | 动作离散化为 token | ✅ | Open X-Embodiment |
| π0 | ~3B | Flow Matching | ✅ | 10k+ 小时演示 |
| SmolVLA | 450M/2.1B | Flow Matching | ✅ | 公开社区数据 |
| Octo | 93M | Diffusion | ✅ | Open X-Embodiment |

### VLA 的核心架构

```
          ┌─────────────┐
          │  语言指令     │  "把红色方块放到盘子里"
          └──────┬──────┘
                 │
    ┌────────────▼────────────┐
    │    语言编码器             │  (Llama / PaLM / SmolLM)
    │    Language Encoder      │
    └────────────┬────────────┘
                 │
                 │  融合
                 │
    ┌────────────▼────────────┐
    │    视觉编码器             │  (SigLIP / DINOv2 / ViT)
    │    Vision Encoder        │
    └────────────┬────────────┘
                 ↑
          ┌──────┴──────┐
          │  RGB 图像    │  来自机器人摄像头
          └─────────────┘
                 │
    ┌────────────▼────────────┐
    │    动作解码器             │  (Tokenization / Diffusion / Flow)
    │    Action Decoder        │
    └────────────┬────────────┘
                 │
          ┌──────▼──────┐
          │  机器人动作   │  [Δx, Δy, Δz, Δrx, Δry, Δrz, gripper]
          └─────────────┘
```

## 1.5 硬件生态

### 常见机器人平台

| 类型 | 代表 | 自由度 | 用途 |
|------|------|--------|------|
| 桌面机械臂 | WidowX, SO-100, Koch v1.1 | 6-7 DOF | 桌面操作 |
| 双臂系统 | ALOHA 2, Bi-manual setups | 12-14 DOF | 复杂操作 |
| 移动机器人 | TurtleBot, Stretch | 底盘+臂 | 导航+操作 |
| 人形机器人 | Figure 01, Unitree H1 | 20+ DOF | 通用任务 |

> 没有实体机器人也没关系！仿真环境（MuJoCo、Isaac Lab）可以提供完整的学习体验。

## 1.6 阅读材料

### 必读
1. [A Survey on Vision-Language-Action Models for Embodied AI](https://arxiv.org/abs/2405.14093) — VLA 综述
2. [RT-2: Vision-Language-Action Models](https://arxiv.org/abs/2307.15818) — VLA 开创性工作
3. [Towards Generalist Robot Policies](https://arxiv.org/abs/2310.12621) — Open X-Embodiment

### 推荐
4. [具身智能的前世今生](https://zhuanlan.zhihu.com/p/670093654) — 中文入门好文
5. [The Bitter Lesson (Rich Sutton)](http://www.incompleteideas.net/IncsightIdeas/BitterLesson.html) — 理解"通用方法终将胜出"

## 练习

1. **概念题**: 用自己的话解释"为什么具身智能需要与物理世界交互，而不是只在数字世界中学习？"
2. **调研题**: 选择一个你感兴趣的 VLA 模型，阅读其论文摘要和 Introduction，总结其核心创新点。
3. **思考题**: 你认为 VLA 模型相比传统的感知-规划-控制分离架构有什么优缺点？
