# Dive into VLA — 从零深入具身智能与视觉-语言-动作模型

> 一套系统性的具身智能（Embodied AI）学习课程，从基础理论到前沿 VLA 模型实战。

## 为什么做这个课程？

2024-2026 年，具身智能迎来了爆发式增长。以 RT-2、OpenVLA、π0、SmolVLA 为代表的 **Vision-Language-Action (VLA)** 模型，让机器人第一次能够像人一样"看图说话并动手"。然而，这个领域横跨机器人学、强化学习、计算机视觉、自然语言处理，学习门槛极高。

本课程旨在提供一条**清晰的学习路径**，让你从零开始，一步步理解并实践 VLA 模型。

## 硬件要求

本课程采用“按能力分级”的硬件描述（更通用、也更不容易过时）：

| 设备 | 用途 | 适用章节 |
|------|------|----------|
| 🖥️ 本地（CPU 或小显存 GPU） | RL / MuJoCo 仿真、小模型推理、数据可视化、代码阅读 | 全部章节（理论 + 轻量实验） |
| ☁️ 远程 GPU（中大显存，推荐 ≥16GB） | 大模型推理、LoRA/QLoRA 微调、Isaac Lab、VLA 训练 | Ch05-Ch09（标注 ☁️ 的实验） |

> 没有远程 GPU 也能学完大部分内容！课程会标注每个实验的最低显存/算力需求与可替代方案。

## 课程大纲

### 第零章：环境配置 `00-setup/`
- Python 环境管理 (conda/uv)
- PyTorch 安装与 GPU 验证
- 关键库安装 (MuJoCo, Gymnasium, transformers, lerobot)
- 云服务器 SSH 配置与远程开发
- **预计时间**: 1-2 小时

### 第一章：具身智能导论 `01-intro/`
- 什么是具身智能？与传统 AI 的区别
- 具身智能的发展历程：从 Shakey 到 VLA
- 核心概念：感知-决策-执行循环
- VLA 模型全景图：RT-2, OpenVLA, π0, SmolVLA
- 硬件生态：机械臂、移动机器人、人形机器人
- **预计时间**: 3-4 小时

### 第二章：强化学习基础 `02-rl-basics/`
- 马尔可夫决策过程 (MDP)
- 价值函数与 Q-Learning
- 策略梯度方法 (REINFORCE, PPO)
- 模仿学习 (Behavior Cloning, DAgger)
- 🔬 **实验**: CartPole / MountainCar (本地可跑)
- 🔬 **实验**: 连续动作空间控制 (Pendulum)
- **预计时间**: 8-12 小时

### 第三章：仿真环境实战 `03-simulation/`
- MuJoCo 物理引擎入门
- MJCF 模型格式详解
- Gymnasium 环境接口
- 机器人仿真：Ant、Humanoid 运动控制
- ☁️ Isaac Lab / Isaac Sim 进阶（需要云 GPU）
- 🔬 **实验**: 用 PPO 训练 Ant 四足运动 (本地)
- 🔬 **实验**: 自定义 MuJoCo 环境
- **预计时间**: 8-12 小时

### 第四章：感知与语言基础 `04-perception/`
- 视觉 Transformer (ViT) 原理
- 视觉基础模型：CLIP, SigLIP, DINOv2
- 大语言模型基础：Transformer, Attention
- 多模态模型：从 CLIP 到 VLM
- 🔬 **实验**: 用 CLIP 做零样本目标检测 (本地)
- 🔬 **实验**: 用 DINOv2 提取视觉特征
- **预计时间**: 8-12 小时

### 第五章：VLA 模型架构解析 `05-vla-architecture/`
- RT-2: 从 VLM 到 VLA 的开创性工作
- OpenVLA: 开源 7B VLA 架构深度拆解
- π0 / π0.5: Flow Matching 动作生成
- SmolVLA: 轻量级 VLA 设计哲学
- 动作表示方法：离散化 vs 扩散 vs Flow Matching
- 🔬 **实验**: 阅读 OpenVLA 源码并理解推理流程
- 🔬 **实验**: SmolVLA 推理测试 (本地 / 量化)
- **预计时间**: 10-15 小时

### 第六章：数据工程 `06-data-engineering/`
- Open X-Embodiment 数据集全景
- LeRobot 数据格式 (v3.0) 详解
- 数据采集：遥操作与演示录制
- 数据预处理与增强
- 🔬 **实验**: 探索 LeRobot 数据集
- 🔬 **实验**: 构建自定义数据管线
- **预计时间**: 6-8 小时

### 第七章：VLA 训练实战 `07-vla-training/`
- Behavior Cloning 训练流程
- ☁️ SmolVLA 微调 (LeRobot 框架)
- ☁️ OpenVLA LoRA 微调
- ☁️ π0 微调 (openpi 框架)
- 训练技巧：学习率、数据配比、评估
- 🔬 **实验**: SmolVLA 在 LIBERO 上微调 (☁️)
- 🔬 **实验**: OpenVLA LoRA 微调 (☁️)
- **预计时间**: 15-20 小时

### 第八章：部署与优化 `08-deployment/`
- 模型量化：INT8, INT4, GPTQ, AWQ
- 推理优化：KV Cache, Speculative Decoding
- 边缘部署：TensorRT, ONNX
- 异步推理与实时控制
- 🔬 **实验**: SmolVLA 量化部署（本地小显存也可）
- 🔬 **实验**: 推理延迟基准测试
- **预计时间**: 8-10 小时

### 第九章：前沿探索 `09-frontier/`
- 世界模型与预测式控制
- VLA + 强化学习 (RLinf-VLA, OmniVLA-RL)
- 多机器人协作与迁移
- 通用具身智能的挑战与未来
- VLA Foundry 统一框架
- 🔬 **实验**: 复现一篇前沿论文的关键实验
- **预计时间**: 10-15 小时

## 学习路线图

```
第0章 环境配置
    │
    ▼
第1章 具身智能导论 ──────────────────────────────────┐
    │                                                │
    ▼                                                ▼
第2章 强化学习基础                          第4章 感知与语言基础
    │                                                │
    ▼                                                │
第3章 仿真环境实战                                    │
    │                                                │
    └──────────────┬─────────────────────────────────┘
                   │
                   ▼
           第5章 VLA 架构解析
                   │
                   ▼
           第6章 数据工程
                   │
                   ▼
           第7章 VLA 训练实战
                   │
                   ▼
           第8章 部署与优化
                   │
                   ▼
           第9章 前沿探索
```

> 第2章和第4章可以并行学习，加速进度。

## 快速开始

```bash
# 克隆仓库
git clone https://github.com/YOUR_USERNAME/dive2VLA.git
cd dive2VLA

# 创建环境
conda create -n dive2vla python=3.11 -y
conda activate dive2vla

# 安装基础依赖
pip install -r requirements.txt

# 从第零章开始
cd 00-setup
```

## 参考资源

### 核心论文
- [RT-2: Vision-Language-Action Models](https://arxiv.org/abs/2307.15818) (Google DeepMind, 2023)
- [OpenVLA: An Open-Source Vision-Language-Action Model](https://openvla.github.io/) (Stanford/Berkeley, 2024)
- [π0: A Vision-Language-Action Flow Model](https://www.physicalintelligence.company/blog/pi0) (Physical Intelligence, 2024)
- [SmolVLA: Affordable and Efficient Robotics](https://huggingface.co/papers/2506.01844) (Hugging Face, 2025)
- [VLA Foundry: A Unified Framework](https://arxiv.org/abs/2604.19728) (Toyota Research, 2026)

### 开源框架
- [LeRobot](https://github.com/huggingface/lerobot) — Hugging Face 机器人学习框架
- [openpi](https://github.com/Physical-Intelligence/openpi) — π0 官方开源实现
- [OpenVLA](https://github.com/openvla/openvla) — 开源 VLA 模型
- [MuJoCo](https://mujoco.org/) — 物理仿真引擎
- [Isaac Lab](https://isaac-sim.github.io/IsaacLab/) — NVIDIA GPU 加速仿真

### 数据集
- [Open X-Embodiment](https://robotics-transformer-x.github.io/) — 最大机器人数据集
- [LIBERO](https://libero-project.github.io/) — 机器人操作基准
- [DROID](https://droid-dataset.github.io/) — 多机器人演示数据集

## 许可证

本课程内容采用 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) 许可证。
代码部分采用 [MIT License](LICENSE)。

## 贡献

欢迎提交 Issue 和 PR！详见 [CONTRIBUTING.md](CONTRIBUTING.md)。

---

*Dive into VLA — 让每个人都能理解和实践具身智能。*
