# 第九章：前沿探索

> 站在巨人的肩膀上，眺望具身智能的未来。

## 硬件需求
- ✅ 论文阅读和理论：无需 GPU
- ☁️ 复现实验：需要云 GPU

## 9.1 世界模型 (World Models)

### 核心思想
让机器人在"脑中"模拟未来，而不是真正执行后再观察结果。

```
当前状态 + 动作 → 世界模型 → 预测的下一状态
                            → 预测的奖励
                            → 预测的图像

"如果我推这个杯子，它会怎样？"
```

### 关键工作
- **Dreamer (v1/v2/v3)**: 在学习的世界模型中做规划
- **UniSim**: 通用模拟器，生成视频预测
- **Genie 2**: DeepMind 的交互式世界模型
- **DIAMOND**: 扩散世界模型

### 世界模型 + VLA
```
                 ┌── 世界模型：想象未来 ──┐
                 │                        │
VLA 策略 ←── 结合 ──→ 更好的决策           │
                 │                        │
                 └── VLA：直接行动 ────────┘
```

## 9.2 VLA + 强化学习

### 为什么需要 RL？
- Behavior Cloning 受限于演示数据的质量上限
- RL 可以超越人类演示，发现更优策略
- 但纯 RL 从零开始太慢 → **BC 预训练 + RL 微调**

### RLinf-VLA
- 统一的 VLA 强化学习框架
- 标准化接口，支持多种 VLA 架构和 RL 算法
- 训练加速 1.6-1.9x
- 在 LIBERO 上提升 20-85%

### OmniVLA-RL
- Mix-of-Transformers 设计
- Flow-GSPO: 将 Flow Matching 与 Group Segmented Policy Optimization 结合
- 更好的空间理解和动作精度

### Green-VLA 的课程学习
五阶段渐进训练:
```
L0: VLM 基础 → L1: 多模态接地 → R0: 多机器人预训练
                                        ↓
               R2: RL 策略对齐 ← R1: 特定机器人适应
```

## 9.3 多机器人与跨具身迁移

### 挑战
- 不同机器人有不同的动作空间维度
- 相同任务，不同身体完成方式不同
- 如何让一个模型适配所有机器人？

### 解决思路
1. **统一动作空间**: 填充/截断到最大维度
2. **具身适配器**: 为每种机器人学习独立的适配层
3. **语义动作**: 用语言描述动作意图而非具体指令
4. **FLA (Fine-tune Language Actions)**: 跨具身微调框架

## 9.4 长程任务规划

### 问题
VLA 模型擅长短程操作（"拿起杯子"），但长程任务需要高层规划（"做一杯咖啡"）。

### 层次化方法
```
           "做一杯咖啡"
                │
    ┌───────── 高层规划器 (LLM) ─────────┐
    │           │           │             │
  "拿杯子"   "放咖啡粉"   "倒水"      "搅拌"
    │           │           │             │
   VLA         VLA         VLA           VLA
    │           │           │             │
  低层控制   低层控制     低层控制      低层控制
```

### 关键工作
- **SayCan**: LLM 规划 + 可行性打分
- **Code as Policies**: LLM 生成机器人控制代码
- **Inner Monologue**: 执行中的自我对话和纠错
- **π0.5**: 内置高层推理的 VLA

## 9.5 VLA Foundry: 统一框架

Toyota Research Institute (2026) 发布的统一训练框架：

- 将 LLM、VLM、VLA 训练统一在同一代码库
- 支持从零训练和利用预训练骨干
- 在 LBM Eval 仿真器上评估
- 模型和权重发布在 Hugging Face

## 9.6 开放挑战

| 挑战 | 现状 | 难度 |
|------|------|------|
| 数据效率 | 仍需数百次演示 | ⭐⭐⭐⭐ |
| 泛化能力 | 对新物体/场景泛化有限 | ⭐⭐⭐⭐⭐ |
| 安全性 | 缺乏形式化安全保证 | ⭐⭐⭐⭐⭐ |
| 长程推理 | 多步任务仍然困难 | ⭐⭐⭐⭐ |
| 实时性 | 大模型推理延迟高 | ⭐⭐⭐ |
| 多模态触觉 | 触觉信息利用不足 | ⭐⭐⭐ |
| 可解释性 | 黑箱决策难以调试 | ⭐⭐⭐⭐ |

## 9.7 论文复现指南

选择一篇前沿论文，尝试复现其关键实验：

### 推荐论文（按难度排序）
1. **入门**: SmolVLA 在新任务上微调 (有完整代码)
2. **中等**: OpenVLA LoRA 微调 + 评估 (有代码，需调参)
3. **进阶**: 实现 Action Chunking Transformer (ACT) from scratch
4. **挑战**: 复现 RLinf-VLA 的 RL 训练流程

### 复现步骤
```
1. 精读论文 (特别是方法部分和附录)
2. 阅读官方代码库
3. 准备数据和环境
4. 先复现推理，再复现训练
5. 对比官方报告的数值
6. 记录发现和困难
```

## 实验

| 实验 | 文件 | 硬件 | 时间 |
|------|------|------|------|
| 论文复现 | `notebooks/01_paper_reproduction.ipynb` | ☁️ GPU | 5-10 hours |
| 前沿方法实验 | `notebooks/02_frontier_experiments.ipynb` | ☁️ GPU | 5-10 hours |

## 阅读材料

### 世界模型
1. [Dreamer V3](https://arxiv.org/abs/2301.04104)
2. [UniSim](https://arxiv.org/abs/2310.06680)

### VLA + RL
3. [RLinf-VLA](https://arxiv.org/abs/2510.06710)
4. [OmniVLA-RL](https://arxiv.org/abs/2604.17706)
5. [Green-VLA](https://www.emergentmind.com/papers/2602.00919)

### 规划
6. [SayCan](https://arxiv.org/abs/2204.01691)
7. [Code as Policies](https://arxiv.org/abs/2209.07753)

### 统一框架
8. [VLA Foundry](https://arxiv.org/abs/2604.19728)
