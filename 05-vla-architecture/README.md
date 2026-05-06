# 第五章：VLA 模型架构解析

> 本章是课程的核心——深入拆解 4 个代表性 VLA 模型的架构设计。

## 硬件需求
- ✅ 源码阅读、架构理解：本地
- ✅ SmolVLA 推理 (量化)：本地可尝试
- ☁️ OpenVLA / π0 推理：建议云 GPU

## 5.1 RT-2: VLA 的开创者

### 核心思想
"如果 VLM 能理解图像并生成文本，那它也能理解机器人观测并生成动作。"

### 架构
```
摄像头图像 + 语言指令
       ↓
   PaLM-E (55B VLM)
       ↓
  文本 token 输出
       ↓
  将特殊 token 映射回连续动作
       ↓
  [x, y, z, rx, ry, rz, gripper]
```

### 动作离散化
- 将每个动作维度的范围 [-1, 1] 均匀分为 256 个 bin
- 每个 bin 对应一个特殊 token
- 7 个动作维度 → 7 个 token
- 损失函数：标准的交叉熵 (next-token prediction)

### 优点与局限
- ✅ 完全复用 VLM 架构，无需额外模块
- ✅ 继承了 VLM 的推理和泛化能力
- ❌ 动作离散化损失精度
- ❌ 无法表示多模态动作分布
- ❌ 模型巨大（55B），无法部署到机器人端

## 5.2 OpenVLA: 开源 VLA 标杆

### 架构详解

```
┌─────────────────────────────────────────────┐
│                 OpenVLA (7B)                 │
│                                             │
│  ┌─────────┐  ┌─────────┐                  │
│  │ SigLIP  │  │ DINOv2  │  双视觉编码器     │
│  │ (ViT)   │  │ (ViT)   │                  │
│  └────┬────┘  └────┬────┘                  │
│       │            │                        │
│       └─────┬──────┘                        │
│             │ 特征融合 (MLP Projector)        │
│             ↓                               │
│  ┌──────────────────────┐                   │
│  │   Llama 2 7B         │                   │
│  │   (语言模型骨干)       │  ← 语言指令 tokens │
│  └──────────┬───────────┘                   │
│             │                               │
│             ↓                               │
│     动作 token 预测 (256 bins × 7 dims)      │
└─────────────────────────────────────────────┘
```

### 关键设计选择
1. **双视觉编码器**: SigLIP (语义) + DINOv2 (空间)，互补
2. **基于 Prismatic VLM**: 在已训练好的 VLM 基础上继续训练
3. **离散化动作**: 沿用 RT-2 的方案，256 bins
4. **训练数据**: Open X-Embodiment (970K episodes, 70+ 机器人)

### 推理流程
```python
# 伪代码
image = robot.get_image()           # [3, 224, 224]
instruction = "pick up the red block"

# 编码
vis_tokens = fuse(siglip(image), dinov2(image))  # 视觉 tokens
lang_tokens = tokenize(instruction)               # 语言 tokens
input_tokens = concat(vis_tokens, lang_tokens)

# 自回归生成 7 个动作 tokens
action_tokens = llm.generate(input_tokens, max_new_tokens=7)

# 解码为连续动作
action = dequantize(action_tokens)  # [7] 连续值
robot.execute(action)
```

- **实验**: `notebooks/01_openvla_code_reading.ipynb`

## 5.3 π0: Flow Matching 范式

### 核心创新
π0 不再将动作离散化为 token，而是使用 **Flow Matching** 直接生成连续动作序列。

### Flow Matching 直觉

```
噪声动作 (t=0)  →→→→  向量场引导  →→→→  干净动作 (t=1)
  随机采样          学习的流场           精确动作
```

类似扩散模型，但是：
- 扩散：学习噪声预测 → 迭代去噪
- Flow：学习速度场 → ODE 求解（更稳定，更快）

### 架构

```
┌──────────────────────────────────────────────┐
│                    π0                         │
│                                              │
│  图像 → 视觉编码器 → 视觉 tokens              │
│  语言 → 语言编码器 → 语言 tokens              │
│  机器人状态 → 状态编码 → 状态 tokens           │
│                                              │
│  [视觉 | 语言 | 状态 | 噪声动作]              │
│            ↓                                 │
│     Transformer (因果注意力)                   │
│            ↓                                 │
│     预测速度场 v(x_t, t)                      │
│            ↓                                 │
│     ODE 积分得到动作序列                       │
│     → Action Chunk [a_1, a_2, ..., a_H]      │
└──────────────────────────────────────────────┘
```

### Action Chunking
- 一次预测未来 H 步动作（通常 H=16 或 32）
- 比逐步预测更平滑、更连贯
- 减少了推理次数，提高实时性

### π0.5 的改进
- 知识隔离 (Knowledge Insulation)：更好地保留 VLM 推理能力
- 开放世界泛化能力增强
- openpi 仓库提供开源实现

## 5.4 SmolVLA: 小而美

### 设计哲学
"不是每个机器人都需要 7B 参数的大脑。"

### 架构

```
┌─────────────────────────────────────────┐
│            SmolVLA (450M)               │
│                                         │
│  图像 → SigLIP → 视觉 tokens            │
│           ↓ 视觉 token 压缩             │
│  语言 → SmolLM → 语言 tokens            │
│                                         │
│  交叉注意力 + 自注意力（交替层）           │
│           ↓                             │
│  Flow Matching 动作头                    │
│           ↓                             │
│  Action Chunk [a_1, ..., a_H]           │
└─────────────────────────────────────────┘
```

### 关键优化
1. **视觉 Token 压缩**: 减少视觉 token 数量，降低计算量
2. **交叉注意力**: 比前缀拼接更高效
3. **Layer Skipping**: 推理时跳过部分层加速
4. **异步推理**: 感知和动作生成解耦

### 与其他模型的对比

| | RT-2 | OpenVLA | π0 | SmolVLA |
|------|------|---------|-----|---------|
| 参数量 | 55B | 7B | ~3B | 450M |
| 动作方式 | 离散 token | 离散 token | Flow | Flow |
| 推理速度 | ~1Hz | ~5Hz | ~10Hz | ~30Hz |
| 消费级 GPU | ❌ | 量化后 ✅ | LoRA ✅ | ✅ |
| 开源 | ❌ | ✅ | ✅ | ✅ |

- **实验**: `notebooks/02_smolvla_inference.ipynb`
- **实验**: `notebooks/03_action_representations.ipynb`

## 5.5 深入：动作表示方法

### 方法对比

| 方法 | 代表 | 原理 | 优点 | 缺点 |
|------|------|------|------|------|
| 离散化 | RT-2, OpenVLA | 连续→离散 token | 简单，复用 LM | 精度损失 |
| 扩散 (Diffusion) | Octo, DDPM | 迭代去噪 | 多模态分布 | 推理慢 |
| Flow Matching | π0, SmolVLA | ODE 速度场 | 快，稳定 | 较新，工具少 |
| GMM | ACT | 高斯混合模型 | 快速推理 | 表达力受限 |

- **实验**: `notebooks/03_action_representations.ipynb`

## 实验列表

| 实验 | 文件 | 硬件 | 时间 |
|------|------|------|------|
| OpenVLA 源码阅读 | `notebooks/01_openvla_code_reading.ipynb` | CPU | 2 hours |
| SmolVLA 推理 | `notebooks/02_smolvla_inference.ipynb` | GPU | 1.5 hours |
| 动作表示对比 | `notebooks/03_action_representations.ipynb` | CPU/GPU | 1.5 hours |
| π0 架构分析 | `notebooks/04_pi0_architecture.ipynb` | CPU | 1.5 hours |

## 阅读材料

### 必读
1. [OpenVLA 论文](https://arxiv.org/abs/2406.09246)
2. [π0 博客](https://www.physicalintelligence.company/blog/pi0)
3. [SmolVLA 论文](https://huggingface.co/papers/2506.01844)

### 推荐
4. [Flow Matching 教程](https://arxiv.org/abs/2210.02747)
5. [Action Chunking with Transformers (ACT)](https://arxiv.org/abs/2304.13705)
6. [VLA 模型对比指南 (2026)](https://www.roboticscenter.ai/guides/vla-models-comparison)
