# 第四章：感知与语言基础

> VLA 模型 = 视觉编码器 + 语言模型 + 动作解码器。本章深入理解前两个组件。

## 硬件需求
- ✅ 大部分实验可在本地运行（注意显存管理）
- 部分大模型推理可能需要 CPU 模式或量化

## 4.1 Vision Transformer (ViT)

### 核心思想
将图像分割成 patches，像处理文本 token 一样处理图像：

```
图像 (224×224×3)
    ↓ 分割为 16×16 patches
14×14 = 196 个 patches
    ↓ 线性投影
196 个 token embeddings
    ↓ + 位置编码
    ↓ Transformer Encoder
    ↓
图像特征
```

### 关键参数
- **Patch Size**: 通常 14×14 或 16×16
- **Hidden Dim**: ViT-B=768, ViT-L=1024, ViT-H=1280
- **Layers**: ViT-B=12, ViT-L=24, ViT-H=32

## 4.2 视觉基础模型

### CLIP (Contrastive Language-Image Pre-training)
- OpenAI 提出的视觉-语言对齐模型
- 对比学习：让匹配的图文对靠近，不匹配的远离
- 零样本分类、检索能力强
- **VLA 中的作用**: 提供语义对齐的视觉特征

### SigLIP (Sigmoid Loss for Language-Image Pre-training)
- Google 提出的 CLIP 改进版
- 用 Sigmoid 替代 Softmax，去除对 batch size 的依赖
- **OpenVLA 使用 SigLIP 作为视觉编码器之一**

### DINOv2
- Meta 的自监督视觉模型
- 不需要文本监督，纯视觉自监督
- 擅长局部特征、空间理解
- **OpenVLA 使用 DINOv2 + SigLIP 双编码器**

```python
# 用 DINOv2 提取特征
import torch
from transformers import AutoModel, AutoImageProcessor

processor = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
model = AutoModel.from_pretrained("facebook/dinov2-base")

inputs = processor(images=image, return_tensors="pt")
with torch.no_grad():
    features = model(**inputs).last_hidden_state  # [1, 257, 768]
```

- **实验**: `notebooks/01_clip_zero_shot.ipynb`
- **实验**: `notebooks/02_dinov2_features.ipynb`

## 4.3 大语言模型基础

### Transformer 核心

```
输入 tokens → Embedding → [Self-Attention + FFN] × N → 输出
```

**Self-Attention 机制**:
- Q (Query), K (Key), V (Value) 三个投影
- Attention(Q,K,V) = softmax(QK^T / √d) · V
- 每个 token 可以关注到所有其他 token

### Decoder-only 架构 (GPT 风格)
- 自回归生成：逐 token 预测
- Causal Mask：只能看到之前的 token
- **大多数 VLA 模型基于此架构**

### 关键模型
| 模型 | 参数量 | 特点 | VLA 中的使用 |
|------|--------|------|-------------|
| Llama 2/3 | 7B-70B | Meta 开源 | OpenVLA 的语言骨干 |
| PaLM | 540B | Google | RT-2 的骨干 |
| SmolLM | 135M-1.7B | HuggingFace | SmolVLA 的语言骨干 |
| Qwen2.5 | 0.5B-72B | 阿里 | 多个中国 VLA 项目 |

## 4.4 多模态模型 (VLM)

### 从单模态到多模态

```
CLIP (对齐)  →  LLaVA (理解)  →  VLA (行动)
图文匹配        看图说话          看图做事
```

### VLM 架构模式

**方式一：交叉注意力 (Cross-Attention)**
- 视觉特征作为 KV，语言特征作为 Q
- Flamingo, SmolVLA 使用此方式

**方式二：前缀拼接 (Prefix)**
- 将视觉 token 拼接在语言 token 前面
- LLaVA, OpenVLA 使用此方式

```
[视觉tokens] [语言tokens] → Transformer → [输出tokens]
```

- **实验**: `notebooks/03_vlm_inference.ipynb`

## 4.5 从 VLM 到 VLA 的关键一步

VLM 输出**文本**，VLA 输出**动作**。这个跨越如何实现？

### 方法一：动作离散化 (OpenVLA, RT-2)
- 将连续动作离散化为 token
- 例如：关节角度 0.5rad → token #256
- 优点：可以直接复用语言模型的生成能力
- 缺点：精度损失，无法表示多模态分布

### 方法二：扩散/Flow (π0, SmolVLA)
- 在 Transformer 特征上接一个扩散/Flow 解码器
- 输出连续动作序列 (Action Chunk)
- 优点：精度高，可以表示多模态分布
- 缺点：推理需要多步去噪

→ 这将是第五章的重点！

## 实验列表

| 实验 | 文件 | 硬件 | 时间 |
|------|------|------|------|
| CLIP 零样本检测 | `notebooks/01_clip_zero_shot.ipynb` | GPU (2GB够) | 45 min |
| DINOv2 特征可视化 | `notebooks/02_dinov2_features.ipynb` | GPU | 45 min |
| VLM 推理体验 | `notebooks/03_vlm_inference.ipynb` | GPU/CPU | 1 hour |
| Attention 可视化 | `notebooks/04_attention_viz.ipynb` | CPU | 30 min |

## 阅读材料

### 必读
1. [An Image is Worth 16x16 Words (ViT)](https://arxiv.org/abs/2010.11929)
2. [CLIP](https://arxiv.org/abs/2103.00020)
3. [Attention Is All You Need](https://arxiv.org/abs/1706.03762) — Transformer 原始论文

### 推荐
4. [DINOv2](https://arxiv.org/abs/2304.07193)
5. [LLaVA](https://arxiv.org/abs/2304.08485)
6. [The Illustrated Transformer](http://jalammar.github.io/illustrated-transformer/) — 可视化讲解
