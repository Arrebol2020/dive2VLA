# 第七章：VLA 训练实战

> 从理论到实践——亲手训练和微调 VLA 模型。

## 硬件需求
- ☁️ **本章大部分实验需要远程 GPU（建议 ≥16GB 显存；更大更好）**
- ✅ 代码理解和小规模实验可在本地进行

## 7.1 训练范式总览

### VLA 训练的三个阶段

```
阶段一：预训练 VLM              阶段二：VLA 预训练           阶段三：任务微调
(通常使用现成的)                (大规模多机器人数据)          (特定机器人+任务)
                    
数十亿图文对                    百万级 episodes              50-200 episodes
→ 视觉语言理解                  → 通用机器人策略              → 专用策略

需要: 数千 GPU·hours            需要: 数百 GPU·hours         需要: 数小时 (1 GPU)
      我们不需要做                     通常用预训练权重             ← 我们重点做这个
```

### 微调策略

| 方法 | 可训练参数 | 显存需求 | 效果 |
|------|-----------|---------|------|
| 全参数微调 | 100% | 极高 (>40GB) | 最好 |
| LoRA | 1-5% | 中 (16-24GB) | 接近全参 |
| QLoRA | 1-5% (量化底座) | 低 (8-16GB) | 略低于 LoRA |
| 冻结骨干 | <10% | 低 | 视任务而定 |

## 7.2 Behavior Cloning 训练流程

最基础的 VLA 训练方式——监督学习：

```python
# 伪代码：BC 训练循环
for epoch in range(num_epochs):
    for batch in dataloader:
        images = batch["observation.images"]      # [B, C, H, W]
        states = batch["observation.state"]        # [B, state_dim]
        instructions = batch["language_instruction"]
        target_actions = batch["action"]            # [B, action_dim]
        
        # 前向传播
        predicted_actions = vla_model(images, instructions, states)
        
        # 计算损失
        loss = mse_loss(predicted_actions, target_actions)  # 连续动作
        # 或 cross_entropy(predicted_tokens, target_tokens)  # 离散化
        
        # 反向传播
        loss.backward()
        optimizer.step()
```

- **实验**: `notebooks/01_bc_basics.ipynb`

## 7.3 SmolVLA 微调 (LeRobot 框架)

SmolVLA (450M) 是最适合入门的 VLA 模型——参数少、训练快。

### 环境准备
```bash
pip install lerobot transformers accelerate
```

### 使用 LeRobot 训练

```bash
# 在 LIBERO 基准上微调 SmolVLA
python -m lerobot.scripts.train \
    --policy.type=smolvla \
    --dataset.repo_id=lerobot/libero_object_no_noops \
    --dataset.episodes="[0,1,2,3,4]" \
    --training.num_steps=20000 \
    --training.batch_size=8 \
    --training.lr=1e-4 \
    --output_dir=outputs/smolvla_libero
```

### 训练配置关键参数
- **学习率**: 1e-4 到 5e-5 (余弦退火)
- **批量大小**: 8-32 (取决于显存)
- **训练步数**: 20K-50K (小数据集) 
- **Action Chunk 长度**: 16-32

- **实验**: `notebooks/02_smolvla_finetune.ipynb`
- **代码**: `code/train_smolvla.py`

## 7.4 OpenVLA LoRA 微调

OpenVLA (7B) 完整微调需要 >40GB 显存，但 LoRA 可以显著降低需求。

### LoRA 原理
```
原始权重 W (冻结)
         ↓
输出 = W·x + ΔW·x
              ↑
        ΔW = A·B  (低秩分解，A: d×r, B: r×d, r<<d)
        只训练 A 和 B
```

### 配置
```python
from peft import LoraConfig

lora_config = LoraConfig(
    r=32,                          # 秩
    lora_alpha=32,                 # 缩放因子
    target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
    lora_dropout=0.05,
)
```

### 训练

```bash
# OpenVLA LoRA 微调 (需要 ~16GB 显存)
python code/train_openvla_lora.py \
    --model_id="openvla/openvla-7b" \
    --dataset="lerobot/aloha_sim_insertion_human_image" \
    --lora_rank=32 \
    --batch_size=4 \
    --num_steps=10000 \
    --lr=2e-5
```

- **实验**: `notebooks/03_openvla_lora.ipynb`
- **代码**: `code/train_openvla_lora.py`

## 7.5 π0 微调 (openpi 框架)

Physical Intelligence 提供了 openpi 框架，支持 π0 的微调。

### 安装
```bash
git clone https://github.com/Physical-Intelligence/openpi.git
cd openpi
pip install -e .
```

### 数据准备 (LeRobot 格式)
```python
# 将数据转换为 openpi 兼容格式
from openpi.data import LeRobotDataAdapter

adapter = LeRobotDataAdapter(
    dataset_repo_id="your_dataset",
    action_key="action",
    state_key="observation.state",
)
```

### 训练

```bash
# π0 微调 (需要 ~22.5GB+ 显存 for LoRA)
python train.py \
    --config=pi0_finetune \
    --dataset=your_dataset \
    --num_steps=30000
```

- **实验**: `notebooks/04_pi0_finetune.ipynb`

## 7.6 训练技巧与调参

### 常见问题及解决

| 问题 | 症状 | 解决方案 |
|------|------|---------|
| 过拟合 | 训练 loss 降低但评估变差 | 早停、数据增强、增大 dropout |
| 动作抖动 | 执行时动作不平滑 | 增大 action chunk、EMA、低通滤波 |
| 分布偏移 | 小错误累积为大失败 | DAgger、增加失败恢复数据 |
| 显存不足 | OOM 错误 | 减小 batch size、梯度累积、混合精度 |

### 评估指标
- **成功率 (Success Rate)**: 最重要的指标
- **轨迹相似度**: 与专家轨迹的 DTW 距离
- **推理延迟**: 每步推理时间 (影响控制频率)

### 训练监控 (W&B)
```python
import wandb
wandb.init(project="dive2vla", name="smolvla-libero")

# 训练中记录
wandb.log({
    "loss": loss.item(),
    "lr": scheduler.get_last_lr()[0],
    "success_rate": eval_result,
})
```

## 实验列表

| 实验 | 文件 | 硬件 | 时间 |
|------|------|------|------|
| BC 基础训练 | `notebooks/01_bc_basics.ipynb` | GPU | 1.5 hours |
| SmolVLA 微调 | `notebooks/02_smolvla_finetune.ipynb` | ☁️ GPU | 3 hours |
| OpenVLA LoRA | `notebooks/03_openvla_lora.ipynb` | ☁️ GPU | 3 hours |
| π0 微调 | `notebooks/04_pi0_finetune.ipynb` | ☁️ GPU | 3 hours |

## 阅读材料

1. [LoRA 论文](https://arxiv.org/abs/2106.09685)
2. [LeRobot 训练文档](https://huggingface.co/docs/lerobot/il_robots)
3. [openpi README](https://github.com/Physical-Intelligence/openpi)
4. [SmolVLA 训练指南](https://huggingface.co/docs/lerobot/smolvla)
