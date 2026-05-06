# 第六章：数据工程

> 数据是 VLA 模型的燃料。本章深入理解机器人学习的数据生态。

## 硬件需求
- ✅ 数据探索和可视化：本地
- ☁️ 大规模数据处理：建议云服务器

## 6.1 机器人数据全景

### 与传统 AI 数据的区别

| 维度 | NLP/CV 数据 | 机器人数据 |
|------|------------|-----------|
| 获取成本 | 低（爬虫、众包） | 极高（遥操作、物理采集） |
| 规模 | 数十亿样本 | 数万~数百万 episodes |
| 格式 | 统一（文本、图像） | 异构（不同机器人、传感器） |
| 时序性 | 弱 | 强（每步都依赖上一步） |
| 标注 | 人工标注 | 动作本身就是标注 |

### 数据稀缺问题
- ImageNet: 1400 万张图片
- Open X-Embodiment: ~200 万 episodes（但来自 70+ 不同机器人）
- 每个具体机器人+任务的数据仍然很少

## 6.2 Open X-Embodiment

Google DeepMind 联合 33 个机构发布的最大机器人数据集：

- **规模**: ~200 万 episodes
- **来源**: 70+ 种不同机器人
- **格式**: RLDS (Reinforcement Learning Datasets)
- **用途**: RT-2-X, OpenVLA 的训练数据

### 数据格式
每个 episode 包含：
```python
{
    "steps": [
        {
            "observation": {
                "image": np.ndarray,          # RGB 图像
                "state": np.ndarray,           # 机器人状态
            },
            "action": np.ndarray,              # 执行的动作
            "reward": float,
            "language_instruction": str,        # 自然语言指令
        },
        ...
    ]
}
```

## 6.3 LeRobot 数据格式 (v3.0)

Hugging Face 的 LeRobot 框架定义了统一的数据格式：

### 目录结构
```
dataset/
├── meta/
│   ├── info.json           # 元数据 (fps, 维度, etc.)
│   ├── episodes.jsonl       # episode 索引
│   └── stats.json          # 归一化统计量
├── data/
│   └── train-*.parquet     # 表格数据 (状态, 动作)
└── videos/
    └── observation.images.top/
        └── train-*.mp4     # 视频数据
```

### v3.0 关键改进
- 多 episode 合并存储（减少文件数）
- 流式加载支持 (`StreamingLeRobotDataset`)
- 标准化的 Parquet + MP4 格式

```python
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

# 加载数据集
dataset = LeRobotDataset("lerobot/aloha_sim_insertion_human_image")

# 查看一条数据
sample = dataset[0]
print(sample.keys())
# dict_keys(['observation.images.top', 'observation.state', 'action', ...])
```

- **实验**: `notebooks/01_explore_lerobot.ipynb`

## 6.4 数据采集：遥操作

### 遥操作方式

| 方式 | 设备 | 特点 |
|------|------|------|
| 领导者-跟随者 | 两个相同机械臂 | 直觉，低延迟 |
| VR 控制器 | Quest, Vision Pro | 灵活，全身 |
| 键盘/手柄 | 标准外设 | 低成本，但不直觉 |
| 手机 APP | 智能手机 | 便携 |

### 数据质量
- **一致性**: 多个演示者的风格差异
- **覆盖率**: 需要覆盖任务的各种初始条件
- **失败数据**: 适量的失败数据可以提高鲁棒性
- **通常需要 50-200 个高质量 episodes 做微调**

## 6.5 数据预处理

### 标准预处理流程

```
原始数据
  ↓ 时间对齐（对齐不同传感器的时间戳）
  ↓ 图像处理（resize, crop, 颜色增强）
  ↓ 动作标准化（归一化到 [-1, 1] 或标准化）
  ↓ 数据增强（随机裁剪、颜色抖动、背景替换）
  ↓ 格式转换（转为 LeRobot 格式）
处理后数据
```

### 动作空间标准化

```python
# 常用方法
# 1. Min-Max 归一化
action_norm = (action - action_min) / (action_max - action_min) * 2 - 1

# 2. Z-Score 标准化
action_norm = (action - action_mean) / action_std
```

- **实验**: `notebooks/02_data_preprocessing.ipynb`

## 6.6 构建自定义数据管线

学习如何将自己的数据转换为 LeRobot 格式：

1. 定义数据 schema
2. 录制/收集数据
3. 转换为 Parquet + MP4
4. 计算统计量
5. 上传到 Hugging Face Hub

- **实验**: `notebooks/03_custom_dataset.ipynb`

## 实验列表

| 实验 | 文件 | 硬件 | 时间 |
|------|------|------|------|
| 探索 LeRobot 数据集 | `notebooks/01_explore_lerobot.ipynb` | CPU | 1 hour |
| 数据预处理 | `notebooks/02_data_preprocessing.ipynb` | CPU | 1 hour |
| 构建自定义数据集 | `notebooks/03_custom_dataset.ipynb` | CPU | 1.5 hours |

## 阅读材料

1. [Open X-Embodiment](https://robotics-transformer-x.github.io/)
2. [LeRobot Dataset v3.0](https://huggingface.co/docs/lerobot/lerobot-dataset-v3)
3. [DROID 数据集](https://droid-dataset.github.io/)
4. [RoboTurk: 众包机器人数据](https://arxiv.org/abs/1811.02790)
