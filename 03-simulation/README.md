# 第三章：仿真环境实战

> 仿真是具身智能研究的基石——在虚拟世界中试错，比在真实世界中便宜一万倍。

## 硬件需求
- ✅ MuJoCo 相关实验：本地可跑
- ☁️ Isaac Lab 实验：建议使用云 GPU

## 3.1 为什么需要仿真？

| 优势 | 说明 |
|------|------|
| 安全 | 机器人不会损坏，可以大胆试错 |
| 速度 | 可以并行数千个环境，加速数据收集 |
| 成本 | 无需购买昂贵的实体机器人 |
| 可复现 | 精确控制实验条件 |
| 多样性 | 轻松变换场景、物体、光照 |

### 主流仿真平台对比

| 平台 | GPU 加速 | 许可证 | 适合场景 |
|------|---------|--------|----------|
| MuJoCo | CPU (MJX: GPU) | Apache 2.0 | RL 训练、接触丰富的操作 |
| Isaac Lab | ✅ (原生) | BSD-3 | 大规模并行训练 |
| PyBullet | CPU | zlib | 快速原型 |
| Sapien | ✅ | MIT | 操作任务 |
| RoboCasa | 基于 MuJoCo | MIT | 家庭场景 |

## 3.2 MuJoCo 入门

### 安装与验证

```python
import mujoco
import mujoco.viewer

# 加载内置模型
model = mujoco.MjModel.from_xml_path("scene.xml")
data = mujoco.MjData(model)

# 仿真一步
mujoco.mj_step(model, data)

# 可视化 (本地有显示器时)
mujoco.viewer.launch(model, data)
```

### MJCF 模型格式

MuJoCo 使用 XML 描述物理场景：

```xml
<mujoco>
  <worldbody>
    <light diffuse=".5 .5 .5" pos="0 0 3" dir="0 0 -1"/>
    <geom type="plane" size="1 1 0.1" rgba=".9 .9 .9 1"/>
    <body name="box" pos="0 0 1">
      <joint type="free"/>
      <geom type="box" size=".1 .1 .1" rgba="1 0 0 1" mass="1"/>
    </body>
  </worldbody>
</mujoco>
```

- **实验**: `notebooks/01_mujoco_basics.ipynb`

## 3.3 Gymnasium 接口

Gymnasium 提供了标准化的 RL 环境接口：

```python
import gymnasium as gym

env = gym.make("Ant-v5", render_mode="human")
obs, info = env.reset()

for _ in range(1000):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        obs, info = env.reset()

env.close()
```

### 关键 MuJoCo 环境

| 环境 | 动作维度 | 观测维度 | 难度 | 说明 |
|------|---------|---------|------|------|
| InvertedPendulum-v5 | 1 | 4 | ⭐ | 倒立摆平衡 |
| HalfCheetah-v5 | 6 | 17 | ⭐⭐ | 二维奔跑 |
| Ant-v5 | 8 | 27 | ⭐⭐⭐ | 四足运动 |
| Humanoid-v5 | 17 | 376 | ⭐⭐⭐⭐ | 人形步行 |

- **实验**: `notebooks/02_gymnasium_mujoco.ipynb`

## 3.4 用 PPO 训练 Ant 四足运动

完整的训练流程：

1. 创建向量化环境（并行多个环境加速采样）
2. 实现 PPO 算法
3. 训练并记录学习曲线
4. 渲染训练好的策略

- **实验**: `notebooks/03_train_ant_ppo.ipynb`
- **代码**: `code/train_ant.py`

## 3.5 自定义 MuJoCo 环境

学习创建自己的任务环境：

1. 编写 MJCF 模型文件
2. 继承 `gymnasium.Env` 实现环境类
3. 定义观测空间、动作空间、奖励函数
4. 注册到 Gymnasium

- **实验**: `notebooks/04_custom_env.ipynb`

## 3.6 [进阶] Isaac Lab (☁️)

Isaac Lab 基于 NVIDIA Isaac Sim，提供 GPU 加速的并行仿真：

```bash
# 在云服务器上安装 Isaac Lab
# 参考: https://isaac-sim.github.io/IsaacLab/

# 训练 Ant 运动
python scripts/reinforcement_learning/skrl/train.py --task=Isaac-Ant-v0
```

- 可以同时运行 4096 个并行环境
- 训练速度比 CPU MuJoCo 快 100x+
- **实验**: `notebooks/05_isaac_lab.ipynb` (☁️)

## 实验列表

| 实验 | 文件 | 硬件 | 时间 |
|------|------|------|------|
| MuJoCo 基础 | `notebooks/01_mujoco_basics.ipynb` | CPU | 30 min |
| Gymnasium MuJoCo 环境 | `notebooks/02_gymnasium_mujoco.ipynb` | CPU | 45 min |
| PPO 训练 Ant | `notebooks/03_train_ant_ppo.ipynb` | CPU/GPU | 2 hours |
| 自定义 MuJoCo 环境 | `notebooks/04_custom_env.ipynb` | CPU | 1 hour |
| Isaac Lab 入门 | `notebooks/05_isaac_lab.ipynb` | ☁️ GPU | 2 hours |

## 阅读材料

1. [MuJoCo Documentation](https://mujoco.readthedocs.io/)
2. [Gymnasium Documentation](https://gymnasium.farama.org/)
3. [MuJoCo Complete Guide 2026](https://robosynx.com/learn/mujoco)
4. [Isaac Lab Quickstart](https://isaac-sim.github.io/IsaacLab/v2.2.0/source/setup/quickstart.html)
