# 第零章：环境配置

> 工欲善其事，必先利其器。本章帮你搭建完整的学习环境。

## 本地环境（推荐：CPU 或小显存 GPU 也可）

### 1. 安装 Conda

推荐使用 [Miniforge](https://github.com/conda-forge/miniforge)（轻量版 Conda）：

```bash
# Windows: 下载并运行 Miniforge3 安装包
# https://github.com/conda-forge/miniforge/releases

# 验证安装
conda --version
```

### 2. 创建项目环境

```bash
conda create -n dive2vla python=3.11 -y
conda activate dive2vla
```

### 3. 安装 PyTorch（CUDA 版）

如果你有 NVIDIA GPU（无论型号），建议安装 CUDA 版 PyTorch；小显存（如 ≤4GB）需要特别注意 batch size、分辨率与是否启用量化：

```bash
# 安装 PyTorch with CUDA 12.1
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### 4. 验证 GPU

```python
import torch
print(f"PyTorch: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"显存: {torch.cuda.get_device_properties(0).total_mem / 1024**3:.1f} GB")
```

### 5. 安装基础依赖

```bash
# 回到项目根目录
cd dive2VLA
pip install -r requirements.txt
```

### 6. 安装 MuJoCo

```bash
pip install mujoco
pip install gymnasium[mujoco]

# 验证
python -c "import mujoco; print(f'MuJoCo: {mujoco.__version__}')"
```

## 远程 GPU 环境（可选，推荐 ≥16GB 显存）

### 1. SSH 配置

在本地 `~/.ssh/config` 中添加：

```
Host gpu-cloud
    HostName <你的服务器IP>
    User <用户名>
    Port 22
    IdentityFile ~/.ssh/id_rsa
    # 保持连接
    ServerAliveInterval 60
    ServerAliveCountMax 3
```

### 2. VS Code 远程开发

1. 安装 VS Code 的 **Remote - SSH** 扩展
2. `Ctrl+Shift+P` → `Remote-SSH: Connect to Host` → 选择 `gpu-cloud`
3. 在远程服务器上克隆仓库并安装环境

### 3. 云服务器环境搭建

```bash
# SSH 登录
ssh gpu-cloud

# 克隆项目
git clone <你的仓库地址>
cd dive2VLA

# 创建环境
conda create -n dive2vla python=3.11 -y
conda activate dive2vla

# 安装完整依赖（包括训练相关）
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt

# 安装训练相关库
pip install transformers accelerate peft bitsandbytes wandb
pip install lerobot
```

### 4. 无显示器的仿真渲染

云服务器通常没有显示器，需要配置 offscreen 渲染：

```bash
# 安装 EGL 支持
sudo apt-get install -y libegl1-mesa-dev libgl1-mesa-dev libgles2-mesa-dev

# 设置环境变量
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl

# 写入 .bashrc
echo 'export MUJOCO_GL=egl' >> ~/.bashrc
echo 'export PYOPENGL_PLATFORM=egl' >> ~/.bashrc
```

### 5. Jupyter 远程访问

```bash
# 在云服务器上启动 Jupyter
jupyter notebook --no-browser --port=8888

# 在本地建立 SSH 隧道
ssh -N -L 8888:localhost:8888 gpu-cloud

# 本地浏览器打开 http://localhost:8888
```

## 验证检查清单

运行以下脚本验证环境是否就绪：

```bash
python 00-setup/check_env.py
```

## 常见问题

### Q: 本地显存不够怎么办？
A: 本课程会标注每个实验的大致显存需求。大部分基础实验（RL、MuJoCo）几乎不吃显存；涉及 VLA 大模型推理/微调时，优先使用量化（INT4/INT8）、LoRA/QLoRA、减小 batch size，或迁移到远程 GPU。

### Q: 没有云服务器怎么办？
A: 第0-4章完全可以在本地完成。第5-9章的理论部分也不需要 GPU。实验部分可以使用 Google Colab (免费) 或 Kaggle GPU 作为替代。

### Q: Windows 还是 Linux？
A: 本地用 Windows 完全没问题。云服务器通常是 Linux，课程中的 Linux 命令都有说明。
