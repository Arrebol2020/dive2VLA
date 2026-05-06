# 第八章：部署与优化

> 训练好的模型需要在实时控制循环中运行——延迟就是一切。

## 硬件需求
- ✅ 量化推理实验：本地小显存 GPU 可做部分（越大越舒服）
- ☁️ 基准测试和对比实验：建议云 GPU

## 8.1 部署挑战

### 实时控制的约束

```
控制频率   对应延迟    典型应用
─────────────────────────────────
1 Hz       1000ms    简单导航
5 Hz       200ms     粗略操作
10 Hz      100ms     精细操作
30 Hz      33ms      灵巧操作
100 Hz     10ms      力控制
```

VLA 模型的推理延迟通常在 30-500ms，需要优化才能满足实时要求。

### 延迟分解

```
总延迟 = 图像预处理 + 视觉编码 + 语言处理 + 动作解码 + 后处理
         (~5ms)      (~20ms)    (~10ms)    (~50-200ms)  (~2ms)
```

## 8.2 模型量化

### 量化基础

将模型权重从高精度（FP32/FP16）压缩为低精度（INT8/INT4）。

| 精度 | 每参数字节 | 7B 模型大小 | 精度损失 |
|------|-----------|-----------|---------|
| FP32 | 4 bytes | ~28 GB | 无 |
| FP16 | 2 bytes | ~14 GB | 极小 |
| INT8 | 1 byte | ~7 GB | 小 |
| INT4 | 0.5 bytes | ~3.5 GB | 中等 |

### 使用 bitsandbytes 量化

```python
from transformers import AutoModelForCausalLM, BitsAndBytesConfig

# INT4 量化配置
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

# 加载量化模型
model = AutoModelForCausalLM.from_pretrained(
    "openvla/openvla-7b",
    quantization_config=bnb_config,
    device_map="auto",
)
# 7B 模型 INT4: ~3.5GB 显存 → 小显存（如 2GB）通常仍然不够
# 但 SmolVLA (450M) INT4: ~250MB → 轻松运行！
```

### GPTQ 量化
```python
# 更激进的量化方法，需要校准数据
from transformers import GPTQConfig

gptq_config = GPTQConfig(bits=4, dataset="c4", tokenizer=tokenizer)
model = AutoModelForCausalLM.from_pretrained(
    model_id, quantization_config=gptq_config
)
```

- **实验**: `notebooks/01_quantization.ipynb`

## 8.3 推理优化技巧

### KV Cache
- 缓存已计算的 Key 和 Value，避免重复计算
- VLA 模型中特别重要：视觉编码只需做一次

### 静态图优化
```python
# torch.compile (PyTorch 2.0+)
model = torch.compile(model, mode="reduce-overhead")

# 或者导出为 ONNX
torch.onnx.export(model, dummy_input, "model.onnx")
```

### TensorRT (NVIDIA)
```python
# 将 ONNX 转为 TensorRT
import tensorrt as trt
# ... 构建引擎
# 推理速度可提升 2-5x
```

### 半精度推理
```python
model = model.half()  # FP32 → FP16
# 推理速度翻倍，精度损失极小
```

## 8.4 异步推理架构

SmolVLA 提出的异步推理模式——感知和执行解耦：

```
时间 →  t0    t1    t2    t3    t4    t5
        
感知  [编码] ────── [编码] ────── [编码]
                                       
动作         [解码]        [解码]
                                       
执行   a0  a1  a2  a3  a4  a5  a6  a7
       └── chunk1 ──┘  └── chunk2 ──┘
```

- 感知频率可以低于执行频率
- Action Chunk 提供多步动作，填补感知间隙
- 有效推理频率提升 2-3x

## 8.5 边缘部署实践

### SmolVLA 在小显存 GPU 上的部署

```python
# SmolVLA 450M 模型在小显存 GPU 上的部署方案（仅作示例）
import torch
from transformers import AutoModel

model = AutoModel.from_pretrained(
    "HuggingFaceTB/SmolVLA-base",
    torch_dtype=torch.float16,      # 半精度
    device_map="auto",
)

# 推理
with torch.no_grad():
    with torch.cuda.amp.autocast():
        action = model.predict(image, instruction)
```

### 推理延迟基准测试框架

```python
import time

def benchmark_inference(model, image, instruction, n_runs=100):
    # 预热
    for _ in range(10):
        model.predict(image, instruction)
    
    torch.cuda.synchronize()
    times = []
    for _ in range(n_runs):
        start = time.perf_counter()
        model.predict(image, instruction)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    
    return {
        "mean_ms": np.mean(times) * 1000,
        "p50_ms": np.percentile(times, 50) * 1000,
        "p99_ms": np.percentile(times, 99) * 1000,
    }
```

- **实验**: `notebooks/02_inference_benchmark.ipynb`
- **实验**: `notebooks/03_edge_deployment.ipynb`

## 实验列表

| 实验 | 文件 | 硬件 | 时间 |
|------|------|------|------|
| 模型量化对比 | `notebooks/01_quantization.ipynb` | GPU | 1.5 hours |
| 推理延迟基准测试 | `notebooks/02_inference_benchmark.ipynb` | GPU | 1 hour |
| 边缘部署实践 | `notebooks/03_edge_deployment.ipynb` | 本地 GPU | 1.5 hours |

## 阅读材料

1. [bitsandbytes 文档](https://huggingface.co/docs/bitsandbytes)
2. [GPTQ 论文](https://arxiv.org/abs/2210.17323)
3. [TensorRT 文档](https://developer.nvidia.com/tensorrt)
4. [SmolVLA 异步推理](https://huggingface.co/docs/lerobot/smolvla)
