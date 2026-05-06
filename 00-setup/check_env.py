"""
Dive into VLA — 环境检查脚本
运行: python 00-setup/check_env.py
"""

import sys
import importlib


def check(name, import_name=None, min_version=None):
    """检查一个包是否安装"""
    import_name = import_name or name
    try:
        mod = importlib.import_module(import_name)
        version = getattr(mod, "__version__", "unknown")
        status = "✅"
        if min_version and version != "unknown":
            from packaging.version import Version
            if Version(version) < Version(min_version):
                status = "⚠️  (版本过低)"
        print(f"  {status} {name:20s} {version}")
        return True
    except ImportError:
        print(f"  ❌ {name:20s} 未安装")
        return False


def main():
    print("=" * 55)
    print("  Dive into VLA — 环境检查")
    print("=" * 55)

    print(f"\nPython: {sys.version}")
    print(f"平台: {sys.platform}\n")

    # 核心依赖
    print("📦 核心依赖:")
    results = []
    results.append(check("numpy", min_version="1.24"))
    results.append(check("matplotlib"))
    results.append(check("jupyter"))
    results.append(check("tqdm"))

    # PyTorch
    print("\n🔥 PyTorch:")
    has_torch = check("torch", min_version="2.0")
    if has_torch:
        import torch
        if torch.cuda.is_available():
            print(f"  ✅ CUDA: {torch.version.cuda}")
            print(f"  ✅ GPU: {torch.cuda.get_device_name(0)}")
            mem_gb = torch.cuda.get_device_properties(0).total_mem / 1024**3
            print(f"  ✅ 显存: {mem_gb:.1f} GB")
            if mem_gb < 4:
                print("  ⚠️  显存 < 4GB，大模型需使用量化或云 GPU")
        else:
            print("  ⚠️  CUDA 不可用 (将使用 CPU，速度较慢)")
    results.append(has_torch)

    # 强化学习 (Ch02)
    print("\n🎮 强化学习 (第2章):")
    results.append(check("gymnasium"))

    # 仿真 (Ch03)
    print("\n🤖 仿真环境 (第3章):")
    results.append(check("mujoco"))

    # 视觉与语言 (Ch04)
    print("\n👁️  感知与语言 (第4章):")
    check("transformers")
    check("Pillow", "PIL")

    # VLA 训练 (Ch07)
    print("\n🚀 VLA 训练 (第7章, 可选):")
    check("lerobot")
    check("accelerate")
    check("peft")
    check("bitsandbytes")

    # 汇总
    print("\n" + "=" * 55)
    core_ok = all(results)
    if core_ok:
        print("  🎉 核心环境就绪！可以开始学习。")
    else:
        print("  ⚠️  部分核心依赖缺失，请按照 00-setup/README.md 安装。")
    print("=" * 55)


if __name__ == "__main__":
    main()
