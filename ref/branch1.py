"""ref/branch1.py — 支线1「环境配置与 GPU 排障实验室」参考实现
对齐方远专栏第 01、16 讲：
1. 三步 GPU 排障矩阵（硬件 N 卡、驱动 >= 450.80.02、PyTorch CUDA 编译版匹配）
2. 第 16 讲 CUDA_VISIBLE_DEVICES 逻辑编号重映射
"""
import json


def diagnose_env(gpu, driver_ver, cuda_rt, torch_build):
    """返回 torch.cuda.is_available() 布尔值与精准排障结论。"""
    if gpu == "none":
        return {"available": False, "code": "NO_GPU", "reason": "未检测到 NVIDIA GPU（如集显或 Intel Mac），只能运行 CPU 版本。"}
    if driver_ver < 450.80:
        return {"available": False, "code": "OLD_DRIVER", "reason": f"驱动版本 {driver_ver:.2f} 过旧（需 >= 450.80.02 才支持 CUDA 11+）。"}
    if torch_build == "cpu":
        return {"available": False, "code": "CPU_WHEEL", "reason": "误装了 CPU-only 版 PyTorch（pip 默认或未指定 cu118/cu121 源）。"}
    # CUDA 运行时兼容性：驱动决定支持的最高 CUDA；PyTorch 编译 CUDA 不能高于驱动上限
    driver_max_cuda = 12.2 if driver_ver >= 535.0 else (11.8 if driver_ver >= 520.0 else 11.0)
    build_cuda = float(torch_build.replace("cu", "")) / 10.0
    if build_cuda > driver_max_cuda:
        return {"available": False, "code": "CUDA_MISMATCH", "reason": f"PyTorch 依赖 CUDA {build_cuda:.1f}，但当前驱动 {driver_ver:.2f} 最高仅支持 CUDA {driver_max_cuda:.1f}。"}
    return {
        "available": True,
        "code": "OK",
        "reason": f"环境健康！{gpu} + 驱动 {driver_ver:.2f} (上限 CUDA {driver_max_cuda:.1f}) 完美兼容 PyTorch {torch_build}。",
    }


def remap_visible_devices(visible_str):
    phys = [int(x.strip()) for x in visible_str.split(",") if x.strip() != ""]
    return [{"logical": f"cuda:{i}", "physical_gpu": p} for i, p in enumerate(phys)]


def main():
    cases = {
        "healthy_cu118": diagnose_env("RTX 3090", 535.12, 11.8, "cu118"),
        "no_gpu": diagnose_env("none", 0.0, 0.0, "cu118"),
        "old_driver": diagnose_env("RTX 3090", 418.67, 10.1, "cu118"),
        "cpu_wheel": diagnose_env("RTX 3090", 535.12, 11.8, "cpu"),
        "cuda_too_new": diagnose_env("RTX 3090", 460.32, 11.2, "cu121"),
    }
    remap = remap_visible_devices("3,2,1,0")
    assert cases["healthy_cu118"]["available"] is True
    assert all(cases[k]["available"] is False for k in ["no_gpu", "old_driver", "cpu_wheel", "cuda_too_new"])
    assert remap[0] == {"logical": "cuda:0", "physical_gpu": 3}

    print(json.dumps({"cases": cases, "cuda_visible_3210": remap}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
