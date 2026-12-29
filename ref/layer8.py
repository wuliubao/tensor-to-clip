"""ref/layer8.py — 第8层「一块卡不够用（从 .to(device) 到 DP 与 DDP）」参考实现
对齐方远专栏第 16 讲：
1. ASimpleNet batch_size=16 在 4 卡上每卡 forward batchsize = 4
2. 单卡 vs DP 4 卡 vs DDP 4 卡显存分布（MB）与通信量精确模型：
   - 设基础模型+优化器占 P=1200 MB，单样本激活+输出占 A=45 MB，每张卡显存上限 8192 MB (8 GB)
   - DP：GPU 0 额外承担整批输出汇聚 + 主梯度聚合 + 主优化器状态，GPU 0 率先在 batch=112 爆显存 (>8192 MB)，而 GPU 1–3 仅用约 38%
   - DDP：4 进程独立各存 1 份模型与 1/4 激活，Ring All-Reduce 均衡同步，4 卡显存完全持平
3. 通信量对比：DP 星型主卡瓶颈 2*(N-1)*P vs DDP Ring All-Reduce 2*(N-1)/N * P
"""
import json


def gpu_memory_mb(mode, total_bs, n_gpus=4, model_mb=600, opt_mb=1200, act_per_sample_mb=64):
    """返回各卡显存占用（MB）、每卡实际 batch_size、是否 OOM (>8192 MB) 及相对吞吐。"""
    cap = 8192.0
    if mode == "single":
        mem = [model_mb + opt_mb + total_bs * act_per_sample_mb]
        per_bs = [total_bs]
        speedup = 1.0
    elif mode == "dp":
        # DP：GPU 0 持有主模型、优化器、整批输出汇聚与梯度汇总缓冲；副卡只持模型副本和 1/N 激活
        sub = total_bs / n_gpus
        g0 = model_mb + opt_mb + sub * act_per_sample_mb + total_bs * (act_per_sample_mb * 0.45) + model_mb * 1.5
        gx = model_mb + sub * act_per_sample_mb + model_mb * 0.35
        mem = [round(g0, 1)] + [round(gx, 1) for _ in range(n_gpus - 1)]
        per_bs = [int(sub)] * n_gpus
        speedup = round(n_gpus * 0.58, 2)  # 受 GIL 与 GPU 0 串行汇聚拖累
    else:  # ddp
        sub = total_bs / n_gpus
        each = model_mb + opt_mb + sub * act_per_sample_mb + model_mb * 0.25
        mem = [round(each, 1)] * n_gpus
        per_bs = [int(sub)] * n_gpus
        speedup = round(n_gpus * 0.92, 2)  # NCCL Ring All-Reduce 接近线性加速
    oom = [m > cap for m in mem]
    return {"mode": mode, "total_bs": total_bs, "per_gpu_bs": per_bs, "mem_mb": mem, "oom": oom, "speedup": speedup}


def comm_volume_ratio(n_gpus=4):
    # 以单份梯度体积 G 为单位：
    # DP 主卡 0 需收 (N-1) 份梯度再发 (N-1) 份参数 = 2*(N-1) * G（全部压在 0 号卡带宽上）
    # DDP Ring All-Reduce 每卡只需收发 2*(N-1)/N * G（与卡数几乎无关！）
    return {
        "n_gpus": n_gpus,
        "dp_gpu0_traffic_xG": round(2.0 * (n_gpus - 1), 2),
        "ddp_per_gpu_traffic_xG": round(2.0 * (n_gpus - 1) / n_gpus, 2),
    }


def main():
    bs16_dp = gpu_memory_mb("dp", 16)
    bs128_dp = gpu_memory_mb("dp", 128)
    bs128_ddp = gpu_memory_mb("ddp", 128)
    bs128_single = gpu_memory_mb("single", 128)
    comm4 = comm_volume_ratio(4)
    comm8 = comm_volume_ratio(8)

    assert bs16_dp["per_gpu_bs"] == [4, 4, 4, 4]
    assert bs128_dp["oom"][0] is True and bs128_dp["oom"][1] is False
    assert all(not x for x in bs128_ddp["oom"])
    assert comm4["dp_gpu0_traffic_xG"] == 6.0 and comm4["ddp_per_gpu_traffic_xG"] == 1.5

    print(json.dumps({
        "bs16_dp": bs16_dp,
        "bs128_single": bs128_single,
        "bs128_dp": bs128_dp,
        "bs128_ddp": bs128_ddp,
        "comm_4gpu": comm4,
        "comm_8gpu": comm8,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
