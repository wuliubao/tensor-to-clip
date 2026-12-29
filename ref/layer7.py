"""ref/layer7.py — 第7层「训练仪表盘（TensorBoard、Visdom 与看图排错）」参考实现
对齐方远专栏第 11、15 讲：
1. 复现第15讲用第14讲 LinearModel 跑 500 轮训练曲线，对比 TensorBoard 平滑/对数缩放 vs Visdom 原始纵轴压扁现象
2. 4 大训练病症（正常收敛 / 学习率过大震荡 / 过拟合 train↓ val↑ / 忘 zero_grad 反弹）的真实曲线生成
"""
import json
import math
from common import Mulberry32, gauss
from layer4 import make_lecture14_data, mse_loss_and_grad


def ema_smooth(vals, weight=0.6):
    out = []
    last = vals[0]
    for v in vals:
        last = last * weight + (1.0 - weight) * v
        out.append(round(last, 4))
    return out


def lec15_500_curve():
    xs, ys = make_lecture14_data(seed=42, n=30)
    w, b, vw, vb = -0.4, 0.3, 0.0, 0.0
    raw = []
    for ep in range(500):
        l, gw, gb = mse_loss_and_grad(xs, ys, w, b)
        raw.append(round(l, 4))
        vw = 0.9 * vw + (gw + 0.01 * w)
        vb = 0.9 * vb + (gb + 0.01 * b)
        w -= 1e-4 * vw
        b -= 1e-4 * vb
    return {
        "ep0": raw[0],
        "ep50": raw[50],
        "ep100": raw[100],
        "ep499": raw[-1],
        "visdom_tail_height_pct": round((raw[50] - raw[-1]) / raw[0] * 100, 2),
        "smoothed_ep50": ema_smooth(raw, 0.6)[50],
    }


def four_diagnoses():
    """生成 40 轮 Train/Val 曲线，用于故障注入与盲测诊断（确定性种子 99）。"""
    r = Mulberry32(99)
    n = 40
    out = {}
    # 1. 正常收敛
    tr, va = [], []
    for t in range(n):
        tr.append(round(2.4 * math.exp(-t / 9.0) + 0.14 + 0.03 * gauss(r), 4))
        va.append(round(2.5 * math.exp(-t / 10.0) + 0.19 + 0.04 * gauss(r), 4))
    out["healthy"] = {"train": tr, "val": va}
    # 2. 过拟合（样本太少死背）
    tr, va = [], []
    for t in range(n):
        tr.append(round(2.3 * math.exp(-t / 6.0) + 0.02 + 0.015 * gauss(r), 4))
        va.append(round(2.4 * math.exp(-t / 7.0) + 0.35 + max(0.0, (t - 12) * 0.065) + 0.04 * gauss(r), 4))
    out["overfit"] = {"train": tr, "val": va}
    # 3. 学习率太大（剧烈震荡发散）
    tr, va = [], []
    for t in range(n):
        tr.append(round(min(6.0, 1.5 + 0.11 * t + abs(1.4 * math.sin(t * 1.9)) + 0.2 * abs(gauss(r))), 4))
        va.append(round(min(6.0, 1.7 + 0.12 * t + abs(1.5 * math.cos(t * 1.7)) + 0.2 * abs(gauss(r))), 4))
    out["lr_high"] = {"train": tr, "val": va}
    # 4. 忘了 zero_grad（周期大起大落）
    tr, va = [], []
    for t in range(n):
        wave = 1.9 * abs(math.sin(t * 0.55)) + 0.55
        tr.append(round(wave + 0.08 * gauss(r), 4))
        va.append(round(wave + 0.16 + 0.09 * gauss(r), 4))
    out["no_zero"] = {"train": tr, "val": va}
    return out


def main():
    c500 = lec15_500_curve()
    diag = four_diagnoses()
    assert c500["ep0"] > 190.0 and c500["ep499"] < 3.0
    assert diag["overfit"]["val"][-1] > diag["overfit"]["val"][12] + 1.0
    print(json.dumps({"lec15_500": c500, "diag_summary": {k: {"tr_end": v["train"][-1], "va_end": v["val"][-1]} for k, v in diag.items()}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
