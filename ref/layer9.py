"""ref/layer9.py — 第9层「实战一：图像分类与迁移微调（VGG → ResNet → EfficientNet）」参考实现
对齐方远专栏第 08（上）、14（下）、17、18 讲：
1. VGG 两层 3×3 (18 参数) vs 一层 5×5 (25 参数)；Inception 1×1 降维前后乘加对比
2. EfficientNet 复合缩放公式 d=α^φ, w=β^φ, r=γ^φ (α=1.2, β=1.1, γ=1.15, αβ²γ²≈1.92)
3. 第18讲极客时间海报验证集 10 张图（默认阈值 0.50 精确复现 8 TP / 2 FN / 0 FP → P=1.0, R=0.8）
"""
import json


def efficientnet_scale(phi):
    alpha, beta, gamma = 1.2, 1.1, 1.15
    d = alpha ** phi
    w = beta ** phi
    r = gamma ** phi
    res = int(round(224 * r))
    flops_x = (d * w * w * r * r)
    return {
        "phi": phi,
        "name": f"EfficientNet-B{phi}",
        "depth_x": round(d, 2),
        "width_x": round(w, 2),
        "res": res,
        "flops_x": round(flops_x, 2),
    }


# 10 张极客时间海报（真标签=1）+ 6 张猫图（真标签=0），含第18讲原文真实打分 0.58476
POSTER_VAL = [
    {"id": "logo/01.jpg", "y": 1, "p": 0.962},
    {"id": "logo/02.jpg", "y": 1, "p": 0.931},
    {"id": "logo/03.jpg", "y": 1, "p": 0.884},
    {"id": "logo/04.jpg", "y": 1, "p": 0.812},
    {"id": "logo/05.jpg", "y": 1, "p": 0.745},
    {"id": "logo/06.jpg", "y": 1, "p": 0.693},
    {"id": "logo/07.jpg", "y": 1, "p": 0.621},
    {"id": "logo/14.jpeg", "y": 1, "p": 0.58476},
    {"id": "logo/09.jpg", "y": 1, "p": 0.432},   # 阈值 0.5 时漏检 FN #1
    {"id": "logo/10.jpg", "y": 1, "p": 0.365},   # 阈值 0.5 时漏检 FN #2
    {"id": "others/cat1.jpg", "y": 0, "p": 0.391},
    {"id": "others/cat2.jpg", "y": 0, "p": 0.284},
    {"id": "others/cat3.jpg", "y": 0, "p": 0.192},
    {"id": "others/cat4.jpg", "y": 0, "p": 0.115},
    {"id": "others/cat5.jpg", "y": 0, "p": 0.064},
    {"id": "others/cat6.jpg", "y": 0, "p": 0.028},
]


def eval_threshold(th):
    tp = fp = fn = tn = 0
    for item in POSTER_VAL:
        pred = 1 if item["p"] >= th else 0
        if pred == 1 and item["y"] == 1:
            tp += 1
        elif pred == 1 and item["y"] == 0:
            fp += 1
        elif pred == 0 and item["y"] == 1:
            fn += 1
        else:
            tn += 1
    prec = tp / (tp + fp) if (tp + fp) else 1.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {"th": th, "tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}


def main():
    vgg_two3 = 2 * (3 * 3)
    vgg_one5 = 5 * 5
    # Inception 192->32 的 5×5：直接算 vs 先 1×1 降到 16 再 5×5 (28×28 特征图)
    inc_direct = 28 * 28 * 32 * 5 * 5 * 192
    inc_1x1 = 28 * 28 * (16 * 1 * 1 * 192 + 32 * 5 * 5 * 16)
    scales = [efficientnet_scale(phi) for phi in range(8)]
    th05 = eval_threshold(0.50)
    th035 = eval_threshold(0.35)

    assert th05["tp"] == 8 and th05["fn"] == 2 and th05["fp"] == 0
    assert th05["precision"] == 1.0 and th05["recall"] == 0.8
    assert th035["recall"] == 1.0 and th035["fp"] == 1

    print(json.dumps({
        "vgg_params": {"two_3x3": vgg_two3, "one_5x5": vgg_one5, "saved_pct": round((1 - vgg_two3 / vgg_one5) * 100, 1)},
        "inception_1x1_ops": {"direct": inc_direct, "with_1x1": inc_1x1, "speedup": round(inc_direct / inc_1x1, 2)},
        "compound_base": round(1.2 * (1.1 ** 2) * (1.15 ** 2), 4),
        "efficientnet_b0_b7": scales,
        "val_th_050": th05,
        "val_th_035": th035,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
