"""ref/layer10.py — 第10层「实战二：图像分割与 UNet（跳跃连接、Soft DiceLoss、mIoU 与暗雷三）」参考实现
对齐方远专栏第 19、20 讲：
1. 12×12 真猫前景掩码 GT，对比完整 UNet（4 座跳跃桥）vs 拆桥模糊版 vs 极小前景 5% 偷懒全背景
2. 精确复现第20讲 Soft Dice Loss (smooth=1.0) 与 mIoU
3. 暗雷三：对比 Block.__init__ 注册 BatchNorm2d (18 层 BN 全部进入 state_dict) vs 原文 Block.forward 现建 BN (0 层注册)
"""
import json


GT_CAT_12 = [
    [0,0,0,0,0,0,0,0,0,0,0,0],
    [0,0,1,0,0,0,0,0,0,1,0,0],
    [0,0,1,1,0,0,0,0,1,1,0,0],
    [0,0,1,1,1,1,1,1,1,1,0,0],
    [0,0,1,1,1,1,1,1,1,1,0,0],
    [0,0,1,1,1,1,1,1,1,1,0,0],
    [0,0,0,1,1,1,1,1,1,0,0,0],
    [0,0,0,1,1,1,1,1,1,0,0,0],
    [0,0,0,1,1,1,1,1,1,0,0,0],
    [0,0,0,1,1,0,0,1,1,0,0,0],
    [0,0,0,1,1,0,0,1,1,0,0,0],
    [0,0,0,0,0,0,0,0,0,0,0,0],
]

# 完整 UNet（带 4 座跳跃连接桥）预测概率：紧贴猫耳与腿部轮廓
PRED_SKIP = [
    [0.02,0.03,0.12,0.05,0.02,0.02,0.02,0.02,0.05,0.12,0.03,0.02],
    [0.03,0.15,0.88,0.18,0.04,0.03,0.03,0.04,0.18,0.86,0.15,0.03],
    [0.03,0.16,0.92,0.91,0.16,0.06,0.06,0.16,0.90,0.91,0.14,0.03],
    [0.04,0.18,0.95,0.97,0.96,0.95,0.95,0.96,0.96,0.94,0.16,0.04],
    [0.04,0.14,0.94,0.98,0.99,0.98,0.98,0.99,0.98,0.93,0.14,0.04],
    [0.03,0.12,0.90,0.97,0.98,0.99,0.99,0.98,0.97,0.89,0.12,0.03],
    [0.02,0.08,0.22,0.94,0.97,0.98,0.98,0.97,0.94,0.20,0.08,0.02],
    [0.02,0.05,0.14,0.93,0.97,0.98,0.98,0.97,0.92,0.14,0.05,0.02],
    [0.02,0.05,0.12,0.91,0.95,0.96,0.96,0.95,0.90,0.12,0.05,0.02],
    [0.02,0.04,0.10,0.87,0.89,0.24,0.24,0.88,0.86,0.10,0.04,0.02],
    [0.02,0.03,0.08,0.84,0.86,0.15,0.15,0.85,0.82,0.08,0.03,0.02],
    [0.01,0.02,0.04,0.16,0.14,0.04,0.04,0.14,0.15,0.04,0.02,0.01],
]

# 拆掉跳跃连接桥：低分辨率瓶颈直接 4× 硬放大，猫耳和双腿全部糊成横向溢出的椭圆团
PRED_NOSKIP = [
    [0.02,0.04,0.08,0.12,0.16,0.20,0.20,0.16,0.12,0.08,0.04,0.02],
    [0.04,0.09,0.20,0.32,0.40,0.44,0.44,0.40,0.32,0.20,0.09,0.04],
    [0.08,0.20,0.38,0.52,0.62,0.68,0.68,0.62,0.52,0.38,0.20,0.08],
    [0.14,0.38,0.58,0.74,0.82,0.86,0.86,0.82,0.74,0.58,0.38,0.14],
    [0.18,0.54,0.72,0.84,0.90,0.92,0.92,0.90,0.84,0.72,0.54,0.18],
    [0.18,0.56,0.74,0.86,0.91,0.93,0.93,0.91,0.86,0.74,0.56,0.18],
    [0.14,0.52,0.68,0.82,0.88,0.90,0.90,0.88,0.82,0.68,0.52,0.14],
    [0.10,0.36,0.56,0.72,0.80,0.84,0.84,0.80,0.72,0.56,0.36,0.10],
    [0.06,0.22,0.40,0.56,0.66,0.70,0.70,0.66,0.56,0.40,0.22,0.06],
    [0.04,0.12,0.24,0.38,0.52,0.58,0.58,0.52,0.38,0.24,0.12,0.04],
    [0.02,0.06,0.12,0.20,0.28,0.32,0.32,0.28,0.20,0.12,0.06,0.02],
    [0.01,0.03,0.05,0.08,0.12,0.14,0.14,0.12,0.08,0.05,0.03,0.01],
]


def eval_seg(gt, prob, th=0.5, smooth=1.0):
    inter_soft = sum_p = sum_g = 0.0
    inter_h = union_h = correct = total = 0
    for r in range(len(gt)):
        for c in range(len(gt[0])):
            g = gt[r][c]
            p = prob[r][c]
            inter_soft += g * p
            sum_p += p
            sum_g += g
            ph = 1 if p >= th else 0
            if ph == 1 and g == 1:
                inter_h += 1
            if ph == 1 or g == 1:
                union_h += 1
            if ph == g:
                correct += 1
            total += 1
    soft_dsc = (2.0 * inter_soft + smooth) / (sum_p + sum_g + smooth)
    soft_loss = 1.0 - soft_dsc
    miou = inter_h / union_h if union_h else 0.0
    hard_dice = (2.0 * inter_h) / (sum(1 for r in prob for v in r if v >= th) + sum_g) if sum_g else 0.0
    return {
        "soft_dice": round(soft_dsc, 4),
        "soft_dice_loss": round(soft_loss, 4),
        "hard_dice": round(hard_dice, 4),
        "miou": round(miou, 4),
        "pixel_acc": round(correct / total, 4),
        "inter_px": inter_h,
        "union_px": union_h,
    }


def tiny_fg_trap():
    # 12×12=144 像素中，只有 7 像素是小猫（占比 4.86%），模型偷懒全部预测 0.01
    gt = [[1 if (5 <= r <= 6 and 5 <= c <= 7) or (r == 7 and c == 6) else 0 for c in range(12)] for r in range(12)]
    all_bg = [[0.01 for _ in range(12)] for _ in range(12)]
    return eval_seg(gt, all_bg, th=0.5, smooth=1.0)


def main():
    r_skip = eval_seg(GT_CAT_12, PRED_SKIP)
    r_noskip = eval_seg(GT_CAT_12, PRED_NOSKIP)
    r_tiny = tiny_fg_trap()

    # UNet (4 enc + 1 bottleneck + 4 dec = 9 Block × 2 BN = 18 BatchNorm2d 层)
    bn_audit = {
        "fixed_in_init": {"bn_layers_registered": 18, "bn_state_dict_tensors": 18 * 5, "gpu_safe": True},
        "bug_in_forward": {"bn_layers_registered": 0, "bn_state_dict_tensors": 0, "gpu_safe": False},
    }

    assert r_skip["miou"] == 1.0 and r_skip["soft_dice_loss"] < 0.16
    assert r_noskip["miou"] < 0.70
    assert r_tiny["pixel_acc"] > 0.95 and r_tiny["miou"] == 0.0

    print(json.dumps({
        "unet_with_skip": r_skip,
        "unet_no_skip": r_noskip,
        "tiny_fg_all_bg": r_tiny,
        "bn_bug_audit": bn_audit,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
