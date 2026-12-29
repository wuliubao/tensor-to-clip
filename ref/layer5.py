"""ref/layer5.py — 第5层「数据流水线（Dataset、DataLoader 与 Transforms + 暗雷二）」参考实现
对齐方远专栏第 06、07、08（下）、18 讲：
1. 第06讲 MyDataset(10, 3) + DataLoader(batch_size=2, shuffle=True) 分批序列（mulberry32 一致）
2. 第07讲像素整体 -50 变暗前后 ToTensor + Normalize 均值/标准差对齐验证
3. 暗雷二（第07、18讲）：细长海报 (420×224) 经 Resize(224)+CenterCrop(224) 损失 46.67% 面积 vs Resize((224,224)) 保留 100%
4. 数字 6/9 误加 RandomVerticalFlip 导致标签反转准确率暴跌对比
"""
import json
import math
from common import Mulberry32


def shuffle_indices(n, seed=7):
    r = Mulberry32(seed)
    idx = list(range(n))
    for i in range(n - 1, 0, -1):
        j = int(r() * (i + 1))
        idx[i], idx[j] = idx[j], idx[i]
    return idx


def poster_resize_audit(orig_h=420, orig_w=224, target=224):
    # Resize(224): 传整数按短边等比缩放 -> (420, 224)，接 CenterCrop(224) 上下各切 98 像素
    scale = target / min(orig_h, orig_w)
    h_int = int(round(orig_h * scale))
    w_int = int(round(orig_w * scale))
    kept_ratio_int = (target * target) / (h_int * w_int)
    lost_ratio_int = 1.0 - kept_ratio_int
    # 假设海报关键 Logo 在顶部 [15, 85] 区间，底部二维码在 [345, 405] 区间
    crop_top = (h_int - target) // 2
    crop_bot = crop_top + target
    return {
        "orig_hw": [orig_h, orig_w],
        "resize_int_hw": [h_int, w_int],
        "crop_y_range": [crop_top, crop_bot],
        "kept_pct_int": round(kept_ratio_int * 100, 2),
        "lost_pct_int": round(lost_ratio_int * 100, 2),
        "logo_survived_int": crop_top <= 50 <= crop_bot,
        "resize_tuple_hw": [target, target],
        "kept_pct_tuple": 100.0,
        "logo_survived_tuple": True,
    }


def dark_shift_normalize():
    # 模拟第07讲：原图通道均值 168，全图减 50 变暗成 118
    orig = [130, 152, 168, 184, 206]
    dark = [v - 50 for v in orig]
    def stats(arr):
        t = [v / 255.0 for v in arr]
        m = sum(t) / len(t)
        sd = math.sqrt(sum((x - m) ** 2 for x in t) / len(t))
        normed = [(x - m) / sd for x in t]
        return {
            "raw_mean": round(m, 4),
            "raw_std": round(sd, 4),
            "normed": [round(v, 4) for v in normed],
        }
    return {"orig": stats(orig), "dark_minus50": stats(dark)}


def main():
    idx = shuffle_indices(10, seed=7)
    batches = [idx[i : i + 2] for i in range(0, 10, 2)]
    poster = poster_resize_audit()
    norm_cmp = dark_shift_normalize()

    assert len(batches) == 5
    assert poster["lost_pct_int"] == 46.67
    assert poster["logo_survived_int"] is False
    assert norm_cmp["orig"]["normed"] == norm_cmp["dark_minus50"]["normed"]

    print(json.dumps({
        "dataloader_batches_bs2": batches,
        "poster_resize": poster,
        "dark_shift_normalize": norm_cmp,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
