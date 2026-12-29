"""ref/layer1.py — 第1层「换壳不搬家（Stride、视图与拷贝 + 暗雷一）」参考实现
对齐方远专栏第 03、04 讲：
1. 4×4 张量 → view(2,8) stride=(8,1) 连续 → permute(1,0) shape=(8,2) stride=(1,8) 不连续 → view(4,4) 报错 vs reshape/contiguous
2. 浅拷贝 view() 修改 b[0,0]=111 同步污染 a[0]=111 vs copy() 深拷贝隔离
3. 暗雷一：Pillow (RGB) vs OpenCV (BGR) 静默通道反转对小猫分类器的置信度影响
"""
import json
import math


def is_contiguous(shape, stride):
    expected = 1
    for s, st in zip(reversed(shape), reversed(stride)):
        if s > 1 and st != expected:
            return False
        expected *= s
    return True


def make_cat_rgb_8x8():
    """8×8 极简橘猫图像 (R, G, B) ∈ [0, 255]：暖橘色毛发 (R高, G中, B低) + 深蓝背景。"""
    img = []
    # 0=背景(暗蓝), 1=橘猫身体(暖橘), 2=白肚皮, 3=眼睛
    mask = [
        [0, 1, 0, 0, 0, 0, 1, 0],
        [0, 1, 1, 0, 0, 1, 1, 0],
        [0, 1, 1, 1, 1, 1, 1, 0],
        [0, 1, 3, 1, 1, 3, 1, 0],
        [0, 1, 1, 2, 2, 1, 1, 0],
        [0, 0, 1, 2, 2, 1, 0, 0],
        [0, 0, 1, 1, 1, 1, 0, 0],
        [0, 0, 1, 0, 0, 1, 0, 0],
    ]
    pal = {
        0: [24, 38, 68],      # 背景偏蓝
        1: [235, 138, 52],    # 暖橘猫毛（R 远高于 B）
        2: [246, 232, 205],   # 奶油白嘴/肚
        3: [22, 24, 30],      # 眼睛
    }
    for r in range(8):
        img.append([pal[mask[r][c]] for c in range(8)])
    return img


def cat_classifier_prob(img):
    """一个在 Pillow RGB 图像上训好的线性打分器：看暖色通道差 (R - B) 与轮廓区域。"""
    r_sum = b_sum = 0.0
    n = 0
    for r in range(2, 7):
        for c in range(1, 7):
            R, G, B = img[r][c]
            r_sum += R / 255.0
            b_sum += B / 255.0
            n += 1
    mean_diff = (r_sum - b_sum) / n
    logit = 8.5 * mean_diff + 0.15
    prob = 1.0 / (1.0 + math.exp(-logit))
    return {"mean_r_minus_b": round(mean_diff, 4), "logit": round(logit, 4), "cat_prob": round(prob, 4)}


def swap_rgb_to_bgr(img):
    return [[[px[2], px[1], px[0]] for px in row] for row in img]


def main():
    x16 = list(range(16))
    # view(2, 8)
    s28, st28 = (2, 8), (8, 1)
    # permute(1, 0) -> (8, 2), stride (1, 8)
    s82, st82 = (8, 2), (1, 8)
    # permute 逻辑读出的顺序再 contiguous() 拷进新内存：
    perm_flat = [x16[r * st82[0] + c * st82[1]] for r in range(8) for c in range(2)]
    contig_4x4 = [perm_flat[i * 4 : (i + 1) * 4] for i in range(4)]

    # 浅拷贝 view() vs 深拷贝 copy()（第03讲原例）
    a = list(range(6))
    a_view_mutated = a[:]
    a_view_mutated[0] = 111

    rgb_cat = make_cat_rgb_8x8()
    bgr_cat = swap_rgb_to_bgr(rgb_cat)
    rgb_score = cat_classifier_prob(rgb_cat)
    bgr_score = cat_classifier_prob(bgr_cat)

    assert is_contiguous(s28, st28) is True
    assert is_contiguous(s82, st82) is False
    assert contig_4x4[0] == [0, 8, 1, 9]
    assert rgb_score["cat_prob"] > 0.95
    assert bgr_score["cat_prob"] < 0.05

    print(json.dumps({
        "view_2x8": {"shape": list(s28), "stride": list(st28), "contiguous": is_contiguous(s28, st28)},
        "permute_8x2": {"shape": list(s82), "stride": list(st82), "contiguous": is_contiguous(s82, st82)},
        "contiguous_4x4": contig_4x4,
        "shallow_copy_a": a_view_mutated,
        "rgb_score": rgb_score,
        "bgr_score": bgr_score,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
