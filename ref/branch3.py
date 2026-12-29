"""ref/branch3.py — 支线3「多模态与基础模型跃迁（CLIP 零样本分类 + Scaling Laws）」参考实现
对齐方远专栏加餐《基础模型：AI 时代的新篇章》与结束语：
1. CLIP 视觉塔与文本塔共享 6 维语义空间的 6×6 余弦相似度矩阵与零样本 Softmax 概率
2. Scaling Laws 三旋钮幂律损失 L(N, D, C)
"""
import json
import math


ITEMS = [
    {"id": "cat", "img": "橘猫", "txt": "一只橘色小猫的照片", "v_img": [0.92, 0.30, 0.08, 0.05, 0.14, 0.04], "v_txt": [0.90, 0.34, 0.06, 0.04, 0.12, 0.05]},
    {"id": "dog", "img": "柯基犬", "txt": "一只彭布罗克柯基犬", "v_img": [0.34, 0.91, 0.07, 0.06, 0.10, 0.05], "v_txt": [0.31, 0.93, 0.05, 0.05, 0.08, 0.04]},
    {"id": "poster", "img": "极客海报", "txt": "极客时间橙色课程海报", "v_img": [0.06, 0.05, 0.94, 0.12, 0.08, 0.28], "v_txt": [0.08, 0.04, 0.92, 0.10, 0.06, 0.32]},
    {"id": "car", "img": "跑车", "txt": "公路上行驶的红色跑车", "v_img": [0.04, 0.07, 0.14, 0.95, 0.05, 0.22], "v_txt": [0.05, 0.06, 0.12, 0.94, 0.06, 0.24]},
    {"id": "apple", "img": "红苹果", "txt": "桌上一个新鲜的红苹果", "v_img": [0.16, 0.09, 0.08, 0.04, 0.96, 0.09], "v_txt": [0.14, 0.08, 0.10, 0.05, 0.95, 0.11]},
    {"id": "laptop", "img": "笔记本", "txt": "写 PyTorch 代码的电脑", "v_img": [0.05, 0.04, 0.30, 0.20, 0.10, 0.92], "v_txt": [0.04, 0.05, 0.28, 0.18, 0.09, 0.94]},
]


def norm(v):
    s = math.sqrt(sum(x * x for x in v))
    return [x / s for x in v]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def softmax(zs):
    m = max(zs)
    ex = [math.exp(z - m) for z in zs]
    s = sum(ex)
    return [v / s for v in ex]


def clip_matrix(logit_scale=10.0):
    imgs = [norm(it["v_img"]) for it in ITEMS]
    txts = [norm(it["v_txt"]) for it in ITEMS]
    cos_mat = [[round(dot(vi, vt), 4) for vt in txts] for vi in imgs]
    prob_mat = [[round(p, 4) for p in softmax([c * logit_scale for c in row])] for row in cos_mat]
    diag_avg = round(sum(cos_mat[i][i] for i in range(len(ITEMS))) / len(ITEMS), 4)
    off_vals = [cos_mat[i][j] for i in range(len(ITEMS)) for j in range(len(ITEMS)) if i != j]
    off_avg = round(sum(off_vals) / len(off_vals), 4)
    return {"cos_mat": cos_mat, "prob_mat": prob_mat, "diag_cos_avg": diag_avg, "off_cos_avg": off_avg}


def scaling_loss(N_bil=7.0, D_bil=140.0, C_pf=100.0):
    """Kaplan / Chinchilla 风格幂律示意：L = 1.69 + 406.4/N^0.34 + 410.7/D^0.28（单位：百万参数/百万词）+ 算力约束项。"""
    n_m = N_bil * 1000.0
    d_m = D_bil * 1000.0
    base = 1.69 + 24.0 * (n_m ** -0.34) + 28.0 * (d_m ** -0.28) + 0.45 * (C_pf ** -0.18)
    return round(base, 4)


def main():
    m = clip_matrix(10.0)
    assert all(m["cos_mat"][i][i] > 0.99 for i in range(6))
    assert all(m["prob_mat"][i][i] > 0.90 for i in range(6))
    l_small = scaling_loss(0.1, 1.0, 1.0)
    l_mid = scaling_loss(7.0, 140.0, 100.0)
    l_large = scaling_loss(175.0, 3000.0, 3000.0)
    assert l_small > l_mid > l_large

    print(json.dumps({
        "clip": m,
        "scaling": {"small_0.1B": l_small, "mid_7B": l_mid, "large_175B": l_large},
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
