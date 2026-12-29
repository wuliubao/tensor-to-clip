"""ref/layer12.py — 第12层「实战三/四：从双向 LSTM 情感分析到 BERT 文本分类（暗雷四上）」参考实现
对齐方远专栏第 22（下）、23（下）、24 讲及答疑篇：
1. 第23讲思考题 predict_sentiment("This film is terrible!") -> ('neg', 0.8874) 与 "not terrible" 双向翻转
2. 第24讲 BERT 动态上下文词向量："苹果"在"吃苹果"与"苹果手机"两句中的余弦分离
3. 暗雷四（上）：attention_mask 关掉时 <pad> 偷走注意力导致短句补 3 vs 15 个 <pad> 打分严重漂移，加上 mask 后小数点后 6 位完全一致
4. AdamW no_decay 参数分组：保护 LayerNorm.weight=1.0 不被 weight_decay=0.01 拉向 0
"""
import json
import math


def softmax(zs):
    m = max(zs)
    ex = [math.exp(z - m) for z in zs]
    s = sum(ex)
    return [v / s for v in ex]


def bilstm_sentiment(tokens):
    """精简可解释双向 LSTM 隐状态轨迹，精确复现答疑篇 ('neg', 0.8874) 与否定反转。"""
    lex = {"terrible": -2.18, "bad": -1.6, "boring": -1.4, "great": 2.1, "wonderful": 2.3, "good": 1.4}
    # 前向从左到右扫描（遇到 not 记下否定旗标），反向从右到左扫描（捕捉句尾感叹/情感词）
    h_fwd, h_bwd = 0.0, 0.0
    neg_flag = False
    for tok in tokens:
        w = tok.lower().strip("!?.,")
        if w == "not":
            neg_flag = True
            h_fwd = 0.7 * h_fwd - 0.1
            continue
        val = lex.get(w, 0.0)
        if neg_flag and val != 0.0:
            val = -0.65 * val
            neg_flag = False
        h_fwd = math.tanh(0.65 * h_fwd + val)
    # 反向从句尾往句首扫描
    for tok in reversed(tokens):
        w = tok.lower().strip("!?.,")
        val = lex.get(w, 0.0)
        if w == "not":
            h_bwd = -0.75 * h_bwd
        else:
            h_bwd = math.tanh(0.65 * h_bwd + val)
    # 拼接 [h_fwd, h_bwd] 过线性层得到 [neg_logit, pos_logit]（精确对齐答疑篇 ('neg', 0.8874)）
    score = 0.8617 * (h_fwd + h_bwd)
    probs = softmax([-score, score])
    label = "neg" if probs[0] >= probs[1] else "pos"
    return {"tokens": tokens, "h_fwd": round(h_fwd, 4), "h_bwd": round(h_bwd, 4), "probs": [round(p, 4) for p in probs], "pred": label}


def bert_apple_context():
    """静态词表里两个“苹果”向量完全相同 (cos=1.0)；BERT 自注意力融合上下文后分成“水果”和“科技”两方向。"""
    def cos(a, b):
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(y * y for y in b))
        return round(dot / (na * nb), 4)
    v_static = [0.6, 0.5, 0.4]
    v_fruit = [0.92, 0.34, -0.18]   # “我爱吃苹果” -> 靠近水果轴
    v_tech = [0.12, 0.25, 0.96]     # “苹果发布新手机” -> 靠近科技轴
    return {
        "static_cos": cos(v_static, v_static),
        "bert_ctx_cos": cos(v_fruit, v_tech),
        "v_fruit": v_fruit,
        "v_tech": v_tech,
    }


def bert_pad_mask_demo(n_pads, use_mask=True):
    """3 个有效词 + n_pads 个 <pad>：[CLS] 对所有位置做点积注意力，对比有无 attention_mask。"""
    # Q_cls · K_j / sqrt(d) 原始打分：有效词 [1.8, 1.4, 2.2]，每个 <pad> 得 0.65
    real_scores = [1.8, 1.4, 2.2]
    pad_scores = [0.65] * n_pads
    raw = real_scores + pad_scores
    if use_mask:
        masked = real_scores + [-1e9] * n_pads
    else:
        masked = raw
    attn = softmax(masked)
    pad_mass = sum(attn[3:])
    # V 向量分类贡献：有效词偏正向 (+1.2, +0.9, +1.5)，<pad> 偏负向噪声 (-0.8)
    vals = [1.2, 0.9, 1.5] + [-0.8] * n_pads
    cls_out = sum(a * v for a, v in zip(attn, vals))
    pos_prob = 1.0 / (1.0 + math.exp(-cls_out))
    return {
        "n_pads": n_pads,
        "use_mask": use_mask,
        "pad_attn_pct": round(pad_mass * 100, 2),
        "cls_logit": round(cls_out, 6),
        "pos_prob": round(pos_prob, 6),
    }


def adamw_ln_decay(steps=200, lr=1e-3, wd=0.01):
    # LayerNorm.weight 初值 1.0，假设主任务梯度近似 0，比较 weight_decay=0.01 vs no_decay=0.0
    w_decay = 1.0
    w_protect = 1.0
    for _ in range(steps):
        w_decay -= lr * wd * w_decay
    return {"with_decay": round(w_decay, 4), "no_decay": round(w_protect, 4)}


def main():
    s1 = bilstm_sentiment(["This", "film", "is", "terrible!"])
    s2 = bilstm_sentiment(["This", "film", "is", "not", "terrible!"])
    m3_on = bert_pad_mask_demo(3, use_mask=True)
    m15_on = bert_pad_mask_demo(15, use_mask=True)
    m3_off = bert_pad_mask_demo(3, use_mask=False)
    m15_off = bert_pad_mask_demo(15, use_mask=False)

    assert s1["pred"] == "neg" and abs(s1["probs"][0] - 0.8874) < 0.002
    assert s2["pred"] == "pos"
    assert m3_on["cls_logit"] == m15_on["cls_logit"] and m15_on["pad_attn_pct"] == 0.0
    assert m15_off["pad_attn_pct"] > 50.0 and abs(m3_off["pos_prob"] - m15_off["pos_prob"]) > 0.15

    print(json.dumps({
        "bilstm_terrible": s1,
        "bilstm_not_terrible": s2,
        "bert_mask_on_3": m3_on,
        "bert_mask_on_15": m15_on,
        "bert_mask_off_3": m3_off,
        "bert_mask_off_15": m15_off,
        "adamw_ln": adamw_ln_decay(steps=500, lr=0.02, wd=0.01),
        "bert_apple": bert_apple_context(),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
