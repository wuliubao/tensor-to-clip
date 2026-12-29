"""ref/layer13.py — 第13层「实战五：BART 自动摘要与基础模型时代（暗雷四下 + 独立 pomo 收束）」参考实现
对齐方远专栏第 25 讲与加餐《基础模型：AI 时代的新篇章》：
1. CNN Liana Barrientos 新闻精简样例：精确计算抽取式 vs BART 生成式的 ROUGE-1 / ROUGE-2 / ROUGE-L (LCS)
2. 暗雷四（下）：shift_tokens_right 与 labels[labels == pad_id] = -100 对损失和有效词梯度的影响
3. Scaling Laws 幂律拟合示意与时代范式对照
"""
import json
import math


REF_SUM = "liana barrientos was charged with fraud after marrying ten men in new york"
EXT_SUM = "liana barrientos has been married ten times and prosecutors say she filed false licenses"
GEN_SUM = "liana barrientos was charged with fraud after marrying ten men in bronx new york"


def rouge_scores(cand_str, ref_str):
    cand = cand_str.lower().split()
    ref = ref_str.lower().split()
    # ROUGE-1 (unigram overlap)
    c_set = {}
    for w in cand:
        c_set[w] = c_set.get(w, 0) + 1
    hit1 = 0
    for w in ref:
        if c_set.get(w, 0) > 0:
            hit1 += 1
            c_set[w] -= 1
    r1_p = hit1 / len(cand)
    r1_r = hit1 / len(ref)
    r1_f = 2 * r1_p * r1_r / (r1_p + r1_r) if (r1_p + r1_r) else 0.0

    # ROUGE-2 (bigram overlap)
    c2 = {}
    for i in range(len(cand) - 1):
        bg = (cand[i], cand[i + 1])
        c2[bg] = c2.get(bg, 0) + 1
    hit2 = 0
    for i in range(len(ref) - 1):
        bg = (ref[i], ref[i + 1])
        if c2.get(bg, 0) > 0:
            hit2 += 1
            c2[bg] -= 1
    r2_p = hit2 / max(1, len(cand) - 1)
    r2_r = hit2 / max(1, len(ref) - 1)
    r2_f = 2 * r2_p * r2_r / (r2_p + r2_r) if (r2_p + r2_r) else 0.0

    # ROUGE-L (LCS)
    m, n = len(cand), len(ref)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m):
        for j in range(n):
            dp[i + 1][j + 1] = dp[i][j] + 1 if cand[i] == ref[j] else max(dp[i][j + 1], dp[i + 1][j])
    lcs = dp[m][n]
    rl_p = lcs / m
    rl_r = lcs / n
    rl_f = 2 * rl_p * rl_r / (rl_p + rl_r) if (rl_p + rl_r) else 0.0

    return {
        "rouge1_f1": round(r1_f, 4),
        "rouge2_f1": round(r2_f, 4),
        "rougeL_f1": round(rl_f, 4),
        "lcs_len": lcs,
    }


def pad_ignore_audit(real_tokens=8, pad_tokens=12, real_loss=2.4, pad_loss=0.05):
    """比较 labels 不设 -100（所有 20 格一起平均）vs 设为 -100（仅 8 个有效摘要词参与损失）。"""
    total = real_tokens + pad_tokens
    mean_no_ignore = (real_tokens * real_loss + pad_tokens * pad_loss) / total
    real_grad_share_bad = real_tokens / total
    return {
        "real_tokens": real_tokens,
        "pad_tokens": pad_tokens,
        "loss_with_ignore": round(real_loss, 4),
        "loss_without_ignore": round(mean_no_ignore, 4),
        "real_grad_weight_without_ignore_pct": round(real_grad_share_bad * 100, 1),
        "real_grad_weight_with_ignore_pct": 100.0,
    }


def main():
    r_ext = rouge_scores(EXT_SUM, REF_SUM)
    r_gen = rouge_scores(GEN_SUM, REF_SUM)
    pad_cmp = pad_ignore_audit()

    assert r_gen["rougeL_f1"] > r_ext["rougeL_f1"]
    assert pad_cmp["real_grad_weight_without_ignore_pct"] == 40.0

    print(json.dumps({
        "extractive_rouge": r_ext,
        "bart_gen_rouge": r_gen,
        "pad_ignore_audit": pad_cmp,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
