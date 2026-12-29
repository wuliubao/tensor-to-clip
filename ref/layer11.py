"""ref/layer11.py — 第11层「让文字进张量（分词、词袋失序、TF-IDF、Embedding 与 pack_padded）」参考实现
对齐方远专栏第 21、22（上）、23（上）讲及答疑篇：
1. 词袋失序："我喜欢你" vs "你喜欢我" 计数向量 100% 相同
2. 第21讲 NLTK TF-IDF 精确复现：sents = ['i like jike', 'i want to eat apple', 'i like lady gaga']
   + 第21讲思考题：财经语料里罕见比喻词 "火箭" TF-IDF 异常虚高
3. 答疑篇词向量维度经验公式：n > 8.33 * ln(N)
4. 第23讲 collate_fn + <pad> + pack_padded_sequence 跳过填充格数量统计
"""
import json
import math


def bow_vector(tokens, vocab):
    return [tokens.count(w) for w in vocab]


def nltk_tfidf(sents):
    """对齐 NLTK TextCollection: tf = count / doc_len, idf = ln(N / df), tf_idf = tf * idf."""
    docs = [s.split() for s in sents]
    N = len(docs)
    out = []
    for doc in docs:
        row = {}
        for w in dict.fromkeys(doc):
            tf = doc.count(w) / len(doc)
            df = sum(1 for d in docs if w in d)
            idf = math.log(N / df)
            row[w] = {"tf": round(tf, 4), "idf": round(idf, 4), "tfidf": round(tf * idf, 4)}
        out.append(row)
    return out


def rocket_trap():
    # 5 篇财经报道均含“股价”“上涨”，仅 1 篇用比喻“火箭”，计算第 0 篇里三个词的 TF-IDF
    docs = [
        ["股价", "像", "火箭", "一样", "上涨"],
        ["股价", "持续", "上涨", "成交", "活跃"],
        ["今日", "股价", "小幅", "上涨", "收红"],
        ["板块", "股价", "震荡", "上涨", "走强"],
        ["市场", "股价", "温和", "上涨", "企稳"],
    ]
    N = len(docs)
    d0 = docs[0]
    res = {}
    for w in ["股价", "上涨", "火箭"]:
        tf = d0.count(w) / len(d0)
        df = sum(1 for d in docs if w in d)
        idf = math.log(N / df)
        res[w] = {"df": df, "tfidf": round(tf * idf, 4)}
    return res


def embed_dim_rule(vocab_size):
    return round(8.33 * math.log(vocab_size), 2)


def pack_stats(lengths=(10, 7, 4)):
    max_len = max(lengths)
    total_cells = len(lengths) * max_len
    real_tokens = sum(lengths)
    pad_cells = total_cells - real_tokens
    return {
        "lengths": list(lengths),
        "padded_shape": [len(lengths), max_len],
        "real_tokens": real_tokens,
        "pad_cells": pad_cells,
        "wasted_pct": round(pad_cells / total_cells * 100, 1),
    }


def main():
    vocab = ["我", "喜欢", "你"]
    v1 = bow_vector(["我", "喜欢", "你"], vocab)
    v2 = bow_vector(["你", "喜欢", "我"], vocab)
    assert v1 == v2 == [1, 1, 1]

    sents = ["i like jike", "i want to eat apple", "i like lady gaga"]
    tf_res = nltk_tfidf(sents)
    rk = rocket_trap()
    assert rk["火箭"]["tfidf"] > rk["股价"]["tfidf"]

    pk = pack_stats((10, 7, 4))
    assert pk["pad_cells"] == 9 and pk["wasted_pct"] == 30.0

    print(json.dumps({
        "bow_same": {"v1": v1, "v2": v2, "equal": v1 == v2},
        "lec21_tfidf": tf_res,
        "rocket_trap": rk,
        "embed_rule": {"V1000": embed_dim_rule(1000), "V10000": embed_dim_rule(10000), "V50000": embed_dim_rule(50000)},
        "pack_stats": pk,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
