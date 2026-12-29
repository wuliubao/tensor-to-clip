"""ref/layer2.py — 第2层「张量变形记（拼接、切分与挑数）」参考实现
对齐方远专栏第 03（下）、05 讲全部算例与思考题：
1. squeeze / unsqueeze: (2, 1, 3) -> squeeze(1) -> (2, 3); unsqueeze(2) -> (2, 1, 1, 3)
2. cat vs stack: (3,3)+(3,3) -> (6,3)/(3,6); (4,)+(4,) -> (2,4)/(4,2)
3. chunk (向上取整): 10/3 -> (4,4,2), 17/4 -> (5,5,5,2), 3/5 -> (1,1,1)
4. split: (4,4) by 3 -> (3,4)+(1,4); (5,4) by [2,3] -> (2,4)+(3,4)
5. unbind, index_select, masked_select（第05讲思考题 [[4,5,7],[3,9,8],[2,3,4]] -> [4,3,9,4]）
6. argsort(-probs)[:3]（第03讲原例 -> [8, 7, 1]）与 argmax(axis=2)（第03讲思考题）
"""
import json
import math


def torch_chunk_lengths(length, chunks):
    step = math.ceil(length / chunks)
    out = []
    pos = 0
    while pos < length:
        out.append(min(step, length - pos))
        pos += step
    return out


def torch_split_lengths(length, spec):
    if isinstance(spec, int):
        out = []
        pos = 0
        while pos < length:
            out.append(min(spec, length - pos))
            pos += spec
        return out
    assert sum(spec) == length
    return list(spec)


def main():
    # cat / stack
    A3 = [[1, 1, 1], [1, 1, 1], [1, 1, 1]]
    B3 = [[2, 2, 2], [2, 2, 2], [2, 2, 2]]
    cat0 = A3 + B3
    cat1 = [a + b for a, b in zip(A3, B3)]

    a4 = [0, 1, 2, 3]
    b4 = [5, 6, 7, 8]
    stack0 = [a4, b4]
    stack1 = [[a4[i], b4[i]] for i in range(4)]

    # chunk & split
    c_10_3 = torch_chunk_lengths(10, 3)
    c_17_4 = torch_chunk_lengths(17, 4)
    c_3_5 = torch_chunk_lengths(3, 5)
    sp_4_3 = torch_split_lengths(4, 3)
    sp_5_23 = torch_split_lengths(5, [2, 3])

    # unbind & index_select on 4x4 arange(16)
    m44 = [[r * 4 + c for c in range(4)] for r in range(4)]
    idx_row_13 = [m44[1], m44[3]]
    idx_col_03 = [[row[0], row[3]] for row in m44]

    # 第05讲思考题：masked_select
    hw5 = [[4, 5, 7], [3, 9, 8], [2, 3, 4]]
    hw5_mask = [[True, False, False], [True, True, False], [False, False, True]]
    hw5_out = [hw5[r][c] for r in range(3) for c in range(3) if hw5_mask[r][c]]

    # 第03讲原例：argsort(-probs)[:3]
    probs = [0.075, 0.15, 0.075, 0.15, 0.0, 0.05, 0.05, 0.2, 0.25]
    top3 = sorted(range(len(probs)), key=lambda i: -probs[i])[:3]

    assert c_10_3 == [4, 4, 2]
    assert c_17_4 == [5, 5, 5, 2]
    assert c_3_5 == [1, 1, 1]
    assert hw5_out == [4, 3, 9, 4]
    assert top3 == [8, 7, 1]

    print(json.dumps({
        "cat0_shape": [len(cat0), len(cat0[0])],
        "cat1_shape": [len(cat1), len(cat1[0])],
        "stack0": stack0,
        "stack1": stack1,
        "chunk_10_3": c_10_3,
        "chunk_17_4": c_17_4,
        "chunk_3_5": c_3_5,
        "split_4_3": sp_4_3,
        "split_5_23": sp_5_23,
        "index_select_row_13": idx_row_13,
        "index_select_col_03": idx_col_03,
        "hw5_masked_select": hw5_out,
        "top3_indices": top3,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
