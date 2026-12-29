"""ref/layer0.py — 第0层「一块内存」参考实现（纯 Python 标准库，与页面 JS 逐位一致）
核对内容：
1. 6 个数一维内存按 C / F 顺序变形为 (2,3) 与 (3,2)
2. 4 个 float64 直接按 int32 字节重解释（还原原专栏第02讲 [0, 1072693248, ...] 真坑）
3. 第02讲 4 位同学 × 3 款游戏 interest_score 的 axis=0 / axis=1 求和与均值
4. 第02讲 np.arange(18).reshape(3,2,3) 沿 axis=0/1/2 取最大值
5. 第04讲 torch.tensor([1,2]) vs torch.Tensor([1,2]) 字节与类型对照
"""
import json
import struct


def reshape_c(flat, rows, cols):
    return [flat[r * cols : (r + 1) * cols] for r in range(rows)]


def reshape_f_from_2x3(flat, rows, cols):
    # 与 numpy.arange(6).reshape(2, 3).reshape((3, 2), order='F') 一致：
    # 先按列优先把 (2,3) 读成一维 [0,3,1,4,2,5]，再按列优先填进 (3,2)
    m23 = reshape_c(flat, 2, 3)
    col_stream = [m23[r][c] for c in range(3) for r in range(2)]
    out = [[0] * cols for _ in range(rows)]
    idx = 0
    for c in range(cols):
        for r in range(rows):
            out[r][c] = col_stream[idx]
            idx += 1
    return out


def dtype_reinterpret_bug():
    vals = [1.0, 2.0, 3.0, 4.0]
    raw_bytes = struct.pack("<4d", *vals)
    as_int32 = list(struct.unpack("<8i", raw_bytes))
    safe_astype = [int(v) for v in vals]
    return {
        "float64": vals,
        "byte_len": len(raw_bytes),
        "bad_int32_2x4": [as_int32[:4], as_int32[4:]],
        "safe_astype_2x2": [safe_astype[:2], safe_astype[2:]],
    }


def axis_2d():
    score = [
        [4, 7, 5],
        [4, 2, 5],
        [7, 2, 4],
        [1, 2, 4],
    ]
    sum_axis0 = [sum(score[r][c] for r in range(4)) for c in range(3)]
    sum_axis1 = [sum(row) for row in score]
    mean_axis0 = [round(v / 4.0, 4) for v in sum_axis0]
    mean_axis1 = [round(v / 3.0, 4) for v in sum_axis1]
    return {
        "score": score,
        "sum_axis0": sum_axis0,
        "sum_axis1": sum_axis1,
        "mean_axis0": mean_axis0,
        "mean_axis1": mean_axis1,
    }


def axis_3d():
    # shape (3, 2, 3)
    t = [[[d * 6 + r * 3 + c for c in range(3)] for r in range(2)] for d in range(3)]
    max0 = [[max(t[d][r][c] for d in range(3)) for c in range(3)] for r in range(2)]
    max1 = [[max(t[d][r][c] for r in range(2)) for c in range(3)] for d in range(3)]
    max2 = [[max(t[d][r][c] for c in range(3)) for r in range(2)] for d in range(3)]
    return {"max_axis0": max0, "max_axis1": max1, "max_axis2": max2}


def main():
    flat6 = list(range(6))
    res = {
        "flat6": flat6,
        "c_2x3": reshape_c(flat6, 2, 3),
        "c_3x2": reshape_c(flat6, 3, 2),
        "f_3x2": reshape_f_from_2x3(flat6, 3, 2),
        "dtype_bug": dtype_reinterpret_bug(),
        "axis_2d": axis_2d(),
        "axis_3d": axis_3d(),
        "tensor_vs_Tensor": {
            "torch.tensor([1, 2])": {"dtype": "torch.int64", "bytes_per_elem": 8, "total_bytes": 16, "index_ok": True},
            "torch.Tensor([1, 2])": {"dtype": "torch.float32", "bytes_per_elem": 4, "total_bytes": 8, "index_ok": False},
        },
    }
    assert res["dtype_bug"]["bad_int32_2x4"][0][:2] == [0, 1072693248]
    assert res["f_3x2"] == [[0, 4], [3, 2], [1, 5]]
    assert res["axis_2d"]["sum_axis0"] == [16, 13, 18]
    assert res["axis_2d"]["sum_axis1"] == [16, 11, 13, 7]
    assert res["axis_3d"]["max_axis0"] == [[12, 13, 14], [15, 16, 17]]
    assert res["axis_3d"]["max_axis1"] == [[3, 4, 5], [9, 10, 11], [15, 16, 17]]
    assert res["axis_3d"]["max_axis2"] == [[2, 5], [8, 11], [14, 17]]
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
