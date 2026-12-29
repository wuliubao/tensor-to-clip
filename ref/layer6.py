"""ref/layer6.py — 第6层「卷积算子家族（标准、深度可分离、空洞与转置卷积）」参考实现
对齐方远专栏第 09、10、19（上）讲全部算例与思考题：
1. 第09讲原例：4×4 [[4,1,7,5],[4,4,2,5],[7,7,2,4],[1,0,2,4]] 与 2×2 [[1,0],[2,1]]，padding='same' -> 4×4 输出
2. 第10讲原例与思考题：标准卷积 vs 深度可分离卷积 (DW+PW) 乘加次数 MACs 精确计算（[1,3,5,5]→4核 及 [1,3,128,128]→10核）
3. 空洞卷积 dilation=1,2,3 感受野与有效核宽计算
4. 第19讲原例：ConvTranspose2d [[1,2],[3,4]] 与 [[1,0],[1,1]] -> 3×3 [[1,2,0],[4,7,2],[3,7,4]]，及“不可逆原值”验证
"""
import json


def conv2d_single(inp, ker, stride=1, pad_top=0, pad_left=0, pad_bot=0, pad_right=0, dilation=1):
    H, W = len(inp), len(inp[0])
    kH, kW = len(ker), len(ker[0])
    pH, pW = H + pad_top + pad_bot, W + pad_left + pad_right
    padded = [[0.0] * pW for _ in range(pH)]
    for r in range(H):
        for c in range(W):
            padded[r + pad_top][c + pad_left] = inp[r][c]
    eff_kH = dilation * (kH - 1) + 1
    eff_kW = dilation * (kW - 1) + 1
    oH = (pH - eff_kH) // stride + 1
    oW = (pW - eff_kW) // stride + 1
    out = []
    for r in range(oH):
        row = []
        for c in range(oW):
            s = 0.0
            for kr in range(kH):
                for kc in range(kW):
                    s += padded[r * stride + kr * dilation][c * stride + kc * dilation] * ker[kr][kc]
            row.append(s)
        out.append(row)
    return out


def conv_transpose2d_single(inp, ker, stride=1, padding=0):
    H, W = len(inp), len(inp[0])
    kH, kW = len(ker), len(ker[0])
    oH = (H - 1) * stride - 2 * padding + kH
    oW = (W - 1) * stride - 2 * padding + kW
    out = [[0.0] * oW for _ in range(oH)]
    for r in range(H):
        for c in range(W):
            for kr in range(kH):
                for kc in range(kW):
                    orow = r * stride + kr - padding
                    ocol = c * stride + kc - padding
                    if 0 <= orow < oH and 0 <= ocol < oW:
                        out[orow][ocol] += inp[r][c] * ker[kr][kc]
    return out


def dw_pw_macs(in_c, out_c, h, w, k=3):
    oh, ow = h - k + 1, w - k + 1
    std = k * k * in_c * out_c * oh * ow
    dw = k * k * in_c * oh * ow
    pw = 1 * 1 * in_c * out_c * oh * ow
    dwpw = dw + pw
    return {
        "in_shape": [1, in_c, h, w],
        "out_shape": [1, out_c, oh, ow],
        "std_macs": std,
        "dw_macs": dw,
        "pw_macs": pw,
        "dwpw_macs": dwpw,
        "ratio": round(dwpw / std, 4),
        "formula_ratio": round(1.0 / out_c + 1.0 / (k * k), 4),
    }


def main():
    # 第09讲原例：padding='same'（PyTorch 对偶数 2×2 核采用左0右1、上0下1 补零）
    inp4 = [[4, 1, 7, 5], [4, 4, 2, 5], [7, 7, 2, 4], [1, 0, 2, 4]]
    ker2 = [[1, 0], [2, 1]]
    out_same = conv2d_single(inp4, ker2, stride=1, pad_top=0, pad_bot=1, pad_left=0, pad_right=1)
    out_valid = conv2d_single(inp4, ker2, stride=1)

    # 第10讲算力对比
    macs_5x5 = dw_pw_macs(3, 4, 5, 5, k=3)
    macs_128 = dw_pw_macs(3, 10, 128, 128, k=3)
    macs_64c = dw_pw_macs(64, 128, 32, 32, k=3)

    # 空洞卷积感受野
    dil_rf = [{"dilation": d, "eff_kernel": d * (3 - 1) + 1, "params": 9} for d in (1, 2, 3)]

    # 第19讲原例：转置卷积 2×2 -> 3×3
    t_in = [[1, 2], [3, 4]]
    t_ker = [[1, 0], [1, 1]]
    t_out = conv_transpose2d_single(t_in, t_ker, stride=1, padding=0)

    # 不可逆原值实验：3×3 原图 -> Conv2d(2×2) 得 2×2 -> ConvTranspose2d(2×2) 回 3×3
    orig3 = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
    down2 = conv2d_single(orig3, t_ker)
    up3 = conv_transpose2d_single(down2, t_ker)

    assert out_same == [[16.0, 11.0, 16.0, 15.0], [25.0, 20.0, 10.0, 13.0], [9.0, 9.0, 10.0, 12.0], [1.0, 0.0, 2.0, 4.0]]
    assert t_out == [[1.0, 2.0, 0.0], [4.0, 7.0, 2.0], [3.0, 7.0, 4.0]]
    assert up3 != orig3

    print(json.dumps({
        "lec09_same": out_same,
        "lec09_valid": out_valid,
        "lec10_5x5": macs_5x5,
        "lec10_hw_128": macs_128,
        "lec10_64to128": macs_64c,
        "dilation_rf": dil_rf,
        "lec19_convT": t_out,
        "non_invertible_check": {"orig3": orig3, "down2": down2, "up3": up3},
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
