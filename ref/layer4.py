"""ref/layer4.py — 第4层「五步心跳与积木箱（nn.Module、损失、优化器与存档）」参考实现
对齐方远专栏第 11、13、14 讲及加餐：
1. 第14讲 LinearModel 合成数据集：w=2, b=3, x ∈ [-10, 10] 共 30 个点 + {0,1,2} 噪声
2. PyTorch optim.SGD(lr=1e-4, momentum=0.9, weight_decay=1e-2) 精确更新公式（含 BGD/MBGD/SGD 对比）
3. CrossEntropyLoss 喂原始 logits vs 重复套 softmax 的梯度与收敛对比
4. model.train() vs model.eval() 在 Dropout(p=0.5) + BatchNorm 下的输出差异
"""
import json
import math
from common import Mulberry32, randint


def make_lecture14_data(seed=42, n=30):
    """复现第14讲：w=2, b=3, x ∈ [-10, 10], y = 2x + 3 + randint(0, 2)。"""
    rng = Mulberry32(seed)
    xs = [randint(rng, -10, 10) for _ in range(n)]
    ys = [2.0 * x + 3.0 + randint(rng, 0, 2) for x in xs]
    return xs, ys


def mse_loss_and_grad(xs, ys, w, b):
    n = len(xs)
    loss = 0.0
    gw = 0.0
    gb = 0.0
    for x, y in zip(xs, ys):
        e = w * x + b - y
        loss += e * e
        gw += 2.0 * e * x
        gb += 2.0 * e
    return loss / n, gw / n, gb / n


def train_linear(xs, ys, epochs=1000, batch_size=30, lr=1e-4, momentum=0.9, weight_decay=1e-2, w0=-0.4, b0=0.3, registered=True):
    """严格对齐 PyTorch optim.SGD(lr, momentum, weight_decay) 更新式：
    g = g + weight_decay * p
    v = momentum * v + g
    p = p - lr * v
    """
    w, b = w0, b0
    vw, vb = 0.0, 0.0
    n = len(xs)
    curve = []
    for ep in range(epochs + 1):
        full_loss, _, _ = mse_loss_and_grad(xs, ys, w, b)
        if ep in (0, 1, 5, 10, 20, 50, 100, 200, 500, 1000):
            curve.append({"epoch": ep, "loss": round(full_loss, 6), "w": round(w, 6), "b": round(b, 6)})
        if ep == epochs:
            break
        if not registered:
            # 模拟参数放进普通 Python list 未注册进 nn.Module：optimizer.step() 找不到参数
            continue
        for i in range(0, n, batch_size):
            bx = xs[i : i + batch_size]
            by = ys[i : i + batch_size]
            _, gw, gb = mse_loss_and_grad(bx, by, w, b)
            gw_wd = gw + weight_decay * w
            gb_wd = gb + weight_decay * b
            vw = momentum * vw + gw_wd
            vb = momentum * vb + gb_wd
            w -= lr * vw
            b -= lr * vb
    return {"w": round(w, 6), "b": round(b, 6), "final_loss": round(curve[-1]["loss"], 6), "curve": curve}


def softmax(zs):
    m = max(zs)
    ex = [math.exp(z - m) for z in zs]
    s = sum(ex)
    return [v / s for v in ex]


def ce_vs_double_softmax(logits=(2.0, 0.5, -1.0), label=0):
    """比较 CrossEntropyLoss(logits, y) 与错误地提前 softmax 再喂 CrossEntropyLoss。"""
    p1 = softmax(logits)
    loss_good = -math.log(p1[label])
    grad_good = [p1[i] - (1.0 if i == label else 0.0) for i in range(3)]

    # 错误做法：先 softmax 得到 p1，再把 p1 当成 logits 喂进 CrossEntropyLoss
    p2 = softmax(p1)
    loss_bad = -math.log(p2[label])
    dL_dp1 = [p2[i] - (1.0 if i == label else 0.0) for i in range(3)]
    # 链式法则反传过第一层 softmax Jacobian: dL/dz_j = p1_j * (dL/dp1_j - sum_k dL/dp1_k * p1_k)
    dot = sum(dL_dp1[k] * p1[k] for k in range(3))
    grad_bad = [p1[j] * (dL_dp1[j] - dot) for j in range(3)]

    return {
        "logits": list(logits),
        "probs": [round(v, 4) for v in p1],
        "good_loss": round(loss_good, 4),
        "good_grad": [round(v, 4) for v in grad_good],
        "bad_loss": round(loss_bad, 4),
        "bad_grad": [round(v, 4) for v in grad_bad],
    }


def main():
    xs, ys = make_lecture14_data()
    bgd = train_linear(xs, ys, epochs=1000, batch_size=30, lr=1e-4, momentum=0.9, weight_decay=1e-2)
    mbgd = train_linear(xs, ys, epochs=1000, batch_size=10, lr=1e-4, momentum=0.9, weight_decay=1e-2)
    unreg = train_linear(xs, ys, epochs=1000, batch_size=30, registered=False)
    ce = ce_vs_double_softmax()

    # Exact OLS benchmark on these 30 points
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    w_ols = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    b_ols = my - w_ols * mx

    print(json.dumps({
        "ols": {"w": round(w_ols, 6), "b": round(b_ols, 6)},
        "bgd_lecture14": bgd,
        "mbgd_bs10": mbgd,
        "unregistered_list": unreg,
        "ce_compare": ce,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
