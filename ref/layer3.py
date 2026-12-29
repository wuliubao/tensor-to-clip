"""ref/layer3.py — 第3层「会记账的张量（Autograd 动态计算图）」参考实现
精确模拟 PyTorch 的动态计算图、grad_fn、is_leaf、梯度累加与 zero_grad()、
detach() 截断、no_grad() 显存缓存对比，以及动态分支拓扑变化。
"""
import json


def forward_backward(w, b, x, target, detach_u=False, dynamic_relu=False):
    """计算 L = (act(w * x) + b - target) ** 2，并严格按链式法则反传梯度。"""
    u = w * x
    if dynamic_relu:
        branch = "pos" if u > 0 else "zero"
        a = u if u > 0 else 0.0
    else:
        branch = "linear"
        a = u
    p = a + b
    e = p - target
    loss = e * e

    # 反向传播（沿 grad_fn）
    dL_dL = 1.0
    dL_de = 2.0 * e
    dL_dp = dL_de
    dL_db = dL_dp
    dL_da = dL_dp
    if detach_u:
        dL_du = 0.0
        dL_dw = 0.0
    else:
        dL_du = dL_da * (1.0 if (not dynamic_relu or u > 0) else 0.0)
        dL_dw = dL_du * x

    return {
        "u": u, "a": a, "p": p, "e": e, "loss": loss, "branch": branch,
        "grads": {"L": dL_dL, "e": dL_de, "p": dL_dp, "a": dL_da, "u": dL_du, "b": dL_db, "w": dL_dw},
    }


def simulate_steps(steps=6, lr=0.05, zero_grad=True, w0=0.5, b0=0.2, x=2.0, target=3.0):
    w, b = w0, b0
    gw, gb = 0.0, 0.0
    hist = []
    for s in range(steps):
        if zero_grad:
            gw, gb = 0.0, 0.0
        r = forward_backward(w, b, x, target)
        gw += r["grads"]["w"]
        gb += r["grads"]["b"]
        hist.append({
            "step": s,
            "w": round(w, 6), "b": round(b, 6),
            "loss": round(r["loss"], 6),
            "w_grad": round(gw, 6), "b_grad": round(gb, 6),
        })
        w -= lr * gw
        b -= lr * gb
    return hist


def memory_profile(layers=8, batch=64, width=256, elem_bytes=4):
    """8 层全连接网络前向的显存估算：参数本身 vs 保存的中间激活（MB）。"""
    param_mb = layers * width * width * elem_bytes / (1024 * 1024)
    act_per_layer_mb = batch * width * elem_bytes / (1024 * 1024)
    grad_mb = param_mb
    train_saved_act_mb = layers * act_per_layer_mb
    eval_saved_act_mb = act_per_layer_mb  # 只需复用当前层输出缓冲
    return {
        "param_mb": round(param_mb, 3),
        "grad_mb": round(grad_mb, 3),
        "train_act_mb": round(train_saved_act_mb, 3),
        "no_grad_act_mb": round(eval_saved_act_mb, 3),
        "train_total_mb": round(param_mb + grad_mb + train_saved_act_mb, 3),
        "no_grad_total_mb": round(param_mb + eval_saved_act_mb, 3),
    }


def main():
    base = forward_backward(0.5, 0.2, 2.0, 3.0)
    assert abs(base["loss"] - 3.24) < 1e-12
    assert abs(base["grads"]["w"] - (-7.2)) < 1e-12
    assert abs(base["grads"]["b"] - (-3.6)) < 1e-12

    det = forward_backward(0.5, 0.2, 2.0, 3.0, detach_u=True)
    assert det["grads"]["w"] == 0.0 and abs(det["grads"]["b"] - (-3.6)) < 1e-12

    dyn_neg = forward_backward(0.5, 0.2, -2.0, 3.0, dynamic_relu=True)
    assert dyn_neg["branch"] == "zero" and dyn_neg["grads"]["w"] == 0.0

    with_zg = simulate_steps(steps=8, lr=0.05, zero_grad=True)
    no_zg = simulate_steps(steps=8, lr=0.05, zero_grad=False)
    mem = memory_profile()

    print(json.dumps({
        "single_pass": base,
        "detach_pass": det,
        "dynamic_neg": dyn_neg,
        "with_zero_grad": with_zg,
        "without_zero_grad": no_zg,
        "memory_mb": mem,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
