"""ref/common.py — 与浏览器端 NV.rng / NV.gauss 逐位一致的随机数工具（mulberry32 + Box-Muller）"""
import math


class Mulberry32:
    """与 nnviz.js 中 NV.rng(seed) 逐位一致的 32 位伪随机数生成器。"""
    def __init__(self, seed: int):
        self.a = seed & 0xFFFFFFFF

    def __call__(self) -> float:
        self.a = (self.a + 0x6D2B79F5) & 0xFFFFFFFF
        t = self.a
        t = ((t ^ (t >> 15)) * (t | 1)) & 0xFFFFFFFF
        t = (t ^ ((t + (((t ^ (t >> 7)) * (t | 61)) & 0xFFFFFFFF)) & 0xFFFFFFFF)) & 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296.0


def gauss(rng: Mulberry32) -> float:
    """与 nnviz.js 中 NV.gauss(r) 一致的 Box-Muller 标准正态采样。"""
    u = 0.0
    while u == 0.0:
        u = rng()
    v = rng()
    return math.sqrt(-2.0 * math.log(u)) * math.cos(2.0 * math.pi * v)


def randint(rng: Mulberry32, lo: int, hi: int) -> int:
    """返回 [lo, hi] 闭区间整数（用于生成确定性样本）。"""
    return lo + int(rng() * (hi - lo + 1))
