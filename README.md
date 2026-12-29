# 从一块内存到端到端训练（bytes-to-model）

一套用 three.js 做的 PyTorch 工程可视化交互课，参照极客时间《PyTorch 深度学习实战》（方远，共 32 讲）重新规划，和另外三门课保持独立完整且互补不重样：

在线看：https://wuliubao.github.io/bytes-to-model/

- [从 y = kx + b 到 Transformer](https://github.com/wuliubao/kxb-to-transformer)：数学函数复合直觉
- [从多臂老虎机到 RLHF](https://github.com/wuliubao/bandit-to-rlhf)：强化学习决策脉络
- [从一枚硬币到概率图](https://github.com/wuliubao/coin-to-graph)：机器学习与概率图直觉
- **本课（`bytes-to-model`）**：PyTorch 底层内存、Autograd 动态图、`nn.Module`、数据流水线、训练监控、多卡分布式与 CV/NLP 实战工程

整门课围绕**「1 块连续内存 + 5 行训练心跳」**展开，每一层只回答一个工程问题、只换一两个零件：

```python
Tensor = 一段连续的一维字节(Storage) + (dtype, shape, stride, device, grad_fn)

for x, y in loader:                        # ① 搬数据：原图/句子 → 规整批次张量
    pred = model(x)                        # ② 向前算：流过 nn.Module，边算边搭动态图
    loss = criterion(pred, y)              # ③ 算多差：输出与答案压成一个标量
    optimizer.zero_grad(); loss.backward() # ④ 倒着传：清旧账，沿图把梯度写进 .grad
    optimizer.step()                       # ⑤ 拧旋钮：按优化器规则更新参数
```

完整教学与排课方案见 [docs/plan.md](docs/plan.md)。

## 已完成页面（阶段一样板）

| 层 | 页面 | 这一层加了什么 | 对应原专栏 |
| --- | --- | --- | --- |
| 首页 | [index.html](index.html) | 课程总纲、5 行心跳、6 套画风分工、4 颗静默暗雷预告与完整路线图 | 全课 |
| 第 0 层 | [layer0-memory.html](layer0-memory.html) | 一块内存：`Storage`、`dtype` 字节错位坑、`C`/`F` 变形、`axis` 沿轴坍缩、`torch.tensor` vs `Tensor` | 01、02、04 讲 |
| 第 3 层 | [layer3-autograd.html](layer3-autograd.html) | 会记账的张量：Autograd 动态计算图、`requires_grad`、`grad_fn`、`is_leaf`、梯度累加与 `zero_grad()`、毁图/`retain_graph`、`detach()` 与 `no_grad()` | 04、12 讲 |
| 第 4 层 | [layer4-module.html](layer4-module.html) | 五步心跳与积木箱：常驻 5 行心跳、`nn.Module` 参数树（`super().__init__` / Python list 坑）、`LinearModel` 30 点真实训练、`CrossEntropyLoss` 接口、`train()`/`eval()`、`state_dict` 存档 | 11、13、14 讲、加餐 |

## 6 套画风与组件库

六套渲染与组件库直接通过 jsDelivr 固定标签引用 [wuliubao/skills](https://github.com/wuliubao/skills) 仓库，本仓库不放拷贝；一种画风只说一件事：

| 画风 | 只用来说 |
| --- | --- |
| `pleintoon` | 现实世界的数据源（真小猫、真海报） |
| `matrix-code` | 底层字节与原始数字流 |
| `mvworld` | 硬件槽位、数据工位、GPU 机柜与系统拓扑 |
| `nnviz` | 正在计算的张量方块墙、发光连线、前向与反向梯度粒子 |
| `wireframe` | 逻辑视图（`shape/stride` 壳）、`requires_grad` 追踪框、网络蓝图、感受野与分割网 |
| `pomo` | 模型收敛后留下的抽象神韵（独立画幅，不与 `nnviz` 混用） |

`ptviz/` 是这套课自己的公共零件（一维内存条、逻辑视图壳、5 行心跳条、动态计算图、一页课骨架与路线）。

## 本地运行

无需构建。在仓库根目录起一个静态服务器：

```bash
python -m http.server 8000
```

然后打开 http://localhost:8000 。页面从 CDN 加载 three.js r128、KaTeX 0.16.9 和上述组件库，需要联网。

## 共建与作者署名

本项目采用人机协同共建模式：

- **主作者**：[wuliubao](https://github.com/wuliubao)（选题规划、画风体系与教学范式设计、专栏对齐与验收把关）
- **AI 共同作者**：Antigravity（Gemini）（课程重排、组件与交互页面实现、参考脚本与对数校验）

提交记录遵循 GitHub 标准的 `Co-authored-by: Antigravity <noreply@google.com>` 共同作者标识规范。

## 参考实现与对数验证

`ref/` 下是每一层的 Python 参考实现（纯 Python 标准库可零依赖直接运行），随机数与页面 `NV.rng` 完全一致（mulberry32）：

```bash
python ref/layer0.py   # 第0层：C/F 变形、float64→int32 字节错位、4×3 轴聚合、3D max、tensor vs Tensor
python ref/layer3.py   # 第3层：微型 Autograd 引擎、前向/反向数值、忘 zero_grad 5 步发散、detach、动态分支与显存
python ref/layer4.py   # 第4层：第14讲 LinearModel 30 点数据集、BGD/SGD/MBGD 收敛轨迹、CE 双重 softmax、train/eval
```
