# 从一个张量到 CLIP（tensor-to-clip）

一套用 three.js 做的 PyTorch 工程可视化交互课，参照极客时间《PyTorch 深度学习实战》（方远，共 32 讲）重新规划，和另外三门课保持独立完整且互补不重样：

在线看：https://wuliubao.github.io/tensor-to-clip/

- [从 y = kx + b 到 Transformer](https://github.com/wuliubao/kxb-to-transformer)：数学函数复合直觉
- [从多臂老虎机到 RLHF](https://github.com/wuliubao/bandit-to-rlhf)：强化学习决策脉络
- [从一枚硬币到概率图](https://github.com/wuliubao/coin-to-graph)：机器学习与概率图直觉
- **本课（`tensor-to-clip`）**：PyTorch 底层内存、Autograd 动态图、`nn.Module`、数据流水线、训练监控、多卡分布式与 CV/NLP 实战工程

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

## 全部页面（全课 19 页圆满收官：首页 + 14 层主线 + 汇总层 + 3 条支线）

| 层 | 页面 | 这一层加了什么 | 对应原专栏 |
| --- | --- | --- | --- |
| 首页 | [index.html](https://wuliubao.github.io/tensor-to-clip/) | **60 秒六画风交互开篇（含独立 `pomo` 宣纸第 6 站）**、5 行心跳、4 颗暗雷预告与完整路线图 | 全课 |
| 第 0 层 | [layer0-memory.html](https://wuliubao.github.io/tensor-to-clip/layer0-memory.html) | 一块内存：`Storage`、`dtype` 字节错位坑、`C`/`F` 变形、`axis` 沿轴坍缩、`torch.tensor` vs `Tensor` | 01、02、04 讲 |
| 第 1 层 | [layer1-view.html](https://wuliubao.github.io/tensor-to-clip/layer1-view.html) | 换壳不搬家：`stride`、连续性与 `view`/`reshape`、浅拷贝人像事故、**暗雷一（RGB vs BGR 98.5%→2.0%）** | 03、04 讲 |
| 第 2 层 | [layer2-reshape.html](https://wuliubao.github.io/tensor-to-clip/layer2-reshape.html) | 张量变形记：`unsqueeze`/`squeeze`、`cat` vs `stack`、`chunk` 向上取整 vs `split`、`masked_select`、`argsort` | 03、05 讲 |
| 第 3 层 | [layer3-autograd.html](https://wuliubao.github.io/tensor-to-clip/layer3-autograd.html) | 会记账的张量：Autograd 动态计算图、`requires_grad`、`grad_fn`、`zero_grad()`、`retain_graph`、`detach()` 与 `no_grad()` | 04、12 讲 |
| 第 4 层 | [layer4-module.html](https://wuliubao.github.io/tensor-to-clip/layer4-module.html) | 五步心跳与积木箱：常驻 5 行心跳、`nn.Module` 参数树、第 14 讲 `LinearModel`、`CrossEntropyLoss`、`train/eval`、`state_dict` | 11、13、14 讲、加餐 |
| 第 5 层 | [layer5-loader.html](https://wuliubao.github.io/tensor-to-clip/layer5-loader.html) | 数据流水线：`Dataset`/`DataLoader`、`ToTensor`/`Normalize`、**暗雷二（长海报 `Resize(224)` 裁切坑）**、`make_grid` | 06、07、08 讲 |
| 第 6 层 | [layer6-conv.html](https://wuliubao.github.io/tensor-to-clip/layer6-conv.html) | 卷积算子家族：4D 形状与 `same` 约束、DW+PW 深度可分离省 8.4× 算力、空洞卷积感受野、`ConvTranspose2d` | 09、10、19 讲 |
| 第 7 层 | [layer7-monitor.html](https://wuliubao.github.io/tensor-to-clip/layer7-monitor.html) | 训练仪表盘：TensorBoard 离线平滑 vs Visdom 500 轮后期压扁、4 大训练病症盲测、`add_image` CHW/HWC 错位 | 11、15 讲 |
| 第 8 层 | [layer8-ddp.html](https://wuliubao.github.io/tensor-to-clip/layer8-ddp.html) | 一块卡不够用：`.to(device)`、DP 0 号卡 OOM 瓶颈 vs DDP 四进程 `DistributedSampler` + Ring All-Reduce、`NCCL/gloo/MPI` | 16 讲 |
| 第 9 层 | [layer9-classify.html](https://wuliubao.github.io/tensor-to-clip/layer9-classify.html) | 实战一图像分类：VGG/GoogLeNet/ResNet/EfficientNet 复合缩放、`pop('_fc')` 换头微调、10 张海报验证集 P/R 阈值与 badcase 日志 | 08、14、17、18 讲 |
| 第 10 层 | [layer10-segment.html](https://wuliubao.github.io/tensor-to-clip/layer10-segment.html) | 实战二图像分割：UNet 4 座跳跃桥拆桥对比、Soft DiceLoss 与 5% 小前景陷阱、**暗雷三（第 20 讲 `forward()` 现建 `BatchNorm2d` 抓虫）** | 19、20 讲 |
| 第 11 层 | [layer11-text.html](https://wuliubao.github.io/tensor-to-clip/layer11-text.html) | 让文字进张量：`jieba` 分词、词袋失序、NLTK TF-IDF 与“股价像火箭”陷阱、`nn.Embedding` 语义空间与 `8.33 ln N`、`pack_padded` | 21、22、23 讲、答疑 |
| 第 12 层 | [layer12-lstm-bert.html](https://wuliubao.github.io/tensor-to-clip/layer12-lstm-bert.html) | 实战三/四文本分类：双向 LSTM 复现 `('neg', 0.8874)` 与否定翻转 vs 多语言 BERT、**暗雷四上（漏 `attention_mask` 偷走 60% 注意力）**、`AdamW no_decay` | 22、23、24 讲、答疑 |
| 第 13 层 | [layer13-bart.html](https://wuliubao.github.io/tensor-to-clip/layer13-bart.html) | 实战五自动摘要：CNN 新闻 ROUGE-1/2/L、BART 拆开 `pipeline` 到 `generate()`、**暗雷四下（`labels=-100`）**、Scaling Laws + **独立 `pomo` 泼墨画卷收束** | 25 讲、加餐《基础模型》 |
| 汇总层 | [summary.html](https://wuliubao.github.io/tensor-to-clip/summary.html) | PyTorch 工程全图：14 座工程石岛地图、**7 项目 5 行换零件控制台**、**4 颗静默暗雷排雷台**、选型决策树、答疑 API 速查与「五个保持」 | 全课、答疑篇、结束语 |
| 支线 1 | [branch1-env.html](https://wuliubao.github.io/tensor-to-clip/branch1-env.html) | 环境与 GPU 排障实验室：4 层供电栈诊断 `cuda.is_available()`、`nvidia-smi`、Docker `--gpus all` 与 `CUDA_VISIBLE_DEVICES` 重映射 | 01、16 讲 |
| 支线 2 | [branch2-debug.html](https://wuliubao.github.io/tensor-to-clip/branch2-debug.html) | PyTorch 抓虫靶场：专栏与答疑篇 **8 个真实报错 / 静默 Bug** 点行排雷闯关 | 答疑篇、02–20 讲 |
| 支线 3 | [branch3-clip.html](https://wuliubao.github.io/tensor-to-clip/branch3-clip.html) | 多模态与基础模型跃迁：CLIP 图文双塔 `6×6` 余弦热力图、零样本中文提示词分类与 Scaling Laws 三旋钮 | 加餐《基础模型》、结束语 |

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
- **AI 共同作者**：[Antigravity](https://github.com/apps/antigravity-for-github)（`antigravity-for-github[bot]`，Gemini）（课程重排、组件与交互页面实现、参考脚本与对数校验）

提交记录遵循 GitHub 标准的 `Co-authored-by: antigravity-for-github[bot] <334007313+antigravity-for-github[bot]@users.noreply.github.com>` 共同作者标识规范。

## 参考实现与对数验证

`ref/` 下是每一层的 Python 参考实现（纯 Python 标准库可零依赖直接运行），随机数与页面 `NV.rng` 完全一致（mulberry32）：

```bash
python ref/layer0.py   # 第0层：C/F 变形、float64→int32 字节错位、4×3 轴聚合、3D max、tensor vs Tensor
python ref/layer1.py   # 第1层：stride 连续性、contiguous 4×4、浅拷贝污染、8×8 小猫 RGB/BGR 置信度
python ref/layer2.py   # 第2层：cat/stack、chunk 向上取整、split、index/masked_select、Top-3 argsort
python ref/layer3.py   # 第3层：微型 Autograd 引擎、前向/反向数值、忘 zero_grad 8 步反弹、detach 与显存
python ref/layer4.py   # 第4层：第14讲 LinearModel 30 点数据集、BGD/MBGD 收敛轨迹、CE 双重 softmax
python ref/layer5.py   # 第5层：DataLoader 洗牌序列、420×224 长海报裁切面积、-50 变暗归一化对齐
python ref/layer6.py   # 第6层：第09讲 4×4 same、第10讲 DW+PW 乘加比、空洞感受野、第19讲转置卷积
python ref/layer7.py   # 第7层：第15讲 500 轮曲线与 Visdom 压扁占比、4 大病症 Train/Val 曲线
python ref/layer8.py   # 第8层：单卡 / DP / DDP 4 卡显存与 OOM 阈值、星型 vs Ring All-Reduce 通信量
python ref/layer9.py   # 第9层：VGG/Inception 算力、EfficientNet B0–B7 缩放、16 张海报验证集 P/R 阈值
python ref/layer10.py  # 第10层：12×12 抠猫掩码、4 座跳跃桥前后对比、5% 小前景陷阱、暗雷三 BN 注册体检
python ref/layer11.py  # 第11层：词袋失序、第21讲 NLTK TF-IDF 与“火箭”陷阱、8.33 ln N、pack_padded 占比
python ref/layer12.py  # 第12层：BiLSTM ('neg',0.8874) 与否定翻转、BERT“苹果”语境、暗雷四上 mask、AdamW no_decay
python ref/layer13.py  # 第13层：CNN 新闻 ROUGE-1/2/L (LCS) 对比、暗雷四下 labels=-100 梯度权重
python ref/branch1.py  # 支线1：4 层 CUDA 驱动/编译版本排障矩阵与 CUDA_VISIBLE_DEVICES 映射
python ref/branch3.py  # 支线3：CLIP 6×6 归一化余弦相似度、零样本概率与 Scaling Laws 幂律损失
node tools/verify_parity.mjs   # 全量 19 页 JS 语法与安全审计 + 16 份 Python↔JS 逐项对数校验
```
