# 从一个张量到 CLIP：PyTorch 工程可视化交互学习方案

> 参照专栏：极客时间《PyTorch 深度学习实战》（方远，共 32 讲）  
> 共建署名：主作者 [wuliubao](https://github.com/wuliubao) · AI 共同作者 Antigravity (Gemini)  
> 参考工程：[kxb-to-transformer](https://github.com/wuliubao/kxb-to-transformer)、[bandit-to-rlhf](https://github.com/wuliubao/bandit-to-rlhf)、[coin-to-graph](https://github.com/wuliubao/coin-to-graph)  
> 画风体系：[wuliubao/skills](https://github.com/wuliubao/skills) 全部 6 套渲染与组件库（`pleintoon` / `matrix-code` / `mvworld` / `nnviz` / `wireframe` / `pomo`）

---

## 一、总纲：1 块连续内存、5 行训练心跳、4 颗静默暗雷

### 1. 与前三门课的边界（独立完整，绝不重样）

前面三门课已经把数学直觉与算法脉络讲透了：

| 课程 | 回答的核心问题 | 讲透了什么（本课不重讲） |
| --- | --- | --- |
| `kxb-to-transformer` | 大模型背后的数学函数怎么复合出来？ | `y = kx + b` → 点积 → 矩阵变换 → MLP 空间折叠与链式法则 → Transformer 数学结构 |
| `bandit-to-rlhf` | 智能体怎么靠试错与奖励学会决策？ | 老虎机 → MDP → DP/MC/TD → Q-learning/DQN → PPO/RLHF/DPO/GRPO |
| `coin-to-graph` | 机器学习怎么从数据猜规律、管不确定性？ | 贝叶斯/回归/正则/ROC/SVM/树/集成/概率图 + 支线（优化器下山轨迹、CNN 图章直觉、RNN 门控直觉、迁移直觉） |
| **本课（`tensor-to-clip`）** | **一个张量里的数字，怎么在 PyTorch 里走完一条工业级深度学习流水线，一路合流到多模态 CLIP？** | **内存布局与视图、Autograd 动态计算图引擎、`nn.Module` 与 `state_dict`、`Dataset/DataLoader` 流水线、卷积算子工程参数、训练监控与排错、单机多卡 DP/DDP、CV/NLP 五大端到端工程实战与 CLIP 零样本** |

全课同样独立完整：没看过前三门课的人照样能顺畅读完；看过前三门课的人，会在每一层看到“算法原理落地到 PyTorch 工程里真正长什么样、最容易在哪儿静默翻车”。

### 2. 贯穿全课的一套骨架：1 块内存 + 5 行心跳

原专栏 32 讲跨越 NumPy、Tensor、Torchvision、卷积、损失、梯度、优化、建网、可视化、分布式，以及图像分类、图像分割、LSTM 情感分析、BERT 文本分类、BART 摘要五大实战。拆开看，**整门课背后只有两个反复出现的东西**：

**底层：1 块连续内存 + 1 张索引卡片（Tensor 的真相）**

```python
Tensor = 一段连续的一维字节(Storage) + (dtype, shape, stride, device, grad_fn)
```

改形状、转置、切片，大多只是**换了一张索引卡片**，底下的字节一动不动；真正触发搬家、报错、静默污染，全是因为没分清“改卡片”还是“改内存”。

**上层：5 行训练心跳（每一页代码面板顶上常驻，类似 `coin-to-graph` 的两行代码条）**

```python
for x, y in loader:                        # ① 搬数据：原图/句子 → 规整批次张量
    pred = model(x)                        # ② 向前算：流过 nn.Module，边算边搭动态图
    loss = criterion(pred, y)              # ③ 算多差：输出与答案压成一个标量
    optimizer.zero_grad(); loss.backward() # ④ 倒着传：清旧账，沿图把梯度写进 .grad
    optimizer.step()                       # ⑤ 拧旋钮：按优化器规则更新参数
```

无论是第 14 讲 30 个点的 `LinearModel`，还是第 18 讲的 `EfficientNet`、第 20 讲的 `UNet`、第 23 讲的双向 `LSTM`、第 24 讲的 `BERT`、第 25 讲的 `BART`，**骨架一行都没变，每一层只是替换或放大其中一两行的零件**。

### 3. 两个贯穿主角

延续 `coin-to-graph`“用极少数具象主角串完一整门课”的思路，主角直接取自方远专栏的真实素材，做成统一风格的可交互标本：

1. **视觉主角：一只小猫 + 一张细长「课程海报」**（对齐原课第 03、07、14、18、19、20 讲的 `jk.jpg` / `dog.jpg` / 极客时间海报 / 8 张标注猫）。小猫和海报一开始是真实 3D/彩色图，随后被读成 RGB 矩阵，一路走完通道反转、缩放裁切、卷积提特征、EfficientNet 分类和 UNet 逐像素抠图。
2. **文字主角：两句短中文 + 一条影评**（对齐原课第 21–25 讲的 `"我喜欢你"` vs `"你喜欢我"`、`"极客时间棒呆啦"`、`"This film is terrible!"` 以及一段英文短新闻）。用来一路演示分词、词袋失序、变长补齐、双向 LSTM 情感打分、BERT 多义词（`"苹果"`）上下文嵌入与 BART 生成摘要。

### 4. 一条贯穿全课的悬念线：4 颗「不报错却算错」的静默暗雷

呼应方远在结束语里最掏心窝的一句话——*“训练指标很好，上线结果完全不对”*——本课从首页就埋下一道悬念：**同一份网络、同一份数据，为什么训练准确率 99%，一上线却全翻车？**

全课分 4 处逐个拆弹（每颗雷都来自专栏真实事故或代码细节）：

1. **暗雷一（第 1 层拆弹）**：训练用 Pillow (RGB)、推理用 OpenCV (BGR) 导致通道静默颠倒；以及方远亲历的手机人像分割**浅拷贝覆盖上一帧输出**事故。
2. **暗雷二（第 5 层拆弹）**：`transforms.Resize(224)` 传整数只按短边等比缩放，接 `CenterCrop` 直接把细长海报核心内容切没（原课第 07、18 讲）；以及验证/推理忘了做与训练一致的 `Normalize`。
3. **暗雷三（第 4、10 层拆弹）**：`forward()` 里现 `new` 层（**精准抓出原课第 20 讲 `UNet Block.forward()` 里现建 `nn.BatchNorm2d` 的真实代码坑！**）导致参数未注册进 `state_dict`；以及推理忘写 `model.eval()` 和 `torch.no_grad()`。
4. **暗雷四（第 11、12、13 层拆弹）**：变长文本不传 `pack_padded_sequence` / `attention_mask`，或生成任务微调忘了把 `labels` 里的 `pad_token_id` 设为 `-100`，导致模型拼命学填充符。

### 5. 全程 4 处跨层回扣

- **回扣 1**：第 0–1 层的 `stride` / `contiguous` / 浅拷贝，在第 5 层 `ToTensor`（HWC→CHW）、第 10 层 `UNet` 通道拼接、第 12 层 `view(-1, num_labels)` 反复出现。
- **回扣 2**：第 2 层的 `unsqueeze` / `cat` / `masked_select`，在第 6 层 `Conv2d` 缺 batch 维报 4D 错、第 10 层 `UNet` 跳跃连接 `torch.cat((up, enc), dim=1)`、第 13 层 `labels[labels == pad] = -100` 原样重现。
- **回扣 3**：第 3 层的 `requires_grad=False` / `no_grad()` / `zero_grad()`，在第 4 层训练循环、第 9 层冻结骨干微调、第 12 层验证评估循环里反复调用。
- **回扣 4**：第 4 层的 `nn.Module` 参数注册树与 `state_dict`，在第 8 层 DDP 广播权重与 `rank==0` 存盘、第 9 层 `pop('_fc')` + `strict=False` 微调加载、第 10 层 `UNet` 抓虫里一以贯之。

---

## 二、为什么重排原专栏 32 讲？

原专栏按「基础(01–05) → Torchvision(06–08) → 卷积(09–10) → 损失/梯度/优化(11–13) → 建网(14) → 可视化/分布式(15–16) → CV/NLP 实战(17–25)」线性展开，学习体验上有四处明显断层：

1. **上手闭环太晚**：学完前 13 讲（占全课一半）还没见过一个能跑通的 PyTorch 训练脚本；第 08 讲就已经在微调 `GoogLeNet`，而 `nn.Module` 直到第 14 讲才讲，导致第 14 讲不得不“再说微调”。
2. **缺少 PyTorch 引擎灵魂**：第 12 讲只讲了数学偏导和链式法则，没有展开 PyTorch 真正的杀手锏——**Autograd 动态计算图、`grad_fn`、`is_leaf`、`detach` 与 `no_grad`**；第 13 讲只用一句话提了 `zero_grad()`。
3. **同家族算子被拆散**：普通卷积、深度可分离卷积、空洞卷积在 09–10 讲，它们的对偶算子**转置卷积**却拖到第 19 讲，放在一起学更容易一次打通“下采样—扩感受野—上采样”的形状规律。
4. **工程排查零散**：很多极宝贵的排错经验散落在各讲正文与《答疑篇》里，缺乏统一的“看曲线、查张量、抓静默 Bug”训练。

### 重排后的四段式学习流

```mermaid
flowchart LR
    A["第一段：张量地基<br/>(第0–2层：内存/视图/变形)"] --> B["第二段：训练引擎<br/>(第3–6层：Autograd/nn.Module/DataLoader/卷积家族)"]
    B --> C["第三段：监控与扩容<br/>(第7–8层：TensorBoard-Visdom/DP-DDP多卡)"]
    C --> D["第四段：五大实战<br/>(第9–10层视觉 / 第11–13层NLP与基础模型)"]
    D --> E["汇总层：工程地图<br/>(5行控制台+排雷台+选型树)"]
    A -.-> S1["支线1：环境与GPU排障"]
    C -.-> S2["支线2：PyTorch抓虫靶场"]
    D -.-> S3["支线3：CLIP与基础模型"]
```

---

## 三、全部 6 套画风的唯一分工规范

严格继承 `coin-to-graph` 的铁律：**一种画风只说一件事，绝不为了炫技乱叠**，并严格遵守各技能 `SKILL.md` 中的技术限制：

| 画风 | 组件库（jsDelivr 固定标签） | 在本课里的唯一语义 | 关键约束与避坑 | 主要出场位置 |
| --- | --- | --- | --- | --- |
| **`pleintoon`** | `pleintoon--v1.1.0` | **现实世界的原始输入**：还没读进内存的真小猫、真海报 | 与 `mvworld` 混用时只让主角用 `PT.toon`，石头保持 `mvworld` 原样；小主角矮于 100px 时把 `uRimK` 调到 `.45`；需 WebGL2 | 首页第 1–2 站；第 1、5、9、10 层的大号小猫/海报主角 |
| **`matrix-code`** | `matrix-code--v1.2.0` | **底层字节与原始数字流**：现实图像/文字一旦读进电脑，只剩一串数字 | 与 `mvworld`/`nnviz` 混用必用 `dusk` 主题 + `mode: 'env'` 保持数值色准确；用 `code.to(1)` 做 1.6 秒“现实→字节”扫描渐变 | 首页第 2 站分屏；第 0 层物理内存带；第 1 层图片读入；第 11 层文本变 ID 流 |
| **`mvworld`** | `mvworld--v2.0.0` | **硬件槽位、数据工位与系统拓扑**：内存条、石板坐标系、DataLoader 传送带、多卡 GPU 机柜石岛、UNet 阶梯塔、汇总地图 | 与 `nnviz` 混用必用 `dusk` 主题、`raised` 视角；石头只做造型不表数值，高度/颜色留给数值石柱 | 几乎每一层主舞台的环境与硬件结构层 |
| **`nnviz`** | `nnviz--v1.1.0` | **正在算的张量与梯度**：张量方块墙、参数磨砂立方体、前向蓝橙连线、反向品红/电光紫梯度粒子、实时公式与代码面板 | 磨砂立方体（参数/损失）不发光；颜色全课统一：冰蓝正、琥珀橙负、冰白无符号大小（概率/损失/显存）、品红/电光紫反向梯度、青绿参数更新/通信同步、薄荷绿当前高亮 | 几乎每一层主计算区（所有张量、卷积计算、Autograd 反向、优化器状态、注意力矩阵） |
| **`wireframe`** | `wireframe--v1.0.0` | **逻辑视图、网络蓝图与空间采样**：不搬内存的 `shape/stride` 外壳、`nn.Module` 模块透视、`requires_grad` 追踪框、感受野/像素分割网格 | 默认 `edges: 'quad'` 去掉斜线；`'lines'`/`'frag'` 透视内部存储与逻辑壳；`'twice'` 高亮被 Autograd 追踪或选中的层；`'post'` + `wire.to(1)` 扫感受野与像素分割网 | 首页第 3 站；第 0–1 层视图外壳；第 3 层追踪高亮；第 6 层感受野/空洞/转置卷积栅格；第 4/9/10 层网络蓝图与分割网 |
| **`pomo`** | `pomo--v1.0.0` | **学完留下的抽象神韵**：把 19 万个像素或整篇长文压缩后的语义精华（预训练表征 / 类别概念 / 文本摘要） | **硬约束：绝不与 `nnviz` 混用**（水墨无正负色，白字压宣纸看不清）。仅用于独立固定画幅或直接套在 `pleintoon`/`mvworld` 主体上，搭配 `words` 题款与 `chop` 朱印 | 首页第 6 站（196,608 个数 → 几笔水墨小猫 + 题款）；第 13 层摘要收尾独立对比画幅 |

---

## 四、完整路线总表（14 层主线 + 汇总层 + 3 条支线）

### 主线（14 层 + 汇总层）

| 层 | 名字 | 这一层要回答的问题 | 新零件（PyTorch 工程核心） | 对应原专栏讲次 | 画风组合 |
| --- | --- | --- | --- | --- | --- |
| **第 0 层** | **一块内存** | 同样 24 个字节，怎么既能当小数又能换形状、沿着轴求平均？ | `ndarray`/`Tensor` 底层一维 `Storage`、`dtype`（直接改字节坑）、`shape`、`order='C'/'F'`、`axis` 坍缩、`torch.tensor()` vs `Tensor()` | 01、02、04 | `matrix-code` + `mvworld` + `wireframe` + `nnviz` |
| **第 1 层** | **换壳不搬家** | 为什么 `permute` 之后调用 `view` 会报错，改切片还会改花原图？ | `stride` 步长、`is_contiguous()`、`view` vs `reshape`、`asarray`/`.view()` 浅拷贝 vs `.copy()` 深拷贝、**暗雷一：RGB/BGR 与浅拷贝事故** | 03、04 | `pleintoon` + `matrix-code` + `mvworld` + `wireframe` + `nnviz` |
| **第 2 层** | **张量变形记** | 多张图怎么叠成一批、通道怎么拆、按条件怎么挑数？ | `squeeze`/`unsqueeze`、`cat` vs `stack`、`chunk`（向上取整）vs `split`、`unbind`、`index_select`、`masked_select`、`argmax`/`argsort` | 03、05 | `mvworld` + `wireframe` + `nnviz` |
| **第 3 层** | **会记账的张量** | 一句 `loss.backward()`，PyTorch 怎么知道每个权重该往哪拧？ | **Autograd 动态计算图**：`requires_grad`、`grad_fn`、`is_leaf`、前向建图/反向毁图、梯度累加与 `zero_grad()`、`detach()` 与 `torch.no_grad()` | 04、12 | `mvworld` + `nnviz` + `wireframe` |
| **第 4 层** | **五步心跳与积木箱** | 怎样把零散的张量、损失、优化器装成可复用、可存档的 `nn.Module`？ | **5 行心跳总亮相**、`nn.Module`（`super().__init__()`、`nn.Parameter`、`named_parameters`）、`train()`/`eval()`、`state_dict` vs 整模型存档、常用 `Loss` 与 `Optimizer` 接口、Epoch/Step/`batch_size` | 11、13、14、加餐(ML) | `mvworld` + `nnviz` + `wireframe` |
| **第 5 层** | **数据流水线** | 几十万张大小不一的图，怎么不爆内存、还能边喂边做增强？ | `Dataset` 三方法、`DataLoader(batch_size, shuffle, num_workers)`、`transforms.Compose`、`ToTensor`/`Normalize`、**暗雷二：`Resize(int)` 裁残长海报**、`make_grid`/`save_image` | 06、07、08(下) | `pleintoon` + `mvworld` + `nnviz` + `wireframe` |
| **第 6 层** | **卷积算子家族** | 同一个 `Conv2d` 改两个参数，怎么省 9 倍算力、扩感受野、还能放大图？ | 4D 形状契约与 `padding='same'`（`stride=1`）、`groups` 深度可分离卷积（DW+PW）、`dilation` 空洞卷积与感受野、`ConvTranspose2d` 转置卷积（`2×2→3×3` 精确算例） | 09、10、19(上) | `mvworld` + `nnviz` + `wireframe` |
| **第 7 层** | **训练仪表盘** | 跑了 500 轮，怎么从曲线和特征图一眼揪出训坏的原因？ | `SummaryWriter`（TensorBoard 离线日志/平滑/`CHW` 图像）vs `Visdom`（实时服务器/无自动缩放）、四大典型病症看图诊断（欠拟合/过拟合/学习率炸/漏清零） | 11、15 | `mvworld` + `nnviz` |
| **第 8 层** | **一块卡不够用** | 插上 4 张 GPU，为什么 `DataParallel` 会把 0 号卡撑爆，DDP 怎么解决？ | `.to(device)`、**DP** 单进程 0 号卡聚散瓶颈 vs **DDP** 多进程 `spawn` + `DistributedSampler`（`shuffle=False`）+ `NCCL/gloo/MPI` All-Reduce 环状同步 + `rank==0` 存盘 | 16 | `mvworld` + `nnviz` + `wireframe` |
| **第 9 层** | **实战一：图像分类与微调** | 只有 10 张海报和几张猫图，怎么挑骨干、换头微调、按业务验收？ | VGG/GoogLeNet(`1×1`降维)/ResNet(残差治退化)/EfficientNet(复合缩放 `αβ²γ²≈2`)、`torchvision.models` 与 `from_pretrained` pop `_fc`、`strict=False` 冻结/微调、混淆矩阵 Precision/Recall 与 `.txt` badcase 清单 | 08(上)、14(下)、17、18 | `pleintoon` + `mvworld` + `nnviz` + `wireframe` |
| **第 10 层** | **实战二：图像分割与 UNet** | 从“整图一个标签”到“每个像素一个标签”，网络、损失和指标怎么变？ | 语义 vs 实例分割、Labelme→VOC(`__ignore__`/`_background_`)、**UNet** 4 层编解码 + 高空 `torch.cat` 跳跃桥、1 通道 Sigmoid + Soft `DiceLoss(smooth=1.0)` + `mIoU`、**暗雷三：抓出原文 `forward` 现建 `BatchNorm2d` 的真 Bug** | 19、20 | `pleintoon` + `mvworld` + `nnviz` + `wireframe` |
| **第 11 层** | **让文字进张量** | 句子长短不一又不是数字，怎么切词、查表、对齐装进一个 batch？ | `jieba` 分词、One-hot/词袋失序（`"我喜欢你"`=`"你喜欢我"`）、TF-IDF/TextRank/LDA、`nn.Embedding(padding_idx=0)` 与语义向量、`torchtext` `collate_fn` + `<pad>` + `pack_padded_sequence(enforce_sorted=False)` | 21、22(上)、23(上) | `matrix-code` + `mvworld` + `nnviz` + `wireframe` |
| **第 12 层** | **实战三/四：LSTM 到 BERT** | 同样给文本分类，自己练双向 LSTM 和微调多语言 BERT 差在哪几个零件？ | 双向 2 层 `nn.LSTM` 拼 `hidden[-1/-2]`（IMDB 影评 `"This film is terrible!"→neg 0.887`）对照 `BERT` 三重嵌入 + `attention_mask`（**暗雷四**）+ `[CLS]` + `BCEWithLogitsLoss` + `AdamW` `no_decay` 参数分组 + 512 长度上限策略 | 22(下)、23(下)、24 | `mvworld` + `nnviz` + `wireframe` |
| **第 13 层** | **实战五：BART 摘要与基础模型** | 从“做选择题”变成“自己写摘要”，输入、标签、推理和时代范式怎么变？ | 抽取 vs 生成、ROUGE、BART 双向编码 + 自回归解码、`pipeline` 展开为 `generate(max_length=130)`、`shift_tokens_right` + **`labels==-100` 遮罩**、`Seq2SeqTrainer`、Scaling Laws 与基础模型跃迁 | 25、加餐(基础模型) | `mvworld` + `nnviz` + `wireframe` + 独立 `pomo` 收束画幅 |
| **汇总层** | **PyTorch 工程全图** | 接到一个真实任务，5 行心跳该换哪几个零件、怎么躲坑、怎么选型？ | 14 座工程石岛地图、**5 行心跳换零件控制台**（一键切换专栏 6 大真实项目）、**4 颗暗雷排雷台**、选型决策树、答疑速查表 | 全课、答疑篇、结束语 | `mvworld` + `nnviz` + `wireframe` |

### 支线（3 条，按需穿插）

| 支线 | 名字 | 解决的问题 | 对应讲次 | 建议接在 |
| --- | --- | --- | --- | --- |
| **支线 1** | **环境与 GPU 排障实验室** | `torch.cuda.is_available()` 为什么老是 `False`？驱动、CUDA、PyTorch、Docker、Jupyter 怎么配对？ | 01、16(开头) | 第 0 层前或第 8 层前 |
| **支线 2** | **PyTorch 抓虫靶场** | 把专栏和答疑篇最经典的 8 个真 Bug 变成“找错一行修代码”闯关题 | 答疑篇 + 02/03/04/09/14/16/20 | 第 7 层或第 10 层后 |
| **支线 3** | **多模态与基础模型跃迁** | 视觉编码器 + 文本编码器怎么拼成 CLIP 零样本分类？Scaling Laws 三旋钮怎么影响能力涌现？ | 加餐(基础模型)、结束语 | 第 13 层后 |

### 每一层动了「5 行心跳」里的哪一行？

| 层 | `Storage` 地基 | ① `loader` | ② `model(x)` | ③ `criterion` | ④ `backward` | ⑤ `step` | 监控 / 扩容 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0–2 | ● | | | | | | |
| 3 | ○ | | ○ | | ● | | |
| 4 | | | ● | ● | ● | ● | |
| 5 | | ● | | | | | |
| 6 | | | ● | | | | |
| 7 | | | | | | | ●（监控） |
| 8 | | ●（Sampler） | ●（DDP 包装） | | ●（All-Reduce） | | ●（多卡） |
| 9 | | ●（海报增强） | ●（EfficientNet 换头） | ●（CE） | ○（冻结骨干） | ●（SGD） | |
| 10 | | ●（VOC 掩码） | ●（UNet 跳跃连接） | ●（Soft Dice） | | ●（Adam） | |
| 11 | | ●（Vocab/Pad/Pack） | ●（Embedding） | | | | |
| 12 | | ●（Attention Mask） | ●（BiLSTM / BERT） | ●（CE / BCE） | | ●（AdamW 分组） | |
| 13 | | ●（shift / `-100`） | ●（BART Enc-Dec） | ●（忽略 `-100`） | | ●（Trainer） | |

> **学习近路**：想最快跑通工程闭环，走 `0 → 1 → 3 → 4 → 5 → 7 → 8`（7 层掌握 PyTorch 核心工程）；偏视觉接 `6 → 9 → 10`；偏 NLP 接 `11 → 12 → 13`。

---

## 五、首页 6 站开场设计（`index.html`）

延续 `coin-to-graph` 首页“拖着一枚硬币走六站”的叙事张力，首页放一只可拖动的**张量立方体滑块**，走完六站即可在 60 秒内看懂整门 PyTorch 课的全貌（低配设备自动降分辨率或静帧，无 WebGL 时纯文字仍可逐站翻看）：

1. **真的（`pleintoon`）**：阳光下的窗台，一只硬边赛璐璐小猫蹲在一张细长课程海报旁，上方浮着一句影评 `"This film is terrible!"`——这是人眼看到的世界。
2. **只剩数（`pleintoon` ↔ `matrix-code` 分屏拖动）**：拖动竖直白线，线右边的小猫与海报瞬间化作绿色流动字节（`matrix-code`），底部拉出一条连续的一维内存字节条——计算机不认识猫，只认识 `uint8` 数组。
3. **戴上壳（`wireframe`）**：底层内存条纹丝不动，上方亮起三层嵌套的半透明线框（`wireframe` `'lines'`），标出 `(3, 256, 256)` 与 `stride` 步长指针；再扫出一道青色探测波（`'post'`），框出卷积感受野。
4. **五步心跳（`mvworld` + `nnviz`）**：小猫张量滑上石岛传送带，穿过方块墙前向计算（蓝橙连线），撞出误差立方体后，品红/电光紫梯度粒子沿动态计算图倒飞回每一块权重，青绿光闪烁完成一步更新。
5. **四卡齐跑（`mvworld` + `nnviz`）**：一座石岛一分为四变成四座 GPU 机柜，四批数据并行前向，反向时四座岛之间亮起环状青绿光带（Ring All-Reduce），四根显存柱整齐持平。
6. **几笔神韵（`pomo` 独立画幅）**：画面退去所有数字、格子和网格，化作一张宣纸——毛笔几笔写意勾出小猫轮廓，肚子留白，空处竖排题款「猫 · 九成九 / 差评 · 八成九」，落朱砂小印。19 万个数字经过训练，最后留下的就是这几笔认得出的神韵。

往下紧接：常驻「1 块内存 + 5 行心跳」总览条、4 颗静默暗雷预告卡片、14 层 + 3 支线可交互路线图。

---

## 六、统一页面结构与共享组件设计（`ptviz/`）

### 1. 每一页的固定骨架（对齐 `bandit-to-rlhf` 与 `coin-to-graph`）

1. **顶部标题带**：层号、一句话导语（讲这一层要解决的工程问题）、与前三门课的关联小徽章。
2. **主舞台（左）+ 分步讲解面板（右 360px）**：
   - 左上角内置实时小图表（Loss/Acc、显存对比、算力对比、ROC/PR 曲线，字号不随缩放模糊）。
   - 下方依次是：步骤圆点条（第 0 步总览 + 6–8 步，每步只亮 1–2 个新零件）、画风/配色图例、实时交互控件、**常驻 5 行心跳高亮条** + 可复制真跑的 PyTorch 代码面板（高亮当前步骤行，注释 `# →` 显示实时张量形状与数值）。
3. **页面下半截**：
   - **三个小实验**：每个预设好场景与种子，点一下就复现一个经典现象或专栏真实翻车 Bug。
   - **容易想错的地方**：收录专栏正文与《答疑篇》里最容易踩的坑。
   - **这些零件后面去哪了**：绿色回扣胶囊，点一下直接跳去后面用到它的那一层对应步骤（`#sN`）。
   - **整课路线导航**（标注对应原专栏讲次）。

### 2. 本课专属薄组件层 `ptviz/`（v0.1 规划）

6 个渲染与基础组件库直接通过 jsDelivr 固定标签引用 `wuliubao/skills`（本仓不存拷贝）；仅把 PyTorch 课程高频复用的 9 个零件收进本仓 `ptviz/`：

| 组件 | 做什么 | 用在哪几层 |
| --- | --- | --- |
| `PTV.memoryStrip` | 一维物理连续内存槽（底层可切 `matrix-code`），带字节格与读/写闪烁光点 | 第 0、1、2、3 层 |
| `PTV.viewCage` | 罩在张量或内存上的 `wireframe` 逻辑视图壳，动态画出 `shape`、`stride` 跳步箭头与连续性红绿灯 | 第 0、1、2、6 层 |
| `PTV.fiveLines` | 常驻 5 行心跳代码条：高亮本层负责的那几行，悬浮显示“这一层换了什么零件” | 第 3–13 层、汇总层 |
| `PTV.graphDag` | Autograd 动态计算图：前向长出节点和 `grad_fn` 虚线指针，反向飞品红/电光紫粒子，支持一键毁图/保图 | 第 3、4、12 层 |
| `PTV.conveyor` | `mvworld` 数据流水线传送带：样本卡片经过各道 `transform` 拱门打包成 `(B, C, H, W)` 批次 | 第 5、9、10、11 层 |
| `PTV.gpuRack` | GPU 机柜石岛：自带显存柱、算力进度条与卡间通信弧线（支持 DP 星型聚散与 DDP 环状 All-Reduce） | 第 8 层、支线 1、首页 |
| `PTV.imgTile` | 像素网格与掩码叠层板：支持 RGB/BGR 通道拆分、裁切红框、像素概率热力图、UNet 预测掩码与真值交并集叠加 | 第 1、5、6、9、10 层 |
| `PTV.tokenRail` | 文本序列轨道：分词积木、`<pad>` 灰格、`attention_mask` 遮板、`pack_padded` 跳过高亮、自回归逐字吐出 | 第 11、12、13 层 |
| `PTV.lesson` | 统一页面骨架：封装步骤、镜头框选、小实验、5 行心跳条、代码复制与 1280/400px 自适应 | 全课所有层 |

---

## 七、逐层详细设计（第 0 层 — 第 13 层、汇总层、3 条支线）

---

### 第 0 层：一块内存（Storage、dtype 与轴）

**问题**：同样 24 个字节，为什么能当 6 个整数、3 个小数，又能按不同方向排成表格、沿着某一根轴压扁？  
**新零件**：一维连续内存 `Storage`、`dtype` 与 `.astype()`、`shape` / `ndim` / `size`（`numel()`）、`reshape` 的 `C`/`F` 顺序、`axis` 沿轴坍缩、`torch.tensor()` vs `torch.Tensor()`。  
**对应讲次**：第 01、02、04 讲。

```python
import numpy as np, torch
raw = np.arange(6, dtype='float64').reshape(2, 3)   # 同一段 48 字节连续内存
score = np.array([[4,7,5],[4,2,5],[7,2,4],[1,2,4]]) # 4 位同学 × 3 款游戏（第02讲原例）
score.mean(axis=1)                                  # → [5.33, 3.67, 4.33, 2.33]
t1, t2 = torch.tensor([1, 2]), torch.Tensor([1, 2]) # int64 vs float32
```

**画面**：底部是一条铺着 `matrix-code` 绿色字节流的物理内存槽；上方浮着 `wireframe` 线框把连续内存框成 `2 × 3` 或 `3 × 2` 的逻辑格子，右边 `nnviz` 方块墙实时呈现对应数值和沿 `axis` 压扁后的结果。

**控件**：切换 `dtype`（`uint8` / `int32` / `float32` / `float64`）、切换 `reshape` 顺序（`'C'` 行优先 vs `'F'` 列优先）、点选聚合轴（`axis=0 / 1 / 2`）、悬停任一逻辑格高亮它在底部一维内存中的真实字节位置。

**分步**：
1. 为什么不用 Python `list`：对比指针满天飞的 `list` 和排成一整条连续砖块的 `ndarray`/`Tensor`（无空隙、同类型）。
2. 一维内存戴上 `shape` 壳：6 个数按 `'C'` 排成 `(2,3)` 和 `(3,2)`，再切 `'F'` 顺序，看编号 `[0,3,1,4,2,5]` 怎么跳着填进格子。
3. 换 `dtype` 怎么算字节：同一个数占 1 / 4 / 8 字节，对比 `.astype('int32')`（安全新开内存）和直接写 `arr.dtype = 'int32'`（原地硬切字节）。
4. 轴 `axis` 是怎么坍缩的：用原课第 02 讲的 `4 × 3` 游戏打分表 `interest_score`，沿 `axis=0`（竖着压成 3 个游戏总分 `[16,13,18]`）和 `axis=1`（横着压成 4 个同学总分 `[16,11,13,7]`）。
5. 升到三维 `(3, 2, 3)`：用原课 `np.arange(18).reshape(3,2,3)`，点 `axis=0/1/2`，看那根轴被抽掉后剩下 `(2,3)` / `(3,3)` / `(3,2)` 的方块墙。
6. 从 NumPy 走进 PyTorch：`torch.tensor()` 推断类型 vs `torch.Tensor()` 永远是 `float32`；`shape`/`size()`/`numel()` 一一对应。

**三个小实验**：
1. **直接改 `.dtype` 字节惨案（第 02 讲真坑）**：把 `(2,2)` 的 `float64` 直接 `arr.dtype = 'int32'`，底下 32 字节被硬生生切半变成 `(2,4)` 乱码 `[0, 1072693248, ...]`，一键切 `.astype('int32')` 恢复正常。
2. **`C` 顺序 vs `F` 顺序变形**：同样 `arange(6)` 变 `(3,2)`，看连线如何在内存中走“之字形” vs “竖列跳”。
3. **`torch.tensor([1,2])` 还是 `torch.Tensor([1,2])`（第 04 讲思考题）**：同样塞进整数列表，前者得到 `int64`（可做索引），后者变成 `float32`（做索引直接报错）。

**容易想错的地方**：`np.arange(2, 9, 3)` 不包含右端点 `9`；`axis=0` 不是“保留第 0 维”，恰恰是“沿着第 0 维把第 0 维压没”。  
**往后看**：这套“底下内存 + 上面卡片”的结构，下一层立刻解释为什么 `permute` 会让 `view` 崩溃。

---

### 第 1 层：换壳不搬家（Stride、视图与拷贝）

**问题**：为什么 `x.permute(1, 0)` 之后调用 `.view(4, 4)` 会报错？为什么改了一个切片，把没动过的变量也改花了？  
**新零件**：步长 `stride`、连续性 `is_contiguous()`、`view()` vs `reshape()` vs `contiguous()`、浅拷贝（`asarray`/`view`/切片）vs 深拷贝（`array`/`copy`/`clone`）、**暗雷一（RGB vs BGR & 浅拷贝覆盖）**。  
**对应讲次**：第 03、04 讲。

```python
x = torch.randn(4, 4).view(2, 8)          # stride=(8, 1)，连续
y = x.permute(1, 0)                       # shape=(8, 2), stride=(1, 8)，不连续！
# y.view(4, 4)                            # 报错！RuntimeError
z = y.reshape(4, 4)                       # 自动拷贝成连续内存，stride=(4, 1)
```

**画面**：左台是 `pleintoon` 小猫卡片（`jk.jpg` 风格 `318×116` 或浓缩 `16×16` RGB 标本），扫描变成 `matrix-code` 数字块再落到石板内存槽上；上方 `wireframe` 骨架展示当前 `shape` 和沿每根轴跳几步的 `stride` 指针箭头；点击任意单元格，发射光线直指底部一维内存里的真实位置。

**控件**：按钮执行 `transpose/permute`、`view`、`contiguous`、`reshape`；滑块拖动步长观察内存跳步；切换 `Pillow(RGB)` / `OpenCV(BGR)` 读图按钮；切换 `view()` / `copy()` 并点击修改某格数值。

**分步**：
1. `stride` 是什么：`(2, 8)` 矩阵往下一行跳 `8` 格、往右一列跳 `1` 格，这就是 `stride=(8, 1)`。
2. `permute` 根本没搬数据：转置成 `(8, 2)` 时，底层内存一个字节都没动，只是把卡片上的 `stride` 换成了 `(1, 8)`——顺着读不再是一条直线（`is_contiguous() == False`）。
3. 为什么 `view` 报错而 `reshape` 能过：`view` 发誓“绝不拷贝内存”，发现步长乱了就罢工；`reshape` 发现不连续会悄悄 `contiguous()` 新抄一份内存（画面中底部复制出一条新内存槽）。
4. 浅拷贝（视图）vs 深拷贝（副本）：用原课 `a = np.arange(6); b = a.view(); b.shape = 2,3; b[0,0] = 111`，改 `b` 时 `a` 同步变红；换 `a.copy()` 彻底隔离。
5. **暗雷一（上）：方远的手机人像分割事故**：模拟两帧流水线，把上一帧输出交给可视化模块画图时用了浅拷贝，画面上刚涂了绿框，下一帧送进模型的输入张量瞬间被污染！
6. **暗雷一（下）：Pillow (RGB) vs OpenCV (BGR)**：同一张小猫/海报图，训练用 Pillow 读成 RGB，线上用 OpenCV 读成 BGR，红蓝通道互换——小猫直接发蓝，**控制台零报错，预测分数彻底翻车**！

**三个小实验**：
1. **亲手触发 `view` 崩溃（第 04 讲原码）**：按顺序点 `view(2,8)` → `permute(1,0)` → `view(4,4)`，看红色报错条弹出，再点 `.contiguous().view(4,4)` 或 `.reshape(4,4)` 修复。
2. **`np.asarray(PIL.Image)` 只读报错（第 03 讲原码）**：把 `im_pillow[:,:,1:] = 0` 点下去，复现 `ValueError: assignment destination is read-only`，再换 `np.array(im)` 正常置零通道。
3. **RGB/BGR 静音翻车**：开启 OpenCV 模式给训练好的小猫分类器喂图，置信度从 `98%` 暴跌到 `14%`，且没有任何异常抛出。

**容易想错的地方**：切片 `a[:, 1:3]` 在 NumPy 和 PyTorch 里都是**视图**，不是拷贝；`torch.from_numpy(a)` 同样和 NumPy **共享同一块 CPU 内存**，改一边另一边跟着变。  
**往后看**：第 5 层 `ToTensor` 会把图像从 `HWC` 转成 `CHW`；第 12 层微调 BERT 前 `logits.view(-1, num_labels)` 要时刻警惕张量是否连续。

---

### 第 2 层：张量变形记（拼接、切分与挑数）

**问题**：多张图片怎么叠成一个批次、32 通道怎么分给 4 个头、怎样不用 `for` 循环就把满足条件的数全挑出来？  
**新零件**：`unsqueeze`/`squeeze`（对应 `np.newaxis`）、`cat` vs `stack`、`chunk` vs `split`、`unbind`、`index_select`、`masked_select`、`argmax`/`argsort`。  
**对应讲次**：第 03（下）、05 讲。

```python
torch.cat((A, B), dim=0)            # 沿已有维度接长：(3,3)+(3,3) → (6,3)
torch.stack((A, B), dim=0)          # 凭空长出新维度：(4,)+(4,) → (2,4)
torch.chunk(torch.arange(10), 3)    # 向上取整分块：长度 (4, 4, 2)！
torch.masked_select(A, A > 0.3)     # 按布尔掩码抽成一维张量
```

**画面**：`mvworld` 石台上摆着若干彩色张量积木（`nnviz` 方块墙），执行拼接、堆叠、切分时积木沿着对应坐标轴滑行、长出新轴或被 `wireframe` 切刀划开；执行 `masked_select` 时，布尔掩码像一块镂空漏板盖在张量上，只漏出为 `True` 的方块掉进下方一维槽。

**控件**：操作切换器（`unsqueeze/squeeze`、`cat/stack`、`chunk/split/unbind`、`index_select/masked_select`、`argmax/argsort`）；维度 `dim` 拨盘；`chunks` / `split_size` 滑块；掩码阈值滑块（默认 `0.3`）。

**分步**：
1. `unsqueeze` 与 `squeeze`：用原课第 03 讲给单通道红图 `(116,318)` 补轴 `[:, :, np.newaxis]` 修复 `AxisError`，以及第 04 讲 `(2,1,3)` 的 `squeeze(1)`（长度不是 1 的维度 squeeze 无效）。
2. `cat` vs `stack`：用原课 `A, B` 对照——`cat` 像把两列火车挂成一列长车（维数不变），`stack` 像把两张纸摞成一沓（维数 +1，DataLoader 拼 batch 用的就是它！）。
3. `chunk`（按份数）vs `split`（按每份大小）：重点动画演示 `10` 个数 `chunk(3)` 先算 `ceil(10/3)=4` 得 `(4, 4, 2)`，`17` 个数 `chunk(4)` 得 `(5, 5, 5, 2)`；对比 `split(3)` 和 `split([2, 3])`。
4. `unbind`：沿着 `dim=0` 拆成 4 条行向量，沿着 `dim=1` 拆成 4 条列向量（原课 `4×4` 例子）。
5. `index_select` 与 `masked_select`：按序号挑行/列（`index` 必须是 `Tensor`），以及用布尔条件 `A > 0.3` 过滤成一维结果。
6. 评估最后一步：`argmax`（原课第 03 讲思考题 `(256,256,2)` 一行变分割掩码 `np.argmax(scores, axis=2)`）与 `argsort(-probs)[:3]` 取 Top-3 类别（原课 10 类 `probs` 输出 `[8, 7, 1]`）。

**三个小实验**：
1. **`chunk(10, 3)` 猜长度（第 05 讲坑）**：先让读者猜 10 分 3 份怎么分，再切下去看 `4, 4, 2`；再试 3 个数 `chunk(5)` 只得到 3 块 `(1,1,1)`。
2. **漏 `unsqueeze` 拼图崩溃（第 03 讲原错）**：把 `(H,W)` 直接和 `(H,W,1)` 沿 `axis=2` 拼接，立刻报 `AxisError`，点一下加轴立刻拼出纯红通道图。
3. **挑出指定元素（第 05 讲思考题）**：在 `[[4,5,7],[3,9,8],[2,3,4]]` 上亲手点亮 4 个格子的布尔漏板，导出 `tensor([4, 3, 9, 4])`（并说明新版 PyTorch 需用 `torch.bool` 替代原答疑里的 `ByteTensor`）。

**容易想错的地方**：`stack` 要求所有张量形状**完全相同**；`cat` 允许在拼接的那一维长度不同，但其余维必须完全一致；`masked_select` 永远压扁成 1D，丢失原来的行列坐标。  
**往后看**：`unsqueeze(0)` 将在第 6 层拯救 `Conv2d` 的 2D 输入；`torch.cat(..., dim=1)` 是第 10 层 `UNet` 跳跃连接的核心一行。

---

### 第 3 层：会记账的张量（Autograd 动态计算图）

**问题**：写完前向计算，只调用一句 `loss.backward()`，PyTorch 怎么知道沿着哪条路、算出每个参数的梯度？  
**新零件**：`requires_grad=True`、动态计算图（DAG）与 `grad_fn`、`is_leaf` 叶子张量、`loss.backward()`、梯度默认累加与 `zero_grad()`、算完即毁图（`retain_graph`）、`detach()` vs `with torch.no_grad()`。  
**对应讲次**：第 04、12 讲（**重点补齐原课第 12 讲缺失的 PyTorch Autograd 引擎实操**；链式法则数学公式简洁回顾，不重复 `kxb-to-transformer` 第 4 层）。

```python
w = torch.tensor(0.5, requires_grad=True)   # 叶子节点：套上追踪框
y = (w * x + b - target) ** 2               # 前向边算边长出 MulBackward / AddBackward / PowBackward
y.backward()                                # 沿 grad_fn 链倒飞梯度，写进 w.grad，随后释放中间图
w.grad.zero_()                              # 忘了清零？下一次 backward 会把新梯度加在旧梯度上！
```

**画面**：石台上左到右排开输入、权重（磨砂立方体）与中间结果；开启 `requires_grad=True` 的张量立刻套上一圈高亮的 `wireframe` `'twice'` 边框。每执行一步运算，舞台上**当场长出**一块新算子石碑（`MulBackward0`、`AddBackward0`、`PowBackward0`）和指向前驱的 `grad_fn` 虚线；点「反向传播」时，品红/电光紫梯度粒子从 `loss` 沿 `grad_fn` 倒飞回每个叶子节点的 `.grad` 槽，**飞过之后中间算子碑与缓存张量随之淡出销毁**（显存柱瞬间回落！）。

**控件**：单步前向 / 单步 `backward()` / 连跑两步不点 `zero_grad()` 开关 / `retain_graph` 开关 / `with torch.no_grad()` 开关 / 点击任意节点点 `detach()` 剪断追踪线。

**分步**：
1. 为什么叫「动态图」：每跑一次前向，PyTorch 现场按 Python `if/for` 走过的路径现搭一张图（对比早期静态图，支持像普通 Python 一样 `print` 和打断点，呼应开篇词）。
2. `requires_grad` 的传染性：只要一个输入亮了追踪框，算出来的输出全自动挂上 `grad_fn`；中间节点不是叶子（`is_leaf == False`），默认不保留 `.grad`。
3. 一句 `backward()` 做了两件事：沿 `grad_fn` 用链式法则倒推梯度写进叶子 `.grad`，同时**销毁计算图释放显存**。
4. 为什么必须 `zero_grad()`：连续跑两次 `backward()`，第二次梯度不是覆盖，而是**加在旧值上**（展示它原本是有意为之：方便大 batch 梯度累积，但常规训练忘了清零就会跑偏！）。
5. 推理时为什么开 `torch.no_grad()`：打开开关，前向一样算，但不建任何 `grad_fn` 节点、不缓存中间激活，右边显存柱直接掉一半！
6. `detach()`：把一根正在算的张量剪断追踪线（比如把上一帧输出拿去画图或算指标，防止把梯度一路传爆内存）。

**三个小实验**：
1. **忘了 `zero_grad()` 跑 5 步**：看 `w.grad` 像滚雪球一样越滚越大，参数一步飞出谷底；勾上清零立刻稳步收敛。
2. **连续调两次 `backward()` 炸图**：第二次触发 `Trying to backward through the graph a second time`，勾上 `retain_graph=True` 看中间图保留不销毁但显存持续高位。
3. **`no_grad()` 显存对比**：同样跑一层 8 层网络前向，看开与不开 `torch.no_grad()` 时中间激活缓存石柱的高度落差。

**容易想错的地方**：`requires_grad=True` 只能设在**浮点/复数**张量上，整数张量设了直接报错；非叶子节点的 `.grad` 读出来是 `None`（除非显式 `.retain_grad()`）；直接对需要求导的叶子张量做就地修改（in-place，如 `w -= lr * w.grad`）会报错，所以更新参数要包在 `with torch.no_grad():` 里。  
**往后看**：下一层把这一套封装进 `nn.Module` 和 `optimizer`，你就不用再手写 `with torch.no_grad()` 更新每个权重了。

---

### 第 4 层：五步心跳与积木箱（`nn.Module`、损失、优化器与存档）

**问题**：模型里动辄上百层、几千万个权重，怎么把参数自动收拢、统一切换训练/推理状态、存成文件再原样读回来？  
**新零件**：**常驻 5 行训练心跳**、`nn.Module`（`super().__init__()`、`nn.Parameter`、`named_parameters()`、`model.train()`/`eval()`）、`state_dict` 存档 vs 整模型存档、PyTorch 常用 `Loss`（`MSELoss`/`CrossEntropyLoss`/`BCEWithLogitsLoss`）与 `Optimizer`（`SGD`/`Adam`/`AdamW`、`param_groups`）、Epoch vs Step vs `batch_size`。  
**对应讲次**：第 11、13、14 讲 + 加餐《机器学习其实就那么几件事》。

```python
class LinearModel(nn.Module):
    def __init__(self):
        super().__init__()                            # 少了这行直接报错！
        self.weight = nn.Parameter(torch.randn(1))    # 自动登记进 parameters()
        self.bias = nn.Parameter(torch.randn(1))
    def forward(self, x):
        return self.weight * x + self.bias            # 第14讲原例：w=2, b=3, 30个点
```

**画面**：中央是一座 `wireframe` 蓝图外壳包着的 `nn.Module` 积木箱，里面嵌着嵌套子模块（原课第 14 讲 `CustomLayer` 嵌套进 `CustomModel`），左侧自动拉出一张 `named_parameters()` 参数登记树；右侧是 `LinearModel` 的 30 个点拟合（$w=2, b=3$, 1000 轮收敛到 $w \approx 2.007, b \approx 3.169$）和 5 行心跳的逐拍脉冲动画。底部增加「存档柜」演示 `state_dict`（只存键值对字典）vs `torch.save(model)`（连类路径一起打包）。

**控件**：单步心跳（按 ①→②→③→④→⑤ 五拍逐行点亮）、`batch_size` 滑块（BGD 全量 / SGD=1 / MBGD=8,32）、`lr` 与 `weight_decay` 滑块、`model.train()` / `model.eval()` 拨动开关（实时看 `Dropout` 门闸开关与 `BatchNorm` 切用滑动均值！）、存盘/读盘按钮。

**分步**：
1. 机器学习其实就那么几件事（加餐）：把「数据处理 → 模型结构 + 损失函数 + 优化方法 → 评估」直接映射到常驻 5 行心跳，厘清 **Epoch / Step / `batch_size`** 的换算（30 个样本、`batch_size=10` → 1 Epoch = 3 Steps）。
2. `nn.Module` 是个自动记账箱：凡是挂在 `self.xxx` 下的 `nn.Parameter` 或子 `nn.Module`，都会自动飞进 `model.parameters()` 列表，一行交给 `optimizer` 托管。
3. PyTorch 损失函数的接口契约：不重推数学，专讲工程接口——0-1 损失导数为 0 传不动梯度；`MSELoss` 接实数；**`CrossEntropyLoss` 内部已经带了 `log_softmax`，输入必须是未归一化的 logits，且标签是类别编号 `int64` 不是 one-hot！**
4. `optimizer` 托管的到底是什么：打开 `optimizer.state_dict()`，看到除了权重引用，还存着 `momentum` 惯性缓冲和 `param_groups`（允许给不同层设不同 `lr` 和 `weight_decay`）。
5. **`model.train()` vs `model.eval()`**：切一下开关，画面里的 `Dropout` 神经元不再随机熄灯，`BatchNorm` 不再用当前小批的均值/方差，而是切回存好的全局 `running_mean/var`。
6. 两种存档方式（第 14 讲）：`torch.save(model.state_dict(), 'm.pth')`（官方推荐，解耦代码结构）vs `torch.save(model, 'm_arc.pth')`（绑定类定义路径，换目录加载容易炸）。

**三个小实验**：
1. **删掉 `super().__init__()` 或把参数放进普通 Python `list`（第 14 讲真坑）**：前者瞬间报 `AttributeError: cannot assign parameters before Module.__init__() call`；后者不报错，但 `parameters()` 为空，训练 1000 轮权重一动不动（对比 `nn.ModuleList` 修复）。
2. **给 `CrossEntropyLoss` 提前套一次 `softmax`**：对比直接喂 logits 和多套一层 `softmax`，梯度被压扁、收敛慢一大截。
3. **推理忘了关 `train()`（加 Dropout + BN）**：同一个输入连续推理 5 次，每次输出结果都不一样；点一下 `model.eval()` 立刻稳定。

**容易想错的地方**：调用模型要写 `model(x)` 而不是 `model.forward(x)`（直接调 `forward` 会跳过 hooks）；损失值不是越小越好（原课第 11 讲思考题：训练集经验风险压到 0 往往过拟合，要配合结构风险 `weight_decay`）；`batch_size` 也不是越大越好（原课第 13 讲思考题：太大容易落进尖锐局部最优、泛化变差）。  
**往后看**：`param_groups` 在第 12 层微调 BERT 时用来给 `bias`/`LayerNorm` 关闭权重衰减；`forward` 里现建层的真坑将在第 10 层 UNet 现场抓获。

---

### 第 5 层：数据流水线（Dataset、DataLoader 与 Transforms）

**问题**：真实数据集动辄几十万张、尺寸五花八门，怎么既不撑爆内存，又能把每张图实时变成花样翻新的标准批次喂给模型？  
**新零件**：`Dataset`（`__init__`/`__len__`/`__getitem__`）、`DataLoader(batch_size, shuffle, num_workers)`、`transforms.Compose`、`ToTensor` / `ToPILImage`、`Resize` / `CenterCrop` / `RandomCrop` / `FiveCrop` / `Flip`、`Normalize(mean, std)`、**暗雷二（`Resize(int)` 裁残长海报）**、`make_grid` / `save_image`。  
**对应讲次**：第 06、07、08（下）讲。

```python
tf = transforms.Compose([
    transforms.Resize((224, 224)),                     # 传 tuple，别传 int 把长海报裁残！
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ToTensor(),                             # PIL HWC [0,255] → Tensor CHW [0,1]
    transforms.Normalize([0.485,0.456,0.406], [0.229,0.224,0.225]),
])
loader = DataLoader(dataset, batch_size=32, shuffle=True, num_workers=2)
```

**画面**：一条横贯 `mvworld` 石台的工业传送带——左侧货架摆着 `pleintoon` 小猫、细长极客时间海报和 MNIST 手写数字卡片；`DataLoader` 的机械臂按打乱后的索引依次调用 `__getitem__` 取出一张图，送入一连串可插拔的 `transforms` 拱门（缩放框 → 裁切线框 → 翻转转盘 → `ToTensor` 轴翻转 → `Normalize` 均值归零色阶槽），在出口处 `stack` 成 `(B, C, H, W)` 方块墙，旁边挂着 `make_grid` 拼出的 32 图抽检墙。

**控件**：拖拽调整 `transforms.Compose` 流水线顺序（允许故意把 `Normalize` 放 `ToTensor` 前面看报错！）、切换 `Resize(224)` vs `Resize((224,224))`、调 `batch_size` / `shuffle` / 模拟 `num_workers` 并行取货、像素整体变暗 `-50` 开关（复现第 07 讲对比）。

**分步**：
1. 为什么把 `Dataset` 和 `DataLoader` 拆成两个类：`Dataset` 只管“总数多少、按编号拿第 i 个”（惰性读取，不一次塞爆内存）；`DataLoader` 负责“打乱顺序、多进程预取、拼成 batch”。
2. 看看 `ToTensor()` 悄悄干了三件事：PIL → Tensor、像素 `[0, 255]` 除 `255` 变 `[0, 1]`、维度从 `(H, W, C)` 翻成 PyTorch 要求的 `(C, H, W)`。
3. 数据增强不是“把硬盘上的图片复制十倍”：每个 Epoch 经过同一道随机拱门（`RandomCrop` / `RandomHorizontalFlip`），同一张小猫每次出来的姿势、位置都不一样。
4. 为什么几乎必须做 `Normalize`：复现原课第 07 讲把 `jk.jpg` 全图减 50 变暗——两张肉眼一样的图，未归一化时激活值整体偏移；减均值除标准差后分布拉回 0 附近，两张图的张量直方图立刻重合。
5. **暗雷二：`Resize(224)` 传整数还是元组？**：把细长极客时间海报送上 `Resize(224)`（短边缩成 224，长边还是 400+），接 `CenterCrop(224)`，上下半截标题和 Logo 直接被红框切掉！换成 `Resize((224, 224))` 全貌保留。
6. 训练前先验货：`make_grid(batch, nrow=8, padding=2)` + `save_image`（原课第 08 讲 MNIST 32 张拼图，提醒 `save_image` 会自动把 GPU 张量搬回 CPU）。

**三个小实验**：
1. **把 `Normalize` 拖到 `ToTensor` 前面**：立刻触发类型错误（`Normalize` 只认 Tensor，不认 PIL.Image；原课第 07 讲明确分类）。
2. **数据增强越多越好吗？**：给手写数字 `6` 和 `9` 加上 `RandomVerticalFlip` 上下翻转，`6` 变成了 `9` 但标签还是 `6`，准确率瞬间腰斩（印证方远“不是增强越多越好”）。
3. **测试集忘了 `Normalize`**：训练时归一化到 `[-1, 1]`，验证时只做了 `ToTensor` 留在 `[0, 1]`，看预测概率分布整体漂移。

**容易想错的地方**：`torchvision.datasets.MNIST` 的 `train=True` 有 6 万张，别像原课提示的那样直接 `list(mnist_dataset)` 把 Jupyter IOPub 撑爆；验证集/测试集绝不能开随机翻转/随机裁切，必须用确定性变换且 `mean/std` 与训练集严格一致。  
**往后看**：这套流水线在第 9 层换成 `ImageFolder` 读海报，在第 10 层自定义 `CatSegmentationDataset` 同步变换原图和掩码，在第 11 层加上 `collate_fn` 专门处理长短不一的文本。

---

### 第 6 层：卷积算子家族（标准、深度可分离、空洞与转置卷积）

**问题**：同样叫卷积，为什么改 `groups` 能省掉近 9 倍计算量？改 `dilation` 怎么能不缩图就看清整只猫？`ConvTranspose2d` 又是怎么把 `2 × 2` 变回 `3 × 3` 的？  
**新零件**：`nn.Conv2d` 完整签名与 4D 形状契约、`padding='same'` 与 `stride=1` 约束、`groups` 深度可分离卷积（DW + PW）、`dilation` 空洞卷积与感受野计算、`nn.ConvTranspose2d` 转置卷积。  
**对应讲次**：第 09、10、19（上）讲（与 `coin-to-graph` 支线 2 互补：那里讲“卷积像图章”，这里专讲 PyTorch 卷积算子的**形状、参数、FLOPs、感受野与上采样机制**）。

```python
# 标准卷积 vs 深度可分离卷积（第10讲原例：[1, 3, 5, 5] → [1, 4, 3, 3]）
dw = nn.Conv2d(3, 3, kernel_size=3, stride=1, groups=3)   # 逐通道各自卷积
pw = nn.Conv2d(3, 4, kernel_size=1, stride=1)             # 1×1 跨通道混合
# 转置卷积（第19讲原例：[[1,2],[3,4]] * [[1,0],[1,1]] → 3×3）
up = nn.ConvTranspose2d(1, 1, kernel_size=2, stride=1, padding=0, bias=False)
```

**画面**：中央是 3D 多通道特征图积木（`nnviz` 方块墙），卷积核像一层带 `wireframe` `'post'` 采样栅格的透视窗滑过输入；右侧实时挂着 **FLOPs 乘加计数柱** 和 **感受野投影亮斑**（输出亮 1 格，输入层反向点亮它能看到的全部格子！）。

**控件**：4 模式一键切换（标准 `Conv2d` / 深度可分离 DW+PW / 空洞 `dilation` / 转置 `ConvTranspose2d`）；滑块调 `kernel_size`、`stride`、`padding`（含 `'valid'`/`'same'`）、`groups`、`dilation`、`in_channels`/`out_channels`；悬停输出任意一格反查输入感受野。

**分步**：
1. 4D 形状契约与权重形状：复现原课第 09 讲 `4×4` 输入 `[[4,1,7,5],...]` 喂进 `Conv2d(1,1,2)` 报 2D/4D 错，用两次 `.unsqueeze(0)` 补成 `[1,1,4,4]`；核对权重四维永远是 `(out_c, in_c, kH, kW)`。
2. `padding='same'` 的暗规矩：复现原课 `padding='same'` 输出 `[[16,11,16,15],[25,20,10,13],[9,9,10,12],[1,0,2,4]]`，并展示为什么 PyTorch 规定 `padding='same'` 时 `stride` 只能是 `1`。
3. 多通道怎么算：输入 `m` 通道、输出 `n` 通道 → 需要 `n` 组 `(m, k, k)` 核，每组把 `m` 个通道逐元素相乘再加成一个输出通道。
4. **深度可分离卷积（`groups=in_c` + `1×1`）**：把“看空间形状”和“混通道”拆成两步（MobileNet 核心），画面右侧 FLOPs 柱实时对比标准卷积 $k^2 m n h' w'$ 与 DW+PW 的比例 $\frac{1}{n} + \frac{1}{k^2}$（$3\times 3$ 核直降近 **9 倍**！）。
5. **空洞卷积（`dilation`）与感受野**：用原课 `6×6 → 3×3 → 2×2` 两层叠加对比单层 `dilation=2`——`wireframe` 采样格拉开间距，**参数量和输出大小丝毫未变，感受野直接从 `3×3` 撑大到 `5×5`**（语义分割保留空间细节的利器）。
6. **转置卷积（`ConvTranspose2d`）**：逐步动画复现原课第 19 讲 `[[1,2],[3,4]]` 与 `[[1,0],[1,1]]` → 插零补边 → 翻转卷积核 → 标准卷积得到 `[[1,2,0],[4,7,2],[3,7,4]]`，用公式 $h_{\text{out}}=(h_{\text{in}}-1)s - 2p + k$ 实时验证。

**三个小实验**：
1. **`padding='same'` + `stride=2` 报错（第 09 讲思考题）**：拖动 `stride` 到 `2`，立刻触发 PyTorch 报错，理解“降采样时 same 的对齐存在歧义”，改用手动整数 `padding`。
2. **DW+PW 实战算账（第 10 讲思考题）**：切到 `[1, 3, 128, 128]`、10 个 `3×3` 输出核，对比标准卷积（4,286,520 次乘加）与 DW+PW（904,932 次乘加，仅约 21%，通道越多越省）。
3. **转置卷积能“还原原图”吗？**：把一张 `3×3` 图先做一次 `Conv2d` 压成 `2×2`，再做 `ConvTranspose2d` 变回 `3×3`——形状回来了，但格子里的数字和原图完全不同（它只是形状的逆，不是数学的逆！）。

**容易想错的地方**：`groups` 必须同时整除 `in_channels` 和 `out_channels`；原课第 09 讲代码注释里把权重四维顺口写成了 `(输入通道数, 输出通道数, 高, 宽)`（因为当时都是 1 没暴露），实际 PyTorch `Conv2d.weight.shape` 永远是 **`(out_channels, in_channels // groups, kH, kW)`**，`ConvTranspose2d` 才反过来是 `(in_channels, out_channels // groups, kH, kW)`。  
**往后看**：DW+PW 是第 9 层 `EfficientNet` 的轻量核心，`ConvTranspose2d` 是第 10 层 `UNet` 解码器上采样的每一级台阶。

---

### 第 7 层：训练仪表盘（TensorBoard、Visdom 与看图排错）

**问题**：模型一跑就是几小时，黑盒里只滚一堆数字，怎么通过监控曲线和特征图，第一时间看出训练出了什么毛病？  
**新零件**：`torch.utils.tensorboard.SummaryWriter`（`add_scalar`/`add_image`/`add_histogram`/`add_graph`）、`Visdom`（`port 8097`、`viz.line(update='append')`、`viz.image`）、离线日志 vs 实时推送、训练曲线病症诊断法。  
**对应讲次**：第 11、15 讲。

```python
writer = SummaryWriter(log_dir='runs/exp1')
writer.add_scalar('Loss/train', loss.item(), step)
writer.add_image('Input/batch', grid_tensor, step, dataformats='CHW')
# 对比 Visdom：先起 python -m visdom.server，再实时追加
viz.line([loss.item()], [step], win='train_loss', update='append')
```

**画面**：`mvworld` 监控控制台上并排立着两块大屏幕——左屏模拟 **TensorBoard（`:6006`）**，底下连着磁盘事件日志文件（`events.out.tfevents`），带平滑滑块和 `Train/Val` 双曲线叠加；右屏模拟 **Visdom（`:8097`）**，用一条实时粒子脉冲管直接连到正在跑的 5 行心跳，实时吐点（且忠实还原原课发现的细节：**不自动缩放纵轴，后期微小震荡会被前期高点压成一条平线**）。控制台前方是一排「故障注入开关」。

**控件**：4 个实时故障注入钮（学习率太大 / 忘记 `zero_grad` / 样本太少死背 / 特征图忘 `Normalize`）、TensorBoard 平滑度 `smoothing` 滑块、图像 `dataformats`（`'CHW'`/`'HWC'`）切换开关。

**分步**：
1. 为什么不能只靠 `print(loss)`：几千步的数字滚动看不出趋势，更看不出“训练降、验证升”的拐点。
2. TensorBoard 的工作流：训练脚本只管写日志进 `runs/`，事后或随时开 `tensorboard --logdir=runs` 读取，天然支持多次实验叠加对比、指数平滑、记录模型计算图与权重直方图。
3. Visdom 的工作流：必须**先启动服务器** `python -m visdom.server`，脚本实时推送坐标点，轻量即时，适合单次实验盯盘。
4. 用同一份第 14 讲 `LinearModel`（500 轮）在两块屏上同步跑：直观看到第 50 轮后 Loss 从 100 降到 1 以下时，Visdom 纵轴被早期高值撑开，曲线后半段看起来像“纹丝不动”，而 TensorBoard 放大/对数轴能看清仍在微调。
5. 看图排错（视觉体检）：把 `add_image` 的 `dataformats` 故意设错看花屏，再用 `make_grid` 检查增强后的输入有没有裁坏、标签有没有错位。
6. 四张「病历曲线」速认：欠拟合（训练/验证双高）、过拟合（训练贴地、验证上扬）、学习率过大（剧烈震荡/NaN）、梯度消失（权重直方图僵死不动）。

**三个小实验**：
1. **双曲线同屏（第 15 讲思考题）**：在 Visdom 窗里用 `viz.line([[loss, acc]], [step], ...)` 同步画 `Loss` 和 `Accuracy` 双线，对比不同量纲挤在同一纵轴的坑。
2. **故障盲测**：随机开启 4 种故障之一，只看监控曲线和输入图，让学习者判断是“学习率太大 / 过拟合 / 忘清零梯度 / 数据裁坏”，点「揭晓」定位到 5 行心跳里出问题的那一行。
3. **图像通道格式填错**：把 `(H, W, 3)` 喂给默认 `dataformats='CHW'` 的 `add_image`，立刻报错或花屏，切回 `'HWC'` 恢复清晰小猫。

**容易想错的地方**：PyTorch ≥ 1.8 已自带 `torch.utils.tensorboard`，不必再装旧版 `tensorboardX`；Visdom 必须先起服务再跑训练脚本，否则连接拒绝；别忘了在训练结束后调用 `writer.close()` 把缓冲区刷盘。  
**往后看**：下一层跑多卡分布式时，**只有 `rank == 0` 的主进程**才能写 TensorBoard 日志和存盘，否则 4 张卡互相覆盖把日志写坏。

---

### 第 8 层：一块卡不够用（从 `.to(device)` 到 DP 与 DDP）

**问题**：模型和批次一变大，单卡显存爆了、算一天才一轮；插上 4 张 GPU，为什么一行 `DataParallel` 反而让 0 号卡先崩，官方推荐的 `DDP` 又是怎么跑的？  
**新零件**：`torch.device` 与 `.to(device)`、**数据并行 vs 模型并行**、`nn.DataParallel`（DP 单进程主卡聚散瓶颈）、`DistributedDataParallel`（DDP 多进程 `spawn`、`world_size`/`rank`、`DistributedSampler`、`init_process_group(backend='nccl'|'gloo'|'mpi')`、Ring All-Reduce、仅 `rank==0` 存盘）。  
**对应讲次**：第 16 讲。

```python
# DP：一行包装，但 0 号卡既要发数据又要汇总算 Loss 和更新权重
model = nn.DataParallel(model, device_ids=[0, 1, 2, 3])
# DDP：每张卡一个独立进程，各自读不重叠数据，反向环状同步梯度
train_sampler = DistributedSampler(dataset)
loader = DataLoader(dataset, batch_size=per_gpu_bs, sampler=train_sampler, shuffle=False)
model = DistributedDataParallel(model, device_ids=[rank])
```

**画面**：4 座 `mvworld` GPU 机柜石岛排成方阵（GPU 0–3），每座岛配一根冰白显存柱、一根算力条和一份 `ASimpleNet` 小模型（原课第 16 讲 `batch_size=16` 切成每卡 `4`）；左侧是一台 CPU 数据仓。上方连线在 **DP 模式**下呈星型全汇向 GPU 0，在 **DDP 模式**下呈青绿发光圆环（Ring All-Reduce）在 4 座岛之间轮转同步！

**控件**：模式切换（单卡 / DP 4 卡 / DDP 4 卡 / 模型并行示意）；`batch_size` 滑块（看 DP 模式下 GPU 0 显存柱率先撞红线 OOM！）；通信后端切换（`nccl` / `gloo` / `mpi`）；开启「全部进程都存盘」演示文件锁冲突。

**分步**：
1. 为什么用 GPU 而不是 CPU：把 1 个复杂大核（CPU 善分支逻辑）对比成一片密密麻麻的并行小计算砖（GPU 善矩阵向量并行），再演示 `.to(device)`——模型在 GPU、输入留在 CPU 时当场报跨设备错。
2. 谁分布（数据并行 vs 模型并行）：数据切份发给同款模型（最常见）vs 模型太大按层切给不同卡（如超大规模模型）。
3. **DP（`DataParallel`）怎么跑（以及为什么会歪）**：单进程里，GPU 0 把 `batch=16` 切成 4 份 `4` 发出去；4 卡算完后**所有输出全挤回 GPU 0 算 Loss、反向完所有梯度再全挤回 GPU 0 更新参数、再把新权重广播给 1/2/3**——画面上 GPU 0 的显存柱比别的卡高出近一倍，其他三卡频频干等！
4. **DDP（`DistributedDataParallel`）怎么破局**：`mp.spawn` 起 4 个独立进程（`world_size=4, rank=0..3`），配合 `DistributedSampler` 各自直接读互不重叠的 1/4 数据；前向各算各的，反向时 4 卡通过 **NCCL Ring All-Reduce** 边传边平均梯度，4 块显存柱一样齐、通信带宽拉满！
5. **DDP 三个工程必守规矩**：① `DataLoader` 传了 `sampler` 后必须 `shuffle=False`（每轮改调 `sampler.set_epoch(epoch)`）；② 只有 `rank == 0` 才写 checkpoint 和 TensorBoard 日志；③ `batch_size` 要按卡数均分（原课官方 ImageNet 模板 `args.batch_size = int(args.batch_size / ngpus_per_node)`）。
6. 多机多卡只是多了一层网线：把其中 2 座石岛拉开变成「机器 A」与「机器 B」，`init_process_group` 用 `env://` 或 TCP 握手，DDP 代码几乎一行不用改！

**三个小实验**：
1. **拉大 `batch_size` 对比 OOM 临界点**：DP 模式下 GPU 0 显存柱率先冲破 100% 红线崩溃（GPU 1–3 还剩大半），切到 DDP 后同样总 `batch_size` 轻松通过且吞吐翻倍。
2. **在 DDP 里同时设 `sampler` 和 `shuffle=True`**：当场报 `ValueError: sampler option is mutually exclusive with shuffle`。
3. **三种通信后端对比（第 16 讲思考题）**：点选 `NCCL`（NVIDIA GPU 官方最快）、`gloo`（PyTorch 内置、CPU 或无 NCCL 兜底）、`MPI`（超算常用、需额外装 OpenMPI），查看各自适用硬件与延迟条。

**容易想错的地方**：`CUDA_VISIBLE_DEVICES="3,2,1,0"` 之后，程序里看到的逻辑编号永远从 `0` 开始重新排；`DataParallel` 用的是 Python 多线程，不仅 0 号卡显存不均，还受 GIL 拖累，**即使单机多卡官方也推荐直接用 DDP**。  
**往后看**：至此，PyTorch 的地基、心脏、流水线、仪表盘和涡轮全部就位；接下来 5 层，把这套完整的 5 行心跳装进 CV 与 NLP 五大真实项目里！

---

### 第 9 层：实战一 — 图像分类与迁移微调（VGG → ResNet → EfficientNet）

**问题**：手里只有 10 张极客时间宣传海报和几张猫图，怎么选现成骨干网络、拆掉旧分类头换新头微调，又怎么按业务诉求决定模型“够不够用”？  
**新零件**：经典骨干结构演进（VGG 两层 `3×3` / GoogLeNet `1×1` 降维 / ResNet 残差块治 56 层退化 / **EfficientNet 复合缩放** $d=\alpha^\phi, w=\beta^\phi, r=\gamma^\phi$）、`torchvision.models` 与 `EfficientNet.from_pretrained`（`pop('_fc')` + `strict=False`）、冻结骨干 vs 全量微调、混淆矩阵（Precision / Recall 业务权衡）与 `.txt` 逐图 badcase 清单。  
**对应讲次**：第 08（上）、14（下）、17、18 讲。

```python
# 1. 拆头微调（第08/14/18讲共通套路）
model = EfficientNet.from_pretrained('efficientnet-b0', num_classes=2)
# 内部动作：load_state_dict(weights, strict=False)，先把原来的 1000 类 _fc 弹出扔掉
# 2. 如果数据极少，先冻住骨干只练新头（第14讲）
for p in model.parameters(): p.requires_grad = False
model._fc.weight.requires_grad = model._fc.bias.requires_grad = True
```

**画面**：前半段是 `mvworld` 阶梯展台，并排立着 4 座可透视（`wireframe`）的经典网络楼宇（VGG16 / GoogLeNet / ResNet50 / EfficientNet-B0~B7），拧动复合缩放旋钮 $\phi$，楼层高度（深度 $d$）、楼体宽度（通道 $w$）和入口小猫/海报画幅（分辨率 $r$）同步长大！后半段切换到**极客时间海报实战工坊**：`pleintoon` 风格海报与小猫经 `ImageFolder` 送进模型，最后在 10 张验证图清单上亮起绿（TP）/ 红（FN）/ 橙（FP）格。

**控件**：骨干结构切换器；EfficientNet 缩放系数 $\phi$ 滑块（实时验证 $\alpha \cdot \beta^2 \cdot \gamma^2 \approx 2$）；微调模式开关（从头练 / 冻骨干只练头 / 全量微调）；分类阈值滑块（实时变动 10 张海报验证集上的 Precision 与 Recall）；`Resize(224)` vs `Resize((224,224))` 开关。

**分步**：
1. 为什么实战很少从零设计 CNN：全局平均池化（GAP）解除输入尺寸限制，ImageNet 百万图练出的通用底层特征拿来就能用（复现第 14 讲 `AlexNet` 认出 `dog.jpg` 是第 263 类彭布罗克柯基）。
2. 三座里程碑各解决了一个什么痛点：VGG（两个 `3×3` 替代 `5×5` 省参数多非线性）→ GoogLeNet（Inception 并行多尺度 + 面试高频题 **`1×1` 卷积降维省算力**）→ ResNet（CIFAR-10 上 56 层连训练误差都比 20 层高——不是过拟合而是“退化”，加一条 $F(x)+x$ 直连近路把 Top-5 错误率压到 3.57%）。
3. **EfficientNet 复合缩放**：单加深度、单加宽度、单加分辨率很快都撞天花板；三者按 $\alpha=1.2, \beta=1.1, \gamma=1.15$ 协同放大，B0 到 B7 算力与精度一路走高。
4. 换头手术与 `strict=False`：对比第 08 讲 `googlenet.fc (1024→10)`、第 14 讲 `alexnet.classifier[6] (4096→10)` 与第 18 讲 `EfficientNet` 自动弹出 `_fc.weight/_fc.bias` 再 `strict=False` 加载的完整过程。
5. **把“小 Logo 检测”改定义成“整张海报分类”**：还原方远的实战需求拆解（如果目标只占图的一丁点，该用目标检测而不是图像分类），并用 `ImageFolder` 跑通 10 轮 B0 训练。
6. 业务验收与 `.txt` 逐图日志：复现原课验证集实测成绩（8 TP / 2 FN / 0 FP → **精确率 100%、召回率 80%**），演示为什么工程里一定要把每张图的概率和路径写进 `.txt`，方便离线调阈值和翻看 badcase（不重跑大模型推理！）。

**三个小实验**：
1. **老板要“尽量把所有极客时间海报都找出来，允许少量误判”（第 18 讲思考题）**：往下拉阈值，看着召回率从 80% 升到 100%，精确率微降，一眼看清业务如何选阈值。
2. **小数据从零练 vs 迁移微调**：同样只有 10 张海报 + 猫图，从头初始化（`pretrained=False`）10 轮几乎乱猜，加载预训练权重 3 轮就稳住。
3. **海报 `Resize(224)` 暗雷再验证**：把原课 `EfficientNet` 官方 demo 默认的 `Resize(int)` 套在长海报上，2 张漏检变成 5 张漏检；改 `Resize((224,224))` 立刻拉回。

**容易想错的地方**：56 层比 20 层差不一定是过拟合——如果连**训练误差**都更高，那是网络退化；ImageNet 预训练模型别忘了配它的专属均值方差 `[0.485, 0.456, 0.406]` / `[0.229, 0.224, 0.225]`（EfficientNet 的 `advprop` 模式则是 `img * 2 - 1`）。  
**往后看**：分类网络把一整张图压成 2 个数；下一层如果要求“每个像素都给一个类别”，就要把压扁的空间再展开回去。

---

### 第 10 层：实战二 — 图像分割与 UNet（像素级分类、DiceLoss 与现场抓虫）

**问题**：人像虚化、抠出图里的小猫，怎么让网络输出一整张像素级掩码？小猫只占画面一小块，为什么交叉熵容易偷懒、要用 DiceLoss？  
**新零件**：语义分割 vs 实例分割、Labelme→VOC 标注流（`__ignore__`/`_background_`）、**UNet 4 层编解码 + 跳跃连接 `torch.cat(..., dim=1)`**、1 通道 Sigmoid 输出、Soft `DiceLoss(smooth=1.0)`、`mIoU`、**暗雷三（抓出原课 `UNet` 代码里 `forward` 现建 `BatchNorm2d` 的真 Bug！）**。  
**对应讲次**：第 19、20 讲。

```python
# UNet 解码一步（第20讲）：转置卷积放大 + 高空跳跃拼接 + 双卷积块
dec4 = self.upconv4(bottleneck)
dec4 = torch.cat((dec4, enc4), dim=1)          # 拼接浅层清晰轮廓，通道数翻倍！
dec4 = self.decoder4(dec4)
# Soft Dice Loss（smooth=1.0 防除零）
dsc = (2. * (y_pred * y_true).sum() + 1.0) / (y_pred.sum() + y_true.sum() + 1.0)
loss = 1. - dsc
```

**画面**：一座标志性的 **3D U 型石桥（`mvworld` 阶梯塔）**——左边是一只 `pleintoon` 小猫走上 4 级越来越矮、越来越厚的编码下采样台（`32→64→128→256`，每步 `MaxPool2d` 面积砍半），经过谷底 `512` 通道瓶颈，再爬上右边 4 级 `ConvTranspose2d` 上采样台；**左右同高度之间架着 4 座发光的 `wireframe` 跳跃连接天桥**！出口处一张 `256×256` 像素栅格网罩在原图小猫上，实时用半透明绿膜（`Image.blend(..., 0.3)`）标出猫的轮廓、交集 `P ∩ G` 与并集 `P ∪ G`。

**控件**：一键拆除/恢复 4 座跳跃连接桥（直观对比抠图边缘糊掉 vs 清晰）；输出头切换（2 通道 Softmax vs 1 通道 Sigmoid）；损失切换（Pixel CE vs Soft DiceLoss）；预测阈值 `0.5` 滑块（同步更新 Dice 与 mIoU）；**「原课 Bug 开关」**（把 `BatchNorm2d` 从 `__init__` 挪进 `forward`！）。

**分步**：
1. 从“整图分类”到“逐像素分类”：区分语义分割（同类涂同色）与实例分割（两只猫涂不同号），点出它和分类的两大区别——输出头是像素级特征图、结构需要编码器+解码器。
2. 标注数据怎么做：复现原课 `Labelme` 勾出小猫多边形 → `label2voc.py` 产出原图与调色板掩码（强调 `label.txt` 头两行必须是 `__ignore__` 和 `_background_`）。
3. **UNet 的灵魂——4 座跳跃连接天桥**：编码器越往下语义越懂“这是猫”但位置越糊；解码器光靠转置卷积硬放大，猫耳朵和尾巴全糊成椭圆。搭上 `torch.cat((up, enc), dim=1)` 天桥，把浅层像素级边界直接送过来，轮廓瞬间锐利！
4. 1 通道够不够（第 19 讲思考题）：二分类抠猫不必输出 2 个通道做 Softmax，输出 1 个通道过 `torch.sigmoid`（`> 0.5` 是猫，否则背景），更省算力。
5. **为什么用 Soft `DiceLoss` 而不是只看准确率**：造一张“小猫只占 5% 面积”的图——模型全猜背景，像素准确率高达 95%，但 `Dice = 0, mIoU = 0`！用重叠度 $\frac{2|P\cap G| + 1}{|P| + |G| + 1}$ 直接盯住前景小猫，平滑项 `smooth=1.0` 保证全空图也不除零。
6. **暗雷三现场抓虫（原课第 20 讲真实隐藏坑）**：对比把 `nn.BatchNorm2d` 写在 `Block.__init__()`（正确）和写在 `Block.forward()` 里（原课代码片段）。打开右侧 `named_parameters()` 与 `state_dict()` 实时列表——后者 BN 的可学参数和滑动统计量**全部失踪**，且每次前向都在 CPU 上现造一个新 BN 层（上 GPU 直接跨设备炸掉）！

**三个小实验**：
1. **拆掉 4 座跳跃天桥**：保持参数几乎不变，观察小猫预测掩码从贴合胡须退化成一团圆土豆，mIoU 大幅下跌。
2. **极小前景挑战**：把小猫缩到只占画面 3%，对比像素准确率（97% 虚假繁荣）与 Dice / mIoU（真实反映漏抠）。
3. **抓住 `forward` 里 `new BatchNorm2d` 的真凶**：一键切换“原课写法”vs“修复写法”，在参数树、GPU 设备检查和验证曲线三处亲眼见证差别。

**容易想错的地方**：分割的数据增强必须对**原图和掩码同步做完全相同的翻转/裁切**（但颜色抖动只给原图，不能抖掩码标签值！）；`mIoU` 算均值时通常只算目标类（如原课只算 `cat` 类，不把占大头的背景掺进去虚抬分数）。  
**往后看**：视觉两大任务到此收官；下一层换上完全不同的原料——文字，看看怎么把一句长短不一的话塞进同一套 5 行心跳。

---

### 第 11 层：让文字进张量（分词、词袋、Embedding 与变长批次）

**问题**：图片天生是规整的长方阵，可文本是符号、长短还不齐，怎么变成 PyTorch 能算的稠密张量批次，还不能让填充的 `<pad>` 干扰模型？  
**新零件**：中文分词（`jieba`）、One-hot / 词袋计数（失序缺陷）、无监督关键词三法速览（TF-IDF / TextRank / LDA）、`nn.Embedding(vocab_size, dim, padding_idx=0)`、`torchtext` 词表与 `collate_fn`、`<pad>` 截断补齐、`pack_padded_sequence(enforce_sorted=False)`。  
**对应讲次**：第 21、22（上）、23（上）讲。

```python
# 第23讲原流水线：把长短不一的影评对齐成统一批次，并告诉 LSTM 真实长度
emb = nn.Embedding(vocab_size, 300, padding_idx=0)
packed = nn.utils.rnn.pack_padded_sequence(
    emb(ids), lengths, batch_first=True, enforce_sorted=False
)
```

**画面**：左侧文字轨道上漂着中文短句 `"我喜欢你"` / `"你喜欢我"` / `"极客时间棒呆啦"` 和三条长度分别为 4、7、12 的英文影评；穿过 `matrix-code` 编号闸门后变成整数 ID，再从一座 `M × N` 词嵌入大墙（`nnviz`）里抽出对应行向量变成 3D 词云点；右边 `PTV.tokenRail` 把长短不一的 3 条影评排齐补上灰色 `<pad>` 砖，再一键压紧成 `PackedSequence`（所有 `<pad>` 灰砖被折叠隐藏，计算粒子直接跳过！）。

**控件**：输入或切换示例句；切换表示方法（One-hot / 词袋 / TF-IDF / Embedding）；拖动 `max_length` 观察截断与补齐；开关 `pack_padded_sequence` 观察 `<pad>` 是否被送进计算步骤。

**分步**：
1. 第一步分词与词袋的死穴：用 `jieba` 切开 `"极客时间棒呆啦"`；再把 `"我喜欢你"` 和 `"你喜欢我"` 变成词袋字典 `{我:1, 喜欢:1, 你:1}`——两个相反的意思撞成**完全相同的向量**，词序丢得一干二净！
2. 不训练也能提关键词（原课第 21 讲三路线速览）：用原课三句英语 `sents` 实算 TF-IDF（演示 $+1$ 防除零与罕见词陷阱），旁注 TextRank 词图游走与 LDA 主题分布。
3. 为什么统计 n-gram 不够、要用 `nn.Embedding`：演示 *水浒传* 里从未同框的词在 n-gram 概率直接归零（数据稀疏）；换 `nn.Embedding` 查表把每个词映射成稠密向量，展示语义平移 $V(\text{国王})-V(\text{皇后}) \approx V(\text{男人})-V(\text{女人})$ 与维度经验尺 $n > 8.33\log N$（答疑篇）。
4. 词表与特殊符号：`build_vocab_from_iterator` 生成词典，把没见过的词全归到 `<unk>`，空位填 `<pad>`（且设 `padding_idx=0`，让 `<pad>` 的嵌入向量永远锁死为全 0、不更新梯度）。
5. 变长句装盒 `collate_fn`：PyTorch 默认的拼盒器要求每个样本形状一致，句子长短不一直接报错；自定义 `collate_fn` 截断到 `max_length=256`、短句补 `<pad>`、同时打包真实长度向量 `lengths`。
6. `pack_padded_sequence` 跳过废料：不打包时，4 个词的短句后面拖着 252 个 `<pad>` 照样一步步算完，最后一步隐状态被冲淡；打包后，计算流按真实长度在各句末尾精准刹车！

**三个小实验**：
1. **词袋分不清爱与被爱**：输入 `"我喜欢你"` 和 `"你喜欢我"`，看词袋直方图 100% 重合；切到序列索引轨道，顺序差别一目了然。
2. **TF-IDF 罕见词翻车（第 21 讲思考题）**：在财经新闻库里放入一句 `"股价像火箭一样上了天"`，看 `"火箭"` 因全局罕见拿到最高 TF-IDF 权重，打开最低词频过滤后恢复正常。
3. **忘记 `enforce_sorted=False`**：把未按长度降序排的 batch 直接喂给 `pack_padded_sequence`，复现排序报错，再打开 `enforce_sorted=False` 自动内部重排并还原。

**容易想错的地方**：`nn.Embedding` 本质上等价于 one-hot 乘矩阵，但工程里绝不会真去造一个 2 万维 one-hot 向量，直接按整数索引取行快几百倍；`vocab.set_default_index(vocab["<unk>"])` 不设的话，测试集遇到一个新词就会直接 `KeyError` 崩溃。  
**往后看**：文字已经规整地装进了 `(batch_size, seq_len)` 张量和长度表，下一层立刻送进双向 LSTM 和 BERT 两种完全不同的模型里。

---

### 第 12 层：实战三/四 — 从双向 LSTM 情感分析到 BERT 文本分类

**问题**：同样是“读一句话、贴个标签”，从自己训一套双向 LSTM，升级到微调预训练多语言 BERT，模型结构、输入准备、损失和优化器到底换了哪几处？  
**新零件**：2 层双向 `nn.LSTM(batch_first=True)` 与 `hidden[-1/-2]` 拼接、Attention 动态加权直觉、HuggingFace `transformers` + 多语言 BERT（WordPiece）、**三重嵌入相加（Token + Segment + Position）**、`[CLS]` `pooled_output`、**暗雷四（`attention_mask` 遮蔽填充）**、`BCEWithLogitsLoss` 多标签、`AdamW` `no_decay` 参数分组、512 长度上限处理策略。  
**对应讲次**：第 22（下）、23（下）、24 讲（与 `kxb-to-transformer` / `coin-to-graph` 支线 4 互补：不重讲 LSTM 三门公式或 Transformer 推演，聚焦 **PyTorch / HuggingFace 工程实装与两代范式对照**）。

```python
# 范式 A（第23讲 IMDB）：双向 LSTM 拼首尾两头最后的隐状态
_, (hidden, _) = self.lstm(packed)
out = self.fc(self.dropout(torch.cat([hidden[-1], hidden[-2]], dim=-1)))
# 范式 B（第24讲多语言新闻）：BERT [CLS] + attention_mask + AdamW 分组衰减
pooled = self.bert(input_ids, attention_mask=mask, token_type_ids=seg)[1]
logits = self.classifier(self.dropout(pooled))
```

**画面**：同一座双轨道对比舞台——左半是 **BiLSTM 流水线**（两股蓝/紫粒子从 `"This film is terrible!"` 的首尾相向穿过 2 层双向 LSTM，在两端出口把 `hidden[-1]` 和 `hidden[-2]` 拼成 600 维送进分类头）；右半是 **BERT 编码器高塔**（底部三层输入板——Token / Segment / Position——叠合升起，上方亮起全连接弧线注意力，`attention_mask` 把末尾 `<pad>` 格拉下黑闸，顶层 `[CLS]` 石柱拔地而起送进 50+ 类新闻分类头）。

**控件**：一键切换 **BiLSTM（IMDB 影评）** / **BERT（新闻分类）**；输入测试句（内置 `"This film is terrible!"` 与两句含 `"苹果"` 的中文句）；开关 `attention_mask`（看注意力弧线漏到 `<pad>` 上！）；打开 `AdamW` 参数分组透视窗（高亮 `no_decay` 白名单）；输入超长 700 字新闻测试 512 截断策略（只留头 / 头+中+尾）。

**分步**：
1. 为什么用双向 LSTM 而不是单向：读到 `"This film is terrible!"`，正向走到末尾记住前文，反向走回开头记住后文，最后把顶层正反两个隐状态 `hidden[-1]` 和 `hidden[-2]` 拼起来（`300×2 = 600`），重现原课测试结果 `('neg', 0.8874)`！
2. 静态词向量的天花板 → 上下文注意力：输入 `"我吃了一个苹果"` 和 `"我买了一台苹果手机"`，左边的静态 Embedding 两个 `"苹果"` 叠在同一点；右边的 BERT 经注意力连线拉向 `"吃"` 与 `"手机"`，两个 `"苹果"` 向量彻底分开！
3. BERT 的三件套输入与 WordPiece：演示中文/英文/小语种怎么切子词（一套 Multilingual Cased 覆盖 104 种语言），并把 `[CLS]` + `Token` + `Segment` + `Position` 三排方块墙逐元素相加。
4. **暗雷四（上）：`attention_mask` 不能漏**：短句补了 `<pad>` 塞进 BERT，如果没把 `attention_mask` 里 `<pad>` 位置设为 `0`，注意力权重就会白白分给无意义的填充位，长短句打分互相污染！
5. 损失与优化器的工程升级（第 24 讲细节）：50+ 类不平衡新闻（含多标签场景）换成 `BCEWithLogitsLoss()`；优化器换成 `AdamW`，并把 `['bias', 'LayerNorm.bias', 'LayerNorm.weight']` 单独分到 `weight_decay = 0.0` 组——画面里这两类参数立方体亮起保护罩，不被衰减拉向 0！
6. 长度上限 512 怎么办（第 24 讲思考题）：拖进一条 800 词长新闻，对比“硬截前 512 丢结尾结论”、“先提关键词”和“头+中+尾拼接”三种实战折中。

**三个小实验**：
1. **亲手测一句影评（第 23 讲思考题 `predict_sentiment`）**：输入 `"This film is terrible!"`（输出 `neg 88.7%`）、再把 `"terrible"` 改成 `"not terrible"`，对比只看关键词的词袋和双向 LSTM 的反转能力。
2. **关掉 `attention_mask` 看看注意力往哪飘**：把同一句话后面补 20 个 `<pad>` 对比补 200 个 `<pad>`，不加 mask 时预测分数剧烈晃动，加上 mask 后两次输出小数点后 6 位完全一致！
3. **拆掉 `AdamW` 的 `no_decay` 分组**：看 `LayerNorm.weight`（初始为 1）被权重衰减硬往 0 拉，导致层归一化失真、微调变慢。

**容易想错的地方**：`nn.LSTM` 默认 `batch_first=False`（第一维是序列长度 `L`，不是 `B`！），如果数据是 `(B, L)` 忘了写 `batch_first=True`，不会立刻报错但维度全乱；单向 LSTM 取 `hidden[-1]`，双向 LSTM 一定要拼 `hidden[-1]` 和 `hidden[-2]`；评估函数 `evaluate()` 里必须同时写 `model.eval()` 和 `with torch.no_grad():`。  
**往后看**：到此为止，图像分类、图像分割、情感分析、文本分类全都是“做选择题”；下一层进入生成式任务——让模型自己开口写摘要。

---

### 第 13 层：实战五 — BART 自动摘要与基础模型时代

**问题**：让模型自己写一段新闻摘要，和前面四个分类任务差在哪？微调生成模型时，为什么还要做 `shift_tokens_right`、并把标签里的 `<pad>` 改成 `-100`？  
**新零件**：抽取式 vs 生成式摘要、ROUGE 指标（ROUGE-N / ROUGE-L）、**BART（双向编码器 + 自回归解码器 + 去噪预训练）**、`pipeline("summarization")` 底层拆解（`BartTokenizer` + `BartForConditionalGeneration.generate()`）、`shift_tokens_right`、**暗雷四（下）：`labels[labels == pad] = -100`**、`HuggingFace datasets` + `Seq2SeqTrainer`、Scaling Laws 与基础模型跃迁。  
**对应讲次**：第 25 讲 + 加餐《基础模型：AI 时代的新篇章》。

```python
# 1. 三行开箱即用 vs 拆开看底层 generate()
summarizer = pipeline("summarization")                          # 默认 facebook/bart-large-cnn
# 2. 微调 BART 的两行核心工程细节（第25讲）
decoder_input_ids = shift_tokens_right(target_ids, pad_token_id)
labels[labels == model.config.pad_token_id] = -100              # CrossEntropyLoss 自动忽略 -100！
```

**画面**：一座左右联动的双塔舞台——左塔是 **BART 双向编码器**（吃进原课 CNN 新闻原文，可演示加噪打乱/挖空再重建的预训练方式），中间横跨交叉注意力弧线，右塔是 **自回归解码器**（解码端每步吐出一个新词，自动绕回输入端当下一步输入）；微调模式下，下方轨道演示 `labels` 整体右移一格形成 `decoder_input_ids`，尾部所有 `<pad>` 格子贴上红底 `-100` 免罚标签！最后一步切入**独立 `pomo` 水墨画幅**：整篇千字长新闻经浓缩，只留几笔水墨写意与竖排摘要题款。

**控件**：模式切换（开箱 `pipeline` / 逐步自回归 `generate()` / 微调 `Teacher Forcing`）；`max_length` & `min_length` 滑块；开关 `labels = -100` 遮罩；ROUGE-1 / ROUGE-2 / ROUGE-L 重叠词高亮器；基础模型 Scaling Laws 演进时间轴（BERT → GPT-3 → PaLM → CLIP/GPT-4）。

**分步**：
1. 抽取式 vs 生成式：用原课 CNN *Liana Barrientos* 新闻演示——抽取式像拿荧光笔挑出两句原话，生成式像看完后自己改写凝练；右侧同步算出 ROUGE-1 / ROUGE-2 / ROUGE-L（最长公共子序列）。
2. BART 为什么长得像「BERT + GPT 合体」：左半双向编码器通读全文理解语境，右半自回归解码器从左到右逐字写摘要；预训练靠“把好句子弄乱/挖洞，让解码器修好”。
3. 把 3 行 `pipeline("summarization")` 剥开：看到它背后悄悄做了 `BartTokenizer(max_length=1024)` → `model.generate(max_length=130, early_stopping=True)` → `tokenizer.decode(skip_special_tokens=True)`，逐步播放解码器一个词一个词往外吐。
4. **微调生成模型的两处关键手艺**：① `shift_tokens_right` 让解码器在位置 $t$ 永远只看到前 $t-1$ 个真词去猜第 $t$ 个词（Teacher Forcing）；② **暗雷四（下）：`labels[labels == pad_token_id] = -100`**——PyTorch `CrossEntropyLoss` 的默认 `ignore_index` 就是 `-100`，不改这一行，损失函数会把一大半精力浪费在教模型“拼命预测 `<pad>`”上！
5. 托管循环 `datasets` + `Seq2SeqTrainer`：看第 4 层的 5 行心跳如何被 `Seq2SeqTrainingArguments` + `Seq2SeqTrainer` 收纳成声明式配置（warmup、weight_decay、logging、eval 一站全包）。
6. 站在山顶回望（加餐《基础模型》）：前 5 个实战是“一个任务训一个小模型”；当硬件算力（4 年 10×）、Transformer 并行性与海量数据三者汇合，触发 **Scaling Laws**，范式跃迁为“一个基础模型适配万物”（接独立 `pomo` 写意画幅收尾，呼应首页第 6 站）。

**三个小实验**：
1. **忘把 `pad_token_id` 改成 `-100`**：微调 50 步后，模型算出来的训练 Loss 看着掉得飞快，一生成却光吐空白和截断词；把 `-100` 加上立刻恢复流畅摘要。
2. **调短/拉长 `max_length` 与 `min_length`**：看 `early_stopping` 在何处触发 `<eos>` 刹车，以及 ROUGE 分数如何随摘要长度变动。
3. **抽取式 vs 生成式对比**：同样限制 30 词，比较直接摘抄首句与 BART 改写后覆盖关键信息的密度与 ROUGE-L。

**容易想错的地方**：原课第 25 讲微调代码里模型名笔误写成了 `'facebook/facebook/bart-large-cnn'`，正确 HuggingFace ID 是 `'facebook/bart-large-cnn'`；`ROUGE` 看重**召回**（参考摘要里的词你盖住了多少），而机器翻译常用的 `BLEU` 看重**精确**。  
**往后看**：14 层主线到此走完！前往汇总层，把全部零件装进一张能拧、能测、能排雷的工程全景图；或走支线 3 进一步玩转 CLIP 多模态双塔。

---

### 汇总层：PyTorch 工程全图（`summary.html`）

**问题**：面对一个全新的真实项目，怎么从 0 搭起整套 PyTorch 流水线、选哪套组合、提前避开哪些静默暗雷？  
**对应讲次**：全课、答疑篇、结束语。

**画面与四大交互区**：
1. **14 座工程石岛全景地图（`mvworld` + `wireframe`）**：4 大群岛（张量地基 0–2 / 训练引擎 3–6 / 监控扩容 7–8 / 五大实战 9–13），石子路标出每一层换了哪个零件，一只带路小猫/张量球一路跳着串完。
2. **「5 行心跳」换零件控制台**：台上摆着 5 只旋钮（数据管道 / 网络结构 / 损失函数 / 优化与分组 / 设备并行），**一键切换专栏 6 大真实工程**（LinearModel / CIFAR-10 AlexNet / 海报 EfficientNet / 猫 UNet / IMDB BiLSTM / 新闻 BERT / 新闻 BART），右侧完整 PyTorch 脚本即时亮出“哪几行换了、哪几行原封不动”。
3. **4 颗静默暗雷排雷台**：把贯穿全课的 4 颗暗雷（RGB/BGR 与浅拷贝、`Resize(int)` 与漏 `Normalize`、`forward` 现建 BN 与漏 `eval()`、漏 `attention_mask` 与 `-100`）排成一列，每颗都能一键“引爆看现象 → 点修看恢复”。
4. **工程选型决策树 + 速查表**：一路点选问题（数据类型？样本量？任务类型？卡数？→ 指向最该先试的方案与对应石岛），页面底部附**答疑篇高频 API 对照词典**（`tensor` vs `Tensor`、`view` vs `reshape`、`cat` vs `stack`、`chunk` vs `split`、DP vs DDP、`NCCL`/`gloo`/`MPI`、Precision/Recall/mIoU/Dice/ROUGE）与方远结束语「五个保持」+ 顶会路线卡片（CVPR/ICCV/ECCV、ACL/EMNLP、ICLR）。

---

### 三条支线设计

#### 支线 1：环境配置与 GPU 排障实验室（对应 01、16 讲）
- **接在**：第 0 层前（新手开荒）或第 8 层前（上卡排障）。
- **场景与交互**：一台 `mvworld` 工作站机箱，四层插槽分别是「操作系统 / NVIDIA 驱动 / CUDA 版本 / PyTorch 安装包」。拖换任意一层版本，实时模拟 `nvidia-smi` 输出和 `torch.cuda.is_available()` 亮绿或报红，带读者走完原课第 01 讲的三步排障清单（有无 N 卡与 CUDA → 驱动是否 `≥ 450.80.02` → PyTorch CUDA 编译版是否匹配），并对比直接装机 vs Docker 镜像隔离与 Jupyter Lab 交互工作流。

#### 支线 2：PyTorch 抓虫靶场（对应答疑篇 + 02/03/04/09/14/16/20 讲真坑）
- **接在**：第 7 层或第 10 层后。
- **场景与交互**：8 道来自方远专栏与答疑篇的**真实报错 / 静默 Bug 关卡**（`arr.dtype='int32'`、只读 `asarray`、非连续 `view`、`Conv2d` 缺 batch 维、漏 `zero_grad`、漏 `super().__init__()`、`UNet forward` 里现 `new BatchNorm2d`、DDP `sampler` + `shuffle=True`）。左边是报错或翻车的 3D 场景，右边是 10 行真实 PyTorch 代码，学习者点击改对出问题的那一行，3D 画面当场从红警切回绿灯运行！

#### 支线 3：多模态与基础模型跃迁（对应加餐《基础模型》+ 结束语）
- **接在**：第 13 层后。
- **场景与交互**：把前面学过的「视觉编码器」和「文本编码器」并排立在同一座舞台上拼成 **CLIP 图文双塔**。左侧放 6 张 `pleintoon` 小图（小猫、柯基、海报、汽车等），右侧可自由输入中文提示词（如 `"一只小猫的照片"`、`"柯基犬"`），两边向量投射进共享 3D 空间，中央 `nnviz` 余弦相似度矩阵热力图实时亮起对角线，亲手体验**一行训练不跑就能做零样本分类**！下方配 Scaling Laws 三旋钮（算力 / 数据量 / 参数规模），直观感受大模型时代与传统单任务建模的分水岭。

---

## 八、数据、参考实现与验证体系（对标 `coin-to-graph` 严格标准）

### 1. 怎么保证页面里的每一个数都是真的

严格沿用 `bandit-to-rlhf` 和 `coin-to-graph` 的工程铁律——**绝不用手编的假数字糊弄读者**：

- **小型纯数值与算子层（第 0–8 层）**：每层编写独立 `ref/layer*.py`（固定种子，使用与浏览器 `NV.rng` 完全一致的 `mulberry32` 随机数流），浏览器端 JS 逐行照算，`tools/parity.js` 自动比对所有关键张量、步长、卷积输出、梯度与训练曲线，确保与 PyTorch/NumPy 参考实现逐位对齐（例如：`4×4` `same` 卷积输出 `[[16,11,16,15],...]`、`ConvTranspose2d` `3×3` 输出 `[[1,2,0],[4,7,2],[3,7,4]]`、`LinearModel` 收敛权重、各层 FLOPs 与显存计数）。
- **实战大模型层（第 9–13 层、支线 3）**：像 `kxb-to-transformer` 的唐诗 GPT 和 `bandit-to-rlhf` 的对句模型那样，在 `ref/` 中用**真实的 PyTorch** 离线训练/推理极简真实样本集（小猫/海报微缩分类模型、轻量化 UNet 分割推理快照、IMDB 真实双向 LSTM 权重/样例轨迹、真实 BERT 注意力与 `[CLS]` 隐状态快照、真实 BART 摘要生成步进轨迹与 ROUGE 分数、CLIP 真实余弦矩阵），导出轻量 JSON（单文件尽量控制在 100–600 KB，独立 `data/*.js` 加载，避免双击本地打开被 `fetch` 拦截），保证画面上的每一条注意力弧线、每一块预测掩码、每一个置信度（如 `"This film is terrible!" → neg 0.887`）都来自真实模型运算！
- **代码面板真跑校验**：延续 `coin-to-graph/tools/panel_run.py`，把每一页代码面板里的 PyTorch 代码抽出来实际跑一遍，确保复制出去就能运行且输出与注释 `# →` 一致。
- **视觉与响应式验收**：每页用技能自带 `scripts/shoot.js`（Playwright + SwiftShader）在 `1280px` 桌面与 `400px` 手机双宽度逐步截图，检查标签不重叠、公式不溢出 360px 面板、6 套画风严格守约（`pomo` 独立不混 `nnviz`，`matrix-code` 留住数值色）。

### 2. 建议工程目录结构（对齐 `coin-to-graph`）

```text
tensor-to-clip/
├── index.html                  # 首页：6 站开场（6 套画风全亮相）+ 5 行心跳 + 路线图
├── layer0-memory.html          # 第0层：一块内存
├── layer1-view.html            # 第1层：换壳不搬家（Stride/视图/暗雷一）
├── layer2-reshape.html         # 第2层：张量变形记
├── layer3-autograd.html        # 第3层：会记账的张量（Autograd 动态计算图）
├── layer4-module.html          # 第4层：五步心跳与积木箱（nn.Module/Loss/Optim）
├── layer5-loader.html          # 第5层：数据流水线（Dataset/DataLoader/暗雷二）
├── layer6-conv.html            # 第6层：卷积算子家族（标准/DW+PW/空洞/转置）
├── layer7-monitor.html         # 第7层：训练仪表盘（TensorBoard vs Visdom）
├── layer8-ddp.html             # 第8层：一块卡不够用（DP vs DDP 多卡通信）
├── layer9-classify.html        # 第9层：实战一 图像分类与微调（EfficientNet 海报）
├── layer10-segment.html        # 第10层：实战二 图像分割与 UNet（Dice/暗雷三）
├── layer11-text.html           # 第11层：让文字进张量（分词/Embedding/Pack）
├── layer12-lstm-bert.html      # 第12层：实战三/四 BiLSTM 到 BERT（暗雷四上）
├── layer13-bart.html           # 第13层：实战五 BART 摘要与基础模型（暗雷四下）
├── summary.html                # 汇总层：PyTorch 工程全图 + 5行控制台 + 排雷台
├── branch1-env.html            # 支线1：环境与 GPU 排障实验室
├── branch2-debug.html          # 支线2：PyTorch 8 关抓虫靶场
├── branch3-clip.html           # 支线3：CLIP 多模态双塔与基础模型
├── open/                       # 首页 6 站开场脚本（小猫/海报模型、6 站状态机）
├── ptviz/                      # 本课共享薄组件库（memoryStrip/viewCage/fiveLines/route.js 等）
├── data/                       # 轻量离线真实数据与推理快照（小猫/海报像素、模型轨迹 JSON）
├── ref/                        # 每层 PyTorch/NumPy 参考实现（layer0.py ~ branch3.py）
├── tools/                      # 截图、对数 parity、代码面板真跑校验脚本
└── docs/plan.md                # 本方案文档（随开发迭代同步记录实测数值）
```

---

## 九、分阶段落地里程碑

照 `kxb-to-transformer` 和 `coin-to-graph` 的成熟节奏，先做两三个核心样板定下手感和组件接口，再批量铺开：

1. **阶段一（样板定型）**：搭建 `ptviz/` 骨架与 `route.js`，率先完成 **第 0 层（一块内存）**、**第 3 层（Autograd 动态图）**、**第 4 层（五步心跳与 `nn.Module`）**——一举验证 `matrix-code + wireframe + mvworld + nnviz` 混用、常驻 5 行心跳条和 Python 对数闭环。
2. **阶段二（引擎与工程补齐）**：完成 **第 1、2、5、6、7、8 层**（视图/暗雷一、变形、DataLoader/暗雷二、卷积家族、监控仪表盘、DP vs DDP 多卡通信），跑通所有纯 PyTorch 工程核心课。
3. **阶段三（五大实战上线）**：用 `ref/` 产出真实轻量化权重/快照，完成 **第 9–13 层**（EfficientNet 分类、UNet 分割与抓虫、文本流水线、BiLSTM vs BERT、BART 摘要与独立 `pomo` 收束）。
4. **阶段四（收官与体验升华）**：制作 **首页 6 站开场**（集齐 6 套画风，含 `pomo` 第 6 站）、**汇总层**（5 行控制台 + 4 颗暗雷排雷台 + 选型树）及 **3 条支线**，完成全站 1280px/400px 截图回归与代码面板全量真跑。

---

## 十、待你拍板的 3 个小问题

1. **课程名与仓库名**：倾向《从一块内存到端到端训练》（`bytes-to-model`），还是更偏直接的《从一行 Tensor 到大模型微调》（`tensor-to-bart` / `tensor-to-pipeline`）？
2. **主线颗粒度**：目前是 **14 层主线 + 汇总层 + 3 条支线**（第 12 层把 BiLSTM 情感分析和 BERT 文本分类做成同台对照，体量更紧凑）。如果希望 BiLSTM 情感分析和 BERT 文本分类各自独立成页（变成 15 层主线），也可以直接拆开。
3. **接下来怎么做**：确认方案后，是否直接按阶段一在 `C:\Users\ahjxl\.gemini\antigravity\scratch\` 下建好工程目录、写入 `docs/plan.md` 并动手做第一批样板页面（第 0 层 + `ptviz` 骨架）？
