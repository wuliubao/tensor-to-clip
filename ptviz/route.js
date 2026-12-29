/* ptviz/route.js — 「从一块内存到端到端训练」整条路线，首页与各层共用。做好一层就给它填上 href */
window.PT_ROUTE=[
 {h:'第一段：张量地基（底层内存与变形）',c:'#38BDF8',items:[
  {n:0,t:'一块内存',q:'同样 24 个字节，怎么既能当小数又能换形状、沿着轴压扁？',d:'Storage、dtype 字节错位坑、C/F 变形、axis 坍缩、tensor vs Tensor',l:'《PyTorch 实战》第 01、02、04 讲',href:'layer0-memory.html'},
  {n:1,t:'换壳不搬家',q:'为什么 permute 后调用 view 会报错，改切片还会改花原图？',d:'stride 步长、is_contiguous、view vs reshape、暗雷一（RGB/BGR 与浅拷贝事故）',l:'《PyTorch 实战》第 03、04 讲',href:'layer1-view.html'},
  {n:2,t:'张量变形记',q:'多张图怎么叠成一批、通道怎么拆、按条件怎么挑数？',d:'squeeze/unsqueeze、cat vs stack、chunk（向上取整）vs split、masked_select',l:'《PyTorch 实战》第 03、05 讲',href:'layer2-reshape.html'}
 ]},
 {h:'第二段：训练引擎（5 行心跳与算子核心）',c:'#00F2A9',items:[
  {n:3,t:'会记账的张量',q:'一句 loss.backward()，PyTorch 怎么知道每个权重该往哪拧？',d:'Autograd 动态计算图、grad_fn、is_leaf、梯度累加与 zero_grad、detach 与 no_grad',l:'《PyTorch 实战》第 04、12 讲',href:'layer3-autograd.html'},
  {n:4,t:'五步心跳与积木箱',q:'怎么把张量、损失、优化器装成可复用、可存档的 nn.Module？',d:'常驻 5 行心跳、nn.Module 参数树、train/eval、state_dict、Loss/Optimizer 接口',l:'《PyTorch 实战》第 11、13、14 讲、加餐',href:'layer4-module.html'},
  {n:5,t:'数据流水线',q:'几十万张大小不一的图，怎么不爆内存、还能边喂边做增强？',d:'Dataset、DataLoader、transforms.Compose、暗雷二（Resize 整数坑）、make_grid',l:'《PyTorch 实战》第 06、07、08 讲',href:'layer5-loader.html'},
  {n:6,t:'卷积算子家族',q:'同一个 Conv2d 改两个参数，怎么省 9 倍算力、扩感受野、还能放大图？',d:'4D 形状与 same 约束、DW+PW 深度可分离、dilation 空洞感受野、ConvTranspose2d',l:'《PyTorch 实战》第 09、10、19 讲',href:'layer6-conv.html'}
 ]},
 {h:'第三段：监控与扩容（排错仪表盘与多卡加速）',c:'#A78BFA',items:[
  {n:7,t:'训练仪表盘',q:'跑了 500 轮，怎么从曲线和特征图一眼揪出训坏的原因？',d:'TensorBoard 离线日志 vs Visdom 实时推送、四大病症看图诊断',l:'《PyTorch 实战》第 11、15 讲',href:'layer7-monitor.html'},
  {n:8,t:'一块卡不够用',q:'插上 4 张卡，为什么 DataParallel 先撑爆 0 号卡，DDP 怎么破局？',d:'.to(device)、DP 主卡瓶颈 vs DDP 多进程 spawn + DistributedSampler + Ring All-Reduce',l:'《PyTorch 实战》第 16 讲',href:'layer8-ddp.html'}
 ]},
 {h:'第四段：五大实战（视觉与 NLP 端到端落地）',c:'#F97316',items:[
  {n:9,t:'图像分类与微调',q:'只有 10 张海报和猫图，怎么挑骨干、换头微调、按业务验收？',d:'VGG/GoogLeNet/ResNet/EfficientNet 复合缩放、pop _fc 微调、Precision/Recall 与 badcase 日志',l:'《PyTorch 实战》第 08、14、17、18 讲',href:'layer9-classify.html'},
  {n:10,t:'图像分割与 UNet',q:'从整图标签到像素级抠图，网络、损失和指标怎么变？',d:'Labelme→VOC、UNet 4 层跳跃桥、Soft DiceLoss 与 mIoU、暗雷三（forward 现建 BN 抓虫）',l:'《PyTorch 实战》第 19、20 讲',href:'layer10-segment.html'},
  {n:11,t:'让文字进张量',q:'句子长短不一又不是数字，怎么切词、查表、对齐装进一个 batch？',d:'jieba 分词、词袋失序、TF-IDF/TextRank/LDA、nn.Embedding、collate_fn 与 pack_padded',l:'《PyTorch 实战》第 21、22、23 讲',href:'layer11-text.html'},
  {n:12,t:'从 LSTM 到 BERT',q:'同样给文本分类，自己练双向 LSTM 和微调多语言 BERT 差在哪几个零件？',d:'双向 LSTM 拼 hidden[-1/-2] 对照 BERT 三重嵌入、暗雷四（attention_mask）、AdamW no_decay',l:'《PyTorch 实战》第 22、23、24 讲',href:'layer12-lstm-bert.html'},
  {n:13,t:'BART 摘要与基础模型',q:'从做选择题变成自己写摘要，输入、标签、推理与时代范式怎么变？',d:'ROUGE、BART 编解码、generate()、shift_tokens_right、labels=-100、Scaling Laws + 独立 pomo 水墨收束',l:'《PyTorch 实战》第 25 讲、加餐《基础模型》',href:'layer13-bart.html'}
 ]},
 {h:'最后',c:'#00F2A9',items:[
  {n:'汇总层',t:'PyTorch 工程全图',q:'接到一个真实项目，5 行心跳该换哪几个零件、躲哪些暗雷？',d:'14 座工程石岛、5 行换零件控制台、4 颗暗雷排雷台、选型树与速查词典',l:'《PyTorch 实战》全课、答疑篇、结束语',href:'summary.html'}
 ]}
];
PT_ROUTE.lec=i=>i.l.split(/(?<=、|，)/).map(x=>`<span>${x}</span>`).join('');

window.PT_BRANCH=[
 {id:'b1',n:'支线1',t:'环境与 GPU 排障',q:'torch.cuda.is_available() 为什么老是 False？',d:'驱动 / CUDA / PyTorch 兼容矩阵、nvidia-smi、Docker 与 Jupyter，接在第0或第8层前',l:'《PyTorch 实战》第 01、16 讲',href:'branch1-env.html'},
 {id:'b2',n:'支线2',t:'PyTorch 抓虫靶场',q:'8 个专栏和答疑篇的真 Bug，你能一眼点出出错那一行吗？',d:'字节错位、只读视图、非连续 view、漏 zero_grad、forward 建 BN 等，接在第7或第10层后',l:'《PyTorch 实战》答疑篇、第 02–20 讲',href:'branch2-debug.html'},
 {id:'b3',n:'支线3',t:'多模态与基础模型',q:'视觉塔 + 文本塔怎么拼成 CLIP，一行不训就能零样本分类？',d:'CLIP 图文余弦相似度热力图、Scaling Laws 三旋钮，接在第13层后',l:'《PyTorch 实战》加餐《基础模型》、结束语',href:'branch3-clip.html'}
];
