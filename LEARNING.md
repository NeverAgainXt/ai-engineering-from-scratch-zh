# My AI Engineering Path
<!-- Managed by the ai-engineering-from-scratch learning skills.
     Repo: https://github.com/fancyboi999/ai-engineering-from-scratch-zh -->

## Mission
做出 AI 产品。想做出能上线的 AI 产品，需要端到端能力。结束时最想构建的是一个 RAG 产品。

## Placement
- Date: 2026-10-08
- Score: 7/10（数学与统计 2/2、经典机器学习 1/2、深度学习 1/2、NLP 与 Transformer 1/2、应用 AI 2/2）
- Entry point: Phase 7: Transformer 深入剖析
- Pace: ~2 hours/week

## Path
| Phase | Name | Status | Est. hours |
|-------|------|--------|------------|
| 0 | 配置与工具 | Skip | -- |
| 1 | 数学基础 | Skip | -- |
| 2 | 机器学习基础 | Review | 26 |
| 3 | 深度学习核心 | Review | 19 |
| 4 | 计算机视觉 | Do | 31 |
| 5 | NLP — 从基础到进阶 | Review | 31 |
| 6 | 语音与音频 | Do | 19 |
| 7 | Transformer 深入剖析 | Review | 17 |
| 8 | 生成式 AI | Do | 16 |
| 9 | 强化学习 | Do | 14 |
| 10 | 从零实现 LLM | Do | 33 |
| 11 | LLM 工程 | Do | 21 |
| 12 | 多模态 AI | Do | 67 |
| 13 | 工具与协议 | Do | 43 |
| 14 | 智能体工程 | Review | 57 |
| 15 | 自主系统 | Do | 20 |
| 16 | 多智能体与蜂群 | Do | 31 |
| 17 | 基础设施与生产 | Do | 29 |
| 18 | 伦理、安全与对齐 | Do | 31 |
| 19 | 总结项目 | Do | 627 |

## Progress log
| Date | Lesson | Quiz | Note |
|------|--------|------|------|
| 2026-10-14 | 04-computer-vision/01-image-fundamentals | 2/2 (post) | 概念都抓住了。两处值得下次回看：① 曾把 RGB→灰度权重归因于传感器 Bayer RGGB 阵列（实际来自人眼 CIE 光视效率；已用 BT.601 vs BT.709 差 24/255 证明）；② 曾以为 HWC 直接喂 Conv2d 会静默算错，实际 PyTorch 抛 RuntimeError（响亮失败）。已理解"能吼的错不致命"。环境：本机无 torch，仅 numpy。 |
| 2026-12-01 | 02-ml-fundamentals/01-what-is-machine-learning | 3/3 (post) | 热身 2/2（7 周间隔后仍答对 ImageNet 标准化、HWC→Conv2d）。三处值得下次回看：① 把「训练 99/测试 60」判成"训练集覆盖不够"、把「训练 60/测试 58」判成"训练测试内容重合"——实际分别是过拟合、欠拟合；判据是两个数字各自的高低，不是只看差值；② 提出"把测试集拆一块补进训练集"来补数据——这是数据泄漏，只能从训练集切验证集；③ 自己推出「MSE 封顶 1、交叉熵可无穷大」，梯度实测（p=0.001 时 0.002 vs 0.999）后能讲清 sigmoid 导数把 MSE 梯度吃掉。另：sparse 的好处选对了条目但归因成"检索内容模糊"，已纠正为"绝大多数维度是 0"。环境：numpy 2.3.4，无 sklearn。 |
| 2026-12-01 | 02-ml-fundamentals/02-linear-regression | 3/3 (post) | 热身 2/2。① 自己推对了 ∂MSE/∂w（写成未整理形式），并接受了"误差只算一次、w 乘 x_i、b 乘 1"的复用结构。② 判断"面积 500–3000 用 η=0.005 会发散"结论正确，但数量级低估 4 个：估梯度 1e4 / 步长 50，实际 6.2e8 / 3.1e6。关键修正：梯度是 e·x 两个大数相乘；稳定性由曲率 2E[x²] 决定（η<1/E[x²]≈2.3e-7），不是由梯度大小决定。③ 把 (XᵀX) 尺寸说成"5000×样本数"，实为 d×d 且与样本数无关，O(d³) 不随数据量增长——这是选 GD 还是闭式解的分界线。④ 抓住 R²=0.957 贴着"75/79=0.949"的理论上限，理解不可约噪声。⑤ 看出 Ridge 是"训练代价变大 0.1193→0.1881 换泛化"的交易。 |
| 2026-12-03 | 02-ml-fundamentals/03-logistic-regression | 3/3 (post) | 热身 2/2。① 推 BCE 梯度时符号错：把 −y(1−p) 与 (1−y)p 相加而非相减，得 −(y+p−2yp) 而非 p−y（方法对：先 ∂L/∂p 再乘 p(1−p)；且漏了乘 x）。自检法：代 y=0，正确值应是 p。② 指标计算全对（P=0.75、R=0.60、F1=0.667、acc=0.85），但把垃圾邮件过滤器该优化"召回率"——实际应保精确率，判据是"哪种错误事后无法发现"，误杀不可见、不可恢复。③ 自己推出 sigmoid 饱和 → 梯度≈0 → 离群点不再拽线。环境：sklearn 现已可用，从零版与 sklearn 混淆矩阵一致。 |

## Review queue
