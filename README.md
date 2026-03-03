# GRPO Algorithm Implementation in PyTorch

这是一个从零开始使用 PyTorch 实现的 **GRPO (Group Relative Policy Optimization)** 算法的最简工作示例。  
GRPO 算法是 DeepSeek 在 DeepSeekMath 以及近期的 DeepSeek-R1 论文中提出的一种高效的强化学习算法，主要用于大语言模型 (LLM) 的对齐和逻辑推理能力训练。

## 什么是 GRPO？

在传统的强化学习算法如 PPO (Proximal Policy Optimization) 中，为了计算某个动作的优势 (Advantage)，我们通常需要训练一个额外的 **Critic 网络 (Value Model)** 来评估状态的预期价值。然而，在 LLM 训练中，Critic 网络的大小通常和 Actor (语言模型本身) 一样大，这导致训练时显存和计算开销极其庞大。

**GRPO 提出的核心改进在于：**
1. **彻底移除了 Critic 网络**：不仅极大地节省了显存，也简化了训练流程。
2. **组内相对优势 (Group Relative Advantage)**：
   - 给定一个 Prompt (也就是状态)，策略模型会一次性采样并生成 $G$ 个不同的回答 (称为一个 Group)。
   - 对这 $G$ 个回答分别进行打分（比如通过 Reward Model 或基于规则的判定器）。
   - 直接在这个小分组内计算这 $G$ 个奖励的**平均值 ($\mu$)** 和 **标准差 ($\sigma$)**。
   - 然后通过 **Z-Score 归一化**将奖励转换为优势值：$\hat{A}_i = \frac{R_i - \mu}{\sigma}$。
3. **KL 散度正则化**：为了防止模型在训练中过于崩溃偏离，GRPO 会使用一个参考模型 (通常为 SFT 模型) 来惩罚当前策略偏离参考策略的程度（KL Divergence）。

这使得 GRPO 可以通过纯数据驱动的“对比相对好坏”来优化模型，而不是硬性去预测一个绝对价值。

## 代码结构

为了实现一个能够快速在本地跑通、并且原理直观的项目，我们实现了一个 "Dummy Task"。

- `grpo.py`: 包含了 `DummyActor` (模拟自回归语言模型生成序列的行为) 和 `GRPO` 的核心优化算法。其中给出了带有详细维度注释和数学解释的代码。
- `test.py`: 提供了一个完整的训练 Loop，任务要求模型通过观察一个随机状态向量，找出特定的 Token 并填充成完整的序列。你可以运行它并观察 Reward 的变化和 Loss 的下降情况。

## 如何运行并验证

首先确保你的环境内安装了 PyTorch。然后在终端运行：

```bash
python test.py
```

如果你看到 `Mean Reward` 在逐步提升（最高可达到序列长度 `4.0`），说明算法核心逻辑已经完全跑通！
