import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
import copy

class DummyActor(nn.Module):
    """
    一个简单的 Actor 网络，用于模拟大语言模型 (LLM) 或序列生成任务。
    它接受一个状态输入，并生成一个固定长度的动作序列 (序列上的每个位置都有独立的 Logits 分布)。
    """
    def __init__(self, state_dim, vocab_size, seq_len, hidden_dim=64):
        super().__init__()
        self.state_dim = state_dim
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        
        # 一个简单的两层 MLP，将状态映射到整个序列的 Logits
        # 这里为了简化实现，Actor 一次性输出所有时间步的 Logits (非自回归)
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, seq_len * vocab_size)
        )
        
    def forward(self, state):
        """
        前向传播计算 Logits
        state: [B, state_dim] - B是Batch Size，也就是Prompt的数量
        返回: [B, seq_len, vocab_size] - 每个时间步每个词的原始打分
        """
        B = state.size(0)
        logits = self.net(state)
        # 调整形状为 [B, 序列长度, 词表大小]
        logits = logits.view(B, self.seq_len, self.vocab_size)
        return logits

    def generate(self, state, G):
        """
        根据状态 (Prompt) 采样出 G 个序列 (即 Group Size)。
        这是 GRPO 的核心操作之一，为每一个 Prompt 采出一个 Group 以便后续计算组内优势。
        
        state: [B, state_dim]
        G: 组大小 (Group Size)，每个Prompt采样的序列数量
        返回: 
            actions: [B, G, seq_len] - 采样的动作
            log_probs: [B, G, seq_len] - 对应的对数概率
        """
        B = state.size(0)
        logits = self.forward(state) # [B, seq_len, vocab_size]
        
        # 将 Logits 扩展到 G 个样本: [B, G, seq_len, vocab_size]
        # 这样同一个 Prompt 就可以用相同的 Logits 独立采样 G 次
        logits = logits.unsqueeze(1).expand(B, G, self.seq_len, self.vocab_size)
        
        # 建立类别分布并采样
        dist = Categorical(logits=logits)
        actions = dist.sample() # 动作形状 [B, G, seq_len]
        log_probs = dist.log_prob(actions) # 概率形状 [B, G, seq_len]
        
        return actions, log_probs

    def get_log_probs(self, state, actions):
        """
        计算给定动作序列的对数概率 (用于计算 PPO Loss 中的 ratio)。
        state: [B, state_dim]
        actions: [B, G, seq_len]
        返回: [B, G, seq_len]
        """
        B, G, T = actions.size()
        logits = self.forward(state) # [B, T, V]
        # 同样需要把 Logits 扩展 G 份以匹配动作张量
        logits = logits.unsqueeze(1).expand(B, G, T, self.vocab_size) # [B, G, T, V]
        
        dist = Categorical(logits=logits)
        log_probs = dist.log_prob(actions) # [B, G, T]
        return log_probs

class GRPO:
    """
    GRPO (Group Relative Policy Optimization) 核心算法类
    由于省去了 Critic 网络，它可以直接基于一组采样的平均奖励进行策略优化。
    """
    def __init__(self, actor, ref_actor, lr=1e-3, clip_eps=0.2, beta=0.01):
        """
        actor: 需要被优化的策略网络 (\pi_	heta)
        ref_actor: 参考策略网络 (\pi_{ref})，通常是 SFT 模型，参数需要冻结
        lr: 学习率
        clip_eps: PPO 算法中对于 ratio 的裁剪比例 (e.g., 0.2)
        beta: KL 散度惩罚项系数
        """
        self.actor = actor
        self.ref_actor = ref_actor
        
        # 冻结参考模型的参数，保证 \pi_{ref} 不在训练中更新
        for param in self.ref_actor.parameters():
            param.requires_grad = False
            
        self.optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.clip_eps = clip_eps
        self.beta = beta
        
    def update(self, states, actions, rewards, old_log_probs):
        """
        执行一次 GRPO 参数更新
        states: [B, state_dim] - 提示/状态
        actions: [B, G, seq_len] - 采样的动作组
        rewards: [B, G] - 每个序列的标量奖励 (对于序列生成，通常给到序列粒度的分数)
        old_log_probs: [B, G, seq_len] - 采样时的旧对数概率 (\pi_{old})
        """
        B, G, T = actions.size()
        
        # -------------------------------------------------------------
        # 1. 计算组内相对优势 (Group Relative Advantage)
        # -------------------------------------------------------------
        # rewards 的形状是 [B, G]，我们需要在 Group 维度上 (dim=1) 计算均值和标准差
        mean_rewards = rewards.mean(dim=1, keepdim=True) # [B, 1]
        std_rewards = rewards.std(dim=1, keepdim=True) # [B, 1]
        
        # 为了避免全同奖励导致 std 极小甚至为 0，导致除以0引发 Nan
        std_rewards = torch.where(std_rewards < 1e-8, torch.ones_like(std_rewards), std_rewards)
        
        # 核心：相对优势 \hat{A}_i = (R_i - mean) / std
        # 这种方式能够自适应不同 Prompt 的难度，且完美移除了对 Critic Value 的依赖
        advantages = (rewards - mean_rewards) / std_rewards # [B, G]
        
        # 由于我们计算的是 Token-Level 的 Loss，需要把 Sequence-Level 的优势
        # 扩展到序列的每一个 Token 上。最终优势张量为 [B, G, seq_len]
        advantages = advantages.unsqueeze(-1).expand(B, G, T)
        
        # -------------------------------------------------------------
        # 2. 计算当前策略与参考策略的对数概率
        # -------------------------------------------------------------
        new_log_probs = self.actor.get_log_probs(states, actions) # [B, G, T]
        
        with torch.no_grad():
            ref_log_probs = self.ref_actor.get_log_probs(states, actions) # [B, G, T]
            
        # -------------------------------------------------------------
        # 3. 计算 KL 散度惩罚
        # -------------------------------------------------------------
        # 为了避免策略崩塌，我们需要限制新策略偏离参考策略的距离。
        # 采用 DeepSeekMath 论文中的无偏估计方法:
        # KL(\pi_	heta || \pi_{ref}) = \frac{\pi_{ref}}{\pi_	heta} - \log \frac{\pi_{ref}}{\pi_	heta} - 1
        # 在对数域上: log_ratio = \log \pi_{ref} - \log \pi_	heta
        # KL_div = exp(log_ratio) - log_ratio - 1
        log_ratio = ref_log_probs - new_log_probs
        kl_div = torch.exp(log_ratio) - log_ratio - 1.0 # 形状: [B, G, T]
        
        # -------------------------------------------------------------
        # 4. 计算 PPO 的 Surrogate Loss (代理目标损失)
        # -------------------------------------------------------------
        # ratio = \pi_	heta / \pi_{old}
        ratio = torch.exp(new_log_probs - old_log_probs) # [B, G, T]
        
        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * advantages
        
        # 策略损失 (Policy Loss): 由于我们通过 Optimizer.step() 是在最小化 Loss，
        # 因此我们对优势的期望取负号：-min(surr1, surr2)
        policy_loss = -torch.min(surr1, surr2) # [B, G, T]
        
        # 总损失 = 策略损失均值 + beta * KL散度均值
        # 对 B, G, T 的所有元素求均值
        loss = policy_loss.mean() + self.beta * kl_div.mean()
        
        # -------------------------------------------------------------
        # 5. 反向传播与优化
        # -------------------------------------------------------------
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        return loss.item(), policy_loss.mean().item(), kl_div.mean().item()
