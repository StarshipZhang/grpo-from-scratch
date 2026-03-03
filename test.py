import torch
import copy
from grpo import DummyActor, GRPO

def get_reward(states, actions, vocab_size):
    """
    一个简单的虚拟奖励函数：
    我们假设目标动作（正确答案）由状态 (Prompt) 向量中最大值所在的索引决定。
    即：目标 Token = state.argmax() % vocab_size
    
    奖励 = 序列中猜中目标 Token 的数量。
    例如：如果目标是2，序列是 [2, 1, 2, 0]，那么该序列得到 2 分。
    
    参数:
        states: [B, state_dim]
        actions: [B, G, seq_len]
    返回: 
        rewards: [B, G] - 返回给 GRPO 使用的序列粒度评分
    """
    B, G, T = actions.size()
    
    # 找到对于每一个 Batch 的目标动作 [B]
    target = states.argmax(dim=-1) % vocab_size
    
    # 将目标的维度扩展为 [B, G, seq_len] 以便与动作张量做布尔对比
    target = target.view(B, 1, 1).expand(B, G, T)
    
    # 统计猜中的数量 (正确则为1，错误为0)
    matches = (actions == target).float()
    
    # 将整个序列的得分相加得到该序列的总分 (Sequence-Level Reward)
    rewards = matches.sum(dim=-1) # [B, G]
    
    return rewards

def main():
    # -----------------------------
    # 1. 超参数配置
    # -----------------------------
    B = 16          # Batch Size (Prompt的批量大小)
    G = 8           # Group Size (每个Prompt采样的回复组大小，即 GRPO 中的组大小)
    state_dim = 10  # 状态(Prompt)的特征维度
    vocab_size = 5  # 词表大小 (也就是可选择的动作数目)
    seq_len = 4     # 序列长度
    epochs = 200    # 训练轮数
    
    # 固定随机数种子，便于复现结果
    torch.manual_seed(42)
    
    # -----------------------------
    # 2. 网络初始化
    # -----------------------------
    # 初始化策略网络 (待训练)
    actor = DummyActor(state_dim, vocab_size, seq_len, hidden_dim=32)
    
    # 初始化参考网络 (完全复制策略网络初始参数，并在训练过程中保持冻结)
    ref_actor = copy.deepcopy(actor)
    
    # 实例化 GRPO 算法
    grpo = GRPO(actor, ref_actor, lr=0.01, clip_eps=0.2, beta=0.01)
    
    print("🚀 开始训练 GRPO 算法...")
    print(f"Batch Size: {B}, Group Size: {G}, 序列长度: {seq_len}, 词表大小: {vocab_size}")
    print(f"提示: 每个序列的理论最高得分为 {seq_len}.0\\n")
    
    # 固定生成一批状态 (Prompts) 用于训练
    # 这相当于给定了 16 道题目，让网络去死记硬背找出答案。
    states = torch.randn(B, state_dim)
    
    # -----------------------------
    # 3. 强化学习训练 Loop
    # -----------------------------
    for epoch in range(epochs):
        # (1) 使用当前策略网络生成 G 个不同的回复，同时记录此时的概率 (old_log_probs)
        with torch.no_grad():
            actions, old_log_probs = actor.generate(states, G)
            
        # (2) 将生成的序列送到环境中评估，计算组内奖励得分
        rewards = get_reward(states, actions, vocab_size)
        mean_reward = rewards.mean().item()
        
        # (3) 使用 GRPO 算法更新策略
        loss, policy_loss, kl_div = grpo.update(states, actions, rewards, old_log_probs)
        
        # 定期打印进度：期望看到 Reward 逐步上升，趋近于理论满分 (seq_len)
        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch+1:03d}/{epochs}] | 总 Loss: {loss: 7.4f} | 策略 Loss: {policy_loss: 7.4f} | KL 散度: {kl_div: 6.4f} | 平均 Reward: {mean_reward: 6.4f}")

    print("\\n✅ 训练结束！")
    
    # -----------------------------
    # 4. 最终策略测试
    # -----------------------------
    print("进行最终测试，每个 Prompt 只采样 1 次 (贪心效果):")
    with torch.no_grad():
        actions, _ = actor.generate(states, 1)
        final_rewards = get_reward(states, actions, vocab_size)
        print(f"🎯 最终平均奖励: {final_rewards.mean().item():.4f} / {seq_len}.0")

if __name__ == "__main__":
    main()
