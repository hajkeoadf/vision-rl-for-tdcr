import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import math
import os

# 导入 stable_baselines3 相关模块
from stable_baselines3 import TD3
from stable_baselines3.common.save_util import load_from_pkl

# 导入环境（用于创建临时模型以加载 buffer）
from SoftManipulatorEnv_reacher import SoftManipulatorEnv

# ===============================
# 分层 Critic 定义
# ===============================
class MultiHeadCritic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(state_dim + action_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU()
        )
        self.q_workspace = nn.Linear(128, 1)
        self.q_precision = nn.Linear(128, 1)
        self.q_exp = nn.Linear(128, 1)
        self.q_distance_penalty = nn.Linear(128, 1)  # 预测 reward -= distance * 1000

    def forward(self, state, action):
        x = torch.cat([state, action], dim=-1)
        features = self.shared(x)
        q_w = self.q_workspace(features)
        q_p = self.q_precision(features)
        q_e = self.q_exp(features)
        q_d = self.q_distance_penalty(features)  # 距离惩罚头
        q_total = q_w + q_p + q_e + q_d
        return q_total, q_w, q_p, q_e, q_d

# ===============================
# 从 Buffer 加载数据并计算分层 reward
# ===============================
def load_data_from_buffer(buffer_path, num_samples=None, batch_size=1000):
    """
    从 replay buffer 中加载数据并计算分层 reward
    
    Args:
        buffer_path: Replay buffer 文件路径
        num_samples: 采样的样本数量（如果为 None，使用全部）
        batch_size: 批量采样的大小
    
    Returns:
        states, actions, rewards_w, rewards_p, rewards_e, rewards_d
    """
    print(f"加载 buffer: {buffer_path}")
    
    # 创建临时环境用于加载 buffer
    temp_env = SoftManipulatorEnv(gui=False)
    temp_model = TD3("MlpPolicy", temp_env, buffer_size=1)
    temp_model._setup_model()
    
    # 加载 buffer
    buffer = load_from_pkl(buffer_path, verbose=1)
    buffer_size = buffer.size()
    print(f"Buffer 大小: {buffer_size} 条经验")
    
    if buffer_size == 0:
        raise ValueError("Buffer 为空！")
    
    # 确定采样数量
    sample_size = min(num_samples, buffer_size) if num_samples is not None else buffer_size
    print(f"采样 {sample_size} 条经验...")
    
    # 存储数据
    all_observations = []
    all_actions = []
    all_rewards_w = []
    all_rewards_p = []
    all_rewards_e = []
    all_rewards_d = []
    
    # 批量采样
    num_batches = (sample_size + batch_size - 1) // batch_size
    
    for i in range(num_batches):
        current_batch_size = min(batch_size, sample_size - i * batch_size)
        if current_batch_size <= 0:
            break
        
        # 采样
        replay_data = buffer.sample(current_batch_size, env=temp_model._vec_normalize_env)
        
        # 转换为 numpy
        observations = replay_data.observations
        actions = replay_data.actions
        next_observations = replay_data.next_observations
        
        if hasattr(observations, 'cpu'):
            observations = observations.detach().cpu().numpy()
            actions = actions.detach().cpu().numpy()
            next_observations = next_observations.detach().cpu().numpy()
        elif hasattr(observations, 'detach'):
            observations = observations.detach().numpy()
            actions = actions.detach().numpy()
            next_observations = next_observations.detach().numpy()
        elif hasattr(observations, 'numpy'):
            observations = observations.numpy()
            actions = actions.numpy()
            next_observations = next_observations.numpy()
        else:
            observations = np.array(observations)
            actions = np.array(actions)
            next_observations = np.array(next_observations)
        
        # 确保形状正确
        if len(observations.shape) == 1:
            observations = observations.reshape(1, -1)
            actions = actions.reshape(1, -1)
            next_observations = next_observations.reshape(1, -1)
        
        # 处理每个样本
        for j in range(current_batch_size):
            # 从观测中提取信息
            # 观测格式: [desired_pos(3), pos(3), error(1)]
            obs = observations[j]
            next_obs = next_observations[j]
            
            # 提取 desired_pos 和 pos
            desired_pos = obs[:3]  # 目标位置（来自观测）
            pos = next_obs[3:6]    # 执行动作后的位置（来自 next_observation）
            
            # 反归一化动作（从 [-1, 1] 到原始动作空间）
            action_norm = actions[j]
            action_raw = temp_model.policy.unscale_action(action_norm)
            
            # 计算距离
            distance = np.linalg.norm(pos - desired_pos)
            
            # 1. 工作空间约束 reward
            # 根据环境代码: if pos[2] > 0.23 or pos[2] < 0.21: reward -= 10.0
            if pos[2] > 0.23 or pos[2] < 0.21:
                r_w = -10.0
            else:
                r_w = 0.0
            
            # 2. 精度阶梯奖励
            # 根据环境代码:
            # if distance <= 0.000001: reward += 50.0
            # elif distance <= 0.000005: reward += 30.0
            # elif distance <= 0.00001: reward += 15.0
            # elif distance <= 0.00002: reward += 5.0
            if distance <= 0.0001:
                r_p = 50.0
            elif distance <= 0.0005:
                r_p = 30.0
            elif distance <= 0.001:
                r_p = 15.0
            elif distance <= 0.002:
                r_p = 5.0
            else:
                r_p = 0.0
            
            # 3. 指数奖励
            # 根据环境代码: reward += 10 * math.exp(-100 * (distance ** 2))
            r_e = 10 * math.exp(-100 * (distance ** 2))
            
            # 4. 距离惩罚（虽然环境代码中注释掉了，但保留此组件以便分析）
            # 这里我们不计算距离惩罚，因为环境中没有使用
            r_d = - distance * 1000
            
            # 存储数据
            # 状态使用 desired_pos（3维）或完整观测（7维）
            # 这里使用 desired_pos 作为状态，因为它是动作的目标
            all_observations.append(desired_pos)
            all_actions.append(action_norm)  # 使用归一化动作
            all_rewards_w.append(r_w)
            all_rewards_p.append(r_p)
            all_rewards_e.append(r_e)
            all_rewards_d.append(r_d)
        
        if (i + 1) % 10 == 0:
            print(f"  已处理 {min((i + 1) * batch_size, sample_size)}/{sample_size} 条...")
    
    # 转换为 numpy array
    states = np.array(all_observations)
    actions = np.array(all_actions)
    rewards_w = np.array(all_rewards_w)
    rewards_p = np.array(all_rewards_p)
    rewards_e = np.array(all_rewards_e)
    rewards_d = np.array(all_rewards_d)
    
    print(f"成功加载 {len(states)} 条经验")
    
    # 关闭临时环境
    temp_env.close()
    
    # 转为 torch tensor
    states = torch.tensor(states, dtype=torch.float32)
    actions = torch.tensor(actions, dtype=torch.float32)
    rewards_w = torch.tensor(rewards_w, dtype=torch.float32).unsqueeze(1)
    rewards_p = torch.tensor(rewards_p, dtype=torch.float32).unsqueeze(1)
    rewards_e = torch.tensor(rewards_e, dtype=torch.float32).unsqueeze(1)
    rewards_d = torch.tensor(rewards_d, dtype=torch.float32).unsqueeze(1)
    
    return states, actions, rewards_w, rewards_p, rewards_e, rewards_d


# ===============================
# 配置参数
# ===============================
BUFFER_PATH = "logs/critic_experiences.pkl"  # Buffer 文件路径
NUM_SAMPLES = None  # 如果为 None，使用全部数据；可以设置为特定数量，如 50000
STATE_DIM = 3  # 状态维度（使用 desired_pos）
ACTION_DIM = 6  # 动作维度
LEARNING_RATE = 1e-3
EPOCHS = 10000
BATCH_SIZE = 2048  # 训练时的 batch size（不是从 buffer 采样时的 batch size）
LOG_INTERVAL = 100  # 打印日志的间隔

# ===============================
# Critic 训练
# ===============================
def main():
    print("=" * 80)
    print("分层 Critic 训练（从 Buffer 加载数据）")
    print("=" * 80)
    
    # 1. 从 buffer 加载数据
    print(f"\n步骤 1: 从 buffer 加载数据...")
    print(f"  Buffer 路径: {BUFFER_PATH}")
    if NUM_SAMPLES is not None:
        print(f"  采样数量: {NUM_SAMPLES}")
    else:
        print(f"  使用全部数据")
    
    states, actions, rewards_w, rewards_p, rewards_e, rewards_d = load_data_from_buffer(
        buffer_path=BUFFER_PATH,
        num_samples=NUM_SAMPLES,
        batch_size=1000  # 从 buffer 采样时的 batch size
    )
    
    print(f"\n数据统计:")
    print(f"  状态维度: {states.shape}")
    print(f"  动作维度: {actions.shape}")
    print(f"  Workspace reward 范围: [{rewards_w.min().item():.2f}, {rewards_w.max().item():.2f}]")
    print(f"  Precision reward 范围: [{rewards_p.min().item():.2f}, {rewards_p.max().item():.2f}]")
    print(f"  Exponential reward 范围: [{rewards_e.min().item():.4f}, {rewards_e.max().item():.4f}]")
    
    # 2. 创建 Critic 网络
    print(f"\n步骤 2: 创建 Critic 网络...")
    print(f"  状态维度: {STATE_DIM}")
    print(f"  动作维度: {ACTION_DIM}")
    critic = MultiHeadCritic(STATE_DIM, ACTION_DIM)
    optimizer = optim.Adam(critic.parameters(), lr=LEARNING_RATE)
    print(f"  学习率: {LEARNING_RATE}")
    
    # 3. 训练循环
    print(f"\n步骤 3: 开始训练...")
    print(f"  总 epoch 数: {EPOCHS}")
    print(f"  训练 batch size: {BATCH_SIZE}")
    
    # 如果数据量小于 batch_size，使用全部数据作为一个 batch
    if len(states) < BATCH_SIZE:
        train_batch_size = len(states)
        print(f"  警告: 数据量 ({len(states)}) 小于 batch_size ({BATCH_SIZE})，使用全部数据")
    else:
        train_batch_size = BATCH_SIZE
    
    for epoch in range(EPOCHS):
        # 随机采样一个 batch
        indices = np.random.choice(len(states), size=train_batch_size, replace=False)
        batch_states = states[indices]
        batch_actions = actions[indices]
        batch_rewards_w = rewards_w[indices]
        batch_rewards_p = rewards_p[indices]
        batch_rewards_e = rewards_e[indices]
        batch_rewards_d = rewards_d[indices]
        
        # 前向传播
        q_total, q_w_pred, q_p_pred, q_e_pred, q_d_pred = critic(batch_states, batch_actions)
        
        # 计算损失
        loss_w = F.mse_loss(q_w_pred, batch_rewards_w)
        loss_p = F.mse_loss(q_p_pred, batch_rewards_p)
        loss_e = F.mse_loss(q_e_pred, batch_rewards_e)
        loss_d = F.mse_loss(q_d_pred, batch_rewards_d)
        loss = loss_w + loss_p + loss_e + loss_d
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # 打印日志
        if (epoch + 1) % LOG_INTERVAL == 0:
            print(f"Epoch {epoch+1}/{EPOCHS}, Total Loss: {loss.item():.6f}, "
                  f"Loss_w: {loss_w.item():.6f}, Loss_p: {loss_p.item():.6f}, "
                  f"Loss_e: {loss_e.item():.6f}, Loss_d: {loss_d.item():.6f}")
    
    # 4. 检查拟合效果
    print(f"\n步骤 4: 检查拟合效果...")
    critic.eval()
    with torch.no_grad():
        # 使用部分数据进行评估
        eval_size = min(1000, len(states))
        eval_indices = np.random.choice(len(states), size=eval_size, replace=False)
        eval_states = states[eval_indices]
        eval_actions = actions[eval_indices]
        eval_rewards_w = rewards_w[eval_indices]
        eval_rewards_p = rewards_p[eval_indices]
        eval_rewards_e = rewards_e[eval_indices]
        eval_rewards_d = rewards_d[eval_indices]
        
        _, q_w_pred, q_p_pred, q_e_pred, q_d_pred = critic(eval_states, eval_actions)
        
        # 计算 MSE
        mse_w = F.mse_loss(q_w_pred, eval_rewards_w).item()
        mse_p = F.mse_loss(q_p_pred, eval_rewards_p).item()
        mse_e = F.mse_loss(q_e_pred, eval_rewards_e).item()
        mse_d = F.mse_loss(q_d_pred, eval_rewards_d).item()
        
        print(f"\n评估结果 (使用 {eval_size} 个样本):")
        print(f"  Workspace reward MSE: {mse_w:.6f}")
        print(f"  Precision reward MSE: {mse_p:.6f}")
        print(f"  Exponential reward MSE: {mse_e:.6f}")
        print(f"  Distance penalty reward MSE: {mse_d:.6f}")
        
        # 显示前几个样本的对比
        print(f"\n前 5 个样本的真实值 vs 预测值:")
        print(f"  Workspace reward (True vs Pred):")
        for i in range(min(5, len(eval_states))):
            print(f"    {eval_rewards_w[i].item():.2f} vs {q_w_pred[i].item():.2f}")
        
        print(f"  Precision reward (True vs Pred):")
        for i in range(min(5, len(eval_states))):
            print(f"    {eval_rewards_p[i].item():.2f} vs {q_p_pred[i].item():.2f}")
        
        print(f"  Exponential reward (True vs Pred):")
        for i in range(min(5, len(eval_states))):
            print(f"    {eval_rewards_e[i].item():.4f} vs {q_e_pred[i].item():.4f}")
    
    print("\n" + "=" * 80)
    print("训练完成！")
    print("=" * 80)
    
    # 5. 保存模型（可选）
    save_path = "logs/hierarchical_critic.pth"
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save({
        'model_state_dict': critic.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'state_dim': STATE_DIM,
        'action_dim': ACTION_DIM,
    }, save_path)
    print(f"\n模型已保存到: {save_path}")


if __name__ == "__main__":
    main()
