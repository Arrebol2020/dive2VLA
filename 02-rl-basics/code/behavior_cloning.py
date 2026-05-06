"""
Behavior Cloning 入门 — 从专家策略中学习。

核心思想: 将 RL 问题转化为监督学习
    L = E[(π(s) - a_expert)^2]

运行: python 02-rl-basics/code/behavior_cloning.py
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt


class ExpertPolicy:
    """CartPole 的简单专家策略（基于角度和角速度的手工规则）"""

    def act(self, obs):
        # obs: [cart_pos, cart_vel, pole_angle, pole_angular_vel]
        angle = obs[2]
        angular_vel = obs[3]
        return 1 if angle + 0.25 * angular_vel > 0 else 0


class ExpertDataset(Dataset):
    def __init__(self, states, actions):
        self.states = torch.FloatTensor(states)
        self.actions = torch.LongTensor(actions)

    def __len__(self):
        return len(self.states)

    def __getitem__(self, idx):
        return self.states[idx], self.actions[idx]


class BCPolicy(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x):
        return self.net(x)

    def act(self, state):
        with torch.no_grad():
            state = torch.FloatTensor(state).unsqueeze(0)
            logits = self.forward(state)
            return logits.argmax(dim=-1).item()


def collect_expert_data(expert, env_name="CartPole-v1", n_episodes=100):
    """收集专家演示数据"""
    env = gym.make(env_name)
    all_states, all_actions = [], []
    total_reward = 0

    for _ in range(n_episodes):
        state, _ = env.reset()
        done = False
        ep_reward = 0
        while not done:
            action = expert.act(state)
            all_states.append(state)
            all_actions.append(action)
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            ep_reward += reward
        total_reward += ep_reward

    env.close()
    avg = total_reward / n_episodes
    print(f"专家平均回报: {avg:.1f} ({n_episodes} episodes, {len(all_states)} 步)")
    return np.array(all_states), np.array(all_actions)


def train_bc(states, actions, epochs=50, lr=1e-3, batch_size=64):
    """训练 Behavior Cloning 策略"""
    dataset = ExpertDataset(states, actions)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    state_dim = states.shape[1]
    action_dim = len(np.unique(actions))

    policy = BCPolicy(state_dim, action_dim)
    optimizer = optim.Adam(policy.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    losses = []
    for epoch in range(epochs):
        epoch_loss = 0
        for batch_states, batch_actions in dataloader:
            logits = policy(batch_states)
            loss = criterion(logits, batch_actions)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(dataloader)
        losses.append(avg_loss)
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch + 1:3d} | Loss: {avg_loss:.4f}")

    return policy, losses


def evaluate(policy, env_name="CartPole-v1", n_episodes=100):
    """评估策略"""
    env = gym.make(env_name)
    rewards = []
    for _ in range(n_episodes):
        state, _ = env.reset()
        done = False
        total_reward = 0
        while not done:
            action = policy.act(state) if hasattr(policy, "act") else policy.act(state)
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total_reward += reward
        rewards.append(total_reward)
    env.close()
    return np.mean(rewards), np.std(rewards)


def experiment_data_amount(expert, data_sizes=(10, 50, 100, 500)):
    """实验：数据量对 BC 性能的影响"""
    results = {}
    for n in data_sizes:
        states, actions = collect_expert_data(expert, n_episodes=n)
        policy, _ = train_bc(states, actions, epochs=50)
        mean_r, std_r = evaluate(policy)
        results[n] = (mean_r, std_r)
        print(f"  {n:4d} episodes → Reward: {mean_r:.1f} ± {std_r:.1f}")
    return results


if __name__ == "__main__":
    print("📚 Behavior Cloning on CartPole\n")

    expert = ExpertPolicy()
    expert_mean, expert_std = evaluate(expert)
    print(f"专家性能: {expert_mean:.1f} ± {expert_std:.1f}\n")

    print("收集专家数据...")
    states, actions = collect_expert_data(expert, n_episodes=100)

    print("\n训练 BC 策略...")
    bc_policy, losses = train_bc(states, actions)

    bc_mean, bc_std = evaluate(bc_policy)
    print(f"\nBC 策略性能: {bc_mean:.1f} ± {bc_std:.1f}")
    print(f"专家性能:     {expert_mean:.1f} ± {expert_std:.1f}")
    print(f"性能比:       {bc_mean / expert_mean:.1%}")

    print("\n--- 数据量实验 ---")
    experiment_data_amount(expert)

    plt.figure(figsize=(10, 5))
    plt.plot(losses)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Behavior Cloning Training Loss")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("02-rl-basics/bc_loss.png", dpi=150)
    plt.show()
