"""
REINFORCE 算法在 CartPole 上的实现。

策略梯度: ∇J ≈ E[Σ ∇log π(a_t|s_t) · G_t]

运行: python 02-rl-basics/code/reinforce.py
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Categorical
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt


class PolicyNetwork(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x):
        return F.softmax(self.net(x), dim=-1)

    def select_action(self, state):
        state = torch.FloatTensor(state).unsqueeze(0)
        probs = self.forward(state)
        dist = Categorical(probs)
        action = dist.sample()
        return action.item(), dist.log_prob(action)


def compute_returns(rewards, gamma=0.99):
    """计算折扣回报 G_t = Σ γ^k r_{t+k}"""
    returns = []
    G = 0
    for r in reversed(rewards):
        G = r + gamma * G
        returns.insert(0, G)
    returns = torch.tensor(returns)
    # 标准化减少方差
    if len(returns) > 1:
        returns = (returns - returns.mean()) / (returns.std() + 1e-8)
    return returns


def train(num_episodes=1000, lr=1e-3, gamma=0.99):
    env = gym.make("CartPole-v1")
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    policy = PolicyNetwork(state_dim, action_dim)
    optimizer = optim.Adam(policy.parameters(), lr=lr)

    episode_rewards = []

    for episode in range(num_episodes):
        state, _ = env.reset()
        log_probs = []
        rewards = []

        done = False
        while not done:
            action, log_prob = policy.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            log_probs.append(log_prob)
            rewards.append(reward)
            state = next_state

        episode_rewards.append(sum(rewards))

        # REINFORCE 更新
        returns = compute_returns(rewards, gamma)
        loss = 0
        for log_prob, G in zip(log_probs, returns):
            loss -= log_prob * G

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if (episode + 1) % 50 == 0:
            avg = np.mean(episode_rewards[-50:])
            print(f"Episode {episode + 1:4d} | Avg Reward (50): {avg:.1f}")

            if avg >= 475:
                print(f"\n🎉 在 {episode + 1} 个 episode 后解决了 CartPole！")
                break

    env.close()
    return policy, episode_rewards


def plot_rewards(rewards, window=50):
    avg_rewards = [
        np.mean(rewards[max(0, i - window):i + 1])
        for i in range(len(rewards))
    ]
    plt.figure(figsize=(10, 5))
    plt.plot(rewards, alpha=0.3, label="Episode Reward")
    plt.plot(avg_rewards, label=f"{window}-episode Average")
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.title("REINFORCE on CartPole")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("02-rl-basics/reinforce_curve.png", dpi=150)
    plt.show()
    print("学习曲线已保存到 02-rl-basics/reinforce_curve.png")


if __name__ == "__main__":
    print("🎮 REINFORCE on CartPole\n")
    policy, rewards = train()
    plot_rewards(rewards)
