"""
用 PPO 训练 MuJoCo Ant 四足运动。

这是一个经典的具身智能实验——让四足机器人学会行走。
Ant 环境: 8维动作空间 (关节力矩), 27维观测空间

运行: python 03-simulation/code/train_ant.py
      python 03-simulation/code/train_ant.py --env HalfCheetah-v5  # 换环境
"""

import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
from collections import deque


class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, action_dim),
        )
        self.log_std = nn.Parameter(torch.zeros(action_dim))

        self.critic = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.zeros_(m.bias)

    def forward(self, state):
        mean = self.actor(state)
        std = self.log_std.exp().expand_as(mean)
        value = self.critic(state)
        return mean, std, value

    def get_action(self, state):
        state_t = torch.FloatTensor(state).unsqueeze(0)
        mean, std, value = self.forward(state_t)
        dist = Normal(mean, std)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(-1)
        return (
            action.squeeze(0).numpy(),
            log_prob.item(),
            value.squeeze().item(),
        )


class RolloutBuffer:
    def __init__(self):
        self.clear()

    def clear(self):
        self.states = []
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.values = []
        self.dones = []

    def add(self, state, action, log_prob, reward, value, done):
        self.states.append(state)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.values.append(value)
        self.dones.append(done)

    def compute_returns_and_advantages(self, last_value, gamma=0.99, lam=0.95):
        values = self.values + [last_value]
        advantages = np.zeros(len(self.rewards))
        gae = 0
        for t in reversed(range(len(self.rewards))):
            delta = (
                self.rewards[t]
                + gamma * values[t + 1] * (1 - self.dones[t])
                - values[t]
            )
            gae = delta + gamma * lam * (1 - self.dones[t]) * gae
            advantages[t] = gae

        returns = advantages + np.array(self.values)
        return (
            torch.FloatTensor(np.array(self.states)),
            torch.FloatTensor(np.array(self.actions)),
            torch.FloatTensor(self.log_probs),
            torch.FloatTensor(returns),
            torch.FloatTensor(advantages),
        )


def ppo_train(
    env_name="Ant-v5",
    total_timesteps=1_000_000,
    steps_per_rollout=2048,
    n_epochs=10,
    batch_size=64,
    lr=3e-4,
    gamma=0.99,
    clip_eps=0.2,
):
    env = gym.make(env_name)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]

    print(f"环境: {env_name}")
    print(f"状态维度: {state_dim}, 动作维度: {action_dim}")
    print(f"总步数: {total_timesteps:,}\n")

    model = ActorCritic(state_dim, action_dim)
    optimizer = optim.Adam(model.parameters(), lr=lr, eps=1e-5)
    buffer = RolloutBuffer()

    state, _ = env.reset()
    episode_rewards = deque(maxlen=100)
    current_episode_reward = 0
    total_steps = 0
    iteration = 0

    while total_steps < total_timesteps:
        buffer.clear()

        for _ in range(steps_per_rollout):
            action, log_prob, value = model.get_action(state)
            clipped_action = np.clip(action, env.action_space.low, env.action_space.high)
            next_state, reward, terminated, truncated, _ = env.step(clipped_action)
            done = terminated or truncated

            buffer.add(state, action, log_prob, reward, value, float(done))
            current_episode_reward += reward
            state = next_state
            total_steps += 1

            if done:
                episode_rewards.append(current_episode_reward)
                current_episode_reward = 0
                state, _ = env.reset()

        # 计算 GAE
        with torch.no_grad():
            _, _, last_value = model.forward(
                torch.FloatTensor(state).unsqueeze(0)
            )
            last_value = last_value.item()

        states, actions, old_log_probs, returns, advantages = (
            buffer.compute_returns_and_advantages(last_value, gamma)
        )
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # PPO 更新
        for _ in range(n_epochs):
            indices = np.random.permutation(len(states))
            for start in range(0, len(states), batch_size):
                idx = indices[start:start + batch_size]
                b_s = states[idx]
                b_a = actions[idx]
                b_olp = old_log_probs[idx]
                b_ret = returns[idx]
                b_adv = advantages[idx]

                mean, std, values = model(b_s)
                dist = Normal(mean, std)
                new_log_probs = dist.log_prob(b_a).sum(-1)
                entropy = dist.entropy().sum(-1).mean()

                ratio = (new_log_probs - b_olp).exp()
                surr1 = ratio * b_adv
                surr2 = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * b_adv

                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = (values.squeeze() - b_ret).pow(2).mean()
                loss = policy_loss + 0.5 * value_loss - 0.01 * entropy

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()

        iteration += 1
        if episode_rewards:
            avg_reward = np.mean(episode_rewards)
            print(
                f"Iter {iteration:3d} | "
                f"Steps: {total_steps:>8,} | "
                f"Avg Reward: {avg_reward:>8.1f} | "
                f"Episodes: {len(episode_rewards)}"
            )

    env.close()
    return model, list(episode_rewards)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", default="Ant-v5", help="Gymnasium 环境名")
    parser.add_argument("--steps", type=int, default=500_000, help="总训练步数")
    args = parser.parse_args()

    print(f"🐜 PPO Training: {args.env}\n")
    model, rewards = ppo_train(env_name=args.env, total_timesteps=args.steps)

    if rewards:
        plt.figure(figsize=(10, 5))
        plt.plot(rewards)
        plt.xlabel("Episode")
        plt.ylabel("Reward")
        plt.title(f"PPO on {args.env}")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        save_path = f"03-simulation/{args.env.lower()}_training.png"
        plt.savefig(save_path, dpi=150)
        print(f"\n训练曲线已保存到 {save_path}")
