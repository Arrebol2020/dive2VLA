"""
PPO (Proximal Policy Optimization) 在连续动作空间 Pendulum 上的实现。

PPO 目标函数:
    L = E[min(ratio · A, clip(ratio, 1-ε, 1+ε) · A)]
    其中 ratio = π_new(a|s) / π_old(a|s)

运行: python 02-rl-basics/code/ppo.py
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt


class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=64):
        super().__init__()
        self.actor_mean = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, action_dim),
        )
        self.actor_log_std = nn.Parameter(torch.zeros(action_dim))

        self.critic = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, state):
        mean = self.actor_mean(state)
        std = self.actor_log_std.exp()
        value = self.critic(state)
        return mean, std, value

    def select_action(self, state):
        state = torch.FloatTensor(state).unsqueeze(0)
        mean, std, value = self.forward(state)
        dist = Normal(mean, std)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(-1)
        return (
            action.squeeze(0).detach().numpy(),
            log_prob.item(),
            value.item(),
        )


class PPOBuffer:
    def __init__(self):
        self.states = []
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.values = []
        self.dones = []

    def store(self, state, action, log_prob, reward, value, done):
        self.states.append(state)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.values.append(value)
        self.dones.append(done)

    def compute_gae(self, last_value, gamma=0.99, lam=0.95):
        values = self.values + [last_value]
        advantages = []
        gae = 0
        for t in reversed(range(len(self.rewards))):
            delta = (
                self.rewards[t]
                + gamma * values[t + 1] * (1 - self.dones[t])
                - values[t]
            )
            gae = delta + gamma * lam * (1 - self.dones[t]) * gae
            advantages.insert(0, gae)

        returns = [adv + val for adv, val in zip(advantages, self.values)]
        return (
            torch.FloatTensor(np.array(self.states)),
            torch.FloatTensor(np.array(self.actions)),
            torch.FloatTensor(self.log_probs),
            torch.FloatTensor(returns),
            torch.FloatTensor(advantages),
        )

    def clear(self):
        self.__init__()


def ppo_update(
    model, optimizer, states, actions, old_log_probs, returns, advantages,
    clip_eps=0.2, value_coef=0.5, entropy_coef=0.01, n_epochs=10, batch_size=64,
):
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    dataset_size = states.shape[0]

    for _ in range(n_epochs):
        indices = np.random.permutation(dataset_size)
        for start in range(0, dataset_size, batch_size):
            idx = indices[start:start + batch_size]
            b_states = states[idx]
            b_actions = actions[idx]
            b_old_log_probs = old_log_probs[idx]
            b_returns = returns[idx]
            b_advantages = advantages[idx]

            mean, std, values = model(b_states)
            dist = Normal(mean, std)
            new_log_probs = dist.log_prob(b_actions).sum(-1)
            entropy = dist.entropy().sum(-1).mean()

            ratio = (new_log_probs - b_old_log_probs).exp()
            surr1 = ratio * b_advantages
            surr2 = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * b_advantages
            policy_loss = -torch.min(surr1, surr2).mean()
            value_loss = (values.squeeze() - b_returns).pow(2).mean()

            loss = policy_loss + value_coef * value_loss - entropy_coef * entropy

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()


def train(
    env_name="Pendulum-v1",
    num_iterations=200,
    steps_per_iter=2048,
    lr=3e-4,
    gamma=0.99,
):
    env = gym.make(env_name)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]

    model = ActorCritic(state_dim, action_dim)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    buffer = PPOBuffer()

    all_rewards = []
    state, _ = env.reset()
    episode_reward = 0

    for iteration in range(num_iterations):
        for _ in range(steps_per_iter):
            action, log_prob, value = model.select_action(state)
            clipped_action = np.clip(action, env.action_space.low, env.action_space.high)
            next_state, reward, terminated, truncated, _ = env.step(clipped_action)
            done = terminated or truncated

            buffer.store(state, action, log_prob, reward, value, done)
            episode_reward += reward
            state = next_state

            if done:
                all_rewards.append(episode_reward)
                episode_reward = 0
                state, _ = env.reset()

        # 计算 GAE 并更新
        with torch.no_grad():
            _, _, last_value = model.forward(
                torch.FloatTensor(state).unsqueeze(0)
            )
            last_value = last_value.item()

        states, actions, log_probs, returns, advantages = buffer.compute_gae(
            last_value, gamma
        )
        ppo_update(model, optimizer, states, actions, log_probs, returns, advantages)
        buffer.clear()

        if (iteration + 1) % 10 == 0 and all_rewards:
            recent = all_rewards[-10:] if len(all_rewards) >= 10 else all_rewards
            print(
                f"Iter {iteration + 1:3d} | "
                f"Episodes: {len(all_rewards)} | "
                f"Avg Reward: {np.mean(recent):.1f}"
            )

    env.close()
    return model, all_rewards


def plot_rewards(rewards, window=10):
    if len(rewards) < window:
        return
    avg_rewards = [
        np.mean(rewards[max(0, i - window):i + 1])
        for i in range(len(rewards))
    ]
    plt.figure(figsize=(10, 5))
    plt.plot(rewards, alpha=0.3, label="Episode Reward")
    plt.plot(avg_rewards, label=f"{window}-episode Average")
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.title("PPO on Pendulum")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("02-rl-basics/ppo_curve.png", dpi=150)
    plt.show()
    print("学习曲线已保存到 02-rl-basics/ppo_curve.png")


if __name__ == "__main__":
    print("🎮 PPO on Pendulum (连续动作空间)\n")
    model, rewards = train()
    plot_rewards(rewards)
