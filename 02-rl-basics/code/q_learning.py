"""
Q-Learning 在 FrozenLake 环境中的实现。

Q-Learning 更新规则:
    Q(s, a) ← Q(s, a) + α [r + γ max_a' Q(s', a') - Q(s, a)]

运行: python 02-rl-basics/code/q_learning.py
"""

import numpy as np
import gymnasium as gym
import matplotlib.pyplot as plt
from collections import defaultdict


def q_learning(
    env_name: str = "FrozenLake-v1",
    num_episodes: int = 10000,
    lr: float = 0.1,
    gamma: float = 0.99,
    epsilon_start: float = 1.0,
    epsilon_end: float = 0.01,
    epsilon_decay: float = 0.9995,
):
    env = gym.make(env_name, is_slippery=True)
    n_states = env.observation_space.n
    n_actions = env.action_space.n
    Q = np.zeros((n_states, n_actions))

    epsilon = epsilon_start
    episode_rewards = []

    for episode in range(num_episodes):
        state, _ = env.reset()
        total_reward = 0
        done = False

        while not done:
            if np.random.random() < epsilon:
                action = env.action_space.sample()
            else:
                action = np.argmax(Q[state])

            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            # Q-Learning 更新
            best_next = np.max(Q[next_state]) if not terminated else 0
            td_target = reward + gamma * best_next
            Q[state, action] += lr * (td_target - Q[state, action])

            state = next_state
            total_reward += reward

        epsilon = max(epsilon_end, epsilon * epsilon_decay)
        episode_rewards.append(total_reward)

        if (episode + 1) % 1000 == 0:
            avg = np.mean(episode_rewards[-100:])
            print(f"Episode {episode + 1:5d} | Avg Reward (100): {avg:.3f} | ε: {epsilon:.4f}")

    env.close()
    return Q, episode_rewards


def evaluate(Q, env_name="FrozenLake-v1", num_episodes=100):
    env = gym.make(env_name, is_slippery=True)
    successes = 0

    for _ in range(num_episodes):
        state, _ = env.reset()
        done = False
        while not done:
            action = np.argmax(Q[state])
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            if terminated and reward > 0:
                successes += 1

    env.close()
    return successes / num_episodes


def plot_learning_curve(rewards, window=100):
    avg_rewards = [
        np.mean(rewards[max(0, i - window):i + 1])
        for i in range(len(rewards))
    ]
    plt.figure(figsize=(10, 5))
    plt.plot(avg_rewards)
    plt.xlabel("Episode")
    plt.ylabel(f"Average Reward ({window}-episode window)")
    plt.title("Q-Learning on FrozenLake")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("02-rl-basics/q_learning_curve.png", dpi=150)
    plt.show()
    print("学习曲线已保存到 02-rl-basics/q_learning_curve.png")


if __name__ == "__main__":
    print("🎮 Q-Learning on FrozenLake\n")

    Q, rewards = q_learning()

    success_rate = evaluate(Q)
    print(f"\n评估成功率: {success_rate:.1%}")

    print("\n学到的策略 (4×4 网格):")
    action_names = ["←", "↓", "→", "↑"]
    policy = np.argmax(Q, axis=1).reshape(4, 4)
    for row in policy:
        print("  ".join(action_names[a] for a in row))

    plot_learning_curve(rewards)
