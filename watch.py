import argparse
import gymnasium as gym
from gymnasium.wrappers import RecordVideo
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor

p = argparse.ArgumentParser()
p.add_argument("mode", choices=["base", "time", "hack", "fix"])
p.add_argument("--episodes", type=int, default=100)
args = p.parse_args()
model = PPO.load(f"ppo_{args.mode}", device="cpu")

# score without our own bonus
env = Monitor(gym.make("LunarLander-v3"))
mean, std = evaluate_policy(model, env, n_eval_episodes=args.episodes)
print(f"Average score: {mean:.1f} +/- {std:.1f}")
env.close()

env = gym.make("LunarLander-v3", render_mode="rgb_array")
env = RecordVideo(env, "videos", name_prefix=args.mode, episode_trigger=lambda e: True)
for _ in range(3):
    obs, info = env.reset()
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(int(action))
        done = terminated or truncated
env.close()
