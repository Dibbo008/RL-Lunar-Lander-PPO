import argparse
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from reward import MyReward

p = argparse.ArgumentParser()
p.add_argument("mode", choices=["base", "time", "hack", "fix"])
p.add_argument("--steps", type=int, default=1_000_000)
args = p.parse_args()

env = make_vec_env("LunarLander-v3", n_envs=16,
                   wrapper_class=MyReward,
                   wrapper_kwargs={"mode": args.mode})
model = PPO("MlpPolicy", env, verbose=1, device="cpu",
            n_steps=1024, batch_size=64, n_epochs=4,
            gamma=0.999, gae_lambda=0.98, ent_coef=0.01)
model.learn(total_timesteps=args.steps)
model.save(f"ppo_{args.mode}")