import gymnasium as gym

env = gym.make("LunarLander-v3", render_mode="human")
env.reset()
for _ in range(600):
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    if terminated or truncated:
        env.reset()
env.close()
