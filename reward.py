import gymnasium as gym


class MyReward(gym.Wrapper):
    def __init__(self, env, mode):
        super().__init__(env)
        self.mode = mode
        self.was_calm = 0

    def calm(self, obs):
        # sideways speed, up/down speed, tilt
        return int(all(abs(obs[i]) < 0.1 for i in (2, 3, 4)))

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.was_calm = self.calm(obs)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        now = self.calm(obs)
        if self.mode == "time":
            reward -= 0.05
        elif self.mode == "hack":
            reward += now
        elif self.mode == "fix":
            reward += (now - self.was_calm) - 0.05
        self.was_calm = now
        return obs, reward, terminated, truncated, info
