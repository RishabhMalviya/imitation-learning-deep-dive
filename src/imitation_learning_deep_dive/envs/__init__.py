from abc import ABC


class BaseEnv(ABC):
    def __init__(self, name, env, oracle):
        self.name = name
        self.env = env
        self.oracle = oracle

    def reset(self, seed):
        obs, _ = self.env.reset(seed=seed)

        return obs

    def step(self, action):
        next_obs, reward, terminated, truncated, info = self.env.step(action)

        return next_obs, reward, terminated, truncated, info

    def close(self):
        self.env.close()

    def render(self):
        return self.env.render()
