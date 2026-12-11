import gymnasium as gym
import numpy as np
from gymnasium.wrappers import TimeLimit

from gae.engine.envirements.base_envirements import BaseEnvironment


class HalfCheetah(BaseEnvironment):
    def __init__(self, config, logger):
        super().__init__(config, logger)
        self.config = config
        self.logger = logger
        self.env = gym.make("HalfCheetah-v5", reset_noise_scale=0.1)
        self.env = TimeLimit(self.env, max_episode_steps=self.config.episode_steps)

    def record_video(self, video_folder):
        env = gym.make(self.env.spec, render_mode="rgb_array", camera_name="track")
        self.env.close()
        self.env = gym.wrappers.RecordVideo(env, video_folder=str(video_folder), name_prefix="policy")

    def reset(self):
        state, _ = self.env.reset()
        return state

    def step(self, action, only_terminated=False):
        bounds = self.env.action_space
        action = np.clip(action, bounds.low, bounds.high)
        next_state, reward, terminated, truncated, info = self.env.step(action)
        done = terminated if only_terminated else terminated or truncated
        return next_state, reward, done

    def close(self):
        self.env.close()
