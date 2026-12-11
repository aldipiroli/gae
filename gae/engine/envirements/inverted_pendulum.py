import gymnasium as gym
import numpy as np

from gae.engine.envirements.base_envirements import BaseEnvironment


class InvertedPendulum(BaseEnvironment):
    def __init__(self, config, logger):
        super().__init__(config, logger)
        self.config = config
        self.logger = logger
        self.env = gym.make("InvertedPendulum-v5", reset_noise_scale=0.1)

    def record_video(self, video_folder):
        env = gym.make(self.env.spec, render_mode="rgb_array")
        self.env.close()
        self.env = gym.wrappers.RecordVideo(env, video_folder=str(video_folder), name_prefix="policy")

    def reset(self):
        state, _ = self.env.reset()
        return state

    def step(self, action, only_terminated=False):
        action = np.tanh(action)
        next_state, reward, terminated, truncated, info = self.env.step(action)
        done = terminated if only_terminated else terminated or truncated
        return next_state, reward, done

    def close(self):
        self.env.close()
