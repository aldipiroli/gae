import gymnasium as gym
import numpy as np

from gae.engine.envirements.base_envirements import BaseEnvironment


class Swimmer(BaseEnvironment):
    def __init__(self, config, logger):
        super().__init__(config, logger)
        self.env = gym.make("Swimmer-v5")
        self.state_scale = config.state_scale

    def record_video(self, video_folder):
        env = gym.make(self.env.spec, render_mode="rgb_array", camera_name="track")
        self.env.close()
        self.env = gym.wrappers.RecordVideo(env, video_folder=str(video_folder), name_prefix="policy")

    def reset(self):
        state, _ = self.env.reset()
        return state * self.state_scale

    def step(self, action, only_terminated=False):
        action = np.tanh(action)
        reward = 0.0
        for _ in range(self.config.action_repeat):
            next_state, step_reward, terminated, truncated, _ = self.env.step(action)
            reward += step_reward
            if terminated or truncated:
                break
        done = terminated if only_terminated else terminated or truncated
        return next_state * self.state_scale, reward, done

    def close(self):
        self.env.close()
