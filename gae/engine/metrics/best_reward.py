from torchmetrics import MaxMetric, MeanMetric, MinMetric

from gae.engine.metrics.base_metrics import BaseMetrics


class BestReward(BaseMetrics):
    def __init__(self, config, logger):
        super().__init__(config, logger)
        self.avg_reward = MeanMetric()
        self.max_reward = MaxMetric()
        self.min_reward = MinMetric()
        self.set_main_metric_name(name="avg_reward")

    def update(self, episode_rewards):
        episode_rewards = episode_rewards.detach().cpu()
        self.avg_reward.update(episode_rewards)
        self.max_reward.update(episode_rewards)
        self.min_reward.update(episode_rewards)

    def compute(self):
        return {
            "avg_reward": self.avg_reward.compute().item(),
            "max_reward": self.max_reward.compute().item(),
            "min_reward": self.min_reward.compute().item(),
        }

    def reset(self):
        self.avg_reward.reset()
        self.max_reward.reset()
        self.min_reward.reset()
