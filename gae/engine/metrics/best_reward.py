from torchmetrics import MaxMetric

from gae.engine.metrics.base_metrics import BaseMetrics


class BestReward(BaseMetrics):
    def __init__(self, config, logger):
        super().__init__(config, logger)
        self.best_reward = MaxMetric()
        self.set_main_metric_name(name="best_reward")

    def update(self, episode_rewards):
        self.best_reward.update(episode_rewards.detach().cpu())

    def compute(self):
        return {"best_reward": self.best_reward.compute().item()}

    def reset(self):
        self.best_reward.reset()
