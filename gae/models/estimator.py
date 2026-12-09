import torch.nn as nn

from gae.models.base_model import BaseModel


class Estimator(BaseModel):
    def __init__(self, cfg, logger):
        super().__init__(cfg, logger)
        self.model = nn.Sequential(
            nn.Linear(cfg.state_size, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
        )

    def forward(self, x):
        b = x.shape[0]
        reward = self.model(x)
        reward = reward.reshape(b, 1)
        return reward
