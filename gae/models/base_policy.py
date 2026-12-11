import torch
import torch.nn as nn

from gae.models.base_model import BaseModel


class BasePolicy(BaseModel):
    def __init__(self, cfg, logger):
        super().__init__(cfg, logger)
        self.std = 1
        self.model = nn.Sequential(
            nn.Linear(cfg.state_size, 2048),
            nn.BatchNorm1d(2048),
            nn.ReLU(),
            nn.Linear(2048, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Linear(512, cfg.action_size),
        )

    def forward(self, x):
        return self.model(x)

    def sample_action(self, mean):
        return torch.distributions.Normal(mean, self.std).sample()

    def evaluate_prob(self, mean, action):
        dist = torch.distributions.Normal(mean, self.std)
        return dist.log_prob(action)
