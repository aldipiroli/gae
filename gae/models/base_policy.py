import torch
import torch.nn as nn

from gae.models.base_model import BaseModel


class BasePolicy(BaseModel):
    def __init__(self, cfg, logger):
        super().__init__(cfg, logger)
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
            nn.Linear(512, 2 * cfg.action_size),
        )

    def forward(self, x):
        output = self.model(x)
        mean = output[..., : self.cfg.action_size]
        std = output[..., self.cfg.action_size :].sigmoid()
        std = self.cfg.std_min + (self.cfg.std_max - self.cfg.std_min) * std
        return mean, std

    def sample_action(self, output):
        mean, std = output
        return torch.distributions.Normal(mean, std).sample()

    def evaluate_prob(self, output, action):
        mean, std = output
        dist = torch.distributions.Normal(mean, std)
        return dist.log_prob(action)
