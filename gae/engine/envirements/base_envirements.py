import torch.nn as nn


class BaseEnvironment(nn.Module):
    def __init__(self, config, logger):
        super().__init__()
        self.config = config
        self.logger = logger
