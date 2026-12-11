import math
import time

import torch
from hydra.utils import get_class

from gae.utils import ml as ml_utils
from gae.utils.ckpt_handler import CheckpointManager
from gae.utils.exp_logger import ExperimentLogger


class TrainerBase:
    def __init__(self, cfg, logger):
        self.cfg = cfg
        self.logger = logger
        self.exp_logger = self.set_exp_logger()

        self.device = ml_utils.get_device()
        self.logger.info(f"Using device: {self.device}")
        self.ckpt_manager = CheckpointManager(cfg, logger)
        self.set_variables()
        self.set_mixed_precision()

    def initialize(self):
        # environment
        env = get_class(self.cfg.environments._target_)(self.cfg.environments, self.logger)
        self.set_environment(env)

        # policy
        policy = get_class(self.cfg.policy._target_)(self.cfg.policy, self.logger)
        self.set_policy(policy)

        # value estimator
        estimator = get_class(self.cfg.estimator._target_)(self.cfg.estimator, self.logger)
        self.set_estimator(estimator)

        # loss & optim
        self.optimizer_policy = self.set_optimizer(self.policy, self.cfg.optim.policy_lr)
        self.optimizer_estimator = self.set_optimizer(self.estimator, self.cfg.optim.estimator_lr)

        # metrics
        self.metrics = get_class(self.cfg.metrics._target_)(self.cfg.metrics, self.logger)

    def set_variables(self):
        self.epoch = 0
        self.total_iters_train = 0
        self.epoch_start_time = time.time()

    def set_mixed_precision(self):
        self.use_amp = self.cfg.optim.mixed_precision
        self.amp_dtype = getattr(torch, self.cfg.optim.amp_dtype)
        use_scaler = self.use_amp and self.amp_dtype == torch.float16
        self.scaler = torch.amp.GradScaler(self.device.type, enabled=use_scaler)
        self.logger.info(f"Mixed precision: {self.use_amp}, dtype: {self.amp_dtype}")

    def autocast(self):
        return torch.autocast(self.device.type, dtype=self.amp_dtype, enabled=self.use_amp)

    def set_exp_logger(self):
        return ExperimentLogger(self.cfg)

    def save_checkpoint(self):
        self.ckpt_manager.save(
            self.policy,
            self.optimizer_policy,
            self.epoch,
            self.total_iters_train,
            estimator=self.estimator,
            optimizer_estimator=self.optimizer_estimator,
        )

    def load_latest_checkpoint(self, ckpt_dir):
        state = self.ckpt_manager.load_latest_ckpt(
            ckpt_dir,
            self.policy,
            self.optimizer_policy,
            estimator=self.estimator,
            optimizer_estimator=self.optimizer_estimator,
        )
        self.restore_training_state(state)

    def load_checkpoint(self, ckpt_path):
        state = self.ckpt_manager.load_ckpt(
            ckpt_path,
            self.policy,
            self.optimizer_policy,
            estimator=self.estimator,
            optimizer_estimator=self.optimizer_estimator,
        )
        self.restore_training_state(state)

    def restore_training_state(self, state):
        self.epoch = state["epoch"]
        self.total_iters_train = state["total_iters"]

    def set_optimizer(self, model, lr):
        optim = self.cfg.optim
        optimizer = optim.optimizer
        wd = optim.weight_decay

        optimizers = {
            "AdamW": lambda: torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd),
            "Adam": lambda: torch.optim.Adam(model.parameters(), lr=lr, weight_decay=0),
            "SGD": lambda: torch.optim.SGD(model.parameters(), lr=lr, weight_decay=0),
        }
        assert optimizer in optimizers
        optimizer = optimizers[optimizer]()
        self.logger.info(f"Optimizer: {optimizer}")
        return optimizer

    def lr_at(self, step):
        optim = self.cfg.optim
        total_steps = optim.epochs * len(self.train_loader)
        warmup = min(1.0, step / max(1, optim.warmup_steps))
        return optim.policy_lr * warmup * 0.5 * (1 + math.cos(math.pi * step / total_steps))

    def set_policy(self, policy):
        self.policy = policy
        self.policy = self.policy.to(self.device)
        self.policy.compile(mode="default")

        self.logger.info("Policy:")
        ml_utils.count_model_params(self.policy, self.logger)

    def set_estimator(self, estimator):
        self.estimator = estimator
        self.estimator = self.estimator.to(self.device)
        self.estimator.compile(mode="default")

        self.logger.info("estimator:")
        ml_utils.count_model_params(self.estimator, self.logger)

    def set_environment(self, env):
        self.env = env
        self.logger.info(f"Environment: {self.env}")

    def set_loss_function(self, loss_fn):
        self.loss_fn = loss_fn.to(self.device)
        self.logger.info(f"Loss function {self.loss_fn}")

    def update_pbar(self, pbar, mode, loss=None):
        pbar.set_postfix(
            {
                "mode": mode,
                "epoch": f"{self.epoch}/{self.cfg.optim.epochs}",
                "loss": loss.item() if loss is not None else None,
                "lr": self.optimizer.param_groups[0]["lr"],
            }
        )

    def optimize_step(self, loss):
        accum_steps = self.cfg.optim.grad_accum_steps
        scaled_loss = loss / accum_steps
        self.scaler.scale(scaled_loss).backward()

        is_update_step = (self.total_iters_train + 1) % accum_steps == 0
        if is_update_step:
            for group in self.optimizer.param_groups:
                group["lr"] = self.lr_at(self.total_iters_train)
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.cfg.optim.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad()

    def get_epoch_time(self):
        now = time.time()
        epoch_time = now - self.epoch_start_time
        self.epoch_start_time = now
        return epoch_time

    def get_lr(self):
        return self.optimizer.param_groups[0]["lr"]
