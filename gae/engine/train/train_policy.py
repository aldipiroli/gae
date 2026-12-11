import torch
from tqdm import tqdm

from gae.engine.train.trainer_base import TrainerBase
from gae.utils.ml import to_device


class TrainPolicy(TrainerBase):
    def train(self):
        self.logger.info("Started training..")
        start_epoch = self.epoch
        total_epochs = self.cfg.optim.epochs
        for epoch in tqdm(
            range(start_epoch, total_epochs), desc="Training", unit="epoch", initial=start_epoch, total=total_epochs
        ):
            self.epoch = epoch
            all_trajectories = self.run_policy()
            self.save_checkpoint()
            self.fit_estimate(all_trajectories)
            self.improve_policy()
        self.exp_logger.close()

    def prepare_state(self, x):
        # np to cuda
        param = next(self.policy.parameters(), None)
        if not isinstance(x, torch.Tensor):
            x = torch.as_tensor(x, dtype=param.dtype)
        x = to_device(x)

        # batch
        x = x.unsqueeze(0)
        return x

    def prepare_action(self, action):
        if isinstance(action, torch.Tensor):
            action = action.detach().cpu().numpy()
        action = action.reshape(-1)
        return action

    def store_trajectory(self, trajectory, state, next_state, output, action, reward):
        state = torch.tensor(state).float().to(self.device)
        next_state = torch.tensor(next_state).float().to(self.device)
        action = torch.tensor(action).float().to(self.device)
        reward = torch.tensor(reward).float().to(self.device)
        trajectory["state"].append(state)
        trajectory["next_state"].append(next_state)
        trajectory["output"].append(output)
        trajectory["action"].append(action)
        trajectory["reward"].append(reward)
        return trajectory

    def run_policy(self):
        self.policy.eval()
        all_trajectories = []
        for _ in tqdm(range(self.cfg.optim.N), desc="Rollouts", unit="episode", leave=False):
            trajectory = {"state": [], "next_state": [], "output": [], "action": [], "reward": []}
            state = self.env.reset()
            done = False
            while not done:
                output = self.policy(self.prepare_state(state))
                action = self.policy.sample_action(output)
                next_state, reward, done = self.env.step(self.prepare_action(action))
                trajectory = self.store_trajectory(trajectory, state, next_state, output, action, reward)
                state = next_state
            all_trajectories.append(trajectory)
        self.compute_rollout_stats(all_trajectories)
        return all_trajectories

    def fit_estimate(self, all_trajectories):
        self.fit_value_estimator(all_trajectories)
        self.gae(all_trajectories)

    def fit_value_estimator(self, all_trajectories):
        loss_fn = torch.nn.MSELoss()
        tot_loss = 0
        tot_steps = 0
        for trajectory in all_trajectories:
            for t in range(len(trajectory["state"])):
                reward = trajectory["reward"][t].unsqueeze(0)
                st = trajectory["state"][t].unsqueeze(0)
                st_p1 = trajectory["next_state"][t].unsqueeze(0)
                with torch.no_grad():
                    y = reward + self.cfg.optim.discount * self.estimator(st_p1)
                tot_loss += loss_fn(self.estimator(st), y)
                tot_steps += 1
                if tot_steps % self.cfg.optim.estimator_update_freq == 0:
                    tot_loss = self.optimize_estimator(tot_loss)
        if tot_steps % self.cfg.optim.estimator_update_freq != 0:
            self.optimize_estimator(tot_loss)

    def optimize_estimator(self, tot_loss):
        self.optimizer_estimator.zero_grad()
        tot_loss.backward()
        self.optimizer_estimator.step()
        self.exp_logger.write_float(tot_loss, self.epoch, name="estimator/loss")
        tot_loss = 0
        return tot_loss

    def gae(self, all_trajectories):
        # Generalized Advantage Estimator
        self.policy.eval()
        self.optimizer_policy.zero_grad()
        tot_grad = 0
        all_advantages = self.compute_advantages(all_trajectories)
        for trajectory, advantage in zip(all_trajectories, all_advantages, strict=True):
            grad = 0
            for t in range(len(trajectory["state"])):
                output = trajectory["output"][t]
                action = trajectory["action"][t]
                log_prob = self.policy.evaluate_prob(output, action).sum()
                grad += log_prob * advantage[t]
            tot_grad += grad
        grad_approx = -tot_grad / len(all_trajectories)
        grad_approx.backward()
        return grad_approx

    def compute_advantages(self, all_trajectories):
        all_advantages = []
        for trajectory in all_trajectories:
            avantage = []
            running_advantage = 0
            lamdba = self.cfg.optim.lamdba
            gamma = self.cfg.optim.discount
            h = len(trajectory["state"])
            for t in reversed(range(h)):
                reward = trajectory["reward"][t]
                st = trajectory["state"][t].unsqueeze(0)
                st_p1 = trajectory["next_state"][t].unsqueeze(0)
                running_advantage = (reward + gamma * self.estimator(st_p1) - self.estimator(st)) + (
                    lamdba * gamma
                ) * running_advantage
                avantage.append(running_advantage)

            avantage = avantage[::-1]
            avantage = torch.tensor(avantage)
            all_advantages.append(avantage)

        if self.cfg.optim.normalize_advantage:
            batch = torch.cat(all_advantages)
            mean = torch.mean(batch)
            std = torch.std(batch)
            all_advantages = [(advantage - mean) / (std + 1e-6) for advantage in all_advantages]
        return all_advantages

    def improve_policy(self):
        self.optimizer_policy.step()

    def compute_rollout_stats(self, all_trajectories):
        episode_rewards = torch.stack([sum(t["reward"]) for t in all_trajectories])

        self.metrics.reset()
        self.metrics.update(episode_rewards)

        reward_stats = self.metrics.compute()
        self.ckpt_manager.is_best_ckpt(reward_stats[self.metrics.main_metric])
        self.metrics.print_metrics()
        self.exp_logger.write_dict(reward_stats, self.epoch, prefix="reward_stats")
        self.exp_logger.write_float(int(self.ckpt_manager.best_ckpt), self.epoch, name="reward_stats/is_best")
