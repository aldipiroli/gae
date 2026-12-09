import torch

from gae.engine.train.trainer_base import TrainerBase
from gae.utils.ml import to_device


class TrainPolicy(TrainerBase):
    def train(self):
        self.logger.info("Started training..")
        start_epoch = self.epoch
        for epoch in range(start_epoch, self.cfg.optim.epochs):
            self.epoch = epoch
            all_trajectories = self.run_policy()
            self.fit_estimate(all_trajectories)
            self.improve_policy()
            self.save_checkpoint()
        self.exp_logger.close()

    def prepare_state(self, x):
        # np to cuda
        param = next(self.model.parameters(), None)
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

    def store_trajectory(self, trajectory, state, output, action, reward):
        trajectory["state"].append(state)
        trajectory["output"].append(output)
        trajectory["action"].append(action)
        trajectory["reward"].append(reward)
        return trajectory

    def run_policy(self):
        self.model.eval()
        all_trajectories = []
        for _ in range(self.cfg.optim.N):
            trajectory = {"state": [], "output": [], "action": [], "reward": []}
            state = self.env.reset()
            done = False
            while not done:
                output = self.model(self.prepare_state(state))
                action = self.model.sample_action(output[:, 0], output[:, 1])
                next_state, reward, done = self.env.step(self.prepare_action(action))
                trajectory = self.store_trajectory(trajectory, state, output, action, reward)
                state = next_state
            all_trajectories.append(trajectory)
        self.compute_rollout_stats(all_trajectories)
        return all_trajectories

    def fit_estimate(self, all_trajectories):
        if self.cfg.optim.policy_type == "gae":
            self.gae(all_trajectories)
        elif self.cfg.optim.policy_type == "gae_rtg":
            self.gae_rtg(all_trajectories)
        else:
            raise NotImplementedError

    def gae(self, all_trajectories):
        # Vanilla Policy Gradient
        self.model.eval()
        self.optimizer.zero_grad()
        tot_grad = 0
        for trajectory in all_trajectories:
            grads = 0
            rewards = 0
            for t, (output, action, reward) in enumerate(
                zip(trajectory["output"], trajectory["action"], trajectory["reward"], strict=True)
            ):
                log_prob = self.model.evaluate_prob(output[:, 0], output[:, 1], action)
                grads += log_prob
                rewards += torch.pow(self.cfg.optim.discount, torch.tensor(t)) * reward
            tot_grad += grads * rewards
        grad_approx = -tot_grad / len(all_trajectories)
        grad_approx.backward()
        return grad_approx

    def gae_rtg(self, all_trajectories):
        # Vanilla Policy Gradient + reward to go
        self.model.eval()
        self.optimizer.zero_grad()
        tot_grad = 0
        for trajectory in all_trajectories:
            grads = 0
            all_rtg = self.compute_rtg(trajectory)
            for t, (output, action) in enumerate(zip(trajectory["output"], trajectory["action"], strict=True)):
                log_prob = self.model.evaluate_prob(output[:, 0], output[:, 1], action)
                grads += log_prob * all_rtg[t]
            tot_grad += grads
        grad_approx = -tot_grad / len(all_trajectories)
        grad_approx.backward()
        return grad_approx

    def compute_rtg(self, trajectory):
        all_rtg = []
        running_rtg = 0
        for reward in trajectory["reward"][::-1]:
            running_rtg = reward + self.cfg.optim.discount * running_rtg  # R_t = r_t + gamma*R_t+1
            all_rtg.append(running_rtg)
        return all_rtg[::-1]

    def improve_policy(self):
        self.optimizer.step()

    def compute_rollout_stats(self, all_trajectories):
        states_visited = 0
        for trajectory in all_trajectories:
            states_visited += len(trajectory["state"])
        rollout_stats = {"states_visited": states_visited / len(all_trajectories)}
        self.exp_logger.write_dict(rollout_stats, self.epoch, prefix="rollout_stats")
        print("rollout_stats", rollout_stats)
