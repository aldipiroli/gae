from torch.utils.tensorboard import SummaryWriter


class ExperimentLogger:
    def __init__(self, cfg):
        self.log_every = cfg.optim.experiment_log_frequency
        self.writer = SummaryWriter(str(cfg.artifacts.folders["tb_log"]))

    def close(self):
        self.writer.close()

    def write_float(self, value, step, name):
        if step % self.log_every != 0:
            return
        self.writer.add_scalar(name, value, step)

    def write_dict(self, values, step, prefix="", force=False):
        if not force and step % self.log_every != 0:
            return
        for k, v in values.items():
            name = f"{prefix}/{k}" if prefix else k
            self.writer.add_scalar(name, v, step)

    def write_images(self, img, step, prefix="img"):
        if step % self.log_every != 0:
            return
        self.writer.add_image(prefix, img, step)

    def write_text(self, text, name, step):
        if step % self.log_every != 0:
            return
        self.writer.add_text(name, str(text), step)
