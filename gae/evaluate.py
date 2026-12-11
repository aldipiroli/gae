import argparse
import os
import sys

import torch
from hydra.utils import get_class

import gae.utils.misc as misc_utils


def evaluate(args):
    if sys.platform == "linux" and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        os.environ.setdefault("MUJOCO_GL", "egl")

    cfg, logger = misc_utils.run_initial_setup(args, prefix="eval", set_seed=False)
    trainer = get_class(cfg.optim._target_)(cfg, logger)
    trainer.initialize()
    if args.ckpt is not None:
        trainer.load_checkpoint(args.ckpt)

    try:
        trainer.env.record_video(cfg.artifacts.folders.img)
        trainer.policy.eval()
        with torch.no_grad():
            state = trainer.env.reset()
            done = False
            while not done:
                output = trainer.policy(trainer.prepare_state(state))
                action = trainer.policy.sample_action(output)
                state, _, done = trainer.env.step(trainer.prepare_action(action), only_terminated=False)
    finally:
        trainer.env.close()
        trainer.exp_logger.close()

    logger.info(f"Saved video to {cfg.artifacts.folders.img / 'policy-episode-0.mp4'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cfg_file", type=str, default="cfg/cfg.yaml", help="cfg path")
    parser.add_argument("--ckpt", type=str, default=None)
    parser.add_argument("--debug", action="store_true")
    args, overrides = parser.parse_known_args()
    args.overrides = overrides
    evaluate(args)
