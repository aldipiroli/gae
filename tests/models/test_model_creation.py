from unittest.mock import MagicMock

from hydra.utils import get_class

from gae.utils.misc import load_config


def test_model_loading():
    cfg = load_config(config_file="gae/configs/gae.yaml")
    get_class(cfg.policy._target_)(cfg.policy, MagicMock())
