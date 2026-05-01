from __future__ import annotations
import os
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
from accelerate.accelerator import Accelerator

import logging
import random

import hydra
from omegaconf import DictConfig, OmegaConf

log = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
    log.info("Global seed set to %d", seed)


@hydra.main(version_base=None, config_path="config", config_name="config")
def main(cfg: DictConfig) -> None:
    log.info("Configuration:\n%s", OmegaConf.to_yaml(cfg))

    set_seed(cfg.seed)

    if cfg.get("use_unsloth", True):
        import unsloth  # noqa: F401 — side-effect import; patches torch before model load

    from src.train import build_trainer, run_training
    from src.model import apply_lora, ensure_model_snapshot, load_model_and_tokenizer
    from src.data import load_dataset_from_cfg

    ensure_model_snapshot(cfg)

    log.info("Loading datasets…")
    train_datasets, validation_datasets = load_dataset_from_cfg(cfg)

    model, tokenizer = load_model_and_tokenizer(cfg)
    if cfg.model.lora:
        model = apply_lora(model, cfg)

    import torch
    torch.set_float32_matmul_precision('high')

    trainer = build_trainer(model, tokenizer, train_datasets, validation_datasets, cfg)
    run_training(trainer, cfg, trainer.accelerator)


if __name__ == "__main__":
    main()
