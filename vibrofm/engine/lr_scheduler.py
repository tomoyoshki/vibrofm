import logging

from timm.scheduler.cosine_lr import CosineLRScheduler
from timm.scheduler.step_lr import StepLRScheduler

# Short runs (train_epochs - warmup_epochs == 1, as in the notebooks) make timm log "Cosine annealing
# scheduler will have no effect on the learning rate". That is expected there, so hide it.
logging.getLogger("timm.scheduler.cosine_lr").setLevel(logging.ERROR)


def define_lr_scheduler(cfg, optimizer):
    """The learning rate scheduler of the current stage (YAML `*lr_scheduler`)."""
    if cfg.train_mode in {"supervised"}:
        model_config = cfg.dataset_config[cfg.model]
        optimizer_config = model_config["optimizer"]
        scheduler_config = model_config["lr_scheduler"]
    elif cfg.stage == "pretrain":
        optimizer_config = cfg.dataset_config[cfg.learn_framework]["pretrain_optimizer"]
        scheduler_config = cfg.dataset_config[cfg.learn_framework]["pretrain_lr_scheduler"]
    elif cfg.stage == "finetune":
        optimizer_config = cfg.dataset_config[cfg.learn_framework]["finetune_optimizer"]
        scheduler_config = cfg.dataset_config[cfg.learn_framework]["finetune_lr_scheduler"]
    else:
        raise ValueError(f"No learning rate scheduler for train mode {cfg.train_mode} and stage {cfg.stage}")

    if scheduler_config["name"] == "cosine":
        lr_scheduler = CosineLRScheduler(
            optimizer,
            t_initial=(scheduler_config["train_epochs"] - scheduler_config["warmup_epochs"])
            if scheduler_config["warmup_prefix"]
            else scheduler_config["train_epochs"],
            cycle_mul=1.0,
            lr_min=optimizer_config["min_lr"],
            warmup_lr_init=optimizer_config["warmup_lr"],
            warmup_t=scheduler_config["warmup_epochs"],
            cycle_limit=1,
            t_in_epochs=True,
            warmup_prefix=scheduler_config["warmup_prefix"],
        )
    elif scheduler_config["name"] == "step":
        lr_scheduler = StepLRScheduler(
            optimizer,
            decay_t=scheduler_config["decay_epochs"],
            decay_rate=scheduler_config["decay_rate"],
            warmup_lr_init=optimizer_config["warmup_lr"],
            warmup_t=scheduler_config["warmup_epochs"],
            t_in_epochs=True,
        )
    else:
        raise Exception(f"Unknown LR scheduler: {scheduler_config['name']}")

    return lr_scheduler
