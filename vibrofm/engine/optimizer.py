from torch import optim as optim


def define_optimizer(cfg, parameters):
    """The optimizer of the current stage (YAML `*optimizer`)."""
    if cfg.train_mode in {"supervised"}:
        optimizer_config = cfg.dataset_config[cfg.model]["optimizer"]
    elif cfg.stage == "pretrain":
        optimizer_config = cfg.dataset_config[cfg.learn_framework]["pretrain_optimizer"]
    elif cfg.stage == "finetune":
        optimizer_config = cfg.dataset_config[cfg.learn_framework]["finetune_optimizer"]
    else:
        raise ValueError(f"No optimizer for train mode {cfg.train_mode} and stage {cfg.stage}")
    optimizer_name = optimizer_config["name"]
    
    # select weight decay
    if isinstance(optimizer_config["weight_decay"], dict):
        weight_decay = optimizer_config["weight_decay"][cfg.model]
    else:
        weight_decay = optimizer_config["weight_decay"]

    if optimizer_name == "Adam":
        optimizer = optim.Adam(
            parameters,
            lr=optimizer_config["start_lr"],
            weight_decay=weight_decay,
        )
    elif optimizer_name == "AdamW":
        optimizer = optim.AdamW(
            parameters,
            lr=optimizer_config["start_lr"],
            weight_decay=weight_decay,
        )
    elif optimizer_name == "SGD":
        optimizer = optim.SGD(
            parameters,
            lr=optimizer_config["start_lr"],
            weight_decay=weight_decay,
        )
    else:
        raise NotImplementedError(f"Optimizer {optimizer_name} not implemented.")

    return optimizer
