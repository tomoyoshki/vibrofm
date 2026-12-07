"""Loading weights and choosing which parameters train in each stage."""

import torch


def load_weights(model, weight_file, include_class_layer=True, device=None):
    """Load a checkpoint (a state_dict) into `model`, ignoring keys the model does not have.

    Pretraining checkpoints hold only the backbone, so loading one into a classifier keeps the
    classifier's own head. Use `include_class_layer=False` to skip `class_layer` weights
    (e.g. when the head was trained for a different number of classes).
    """
    trained_dict = torch.load(weight_file, map_location=device)
    model_dict = model.state_dict()
    if include_class_layer:
        load_dict = {k: v for k, v in trained_dict.items() if k in model_dict}
    else:
        load_dict = {k: v for k, v in trained_dict.items() if k in model_dict and "class_layer" not in k}
    model_dict.update(load_dict)
    model.load_state_dict(model_dict)
    return model


def class_layer_state(model):
    """The state_dict entries of `model`'s class layer, which is all that finetuning trains.

    Load the encoder first, then these: `load_weights` copies only the keys a file holds.
    """
    return {name: tensor for name, tensor in model.state_dict().items() if "class_layer" in name}


def set_learnable_params_finetune(cfg, model):
    """Freeze the backbone for finetuning; return the parameters that still train.

    Only parameters whose name contains "class_layer" (the classification head) train.
    """
    learnable_parameters = []
    for name, param in model.named_parameters():
        param.requires_grad = "class_layer" in name
        if param.requires_grad:
            learnable_parameters.append(param)
    return learnable_parameters


def freeze_patch_embedding(cfg, framework):
    """Freeze the backbone's patch embedding layers during pretraining (as in Momentum Contrast v3, MoCo v3)."""
    for name, param in framework.backbone.named_parameters():
        if "patch_embed" in name:
            param.requires_grad = False

    return framework
