"""A small configurable MLP, used for the class head and the projection heads."""

import torch.nn as nn


class MLP(nn.Sequential):
    """Linear layers with an activation between them: `in_dim -> *hidden_dims -> out_dim`.

    Without `hidden_dims` it is a single `Linear`. There is no activation after the last layer.
    The layers are numbered like any `nn.Sequential` (`0` = first Linear, `1` = activation,
    `2` = next Linear, ...), so checkpoint names match a hand-written `nn.Sequential`.

        MLP(512, 7)                                   # Linear(512, 7)
        MLP(512, 7, hidden_dims=[512])                # Linear(512, 512) -> GELU -> Linear(512, 7)
        MLP(256, 256, hidden_dims=[256], act=nn.ReLU) # Linear -> ReLU -> Linear

    Args:
        in_dim: input size.
        out_dim: output size.
        hidden_dims: sizes of the intermediate layers; empty for a single Linear.
        act: activation class placed between Linear layers (`nn.GELU`, `nn.ReLU`, ...).
    """

    def __init__(self, in_dim, out_dim, hidden_dims=(), act=nn.GELU):
        dims = [in_dim, *hidden_dims, out_dim]
        layers = []
        for i in range(len(dims) - 1):
            if i > 0:
                layers.append(act())
            layers.append(nn.Linear(dims[i], dims[i + 1]))
        super().__init__(*layers)
