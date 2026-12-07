import torch
import torch.nn as nn
import torch.nn.functional as F

from vibrofm.models.mlp import MLP
from vibrofm.models.outputs import BackboneOutput
from vibrofm.models.padding_utils import get_padded_size
from timm.models.layers import trunc_normal_

from vibrofm.models.SwinModules import PatchEmbed, build_swin_stages


class SwinTransformer(nn.Module):
    """Multi-modal Swin Transformer backbone.

    Each modality's spectrogram goes through its own patch embedding and Swin layers, and the
    modality features are concatenated for the class head. The data must have a single sensor location.
    Pretraining objectives bring their own projection heads (see `vibrofm.objectives`).

    Args:
        cfg: the config from `load_config`; reads `dataset_config["SwinTransformer"]`.

    `forward(freq_inputs)` returns a `BackboneOutput` (modality_features, features, logits).

    The submodules keep the names of the original code, because they are the keys of the saved
    weights: `freq_interval_layers` are the Swin stages, `mod_in_layers` the Linear layers that make
    each modality's feature, and `class_layer` the class head.
    """

    def __init__(self, cfg) -> None:
        super().__init__()
        self.cfg = cfg
        self.config = cfg.dataset_config["SwinTransformer"]
        self.modalities = cfg.dataset_config["modality_names"]
        self.num_segments = cfg.dataset_config["num_segments"]

        locations = cfg.dataset_config["location_names"]
        if len(locations) != 1:
            raise ValueError(f"SwinTransformer supports a single location, got {locations}")
        # Modules stay keyed [location][modality], so checkpoint names include the location
        self.location = locations[0]
        self.init_encoder()

    def init_encoder(self) -> None:
        """One branch per modality, then the heads."""
        location = self.location
        self.freq_interval_layers = nn.ModuleDict({location: nn.ModuleDict()})  # Swin stages
        self.patch_embed = nn.ModuleDict({location: nn.ModuleDict()})
        self.absolute_pos_embed = nn.ModuleDict({location: nn.ParameterDict()})
        self.mod_in_layers = nn.ModuleDict({location: nn.ModuleDict()})  # Linear: Swin output -> modality feature
        for modality in self.modalities:
            self.init_branch(modality)
        self.init_heads()

    def init_branch(self, modality) -> None:
        """One modality: patch embedding -> positional embedding -> Swin stages -> Linear to loc_out_channels."""
        location = self.location
        depths = self.config["time_freq_block_num"][modality]
        patch_size = self.config["patch_size"]["freq"][modality]
        embed_dim = self.config["time_freq_out_channels"]

        # Patch embedding of the padded grid: (H, W, in_chans) -> (H / patch, W / patch, embed_dim)
        self.patch_embed[location][modality] = PatchEmbed(
            img_size=get_padded_size(self.img_size(modality), self.config["window_size"][modality], patch_size, len(depths)),
            patch_size=patch_size,
            in_chans=self.cfg.dataset_config["loc_mod_in_freq_channels"][location][modality] * self.config["in_stride"][modality],
            embed_dim=embed_dim,
            norm_layer=nn.LayerNorm,
        )
        patch_embed = self.patch_embed[location][modality]

        # Absolute positional embedding (used only when APE is True)
        self.absolute_pos_embed[location][modality] = nn.Parameter(torch.zeros(1, patch_embed.num_patches, embed_dim))
        trunc_normal_(self.absolute_pos_embed[location][modality], std=0.02)

        # Swin stages, then a Linear from the flattened token grid to the modality feature
        stages, out_dim, out_resolution = build_swin_stages(
            embed_dim,
            patch_embed.patches_resolution,
            depths,
            num_heads=self.config["time_freq_head_num"],
            window_size=self.config["window_size"][modality],
            drop=self.config["dropout_ratio"],
            attn_drop=self.config["attn_drop_rate"],
            drop_path_rate=self.config["drop_path_rate"],
        )
        self.freq_interval_layers[location][modality] = stages
        self.mod_in_layers[location][modality] = nn.Linear(
            out_resolution[0] * out_resolution[1] * out_dim, self.config["loc_out_channels"]
        )

    def init_heads(self) -> None:
        """The class head `class_layer`."""
        # Size of `features`, the concatenated modality features
        self.feature_dim = self.config["loc_out_channels"] * len(self.modalities)

        # Linear class head, or an MLP when pretrained_head is not "linear"
        linear = self.cfg.train_mode == "supervised" or self.config["pretrained_head"] == "linear"
        hidden_dims = [] if linear else [self.config["fc_dim"]]
        self.class_layer = MLP(self.feature_dim, self.cfg.num_class, hidden_dims=hidden_dims)

    def img_size(self, modality):
        """(segments, frequency bins / in_stride) of a modality's grid, before padding."""
        spectrum_len = self.cfg.dataset_config["loc_mod_spectrum_len"][self.location][modality]
        return self.num_segments, spectrum_len // self.config["in_stride"][modality]

    def pad_input(self, freq_inputs, modality):
        """One modality's [b, 2, segments, bins] input as the padded image that its patch embedding expects."""
        stride = self.config["in_stride"][modality]
        x = freq_inputs[self.location][modality]

        # [b, c, segments, bins] --> [b, segments, bins, c]
        x = torch.permute(x, [0, 2, 3, 1])
        b, i, s, c = x.shape

        # Fold `stride` neighbouring bins into the channels, so audio and seismic get similar image sizes
        x = torch.reshape(x, (b, i, s // stride, c * stride))

        # Back to [b, c, segments, bins], the (b, c, h, w) layout of PatchEmbed
        x = torch.permute(x, [0, 3, 1, 2])

        # Pad [segments, bins] to the padded image size
        img_size = self.img_size(modality)
        padded_img_size = self.patch_embed[self.location][modality].img_size
        padded_height = padded_img_size[0] - img_size[0]
        padded_width = padded_img_size[1] - img_size[1]
        return F.pad(input=x, pad=(0, padded_width, 0, padded_height), mode="constant", value=0)

    def patch_forward(self, freq_inputs):
        """Pad and patch-embed each modality: {modality: [b, tokens, C]}."""
        return {
            modality: self.patch_embed[self.location][modality](self.pad_input(freq_inputs, modality))
            for modality in self.modalities
        }

    def forward_encoder(self, tokens):
        """Swin layers --> modality features --> concatenation --> class head. Returns a `BackboneOutput`."""
        # Step 1: Swin layers and modality feature, [b, tokens, C] --> [b, loc_out_channels]
        modality_features = {}
        for modality in self.modalities:
            x = tokens[modality]
            if self.config["APE"]:
                x = x + self.absolute_pos_embed[self.location][modality]
            x = self.freq_interval_layers[self.location][modality](x)
            modality_features[modality] = self.mod_in_layers[self.location][modality](x.flatten(start_dim=1))

        # Step 2: concatenate the modalities, [b, num_modalities * C] --> class layer
        features = torch.cat([modality_features[modality] for modality in self.modalities], dim=1)
        logits = self.class_layer(features)

        return BackboneOutput(
            modality_features=modality_features,
            features=features,
            logits=logits,
        )

    def forward(self, freq_inputs):
        """freq_inputs: {location: {modality: [b, 2, segments, L]}} from the Augmenter. Returns `BackboneOutput`."""
        return self.forward_encoder(self.patch_forward(freq_inputs))
