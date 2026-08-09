from pathlib import Path
import sys
import types

import torch
import torch.nn as nn
import torch.nn.functional as F


class Conv(nn.Module):
    def __init__(self, out_ch: int, dropout: float = 0.0):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.Dropout2d(dropout),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.Dropout2d(dropout),
            nn.LeakyReLU(0.1, inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class FeatureFuse(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv11 = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.conv33 = nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False)
        self.conv33_di = nn.Conv2d(in_ch, out_ch, 3, padding=2, dilation=2, bias=False)
        self.norm = nn.BatchNorm2d(out_ch)

    def forward(self, x):
        return self.norm(self.conv11(x) + self.conv33(x) + self.conv33_di(x))


class Up(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.up = nn.Sequential(
            nn.ConvTranspose2d(in_ch, out_ch, 2, stride=2, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.1, inplace=False),
        )

    def forward(self, x):
        return self.up(x)


class Down(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.down = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 2, stride=2, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.1, inplace=True),
        )

    def forward(self, x):
        return self.down(x)


class Block(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        dropout: float = 0.0,
        is_up: bool = False,
        is_down: bool = False,
        fuse: bool = False,
    ):
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.fuse = FeatureFuse(in_ch, out_ch) if fuse else nn.Conv2d(in_ch, out_ch, 1)
        self.is_up = is_up
        self.is_down = is_down
        self.conv = Conv(out_ch, dropout)
        if is_up:
            self.up = Up(out_ch, out_ch // 2)
        if is_down:
            self.down = Down(out_ch, out_ch * 2)

    def forward(self, x):
        if self.in_ch != self.out_ch:
            x = self.fuse(x)
        x = self.conv(x)
        if not self.is_up and not self.is_down:
            return x
        if self.is_up and not self.is_down:
            return x, self.up(x)
        if not self.is_up and self.is_down:
            return x, self.down(x)
        return x, self.up(x), self.down(x)


class FRUNet(nn.Module):
    """FR-UNet copied from the official implementation with feature export support."""

    def __init__(
        self,
        num_classes: int = 1,
        num_channels: int = 1,
        feature_scale: int = 2,
        dropout: float = 0.2,
        fuse: bool = True,
        out_ave: bool = True,
    ):
        super().__init__()
        self.out_ave = out_ave
        filters = [int(x / feature_scale) for x in [64, 128, 256, 512, 1024]]
        self.feature_channels = (filters[0], filters[1], filters[2], filters[3], filters[3])

        self.block1_3 = Block(num_channels, filters[0], dropout, is_down=True, fuse=fuse)
        self.block1_2 = Block(filters[0], filters[0], dropout, is_down=True, fuse=fuse)
        self.block1_1 = Block(filters[0] * 2, filters[0], dropout, is_down=True, fuse=fuse)
        self.block10 = Block(filters[0] * 2, filters[0], dropout, is_down=True, fuse=fuse)
        self.block11 = Block(filters[0] * 2, filters[0], dropout, is_down=True, fuse=fuse)
        self.block12 = Block(filters[0] * 2, filters[0], dropout, fuse=fuse)
        self.block13 = Block(filters[0] * 2, filters[0], dropout, fuse=fuse)
        self.block2_2 = Block(filters[1], filters[1], dropout, is_up=True, is_down=True, fuse=fuse)
        self.block2_1 = Block(filters[1] * 2, filters[1], dropout, is_up=True, is_down=True, fuse=fuse)
        self.block20 = Block(filters[1] * 3, filters[1], dropout, is_up=True, is_down=True, fuse=fuse)
        self.block21 = Block(filters[1] * 3, filters[1], dropout, is_up=True, fuse=fuse)
        self.block22 = Block(filters[1] * 3, filters[1], dropout, is_up=True, fuse=fuse)
        self.block3_1 = Block(filters[2], filters[2], dropout, is_up=True, is_down=True, fuse=fuse)
        self.block30 = Block(filters[2] * 2, filters[2], dropout, is_up=True, fuse=fuse)
        self.block31 = Block(filters[2] * 3, filters[2], dropout, is_up=True, fuse=fuse)
        self.block40 = Block(filters[3], filters[3], dropout, is_up=True, fuse=fuse)
        self._set_output_heads(num_classes)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
            nn.init.kaiming_normal_(module.weight, a=1e-2)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def _set_output_heads(self, num_classes: int):
        channels = self.feature_channels[0]
        self.final1 = nn.Conv2d(channels, num_classes, 1)
        self.final2 = nn.Conv2d(channels, num_classes, 1)
        self.final3 = nn.Conv2d(channels, num_classes, 1)
        self.final4 = nn.Conv2d(channels, num_classes, 1)
        self.final5 = nn.Conv2d(channels, num_classes, 1)
        self.fuse = nn.Conv2d(5 * num_classes, num_classes, 1)

    def replace_output_heads(self, num_classes: int):
        self._set_output_heads(num_classes)
        for name in ("final1", "final2", "final3", "final4", "final5", "fuse"):
            getattr(self, name).apply(self._init_weights)

    def forward_features(self, x):
        x1_3, x_down1_3 = self.block1_3(x)
        x1_2, x_down1_2 = self.block1_2(x1_3)
        x2_2, x_up2_2, x_down2_2 = self.block2_2(x_down1_3)
        x1_1, x_down1_1 = self.block1_1(torch.cat([x1_2, x_up2_2], dim=1))
        x2_1, x_up2_1, x_down2_1 = self.block2_1(torch.cat([x_down1_2, x2_2], dim=1))
        x3_1, x_up3_1, x_down3_1 = self.block3_1(x_down2_2)
        x10, x_down10 = self.block10(torch.cat([x1_1, x_up2_1], dim=1))
        x20, x_up20, x_down20 = self.block20(torch.cat([x_down1_1, x2_1, x_up3_1], dim=1))
        x30, x_up30 = self.block30(torch.cat([x_down2_1, x3_1], dim=1))
        x40, x_up40 = self.block40(x_down3_1)
        x11, x_down11 = self.block11(torch.cat([x10, x_up20], dim=1))
        x21, x_up21 = self.block21(torch.cat([x_down10, x20, x_up30], dim=1))
        x31, x_up31 = self.block31(torch.cat([x_down20, x30, x_up40], dim=1))
        x12 = self.block12(torch.cat([x11, x_up21], dim=1))
        x22, x_up22 = self.block22(torch.cat([x_down11, x21, x_up31], dim=1))
        x13 = self.block13(torch.cat([x12, x_up22], dim=1))

        if self.out_ave:
            logits = (
                self.final1(x1_1)
                + self.final2(x10)
                + self.final3(x11)
                + self.final4(x12)
                + self.final5(x13)
            ) / 5
        else:
            logits = self.final5(x13)

        pyramid = (x13, x21, x31, x40, F.max_pool2d(x40, 2))
        return logits, pyramid

    def forward(self, x):
        logits, _ = self.forward_features(x)
        return logits


def _load_official_weights(model: nn.Module, checkpoint_path: str | Path):
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"FR-UNet checkpoint not found: {path}")
    bunch_module = sys.modules.get("bunch")
    if bunch_module is None:
        bunch_module = types.ModuleType("bunch")
        bunch_class = type("Bunch", (dict,), {})
        bunch_class.__module__ = "bunch"
        bunch_module.Bunch = bunch_class
        sys.modules["bunch"] = bunch_module
    else:
        bunch_class = bunch_module.Bunch

    if hasattr(torch.serialization, "add_safe_globals"):
        torch.serialization.add_safe_globals([bunch_class])
        try:
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:
            checkpoint = torch.load(path, map_location="cpu")
    else:
        try:
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:
            checkpoint = torch.load(path, map_location="cpu")
    state_dict = checkpoint.get("state_dict", checkpoint)
    state_dict = {key.removeprefix("module."): value for key, value in state_dict.items()}
    model.load_state_dict(state_dict, strict=True)


class RGBToGray(nn.Conv2d):
    def __init__(self):
        super().__init__(3, 1, 1, bias=False)
        with torch.no_grad():
            self.weight.copy_(torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1))


class FRUNetStage1(nn.Module):
    def __init__(self, out_ch: int = 3, pretrained_path: str | Path | None = None):
        super().__init__()
        self.rgb_to_gray = RGBToGray()
        self.fr_unet = FRUNet(num_classes=1, num_channels=1)
        if pretrained_path is not None:
            _load_official_weights(self.fr_unet, pretrained_path)
        self.fr_unet.replace_output_heads(out_ch)

    def forward(self, rgb):
        return self.fr_unet(self.rgb_to_gray(rgb))


class FRUNetFeatureEncoder(nn.Module):
    def __init__(self, pretrained_path: str | Path | None = None):
        super().__init__()
        self.rgb_to_gray = RGBToGray()
        self.fr_unet = FRUNet(num_classes=1, num_channels=1)
        if pretrained_path is not None:
            _load_official_weights(self.fr_unet, pretrained_path)
        self.feature_channels = self.fr_unet.feature_channels

    def forward(self, rgb):
        _, features = self.fr_unet.forward_features(self.rgb_to_gray(rgb))
        return features
