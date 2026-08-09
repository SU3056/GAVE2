import torch
import torch.nn as nn
import torch.nn.functional as F

from fr_unet_adapter import FRUNetFeatureEncoder


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UpConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, 2, stride=2)

    def forward(self, x):
        return self.up(x)


class AttentionGate(nn.Module):
    def __init__(self, skip_ch: int, gate_ch: int, inter_ch: int):
        super().__init__()
        self.theta = nn.Sequential(
            nn.Conv2d(skip_ch, inter_ch, 1, bias=False),
            nn.BatchNorm2d(inter_ch),
        )
        self.phi = nn.Sequential(
            nn.Conv2d(gate_ch, inter_ch, 1, bias=False),
            nn.BatchNorm2d(inter_ch),
        )
        self.psi = nn.Sequential(
            nn.Conv2d(inter_ch, 1, 1),
            nn.Sigmoid(),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, skip, gate):
        attn = self.relu(self.theta(skip) + self.phi(gate))
        attn = self.psi(attn)
        return skip * attn


class GatedFusion(nn.Module):
    def __init__(self, ch: int, n_modalities: int = 3):
        super().__init__()
        self.n_modalities = n_modalities
        self.weight = nn.Sequential(
            nn.Conv2d(ch * n_modalities, ch * n_modalities, 1),
            nn.Sigmoid(),
        )
        self.refine = ConvBlock(ch, ch)

    def forward(self, *features):
        stacked = torch.cat(features, dim=1)
        weights = self.weight(stacked).chunk(self.n_modalities, dim=1)
        fused = 0
        for feature, weight in zip(features, weights):
            fused = fused + feature * weight
        return self.refine(fused)


class FeatureAdapter(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.project = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.project(x)


class Encoder(nn.Module):
    def __init__(self, in_ch: int, base_ch: int):
        super().__init__()
        self.conv1 = ConvBlock(in_ch, base_ch)
        self.conv2 = ConvBlock(base_ch, base_ch * 2)
        self.conv3 = ConvBlock(base_ch * 2, base_ch * 4)
        self.conv4 = ConvBlock(base_ch * 4, base_ch * 8)
        self.conv5 = ConvBlock(base_ch * 8, base_ch * 16)

    def forward(self, x):
        x1 = self.conv1(x)
        x2 = self.conv2(F.max_pool2d(x1, 2))
        x3 = self.conv3(F.max_pool2d(x2, 2))
        x4 = self.conv4(F.max_pool2d(x3, 2))
        x5 = self.conv5(F.max_pool2d(x4, 2))
        return x1, x2, x3, x4, x5


class AttentionDecoder(nn.Module):
    def __init__(self, out_ch: int, base_ch: int):
        super().__init__()
        self.up1 = UpConv(base_ch * 16, base_ch * 8)
        self.att1 = AttentionGate(base_ch * 8, base_ch * 8, base_ch * 4)
        self.conv1 = ConvBlock(base_ch * 16, base_ch * 8)

        self.up2 = UpConv(base_ch * 8, base_ch * 4)
        self.att2 = AttentionGate(base_ch * 4, base_ch * 4, base_ch * 2)
        self.conv2 = ConvBlock(base_ch * 8, base_ch * 4)

        self.up3 = UpConv(base_ch * 4, base_ch * 2)
        self.att3 = AttentionGate(base_ch * 2, base_ch * 2, base_ch)
        self.conv3 = ConvBlock(base_ch * 4, base_ch * 2)

        self.up4 = UpConv(base_ch * 2, base_ch)
        self.att4 = AttentionGate(base_ch, base_ch, max(base_ch // 2, 1))
        self.conv4 = ConvBlock(base_ch * 2, base_ch)

        self.out = nn.Conv2d(base_ch, out_ch, 1)

    def forward(self, feats):
        x1, x2, x3, x4, x5 = feats
        x = self.up1(x5)
        x = self.conv1(torch.cat([self.att1(x4, x), x], dim=1))
        x = self.up2(x)
        x = self.conv2(torch.cat([self.att2(x3, x), x], dim=1))
        x = self.up3(x)
        x = self.conv3(torch.cat([self.att3(x2, x), x], dim=1))
        x = self.up4(x)
        x = self.conv4(torch.cat([self.att4(x1, x), x], dim=1))
        return self.out(x)


class CrossModalAttentionUNet(nn.Module):
    def __init__(
        self,
        out_ch: int = 3,
        base_ch: int = 16,
        fr_pretrained_path: str | None = None,
    ):
        super().__init__()
        self.rgb_encoder = Encoder(3, base_ch)
        self.ffa_a_encoder = Encoder(1, base_ch)
        self.ffa_v_encoder = Encoder(1, base_ch)
        self.fr_encoder = FRUNetFeatureEncoder(pretrained_path=fr_pretrained_path)
        channels = [base_ch, base_ch * 2, base_ch * 4, base_ch * 8, base_ch * 16]
        self.fr_adapters = nn.ModuleList(
            [
                FeatureAdapter(fr_ch, out_channels)
                for fr_ch, out_channels in zip(self.fr_encoder.feature_channels, channels)
            ]
        )
        self.fusions = nn.ModuleList([GatedFusion(ch, 4) for ch in channels])
        self.decoder = AttentionDecoder(out_ch, base_ch)

    def forward(self, x):
        if x.shape[1] < 5:
            raise ValueError(f"CrossModalAttentionUNet expects at least 5 channels, got {x.shape[1]}")
        rgb = x[:, 0:3]
        ffa_a = x[:, 3:4]
        ffa_v = x[:, 4:5]
        rgb_feats = self.rgb_encoder(rgb)
        a_feats = self.ffa_a_encoder(ffa_a)
        v_feats = self.ffa_v_encoder(ffa_v)
        fr_feats = [adapter(feature) for adapter, feature in zip(self.fr_adapters, self.fr_encoder(rgb))]
        fused = [
            fusion(r, a, v, fr)
            for fusion, r, a, v, fr in zip(self.fusions, rgb_feats, a_feats, v_feats, fr_feats)
        ]
        return self.decoder(fused)


class AttentionUNet(nn.Module):
    def __init__(self, in_ch: int, out_ch: int = 3, base_ch: int = 16):
        super().__init__()
        self.encoder = Encoder(in_ch, base_ch)
        self.decoder = AttentionDecoder(out_ch, base_ch)

    def forward(self, x):
        return self.decoder(self.encoder(x))


class CMAttentionWNet(nn.Module):
    def __init__(
        self,
        base_ch: int = 16,
        out_ch: int = 3,
        fr_pretrained_path: str | None = None,
    ):
        super().__init__()
        self.stage1 = CrossModalAttentionUNet(
            out_ch=out_ch,
            base_ch=base_ch,
            fr_pretrained_path=fr_pretrained_path,
        )
        self.stage2 = AttentionUNet(in_ch=5 + out_ch, out_ch=out_ch, base_ch=base_ch)

    def forward(self, x):
        coarse = self.stage1(x)
        refined_in = torch.cat([x, torch.sigmoid(coarse)], dim=1)
        refined = self.stage2(refined_in)
        return [coarse, refined]
