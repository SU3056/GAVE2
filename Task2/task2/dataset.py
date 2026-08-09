from pathlib import Path
import random

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
import torch.nn.functional as F


def _read_float_image(path: Path, mode: str) -> np.ndarray:
    img = Image.open(path).convert(mode)
    arr = np.asarray(img).astype(np.float32) / 255.0
    if arr.ndim == 2:
        arr = arr[..., None]
    return arr


def _resize_tensor(tensor: torch.Tensor, size: tuple[int, int], nearest: bool = False) -> torch.Tensor:
    mode = "nearest" if nearest else "bilinear"
    kwargs = {} if nearest else {"align_corners": False}
    tensor = tensor.unsqueeze(0)
    tensor = F.interpolate(tensor, size=size, mode=mode, **kwargs)
    return tensor.squeeze(0)


class GAVE2FiveChannelDataset(Dataset):
    def __init__(
        self,
        root: str,
        stems: list[str] | None = None,
        image_size: tuple[int, int] | None = None,
        augment: bool = False,
    ):
        self.root = Path(root)
        self.image_dir = self.root / "images"
        self.ffa_a_dir = self.root / "FFA_A"
        self.ffa_v_dir = self.root / "FFA_AV"
        self.av_dir = self.root / "av"
        self.mask_dir = self.root / "masks"
        self.image_size = image_size
        self.augment = augment

        if stems is None:
            stems = self._find_complete_stems()
        self.stems = sorted(stems)
        if not self.stems:
            raise RuntimeError(f"No complete samples found in {self.root}")

    def _find_complete_stems(self) -> list[str]:
        image_stems = {p.stem for p in self.image_dir.glob("*.png")}
        required_dirs = [self.ffa_a_dir, self.ffa_v_dir, self.av_dir, self.mask_dir]
        for directory in required_dirs:
            image_stems &= {p.stem for p in directory.glob("*.png")}
        return sorted(image_stems)

    def __len__(self):
        return len(self.stems)

    def __getitem__(self, index):
        stem = self.stems[index]
        rgb = _read_float_image(self.image_dir / f"{stem}.png", "RGB")
        ffa_a = _read_float_image(self.ffa_a_dir / f"{stem}.png", "L")
        ffa_v = _read_float_image(self.ffa_v_dir / f"{stem}.png", "L")
        av = _read_float_image(self.av_dir / f"{stem}.png", "RGB")
        mask = _read_float_image(self.mask_dir / f"{stem}.png", "L")

        # Original annotation: R=artery, G=intersection/uncertain, B=vein.
        # Training target: [artery, full vessel tree, vein].
        artery = np.clip(av[..., 0:1] + av[..., 1:2], 0.0, 1.0)
        vessel = np.clip(av[..., 0:1] + av[..., 1:2] + av[..., 2:3], 0.0, 1.0)
        vein = np.clip(av[..., 2:3] + av[..., 1:2], 0.0, 1.0)
        target = np.concatenate([artery, vessel, vein], axis=-1)
        image = np.concatenate([rgb, ffa_a, ffa_v], axis=-1)

        image_t = torch.from_numpy(image.transpose(2, 0, 1)).float()
        target_t = torch.from_numpy(target.transpose(2, 0, 1)).float()
        mask_t = torch.from_numpy(mask.transpose(2, 0, 1)).float()
        mask_t = (mask_t > 0.5).float()

        if self.image_size is not None:
            image_t = _resize_tensor(image_t, self.image_size, nearest=False)
            target_t = _resize_tensor(target_t, self.image_size, nearest=True)
            mask_t = _resize_tensor(mask_t, self.image_size, nearest=True)

        if self.augment:
            if random.random() < 0.5:
                image_t = torch.flip(image_t, dims=[2])
                target_t = torch.flip(target_t, dims=[2])
                mask_t = torch.flip(mask_t, dims=[2])
            if random.random() < 0.5:
                image_t = torch.flip(image_t, dims=[1])
                target_t = torch.flip(target_t, dims=[1])
                mask_t = torch.flip(mask_t, dims=[1])
            if random.random() < 0.5:
                image_t = torch.rot90(image_t, 2, dims=[1, 2])
                target_t = torch.rot90(target_t, 2, dims=[1, 2])
                mask_t = torch.rot90(mask_t, 2, dims=[1, 2])

        image_t = image_t * mask_t
        target_t = target_t * mask_t
        return {
            "image": image_t,
            "target": target_t,
            "mask": mask_t,
            "stem": stem,
        }
