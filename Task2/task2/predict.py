"""Generate Task2 probability maps from the trained CM-Attention-WNet."""
from pathlib import Path
import argparse

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from tqdm import tqdm

from model import CMAttentionWNet

HERE = Path(__file__).resolve().parent
DEFAULT_VAL_ROOT = HERE.parents[2] / "GAVE2_preliminary" / "validation"


def read_image(path: Path, mode: str) -> np.ndarray:
    arr = np.asarray(Image.open(path).convert(mode)).astype(np.float32) / 255.0
    if arr.ndim == 2:
        arr = arr[..., None]
    return arr


def to_tensor(arr: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(arr.transpose(2, 0, 1)).float()


def load_checkpoint(weights_dir: Path, device):
    best, latest = weights_dir / "best.pth", weights_dir / "latest.pth"
    path = best if best.exists() else latest
    if not path.exists():
        raise FileNotFoundError(f"No best.pth or latest.pth found in {weights_dir}")
    return torch.load(path, map_location=device), path


def parse_args():
    p = argparse.ArgumentParser(description="Generate raw Task2 probability maps.")
    p.add_argument("--val-root", type=Path, default=DEFAULT_VAL_ROOT)
    p.add_argument("--weights-dir", type=Path, default=HERE / "out")
    p.add_argument("--probability-dir", type=Path, default=HERE / "probabilities")
    p.add_argument("--image-size", type=int, nargs=2, default=[1024, 1536], metavar=("H", "W"))
    p.add_argument("--base-channels", type=int, default=None)
    p.add_argument("--threshold-mask", type=float, default=0.5)
    p.add_argument("--gpu-id", type=int, default=0)
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device(f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu")
    checkpoint, weights_path = load_checkpoint(args.weights_dir, device)
    ckpt_args = checkpoint.get("args", {})
    base_channels = args.base_channels or int(ckpt_args.get("base_channels", 16))
    model = CMAttentionWNet(base_ch=base_channels, out_ch=3).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    image_dir = args.val_root / "images"
    ffa_a_dir = args.val_root / "FFA_A"
    ffa_v_dir = args.val_root / "FFA_AV"
    mask_dir = args.val_root / "masks"
    args.probability_dir.mkdir(parents=True, exist_ok=True)
    image_size = tuple(args.image_size)
    print(f"Loaded weights: {weights_path}")
    print(f"Saving probability maps to: {args.probability_dir}")

    for image_path in tqdm(sorted(image_dir.glob("*.png")), desc="Task2 prediction"):
        paths = [ffa_a_dir / image_path.name, ffa_v_dir / image_path.name, mask_dir / image_path.name]
        if not all(path.exists() for path in paths):
            print(f"Warning: missing paired files for {image_path.name}, skip")
            continue
        rgb = read_image(image_path, "RGB")
        ffa_a = read_image(paths[0], "L")
        ffa_v = read_image(paths[1], "L")
        mask = read_image(paths[2], "L")
        original_h, original_w = rgb.shape[:2]
        support = mask[..., 0] > args.threshold_mask
        image_t = to_tensor(np.concatenate([rgb, ffa_a, ffa_v], axis=-1)).unsqueeze(0).to(device)
        mask_t = to_tensor(support[..., None].astype(np.float32)).unsqueeze(0).to(device)
        image_t = F.interpolate(image_t, size=image_size, mode="bilinear", align_corners=False) * F.interpolate(mask_t, size=image_size, mode="nearest")
        mask_t = F.interpolate(mask_t, size=image_size, mode="nearest")
        with torch.no_grad():
            pred = torch.sigmoid(model(image_t)[-1]) * mask_t
            pred = F.interpolate(pred, size=(original_h, original_w), mode="bilinear", align_corners=False)
        np.savez_compressed(args.probability_dir / f"{image_path.stem}.npz", probabilities=pred.squeeze(0).clamp(0, 1).cpu().numpy().astype(np.float32), support=support)


if __name__ == "__main__":
    main()
