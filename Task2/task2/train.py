import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import GAVE2FiveChannelDataset
from losses import SegmentationLoss, masked_dice_score
from model import CMAttentionWNet


HERE = Path(__file__).resolve().parent
DEFAULT_FR_WEIGHTS = HERE.parent / "FR-UNet-master" / "pretrained_weights" / "DRIVE" / "checkpoint-epoch40.pth"


def parse_args():
    parser = argparse.ArgumentParser(description="Train CM-Attention-WNet on GAVE2 five-channel inputs.")
    parser.add_argument("--train-root", type=str, default=str(HERE.parents[2] / "GAVE2_preliminary" / "training"))
    parser.add_argument("--output-dir", type=str, default=str(HERE / "out"))
    parser.add_argument("--image-size", type=int, nargs=2, default=[1024, 1536], metavar=("H", "W"))
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument("--fr-pretrained-weights", type=str, default=str(DEFAULT_FR_WEIGHTS))
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--fr-learning-rate", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--stage1-weight", type=float, default=0.4)
    parser.add_argument("--early-stopping-patience", type=int, default=10)
    parser.add_argument("--min-delta", type=float, default=1e-6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--resume", type=str, default=None)
    return parser.parse_args()


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def split_stems(root: str, val_ratio: float, seed: int):
    dataset = GAVE2FiveChannelDataset(root)
    stems = dataset.stems
    rng = random.Random(seed)
    rng.shuffle(stems)
    n_val = max(1, int(round(len(stems) * val_ratio))) if len(stems) > 1 else 0
    val_stems = sorted(stems[:n_val])
    train_stems = sorted(stems[n_val:])
    return train_stems, val_stems


def make_loader(root, stems, image_size, augment, batch_size, num_workers, shuffle):
    dataset = GAVE2FiveChannelDataset(root, stems=stems, image_size=image_size, augment=augment)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=shuffle and len(dataset) >= batch_size,
    )


def run_epoch(model, loader, criterion, optimizer, scaler, device, stage1_weight, train: bool):
    model.train(train)
    total_loss = 0.0
    dice_sum = torch.zeros(3, device=device)
    n_batches = 0
    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for batch in tqdm(loader, leave=False):
            image = batch["image"].to(device, non_blocking=True)
            target = batch["target"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)

            if train:
                optimizer.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=scaler is not None):
                coarse, refined = model(image)
                loss = stage1_weight * criterion(coarse, target, mask) + criterion(refined, target, mask)

            if train:
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            total_loss += loss.detach().item()
            dice_sum += masked_dice_score(refined.detach(), target, mask)
            n_batches += 1

    mean_loss = total_loss / max(n_batches, 1)
    mean_dice = (dice_sum / max(n_batches, 1)).detach().cpu().tolist()
    return mean_loss, mean_dice


def save_checkpoint(path, model, optimizer, epoch, best_score, epochs_without_improvement, args):
    torch.save(
        {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "best_score": best_score,
            "epochs_without_improvement": epochs_without_improvement,
            "args": vars(args),
        },
        path,
    )


def main():
    args = parse_args()
    seed_everything(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_stems, val_stems = split_stems(args.train_root, args.val_ratio, args.seed)
    image_size = tuple(args.image_size) if args.image_size else None
    with open(output_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump({**vars(args), "train_stems": train_stems, "val_stems": val_stems}, f, indent=2)

    train_loader = make_loader(args.train_root, train_stems, image_size, True, args.batch_size, args.num_workers, True)
    val_loader = make_loader(args.train_root, val_stems, image_size, False, args.batch_size, args.num_workers, False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CMAttentionWNet(
        base_ch=args.base_channels,
        out_ch=3,
        fr_pretrained_path=args.fr_pretrained_weights,
    ).to(device)
    criterion = SegmentationLoss().to(device)
    fr_prefix = "stage1.fr_encoder.fr_unet."
    fr_parameters = []
    new_parameters = []
    for name, parameter in model.named_parameters():
        if name.startswith(fr_prefix):
            fr_parameters.append(parameter)
        else:
            new_parameters.append(parameter)
    optimizer = torch.optim.AdamW(
        [
            {"params": new_parameters, "lr": args.learning_rate},
            {"params": fr_parameters, "lr": args.fr_learning_rate},
        ],
        weight_decay=args.weight_decay,
    )
    scaler = torch.cuda.amp.GradScaler() if args.amp and device.type == "cuda" else None

    start_epoch = 1
    best_score = -1.0
    epochs_without_improvement = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch = checkpoint["epoch"] + 1
        best_score = checkpoint.get("best_score", best_score)
        epochs_without_improvement = checkpoint.get("epochs_without_improvement", 0)

    log_path = output_dir / "history.csv"
    if not log_path.exists():
        log_path.write_text("epoch,train_loss,val_loss,val_dice_a,val_dice_vessel,val_dice_v,mean_dice\n", encoding="utf-8")

    for epoch in range(start_epoch, args.epochs + 1):
        print(f"Epoch {epoch}/{args.epochs}")
        train_loss, _ = run_epoch(model, train_loader, criterion, optimizer, scaler, device, args.stage1_weight, train=True)
        val_loss, val_dice = run_epoch(model, val_loader, criterion, optimizer, None, device, args.stage1_weight, train=False)
        mean_dice = float(sum(val_dice) / len(val_dice))

        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"{epoch},{train_loss:.6f},{val_loss:.6f},{val_dice[0]:.6f},{val_dice[1]:.6f},{val_dice[2]:.6f},{mean_dice:.6f}\n")

        print(
            f"  train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"dice[A,Vessel,V]=[{val_dice[0]:.4f}, {val_dice[1]:.4f}, {val_dice[2]:.4f}]"
        )
        if mean_dice > best_score + args.min_delta:
            best_score = mean_dice
            epochs_without_improvement = 0
            save_checkpoint(output_dir / "best.pth", model, optimizer, epoch, best_score, epochs_without_improvement, args)
            print(f"  saved best checkpoint, mean_dice={best_score:.4f}")
        else:
            epochs_without_improvement += 1
            print(
                f"  no improvement for {epochs_without_improvement}/"
                f"{args.early_stopping_patience} epochs"
            )
        save_checkpoint(output_dir / "latest.pth", model, optimizer, epoch, best_score, epochs_without_improvement, args)
        if epochs_without_improvement >= args.early_stopping_patience:
            print(
                f"Early stopping: validation mean Dice did not improve for "
                f"{args.early_stopping_patience} consecutive epochs."
            )
            break


if __name__ == "__main__":
    main()
