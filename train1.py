import random
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models
from tqdm import tqdm

from config import CFG
from utils import set_seed, ensure_dir


def remove_class_indices(imagefolder_ds, remove_class="unknown"):
    """Return indices excluding remove_class."""
    if remove_class in imagefolder_ds.class_to_idx:
        bad_idx = imagefolder_ds.class_to_idx[remove_class]
        return [i for i, (_, y) in enumerate(imagefolder_ds.samples) if y != bad_idx]
    return list(range(len(imagefolder_ds)))


def limit_per_class(imagefolder_ds, indices, max_per_class=1000, seed=42):
    """Sample up to max_per_class per class from given indices."""
    random.seed(seed)
    cls_to_indices = defaultdict(list)
    for i in indices:
        _, y = imagefolder_ds.samples[i]
        cls_to_indices[y].append(i)

    chosen = []
    for y, idxs in cls_to_indices.items():
        random.shuffle(idxs)
        chosen.extend(idxs[:max_per_class])

    random.shuffle(chosen)
    return chosen


def sample_total_balanced(imagefolder_ds, indices, total=1000, seed=42):
    """
    Sample ~total images in a roughly class-balanced way.
    If a class has fewer images than quota, it will take all it can and redistribute.
    """
    random.seed(seed)
    cls_to_indices = defaultdict(list)
    for i in indices:
        _, y = imagefolder_ds.samples[i]
        cls_to_indices[y].append(i)

    for y in cls_to_indices:
        random.shuffle(cls_to_indices[y])

    classes = sorted(cls_to_indices.keys())
    k = len(classes)
    if k == 0:
        return []

    base = total // k
    remainder = total % k

    chosen = []
    # First pass: take base (+1 for remainder classes)
    for idx, y in enumerate(classes):
        quota = base + (1 if idx < remainder else 0)
        take = min(quota, len(cls_to_indices[y]))
        chosen.extend(cls_to_indices[y][:take])
        cls_to_indices[y] = cls_to_indices[y][take:]  # remove used

    # Second pass: if not enough, fill from remaining pool
    if len(chosen) < total:
        pool = []
        for y in classes:
            pool.extend(cls_to_indices[y])
        random.shuffle(pool)
        need = total - len(chosen)
        chosen.extend(pool[:need])

    random.shuffle(chosen)
    return chosen[:total]


def get_used_classes(imagefolder_ds, indices):
    """Return sorted unique class names present in indices."""
    idx_to_class = {v: k for k, v in imagefolder_ds.class_to_idx.items()}
    present_class_idxs = sorted({imagefolder_ds.samples[i][1] for i in indices})
    return [idx_to_class[i] for i in present_class_idxs]


def main():
    cfg = CFG()
    set_seed(cfg.seed)
    ensure_dir(cfg.run_dir)

    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")

    train_tf = transforms.Compose([
        transforms.Resize((cfg.img_size, cfg.img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    val_tf = transforms.Compose([
        transforms.Resize((cfg.img_size, cfg.img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_full = datasets.ImageFolder(root=str(Path(cfg.data_root) / "train"), transform=train_tf)
    val_full = datasets.ImageFolder(root=str(Path(cfg.data_root) / "val"), transform=val_tf)

    print("Original classes:", train_full.classes)
    print("Original train images:", len(train_full))
    print("Original val images:", len(val_full))

    # ---- TRAIN: remove unknown + limit 1000/class ----
    train_keep = remove_class_indices(train_full, remove_class="unknown")
    train_indices = limit_per_class(train_full, train_keep, max_per_class=1000, seed=cfg.seed)

    # ---- VAL: remove unknown + sample TOTAL ~1000 ----
    val_keep = remove_class_indices(val_full, remove_class="unknown")
    val_indices = sample_total_balanced(val_full, val_keep, total=1000, seed=cfg.seed)

    train_ds = Subset(train_full, train_indices)
    val_ds = Subset(val_full, val_indices)

    used_classes = get_used_classes(train_full, train_indices)
    num_classes = len(used_classes)

    print("\nAfter filtering/sampling:")
    print("Used classes (train):", used_classes)
    print("Num classes:", num_classes)
    print("Train images:", len(train_ds))
    print("Val images (total):", len(val_ds))

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
    )

    print("Train batches/epoch:", len(train_loader))
    print("Val batches/epoch:", len(val_loader))

    model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    best_val_acc = 0.0
    best_path = Path(cfg.run_dir) / "best.pt"

    for epoch in range(1, cfg.epochs + 1):
        # ---- Train ----
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0

        for x, y in tqdm(train_loader, desc=f"Epoch {epoch}/{cfg.epochs} [Train]"):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * x.size(0)
            train_correct += (logits.argmax(1) == y).sum().item()
            train_total += x.size(0)

        train_loss /= max(train_total, 1)
        train_acc = train_correct / max(train_total, 1)

        # ---- Val ----
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for x, y in tqdm(val_loader, desc=f"Epoch {epoch}/{cfg.epochs} [Val]"):
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)

                logits = model(x)
                loss = criterion(logits, y)

                val_loss += loss.item() * x.size(0)
                val_correct += (logits.argmax(1) == y).sum().item()
                val_total += x.size(0)

        val_loss /= max(val_total, 1)
        val_acc = val_correct / max(val_total, 1)

        print(
            f"Epoch {epoch}: "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {"model_state": model.state_dict(), "classes": used_classes, "img_size": cfg.img_size},
                best_path,
            )
            print(f"✅ Saved best model to {best_path} (val_acc={best_val_acc:.4f})")

    print("\nTraining finished.")
    print("Best val accuracy:", best_val_acc)


if __name__ == "__main__":
    main()
