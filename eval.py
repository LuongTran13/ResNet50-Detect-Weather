import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix

from config import CFG

def main():
    cfg = CFG()
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")

    ckpt_path = Path(cfg.run_dir) / "best.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu")
    classes = ckpt["classes"]
    img_size = ckpt["img_size"]
    num_classes = len(classes)

    tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])

    val_ds = datasets.ImageFolder(root=str(Path(cfg.data_root) / "val"), transform=tf)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)

    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model.load_state_dict(ckpt["model_state"])
    model = model.to(device)
    model.eval()

    y_true, y_pred = [], []

    with torch.no_grad():
        for x, y in val_loader:
            x = x.to(device)
            logits = model(x)
            pred = logits.argmax(1).cpu().tolist()
            y_pred.extend(pred)
            y_true.extend(y.tolist())

    print("Classes:", classes)
    print("\nClassification report:\n")
    print(classification_report(y_true, y_pred, target_names=classes, digits=4))
    print("Confusion matrix:\n")
    print(confusion_matrix(y_true, y_pred))

if __name__ == "__main__":
    main()
