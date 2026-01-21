import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
from pathlib import Path

from config import CFG

def main():
    cfg = CFG()
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")

    ckpt_path = Path(cfg.run_dir) / "best.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu")
    classes = ckpt["classes"]
    img_size = ckpt["img_size"]
    num_classes = len(classes)

    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model.load_state_dict(ckpt["model_state"])
    model = model.to(device)
    model.eval()

    tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])

    img_path = r"D:\BTL20251\LanAnh1\Test\nang.jpg"  # đổi đường dẫn ảnh bạn muốn test
    img = Image.open(img_path).convert("RGB")
    x = tf(img).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(x)
        prob = torch.softmax(logits, dim=1)[0]
        idx = int(prob.argmax())
        print("Prediction:", classes[idx], " | confidence:", float(prob[idx]))

if __name__ == "__main__":
    main()
