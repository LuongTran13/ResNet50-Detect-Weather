import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path

from config import CFG


def main():
    cfg = CFG()
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")

    # ---- Load model ----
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

    # ---- Transform ----
    tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    # ---- Load image ----
    #img_path = r"D:\BTL20251\LanAnh1\Test\nang.jpg"
    #img_path = r"D:\BTL20251\LanAnh1\Test\mua.jpg" 
    img_path = r"D:\BTL20251\LanAnh1\Test\suongmu.jpg" 
    #img_path = r"D:\BTL20251\LanAnh1\Test\tuyet.jpg"   
    img = Image.open(img_path).convert("RGB")
    x = tf(img).unsqueeze(0).to(device)

    # ---- Inference ----
    with torch.no_grad():
        logits = model(x)
        prob = torch.softmax(logits, dim=1)[0]
        idx = int(prob.argmax())
        label = classes[idx]
        confidence = float(prob[idx]) * 100

    # ---- Draw result on image ----
    draw = ImageDraw.Draw(img)

    text = f"Weather: {label} ({confidence:.1f}%)"

    # Font mặc định (chạy trên mọi máy)
    try:
        font = ImageFont.truetype("arial.ttf", 28)
    except:
        font = ImageFont.load_default()

    # Vẽ nền chữ cho dễ nhìn
    text_size = draw.textbbox((0, 0), text, font=font)
    x1, y1, x2, y2 = text_size
    draw.rectangle([10, 10, 10 + (x2-x1) + 10, 10 + (y2-y1) + 10], fill=(0, 0, 0))
    draw.text((15, 15), text, fill=(255, 255, 255), font=font)

    # ---- Save & show ----
    out_path = Path("output_prediction.jpg")
    img.save(out_path)
    img.show()

    print("Prediction:", label)
    print(f"Confidence: {confidence:.2f}%")
    print("Saved result to:", out_path.resolve())


if __name__ == "__main__":
    main()

