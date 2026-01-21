from dataclasses import dataclass
from pathlib import Path

@dataclass
class CFG:
    # Đổi đúng đường dẫn dataset của bạn
    data_root: str = r"D:\BTL20251\LanAnh1\LanAnh"

    # Output
    run_dir: str = r"runs/exp1"

    # Train params
    img_size: int = 512
    batch_size: int = 4
    epochs: int = 10
    lr: float = 1e-4
    weight_decay: float = 1e-4
    num_workers: int = 4
    device: str = "cuda"   # "cuda" hoặc "cpu"
    seed: int = 42
