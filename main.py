import yaml
import torch
from src.datasets import get_dataloaders


def main():
    with open("params.yaml", "r", encoding="utf-8") as f:
        params = yaml.safe_load(f)

    train_cfg = params["train"]
    print("Loaded params:")
    print(train_cfg)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Training will run on device:", device)

    if device == "cuda":
        print("Gpu:", torch.cuda.get_device_name(0))

    train_loader, test_loader = get_dataloaders(train_cfg["batch_size"])

    # Sanity check
    x, y = next(iter(train_loader))
    print("One batch shape:", x.shape, y.shape)


if __name__ == "__main__":
    main()
