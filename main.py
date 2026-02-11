import yaml
import torch
from src.datasets import get_dataloaders
from src.model import SimpleNN
import torch.nn as nn
import torch.optim as optim
from src.train import train_one_epoch
from src.evaluate import evaluate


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

    model = SimpleNN(train_cfg["hidden_size"]).to(device)
    print("Model created and moved to device")

    optimizer = optim.Adam(model.parameters(), lr=train_cfg["learning_rate"])
    loss_fn = nn.CrossEntropyLoss()

    epochs = train_cfg["epochs"]
    for epoch in range(1, epochs + 1):
        loss = train_one_epoch(model, train_loader, optimizer, loss_fn, device)
        acc = evaluate(model, test_loader, device)
        print(f"Epoch {epoch}/{epochs} - train_loss: {loss:.4f} - test_acc: {acc:.4f}")


if __name__ == "__main__":
    main()
