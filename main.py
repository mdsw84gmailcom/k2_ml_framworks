import yaml
import torch
from src.datasets import get_dataloaders
from src.model import SimpleNN, TinyCnn
import torch.nn as nn
import torch.optim as optim
from src.train import train_one_epoch
from src.evaluate import evaluate
from datetime import datetime
from src.utils import append_result_csv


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

    model_type = train_cfg.get("model_type", "simple")

    if model_type == "simple":
        model = SimpleNN(train_cfg["hidden_size"]).to(device)
    elif model_type == "cnn":
        model = TinyCnn().to(device)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    print(f"Model created ({model_type}) and moved to device")

    optimizer = optim.Adam(model.parameters(), lr=train_cfg["learning_rate"])
    loss_fn = nn.CrossEntropyLoss()

    final_loss = None
    final_acc = None

    epochs = train_cfg["epochs"]
    for epoch in range(1, epochs + 1):
        loss = train_one_epoch(model, train_loader, optimizer, loss_fn, device)
        acc = evaluate(model, test_loader, device)
        print(f"Epoch {epoch}/{epochs} - train_loss: {loss:.4f} - test_acc: {acc:.4f}")

        final_loss = loss
        final_acc = acc

    result_row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "epochs": train_cfg["epochs"],
        "batch_size": train_cfg["batch_size"],
        "learning_rate": train_cfg["learning_rate"],
        "hidden_size": train_cfg["hidden_size"],
        "final_train_loss": f"{final_loss:.4f}",
        "final_test_acc": f"{final_acc:.4f}",
        "device": device,
    }
    append_result_csv("runs/results.csv", result_row)
    print("Saved results to runs/results.csv")


if __name__ == "__main__":
    main()
