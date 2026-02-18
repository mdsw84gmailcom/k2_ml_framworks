import torch.nn as nn


class SimpleNN(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()

        # === Input Switch: MNIST -> CIFAR-10 ===
        # Mnist: 1x28x28 = 784
        # CIFAR-10: 3x32x32 = 3072
        in_features = 3 * 32 * 32

        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 10),
        )

    def forward(self, x):
        return self.net(x)


# =========================================
# New model: TinyCNN for CIFAR-10
# ========================================


class TinyCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)
