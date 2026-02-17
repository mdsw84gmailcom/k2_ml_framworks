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
