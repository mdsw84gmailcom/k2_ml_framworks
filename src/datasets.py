from torchvision import datasets, transforms
from torch.utils.data import DataLoader


def get_dataloaders(batch_size):
    # === Dataset Switch: MNIST -> CIFAR-10 ===
    # CIFAR-10 images are 32x32 RGB (3 channels).
    # Normalization values are standard per-channel
    # mean and std computed from  the CIFAR-10 training set.
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(
                (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)  # mean  # std
            ),
        ]
    )

    train_dataset = datasets.CIFAR10(
        root="data", train=True, download=True, transform=transform
    )
    test_dataset = datasets.CIFAR10(
        root="data", train=False, download=True, transform=transform
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)

    return train_loader, test_loader
