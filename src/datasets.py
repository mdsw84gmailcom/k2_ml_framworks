from torchvision import datasets, transforms
from torch.utils.data import DataLoader


def get_dataloaders(batch_size):
    # === Dataset: CIFAR-10 with augmention ===
    # CIFAR-10 images are 32x32 RGB (3 channels).

    # === AUGMENTION: only applied to training set ===
    train_transform = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ]
    )

    # No augmentation for test set
    test_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(
                (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)  # mean  # std
            ),
        ]
    )

    train_dataset = datasets.CIFAR10(
        root="data", train=True, download=True, transform=train_transform
    )
    test_dataset = datasets.CIFAR10(
        root="data", train=False, download=True, transform=test_transform
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)

    return train_loader, test_loader
