import matplotlib.pyplot as plt
from collections import Counter

from torchvision import datasets, transforms


def main():
    ds = datasets.CIFAR10(
        root="data",
        train=True,
        download=True,
        transform=transforms.ToTensor(),
    )

    print("dataset:", ds)
    print("Num samples:", len(ds))
    print("Classes:", ds.classes)

    # 1) Show a few images
    fig, axes = plt.subplots(4, 4, figsize=(8, 8))
    for i, ax in enumerate(axes.flat):
        x, y = ds[i]
        img = x.permute(1, 2, 0)
        ax.imshow(img)
        ax.axis("off")
    plt.suptitle("CIFAR-10 sample images", fontsize=9)
    plt.tight_layout()
    plt.show()

    # 2) Class distributio
    labels = [ds[i][1] for i in range(len(ds))]
    counts = Counter(labels)

    names = [ds.classes[i] for i in range(10)]
    values = [counts[i] for i in range(10)]

    plt.figure(figsize=(10, 4))
    plt.bar(names, values)
    plt.xticks(rotation=30, ha="right")
    plt.title("CIFAR-10 class distribution (train set)")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
