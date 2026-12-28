"""Dataset metadata and explicit download boundaries."""
DATASETS = {
    "cifar10": {"channels": 3, "height": 32, "width": 32, "classes": 10,
                "mean": [.4914, .4822, .4465], "std": [.2470, .2435, .2616]},
    "mnist": {"channels": 1, "height": 28, "width": 28, "classes": 10,
              "mean": [.1307], "std": [.3081]},
}


def raw_dataset(name, root, train, download=False):
    from torchvision.datasets import CIFAR10, MNIST
    return {"cifar10": CIFAR10, "mnist": MNIST}[name](root=str(root), train=train, download=download)
