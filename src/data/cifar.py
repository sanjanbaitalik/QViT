"""CIFAR-100 data-loader builder."""

from torch.utils.data import DataLoader
from torchvision import datasets

from .transforms import get_train_transform, get_test_transform


def get_cifar100_loaders(
    data_root: str = "./data",
    batch_size: int = 128,
    num_workers: int = 4,
    img_size: int = 224,
    pin_memory: bool = True,
):
    """Return ``(train_loader, test_loader)`` for CIFAR-100.

    Parameters
    ----------
    data_root : str
        Root directory where the dataset is (or will be) stored.
    batch_size : int
        Mini-batch size.
    num_workers : int
        Number of data-loading workers.
    img_size : int
        Input image size (images are resized to this).
    pin_memory : bool
        Pin memory for faster GPU transfer.

    Returns
    -------
    tuple[DataLoader, DataLoader]
    """
    train_tf = get_train_transform(img_size=img_size, dataset="cifar100")
    test_tf = get_test_transform(img_size=img_size, dataset="cifar100")

    train_ds = datasets.CIFAR100(
        root=data_root, train=True, download=True, transform=train_tf
    )
    test_ds = datasets.CIFAR100(
        root=data_root, train=False, download=True, transform=test_tf
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, test_loader
