"""Image transforms for training and evaluation."""

from torchvision import transforms


# CIFAR-100 images are 32x32.  We resize to 224 for ViT compatibility.
CIFAR_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR_STD = (0.2675, 0.2565, 0.2761)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_train_transform(img_size: int = 224, dataset: str = "cifar100"):
    """Return training transform with random crop, flip, and normalisation."""
    mean, std = _stats(dataset)
    return transforms.Compose([
        transforms.Resize(img_size),
        transforms.RandomCrop(img_size, padding=img_size // 8),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


def get_test_transform(img_size: int = 224, dataset: str = "cifar100"):
    """Return evaluation transform (resize + normalise only)."""
    mean, std = _stats(dataset)
    return transforms.Compose([
        transforms.Resize(img_size),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


def _stats(dataset: str):
    if dataset.lower().startswith("cifar"):
        return CIFAR_MEAN, CIFAR_STD
    return IMAGENET_MEAN, IMAGENET_STD
