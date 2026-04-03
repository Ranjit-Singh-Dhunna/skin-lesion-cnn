"""Train and validation image transforms for skin lesion datasets."""

import torchvision.transforms as T

# ImageNet normalization (standard for torchvision pretrained models)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_train_transforms(cfg: dict) -> T.Compose:
    """Resize, light augmentation, ToTensor, normalize."""
    size = cfg.get("image_size", 224)
    return T.Compose([
        T.Resize((size, size)),
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.RandomRotation(20),
        T.ColorJitter(brightness=0.2, contrast=0.2),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_val_transforms(cfg: dict) -> T.Compose:
    """Resize, ToTensor, normalize (no augmentation)."""
    size = cfg.get("image_size", 224)
    return T.Compose([
        T.Resize((size, size)),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
