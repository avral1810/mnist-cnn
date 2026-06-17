from pathlib import Path
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, transforms
import torch

MNIST_MEAN=(0.1307,)
MNIST_STD=(0.3081,)

def build_transform()->transforms.Compose:
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(MNIST_MEAN, MNIST_STD),
        ]
    )

def create_datasets(
        data_dir: str | Path="data/raw",
) -> tuple[datasets.MNIST, datasets.MNIST]:
    transform  = build_transform()
    train_dataset = datasets.MNIST(
        root=data_dir,
        train=True,
        transform=transform,
        download=True,
    )
    test_dataset = datasets.MNIST(
        root=data_dir,
        train=False,
        transform=transform,
        download=True,
    )
    return train_dataset, test_dataset 
    

def build_dataloaders(
        data_dir: str | Path="data/raw",
        batch_size: int=128,
        num_workers: int=0,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    train, test = create_datasets(data_dir)
    train, val = split_dataset(train, val_frac=0.1, seed=42)
    train_loader = DataLoader(
        dataset=train,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )
    test_loader = DataLoader(
        dataset=test,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    val_loader = DataLoader(
        dataset=val,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    return train_loader, val_loader, test_loader

def split_dataset(
    dataset: datasets.MNIST,
    val_frac: float=0.1,
    seed: int=42,
) -> tuple[Subset, Subset]:
    val_size = int(len(dataset) *(val_frac))
    train_size = len(dataset) - val_size
    generator = torch.Generator().manual_seed(seed)

    train, val = random_split(
        dataset,
        [train_size, val_size],
        generator=generator,
    )
    return train, val