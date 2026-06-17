from digit_classifier.model import MNISTClassifier
from torch import nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader
import torch 

def train_one_epoch(
    model: MNISTClassifier,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: Optimizer,
    device: torch.device,
) -> float:
    model.train()
    train_loss = 0.0
    for x, y in dataloader:
        x = x.to(device)
        y = y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * x.size(0)
    return train_loss / len(dataloader.dataset)
