import torch
from torch import nn
from torch.utils.data import DataLoader

from digit_classifier.model import MNISTClassifier


def evaluate(
    model: MNISTClassifier,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in dataloader:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)
            total_loss += loss.item() * x.size(0)
    avg_loss = total_loss / total
    accuracy = correct / total
    return avg_loss, accuracy
            