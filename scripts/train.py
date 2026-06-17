import torch
from torch import nn
from torch.optim import Adam
from time import perf_counter

from digit_classifier import MNISTClassifier, build_dataloaders, evaluate, train_one_epoch
from digit_classifier.utils import time_execution



@time_execution
def main():
    device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
    )

    batch_size= 1024

    train_loader, val_loader, test_loader = build_dataloaders(batch_size=batch_size)

    model = MNISTClassifier()
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=1e-3)
    model = model.to(device)

    epochs = 100
    print(f"Using device: {device}")
    for epoch in range(epochs):
        start = perf_counter()
        train_loss = train_one_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
        )
        val_loss, val_accuracy = evaluate(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device,
        )
        end = perf_counter() - start
        if epoch < 5 or epoch % 10 == 0:
            print(
                f"Epoch {epoch + 1}/{epochs} | "
                f"train_loss={train_loss:.4f} | "
                f"val_loss={val_loss:.4f} | "
                f"val_accuracy={val_accuracy:.2%} | "
                f"completed in {end:.2f} seconds"
            )
    test_loss, test_accuracy = evaluate(
            model=model,
            dataloader=test_loader,
            criterion=criterion,
            device=device,
        )
    print(
        f"TEST\n"
        f"train_loss={train_loss:.4f} | "
        f"test_loss={test_loss:.4f} | "
        f"test_accuracy={test_accuracy:.2%}"
    )
if __name__ == "__main__":
    main()
