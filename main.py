import torch
import torch.optim as optim

import config
from src.dataset import get_loader
from src.model import CVAE
from src.train import train


def main():
    train_loader = get_loader(config.TRAIN_DIR, config.IMAGE_SIZE, batch_size=config.BATCH_SIZE)

    model = CVAE(latent_dim=config.LATENT_DIM).to(config.DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    epochs = config.EPOCHS

    for epoch in range(1, epochs + 1):
        print(f"Epoch {epoch}/{epochs}")
        train(model, train_loader, optimizer, config.DEVICE)

    PATH = config.MODEL_SAVE_PATH
    torch.save(model.state_dict(), PATH)

if __name__ == "__main__":
    main()
