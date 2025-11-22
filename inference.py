import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

import config
from src.model import CVAE


def load_model(model_path):
    device = config.DEVICE
    model = CVAE(latent_dim=config.LATENT_DIM).to(device)
    model.load_state_dict(torch.load(model_path, weights_only=False))
    return model

def process_image(image_path):
    device = config.DEVICE
    transform = transforms.Compose([
        transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
        transforms.ToTensor(),
    ])
    image = Image.open(image_path).convert("RGB")
    return transform(image).unsqueeze(0).to(device)

def main():
    if len(sys.argv) < 2:
        sys.exit("Provide arg")
    
    model = load_model(config.MODEL_SAVE_PATH)
    image_tensor = process_image(sys.argv[1])

    with torch.no_grad():
        reconstructed, _, _ = model(image_tensor)
    anomaly_map = torch.abs(image_tensor - reconstructed).mean(dim=1, keepdim=True)

    anomaly_map = anomaly_map.squeeze().cpu().numpy()
    anomaly_map = (anomaly_map - anomaly_map.min()) / (anomaly_map.max() - anomaly_map.min())


    orig_np = image_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
    recon_np = reconstructed.squeeze(0).permute(1, 2, 0).cpu().numpy()


    fig, axs = plt.subplots(1, 3, figsize=(12, 4))

    axs[0].imshow(orig_np)
    axs[0].set_title("Original Image")
    axs[0].axis("off")

    axs[1].imshow(recon_np)
    axs[1].set_title("Reconstructed Image")
    axs[1].axis("off")

    axs[2].imshow(orig_np) 
    axs[2].imshow(anomaly_map, cmap='jet', alpha=0.5)
    axs[2].set_title("Anomaly Heatmap")
    axs[2].axis("off")
    plt.tight_layout()
    plt.show()

    mse_loss = torch.mean((reconstructed - image_tensor) ** 2).item()
    print(f"Reconstruction Error (MSE): {mse_loss:.6f}")
    if (mse_loss > config.THRESHOLD):
        print ("DEFECT")
    else:
        print ("NORMAL")

main()
