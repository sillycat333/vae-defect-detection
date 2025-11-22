import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

LATENT_DIM = 128
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
EPOCHS = 30
IMAGE_SIZE = 128

TRAIN_DIR = "data_ae/train"
MODEL_SAVE_PATH = "weights/ae.pth"
THRESHOLD = 0.007183
