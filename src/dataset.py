from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def get_loader(data_dir, image_size=128, batch_size=64, num_workers=4):
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
    ])
    try:
        dataset = datasets.ImageFolder(data_dir, transform=transform)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
        return dataloader
    except:
        print("data_dir not found")

