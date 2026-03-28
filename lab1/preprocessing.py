from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
from utils import inspect_dataset
def get_dataloaders(batch_size, num_workers=0, pin_memory = False):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    train_transform_augmentation = transforms.Compose([
        transforms.RandomRotation(15),      # Rotating 15 degrees
        transforms.RandomAffine(0, translate=(0.1, 0.1)), # przesuniecie
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    train_dataset = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(root="./data", train=False, download=True, transform=transform)

    # train_dataset = Subset(train_dataset, range(100))
    # test_dataset = Subset(test_dataset, range(30))

    # inspect_dataset(train_dataset)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_memory)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)

    return train_loader, test_loader

