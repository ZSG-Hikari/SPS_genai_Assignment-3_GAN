from torchvision import datasets, transforms
from torch.utils.data import DataLoader

def mnist_loader(root="./data", batch_size=128, num_workers=2, train=True):
    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    ds = datasets.MNIST(root=root, train=train, download=True, transform=tfm)
    return DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, drop_last=True)
