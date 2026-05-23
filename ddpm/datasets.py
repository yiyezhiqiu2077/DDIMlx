from torch.utils.data import DataLoader
from torchvision import datasets,transforms
def get_cifar10_dataloader(
   data_dir="./data",
   batch_size=128,
   image_size=32,
    num_workers=2,
        train=True,
):
    transform=transforms.Compose(
        [transforms.Resize(image_size),
         transforms.ToTensor(),
         transforms.Lambda(lambda x:x*2.0-1.0),
         ])
    dataset=datasets.CIFAR10(
        root=data_dir,
        train=train,
        download=True,
        transform=transform,
    )
    dataloader=DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train,
        num_workers=num_workers,
        pin_memory=True,
    )
    return dataloader
