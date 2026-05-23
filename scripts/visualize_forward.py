import sys
from pathlib import Path

import torch
from torchvision.utils import save_image
PROJECT_ROOT=Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))
from ddpm.datasets import get_cifar10_dataloader
from ddpm.diffusion import  GaussianDiffusion
def main():
    device="cuda" if torch.cuda.is_available() else "cpu"
    output_dir=PROJECT_ROOT/"outputs"
    output_dir.mkdir(exist_ok=True)
    dataloader=get_cifar10_dataloader(
        data_dir=str(PROJECT_ROOT/"data"),
        batch_size=8,
        image_size=32,
        num_workers=0,
        train=True,
    )
    images,labels=next(iter(dataloader))
    images=images.to(device)
    diffusion=GaussianDiffusion(
        timesteps=1000,
        beta_start=1e-4,
        beta_end=0.02,
        device=device
    )
    steps=[0,50,100,200,400,600,800,999]
    all_images=[]
    for step in steps:
        t=torch.full(
            size=(images.shape[0],),
            fill_value=step,
            device=device,
            dtype=torch.long,
        )
        noise_images,noise=diffusion.sample(images,t)
        all_images.append(noise_images)
    grid=torch.cat(all_images,dim=0)
    grid=(grid+1)/2
    grid=torch.clamp(grid,0.0,1.0)
    save_path=output_dir/"forward_images.png"
    save_image(
        grid,
        save_path,
        nrow=8,
    )
    print("Save to:",save_path)
    print("Timesteps:",steps)
if __name__=="__main__":
        main()

