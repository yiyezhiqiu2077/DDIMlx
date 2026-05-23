import sys
from pathlib import Path

import torch
from torch.optim import Adam
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from ddpm.datasets import get_cifar10_dataloader
from ddpm.diffusion import GaussianDiffusion
from ddpm.unet import SimpleUnet
from ddpm.loss import p_losses


def main():
    # =========================
    # 1. 基本配置
    # =========================
    device = "cuda" if torch.cuda.is_available() else "cpu"

    epochs = 120
    batch_size = 128
    image_size = 32
    learning_rate = 1e-4
    timesteps = 1000

    save_every = 20

    checkpoint_dir = PROJECT_ROOT / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)

    # =========================
    # 2. 数据集
    # =========================
    dataloader = get_cifar10_dataloader(
        data_dir=str(PROJECT_ROOT / "data"),
        batch_size=batch_size,
        image_size=image_size,
        num_workers=0,
        train=True,
    )

    # =========================
    # 3. 模型
    # =========================
    model = SimpleUnet(
        image_channels=3,
        base_channels=64,
        time_emb_dim=128,
    ).to(device)

    # =========================
    # 4. diffusion 工具
    # =========================
    diffusion = GaussianDiffusion(
        timesteps=timesteps,
        beta_start=1e-4,
        beta_end=0.02,
        device=device,
    )

    # =========================
    # 5. 优化器
    # =========================
    optimizer = Adam(
        model.parameters(),
        lr=learning_rate,
    )

    # =========================
    # 6. 训练循环
    # =========================
    global_step = 0

    for epoch in range(1, epochs + 1):
        model.train()

        progress_bar = tqdm(
            dataloader,
            desc=f"Epoch {epoch}/{epochs}",
        )

        total_loss = 0.0

        for images, labels in progress_bar:
            images = images.to(device)

            batch_size_current = images.shape[0]

            t = torch.randint(
                low=0,
                high=timesteps,
                size=(batch_size_current,),
                device=device,
                dtype=torch.long,
            )

            loss = p_losses(
                model=model,
                diffusion=diffusion,
                x_start=images,
                t=t,
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            global_step += 1

            progress_bar.set_postfix(
                loss=loss.item(),
            )

        avg_loss = total_loss / len(dataloader)

        print(f"Epoch [{epoch}/{epochs}] average loss: {avg_loss:.6f}")

        if epoch % save_every == 0 or epoch == epochs:
            save_path = checkpoint_dir / f"ddpm_epoch_{epoch}.pt"

            torch.save(
                {
                    "epoch": epoch,
                    "global_step": global_step,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "avg_loss": avg_loss,
                },
                save_path,
            )

            print("Saved checkpoint to:", save_path)


if __name__ == "__main__":
    main()