import argparse
import sys
import time
from pathlib import Path

import torch
from torchvision.utils import save_image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from ddpm.diffusion import GaussianDiffusion
from ddpm.unet import SimpleUnet


def parse_args():
    parser = argparse.ArgumentParser(description="Compare DDPM 1000-step sampling and DDIM sampling time.")
    parser.add_argument("--checkpoint", type=str, default=str(PROJECT_ROOT / "checkpoints" / "ddpm_epoch_120.pt"))
    parser.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "outputs" / "compare_sampling"))
    parser.add_argument("--num-samples", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=32)
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--ddim-steps", type=int, default=50)
    parser.add_argument("--eta", type=float, default=0.0)
    parser.add_argument("--base-channels", type=int, default=64)
    parser.add_argument("--time-emb-dim", type=int, default=128)
    return parser.parse_args()


def cuda_sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


@torch.no_grad()
def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model = SimpleUnet(
        image_channels=3,
        base_channels=args.base_channels,
        time_emb_dim=args.time_emb_dim,
    ).to(device)

    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    diffusion = GaussianDiffusion(
        timesteps=args.timesteps,
        beta_start=1e-4,
        beta_end=0.02,
        device=device,
    )

    shape = (args.num_samples, 3, args.image_size, args.image_size)

    # -------------------------
    # DDPM full ancestral sample
    # -------------------------
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    cuda_sync()
    start = time.perf_counter()
    ddpm_samples = diffusion.p_sample_loop(
        model=model,
        shape=shape,
        show_progress=True,
    )
    cuda_sync()
    ddpm_time = time.perf_counter() - start

    ddpm_samples = torch.clamp((ddpm_samples + 1.0) * 0.5, 0.0, 1.0)
    ddpm_path = output_dir / f"ddpm_{args.timesteps}_steps.png"
    save_image(ddpm_samples, ddpm_path, nrow=4)

    # -------------------------
    # DDIM sample
    # -------------------------
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    cuda_sync()
    start = time.perf_counter()
    ddim_samples = diffusion.ddim_sample_loop(
        model=model,
        shape=shape,
        sampling_timesteps=args.ddim_steps,
        eta=args.eta,
        show_progress=True,
    )
    cuda_sync()
    ddim_time = time.perf_counter() - start

    ddim_samples = torch.clamp((ddim_samples + 1.0) * 0.5, 0.0, 1.0)
    ddim_path = output_dir / f"ddim_{args.ddim_steps}_steps_eta_{args.eta}.png"
    save_image(ddim_samples, ddim_path, nrow=4)

    speedup = ddpm_time / ddim_time if ddim_time > 0 else float("inf")

    summary = f"""Sampling comparison
===================

Checkpoint:
  {args.checkpoint}

DDPM ancestral sampling:
  steps = {args.timesteps}
  time  = {ddpm_time:.4f} seconds
  image = {ddpm_path}

DDIM sampling:
  steps = {args.ddim_steps}
  eta   = {args.eta}
  time  = {ddim_time:.4f} seconds
  image = {ddim_path}

Speedup:
  DDIM is about {speedup:.2f}x faster than DDPM in this run.
"""

    print(summary)
    summary_path = output_dir / "sampling_time_compare.txt"
    summary_path.write_text(summary, encoding="utf-8")
    print("Saved comparison summary to:", summary_path)


if __name__ == "__main__":
    main()
