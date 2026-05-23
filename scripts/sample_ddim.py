import argparse
import sys
from pathlib import Path

import torch
from torchvision.utils import save_image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from ddpm.diffusion import GaussianDiffusion
from ddpm.unet import SimpleUnet


def parse_args():
    parser = argparse.ArgumentParser(description="Sample images with full DDIM sampling implementation.")
    parser.add_argument("--checkpoint", type=str, default=str(PROJECT_ROOT / "checkpoints" / "ddpm_epoch_120.pt"))
    parser.add_argument("--output", type=str, default=str(PROJECT_ROOT / "outputs" / "samples_ddim.png"))
    parser.add_argument("--num-samples", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=32)
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--sampling-steps", type=int, default=50)
    parser.add_argument("--eta", type=float, default=0.0, help="eta=0 is deterministic DDIM; eta>0 adds stochasticity")
    parser.add_argument("--base-channels", type=int, default=64)
    parser.add_argument("--time-emb-dim", type=int, default=128)
    parser.add_argument("--no-clip-x-start", action="store_true")
    return parser.parse_args()


@torch.no_grad()
def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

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

    samples = diffusion.ddim_sample_loop(
        model=model,
        shape=(args.num_samples, 3, args.image_size, args.image_size),
        sampling_timesteps=args.sampling_steps,
        eta=args.eta,
        clip_x_start=not args.no_clip_x_start,
        show_progress=True,
    )

    samples = (samples + 1.0) * 0.5
    samples = torch.clamp(samples, 0.0, 1.0)

    save_image(samples, output_path, nrow=4)
    print("Saved DDIM samples to:", output_path)
    print(f"DDIM sampling_steps={args.sampling_steps}, eta={args.eta}")


if __name__ == "__main__":
    main()
