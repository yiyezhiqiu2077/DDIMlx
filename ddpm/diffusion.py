import torch
import torch.nn.functional as F
from tqdm import tqdm


def linear_beta_schedule(timesteps, beta_start=1e-4, beta_end=0.02):
    return torch.linspace(beta_start, beta_end, timesteps)


class GaussianDiffusion:
    """
    Gaussian diffusion utilities.

    This class contains:
    1. DDPM forward noising: q(x_t | x_0)
    2. DDPM ancestral sampling: x_t -> x_{t-1}
    3. DDIM generalized sampling: x_t -> x_{t_prev}, supports eta=0 deterministic DDIM

    Important notation:
        self.alphas       = alpha_t = 1 - beta_t
        self.alphas_cum   = alpha_bar_t = prod_{s<=t} alpha_s
    """

    def __init__(
        self,
        timesteps=1000,
        beta_start=1e-4,
        beta_end=0.02,
        device="cpu",
    ):
        self.timesteps = timesteps
        self.device = device

        self.betas = linear_beta_schedule(
            timesteps=timesteps,
            beta_start=beta_start,
            beta_end=beta_end,
        ).to(device)

        # alpha_t = 1 - beta_t
        self.alphas = 1.0 - self.betas

        # alpha_bar_t = prod_{s=0}^{t} alpha_s
        self.alphas_cum = torch.cumprod(self.alphas, dim=0)

        # alpha_bar_{t-1}; for t=0, use alpha_bar_{-1}=1
        self.alphas_cum_prev = F.pad(
            self.alphas_cum[:-1],
            pad=(1, 0),
            value=1.0,
        )

        # coefficients for q(x_t | x_0)
        self.alphas_cum_sqrt = torch.sqrt(self.alphas_cum)
        self.alphas_minus_cum_sqrt = torch.sqrt(1.0 - self.alphas_cum)

        # coefficient for DDPM reverse mean
        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas)

        # DDPM posterior variance: \tilde{beta}_t
        self.posterior_variance = (
            self.betas
            * (1.0 - self.alphas_cum_prev)
            / (1.0 - self.alphas_cum)
        )
        # numerical safety for t=0
        self.posterior_variance = torch.clamp(self.posterior_variance, min=1e-20)

    def extract(self, values, t, x_shape):
        """
        Extract values[t] for each sample in a batch, then reshape to broadcast.

        values: [T]
        t:      [B]
        return: [B, 1, 1, 1] for image tensors [B, C, H, W]
        """
        batch_size = t.shape[0]

        out = values.gather(
            dim=0,
            index=t,
        )

        return out.reshape(
            batch_size,
            *((1,) * (len(x_shape) - 1)),
        )

    def extract_alpha_cum_for_ddim(self, t, x_shape):
        """
        Extract alpha_bar_t for DDIM.

        DDIM sampling uses a virtual final time t=-1 with alpha_bar_{-1}=1,
        so that the last update returns x_0 directly.
        """
        batch_size = t.shape[0]

        # gather cannot use -1 as the virtual clean-image time, so clamp first
        t_clamped = torch.clamp(t, min=0)
        out = self.alphas_cum.gather(dim=0, index=t_clamped)

        # for t=-1, alpha_bar is defined as 1
        out = torch.where(t < 0, torch.ones_like(out), out)

        return out.reshape(
            batch_size,
            *((1,) * (len(x_shape) - 1)),
        )

    def sample(self, x_start, t, noise=None):
        """
        DDPM forward noising:

            x_t = sqrt(alpha_bar_t) * x_0
                  + sqrt(1 - alpha_bar_t) * epsilon
        """
        if noise is None:
            noise = torch.randn_like(x_start)

        alphas_cum_sqrt_t = self.extract(
            self.alphas_cum_sqrt,
            t,
            x_start.shape,
        )

        alphas_minus_cum_sqrt_t = self.extract(
            self.alphas_minus_cum_sqrt,
            t,
            x_start.shape,
        )

        x_t = (
            alphas_cum_sqrt_t * x_start
            + alphas_minus_cum_sqrt_t * noise
        )

        return x_t, noise

    @torch.no_grad()
    def p_sample(self, model, x, t):
        """
        One DDPM ancestral reverse step:

            x_t -> x_{t-1}

        This uses the standard DDPM reverse mean and posterior variance.
        """
        betas_t = self.extract(
            self.betas,
            t,
            x.shape,
        )

        sqrt_one_minus_alphas_cum_t = self.extract(
            self.alphas_minus_cum_sqrt,
            t,
            x.shape,
        )

        sqrt_recip_alphas_t = self.extract(
            self.sqrt_recip_alphas,
            t,
            x.shape,
        )

        posterior_variance_t = self.extract(
            self.posterior_variance,
            t,
            x.shape,
        )

        pred_noise = model(x, t)

        model_mean = sqrt_recip_alphas_t * (
            x - betas_t * pred_noise / sqrt_one_minus_alphas_cum_t
        )

        noise = torch.randn_like(x)

        # Do not add random noise at t=0.
        nonzero_mask = (t != 0).float().reshape(
            x.shape[0],
            *((1,) * (len(x.shape) - 1)),
        )

        x_prev = (
            model_mean
            + nonzero_mask * torch.sqrt(posterior_variance_t) * noise
        )

        return x_prev

    @torch.no_grad()
    def p_sample_loop(self, model, shape, show_progress=True):
        """
        Full DDPM ancestral sampling:

            x_T -> x_{T-1} -> ... -> x_0

        It uses all `self.timesteps` reverse steps.
        """
        x = torch.randn(
            shape,
            device=self.device,
        )

        iterator = reversed(range(self.timesteps))
        if show_progress:
            iterator = tqdm(iterator, desc="DDPM sampling", total=self.timesteps)

        for i in iterator:
            t = torch.full(
                size=(shape[0],),
                fill_value=i,
                device=self.device,
                dtype=torch.long,
            )

            x = self.p_sample(model, x, t)

        return x

    @torch.no_grad()
    def ddim_sample_step(
        self,
        model,
        x,
        t,
        t_prev,
        eta=0.0,
        clip_x_start=True,
    ):
        """
        One generalized DDIM step:

            x_t -> x_{t_prev}, where t_prev < t.

        eta = 0 gives deterministic DDIM.
        eta > 0 adds stochasticity.

        Formula:
            x0_pred = (x_t - sqrt(1-alpha_bar_t) * eps_theta) / sqrt(alpha_bar_t)
            sigma   = eta * sqrt((1-alpha_bar_prev)/(1-alpha_bar_t)
                                * (1-alpha_bar_t/alpha_bar_prev))
            x_prev  = sqrt(alpha_bar_prev) * x0_pred
                    + sqrt(1-alpha_bar_prev-sigma^2) * eps_theta
                    + sigma * z

        For t_prev = -1, alpha_bar_prev is defined as 1, so x_prev = x0_pred.
        """
        alpha_t = self.extract_alpha_cum_for_ddim(t, x.shape)
        alpha_prev = self.extract_alpha_cum_for_ddim(t_prev, x.shape)

        pred_noise = model(x, t)

        x_start_pred = (
            x - torch.sqrt(1.0 - alpha_t) * pred_noise
        ) / torch.sqrt(alpha_t)

        if clip_x_start:
            x_start_pred = torch.clamp(x_start_pred, -1.0, 1.0)

        # sigma controls stochasticity. eta=0 means deterministic DDIM.
        sigma = eta * torch.sqrt(
            torch.clamp(
                (1.0 - alpha_prev) / (1.0 - alpha_t)
                * (1.0 - alpha_t / alpha_prev),
                min=0.0,
            )
        )

        direction_coef = torch.sqrt(
            torch.clamp(1.0 - alpha_prev - sigma ** 2, min=0.0)
        )

        noise = torch.randn_like(x)

        # If t_prev is -1, this mask becomes 0 and prevents extra noise.
        nonzero_mask = (t_prev >= 0).float().reshape(
            x.shape[0],
            *((1,) * (len(x.shape) - 1)),
        )

        x_prev = (
            torch.sqrt(alpha_prev) * x_start_pred
            + direction_coef * pred_noise
            + nonzero_mask * sigma * noise
        )

        return x_prev, x_start_pred

    @torch.no_grad()
    def ddim_sample_loop(
        self,
        model,
        shape,
        sampling_timesteps=50,
        eta=0.0,
        clip_x_start=True,
        show_progress=True,
    ):
        """
        Full DDIM sampling loop.

        Unlike DDPM, this does not have to use all timesteps. For example:
            timesteps=1000, sampling_timesteps=50
        means the model was trained on 1000 noise levels, but generation only
        uses 50 reverse updates.
        """
        if sampling_timesteps < 1:
            raise ValueError("sampling_timesteps must be >= 1")
        if sampling_timesteps > self.timesteps:
            raise ValueError("sampling_timesteps cannot be larger than timesteps")

        x = torch.randn(
            shape,
            device=self.device,
        )

        # Create time pairs: [999, ..., 0, -1]
        # The final -1 is the virtual clean image time with alpha_bar=1.
        times = torch.linspace(
            -1,
            self.timesteps - 1,
            steps=sampling_timesteps + 1,
            device=self.device,
        ).long()
        times = list(reversed(times.tolist()))
        time_pairs = list(zip(times[:-1], times[1:]))

        iterator = time_pairs
        if show_progress:
            iterator = tqdm(time_pairs, desc=f"DDIM sampling ({sampling_timesteps} steps)")

        for time, time_prev in iterator:
            t = torch.full(
                size=(shape[0],),
                fill_value=time,
                device=self.device,
                dtype=torch.long,
            )
            t_prev = torch.full(
                size=(shape[0],),
                fill_value=time_prev,
                device=self.device,
                dtype=torch.long,
            )

            x, _ = self.ddim_sample_step(
                model=model,
                x=x,
                t=t,
                t_prev=t_prev,
                eta=eta,
                clip_x_start=clip_x_start,
            )

        return x
