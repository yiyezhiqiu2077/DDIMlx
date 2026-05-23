import torch
import torch.nn.functional as F
def p_losses(model,diffusion,x_start,t,noise=None):
    if noise is None:
        noise=torch.randn_like(x_start)
    x_noisy,noise=diffusion.sample(
        x_start=x_start,
        t=t,
        noise=noise,
    )
    pred_noise=model(x_noisy,t)
    loss=F.mse_loss(pred_noise,noise)
    return loss