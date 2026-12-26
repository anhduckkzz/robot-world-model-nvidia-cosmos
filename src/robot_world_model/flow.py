"""Rectified-flow training objective for video conditioned on its first latent frames."""
import random

import torch
import torch.nn.functional as F


def sample_sigma(batch_size, shift, device):
    """Logit-normal noise level, shifted towards high noise."""
    t = torch.sigmoid(torch.randn((batch_size,))).to(device=device, dtype=torch.float32)
    return (shift * t / (1 + (shift - 1) * t)).view(batch_size, 1, 1, 1, 1)


def encode_video(vae, video, latents_mean, latents_std):
    with torch.no_grad():
        mean = vae.encode(video.to(vae.dtype)).latent_dist.mean
    return ((mean - latents_mean) * latents_std).contiguous().float()


def flow_matching_loss(pipe, latents, prompt_embeds, padding_mask, config):
    """Predict velocity (noise - data). Conditioning frames stay clean and do not contribute."""
    device = latents.device
    batch_size = latents.shape[0]
    prompt_embeds = prompt_embeds.clone()
    prompt_embeds[torch.rand(batch_size, device=device) < config.caption_dropout] = 0.0

    num_cond = random.choices([1, 2], weights=[0.5, 0.5], k=batch_size)
    cond_indicator, cond_mask = pipe.create_condition_mask(
        latents.shape, device=device, dtype=torch.float32, num_cond_latent_frames=num_cond
    )

    sigma = sample_sigma(batch_size, config.sigma_shift, device)
    noise = torch.randn_like(latents)
    target = noise - latents
    noisy = noise * sigma + latents * (1 - sigma)
    noisy = latents * cond_mask + noisy * (1 - cond_mask)
    timestep = cond_indicator * config.conditioning_timestep + (1 - cond_indicator) * sigma

    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        prediction = pipe.transformer(
            hidden_states=noisy,
            condition_mask=cond_mask,
            timestep=timestep,
            encoder_hidden_states=prompt_embeds,
            padding_mask=padding_mask,
            return_dict=False,
        )[0]

    prediction = target * cond_mask + prediction * (1 - cond_mask)
    return F.mse_loss(prediction.float(), target.float())
