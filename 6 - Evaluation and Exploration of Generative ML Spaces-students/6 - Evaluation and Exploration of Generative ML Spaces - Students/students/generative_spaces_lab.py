from __future__ import annotations

import math
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn


def resolve_device(device: Optional[torch.device | str] = None) -> torch.device:
    if isinstance(device, torch.device):
        return device
    if isinstance(device, str):
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        return torch.device("mps")
    return torch.device("cpu")


def denorm(images: torch.Tensor) -> torch.Tensor:
    return (images + 1.0) / 2.0


def make_noise_batch_from_shape(
    sample_shape: tuple[int, ...],
    batch_size: int,
    seed: int,
    device: Optional[torch.device | str] = None,
) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.randn((batch_size, *sample_shape), generator=generator)
    return noise.to(resolve_device(device))


class GaussianDiffusion:
    def __init__(self, num_timesteps=1000, beta_start=0.0001, beta_end=0.02, device="cpu"):
        self.num_timesteps = num_timesteps
        self.device = resolve_device(device)
        self.betas = torch.linspace(beta_start, beta_end, num_timesteps, device=self.device)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = torch.cat(
            [torch.tensor([1.0], device=self.device), self.alphas_cumprod[:-1]]
        )
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        self.posterior_variance = (
            self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )

    def q_sample(self, x_0, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x_0)
        sqrt_alpha_prod = self._get_index(self.sqrt_alphas_cumprod, t, x_0.shape)
        sqrt_one_minus_alpha_prod = self._get_index(self.sqrt_one_minus_alphas_cumprod, t, x_0.shape)
        return sqrt_alpha_prod * x_0 + sqrt_one_minus_alpha_prod * noise

    @torch.no_grad()
    def p_sample(self, model, x, t, t_index):
        betas_t = self._get_index(self.betas, t, x.shape)
        sqrt_one_minus_alpha_cumprod_t = self._get_index(self.sqrt_one_minus_alphas_cumprod, t, x.shape)
        sqrt_recip_alphas_t = 1.0 / torch.sqrt(self._get_index(self.alphas, t, x.shape))
        predicted_noise = model(x, t)
        model_mean = sqrt_recip_alphas_t * (
            x - betas_t * predicted_noise / sqrt_one_minus_alpha_cumprod_t
        )

        if t_index == 0:
            return model_mean

        posterior_variance_t = self._get_index(self.posterior_variance, t, x.shape)
        noise = torch.randn_like(x)
        return model_mean + torch.sqrt(posterior_variance_t) * noise

    def _get_index(self, tensor, t, x_shape):
        out = tensor.gather(-1, t)
        return out.view(t.shape[0], *((1,) * (len(x_shape) - 1)))


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        half_dim = self.dim // 2
        scale = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=x.device) * -scale)
        emb = x[:, None] * emb[None, :]
        return torch.cat((emb.sin(), emb.cos()), dim=-1)


class ResnetBlock(nn.Module):
    def __init__(self, dim, time_emb_dim, out_dim=None):
        super().__init__()
        self.out_dim = out_dim or dim
        self.mlp = nn.Sequential(nn.SiLU(), nn.Linear(time_emb_dim, self.out_dim))
        self.conv1 = nn.Conv2d(dim, self.out_dim, 3, padding=1)
        self.conv2 = nn.Conv2d(self.out_dim, self.out_dim, 3, padding=1)
        self.norm1 = nn.GroupNorm(4, dim)
        self.norm2 = nn.GroupNorm(4, self.out_dim)
        self.act = nn.SiLU()
        self.shortcut = nn.Conv2d(dim, self.out_dim, 1) if dim != self.out_dim else nn.Identity()

    def forward(self, x, time_emb):
        h = self.norm1(x)
        h = self.act(h)
        h = self.conv1(h)
        h = h + self.mlp(time_emb)[:, :, None, None]
        h = self.norm2(h)
        h = self.act(h)
        h = self.conv2(h)
        return self.shortcut(x) + h


class LatentDenoiseNetwork(nn.Module):
    def __init__(self, latent_channels=4, model_channels=64, num_res_blocks=3):
        super().__init__()
        self.time_embed = nn.Sequential(
            SinusoidalPosEmb(model_channels),
            nn.Linear(model_channels, model_channels * 4),
            nn.SiLU(),
            nn.Linear(model_channels * 4, model_channels * 4),
        )
        self.init_conv = nn.Conv2d(latent_channels, model_channels, 3, padding=1)
        self.res_blocks = nn.ModuleList(
            [ResnetBlock(model_channels, model_channels * 4) for _ in range(num_res_blocks)]
        )
        self.out_conv = nn.Conv2d(model_channels, latent_channels, 3, padding=1)

    def forward(self, x, t):
        t_emb = self.time_embed(t)
        h = self.init_conv(x)
        for block in self.res_blocks:
            h = block(h, t_emb)
        return self.out_conv(h)


class PixelUNet(nn.Module):
    def __init__(self, in_channels=1, model_channels=64):
        super().__init__()
        self.time_embed = nn.Sequential(
            SinusoidalPosEmb(model_channels),
            nn.Linear(model_channels, model_channels * 4),
            nn.SiLU(),
            nn.Linear(model_channels * 4, model_channels * 4),
        )
        time_dim = model_channels * 4
        self.init_conv = nn.Conv2d(in_channels, model_channels, 3, padding=1)
        self.down1_res = ResnetBlock(model_channels, time_dim)
        self.down1_pool = nn.Conv2d(model_channels, model_channels, 3, stride=2, padding=1)
        self.down2_res = ResnetBlock(model_channels, time_dim, out_dim=model_channels * 2)
        self.down2_pool = nn.Conv2d(model_channels * 2, model_channels * 2, 3, stride=2, padding=1)
        self.mid_res1 = ResnetBlock(model_channels * 2, time_dim)
        self.mid_res2 = ResnetBlock(model_channels * 2, time_dim)
        self.up2_conv = nn.ConvTranspose2d(model_channels * 2, model_channels, 4, stride=2, padding=1)
        self.up2_res = ResnetBlock(model_channels * 3, time_dim, out_dim=model_channels)
        self.up1_conv = nn.ConvTranspose2d(model_channels, model_channels, 4, stride=2, padding=1)
        self.up1_res = ResnetBlock(model_channels * 2, time_dim, out_dim=model_channels)
        self.out_conv = nn.Conv2d(model_channels, in_channels, 3, padding=1)

    def forward(self, x, t):
        t_emb = self.time_embed(t)
        h_init = self.init_conv(x)
        h1 = self.down1_res(h_init, t_emb)
        h1_pool = self.down1_pool(h1)
        h2 = self.down2_res(h1_pool, t_emb)
        h2_pool = self.down2_pool(h2)
        h_mid = self.mid_res1(h2_pool, t_emb)
        h_mid = self.mid_res2(h_mid, t_emb)
        h_up2 = self.up2_conv(h_mid)
        h_up2 = torch.cat([h_up2, h2], dim=1)
        h_up2 = self.up2_res(h_up2, t_emb)
        h_up1 = self.up1_conv(h_up2)
        h_up1 = torch.cat([h_up1, h1], dim=1)
        h_up1 = self.up1_res(h_up1, t_emb)
        return self.out_conv(h_up1)


class Encoder(nn.Module):
    def __init__(self, latent_channels=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
        )
        self.mu = nn.Conv2d(64, latent_channels, kernel_size=1)
        self.logvar = nn.Conv2d(64, latent_channels, kernel_size=1)

    def forward(self, x):
        h = self.net(x)
        return self.mu(h), self.logvar(h)


class Decoder(nn.Module):
    def __init__(self, latent_channels=4):
        super().__init__()
        self.initial_conv = nn.Conv2d(latent_channels, 64, kernel_size=1)
        self.net = nn.Sequential(
            nn.ConvTranspose2d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 1, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.Tanh(),
        )

    def forward(self, z):
        return self.net(self.initial_conv(z))


class VAE(nn.Module):
    def __init__(self, latent_channels=4):
        super().__init__()
        self.encoder = Encoder(latent_channels)
        self.decoder = Decoder(latent_channels)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decoder(z)
        return recon, mu, logvar


@dataclass
class PixelCheckpointBundle:
    checkpoint_path: Path
    diffusion: GaussianDiffusion
    model: PixelUNet
    sample_shape: tuple[int, int, int] = (1, 28, 28)


@dataclass
class LatentCheckpointBundle:
    checkpoint_path: Path
    diffusion: GaussianDiffusion
    model: LatentDenoiseNetwork
    vae: VAE
    sample_shape: tuple[int, int, int] = (4, 4, 4)


def load_checkpoint_dict(
    checkpoint_path: Path | str,
    device: Optional[torch.device | str] = None,
) -> dict:
    checkpoint_path = Path(checkpoint_path)
    device = resolve_device(device)

    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location=device)
    except pickle.UnpicklingError as exc:
        prefix = checkpoint_path.read_bytes()[:16]
        if prefix.lstrip().startswith(b"<"):
            raise ValueError(
                f"{checkpoint_path} does not look like a PyTorch checkpoint. "
                "It looks like HTML, which usually means the download URL points to a web page "
                "or a Google Drive folder instead of a direct file."
            ) from exc
        raise ValueError(
            f"Could not load {checkpoint_path} as a PyTorch checkpoint. "
            "If this file came from the web, verify that it is a direct .pt file download."
        ) from exc

    if not isinstance(checkpoint, dict):
        raise ValueError(
            f"Expected a checkpoint dictionary in {checkpoint_path}, got {type(checkpoint).__name__}."
        )
    return checkpoint


def load_local_pixel_ddpm(
    checkpoint_path: Path | str = Path("checkpoints") / "ddpm_pixel_model.pt",
    device: Optional[torch.device | str] = None,
) -> PixelCheckpointBundle:
    checkpoint_path = Path(checkpoint_path)
    device = resolve_device(device)
    checkpoint = load_checkpoint_dict(checkpoint_path, device=device)

    diffusion = GaussianDiffusion(
        num_timesteps=checkpoint["num_timesteps"],
        device=device,
    )
    model = PixelUNet(
        in_channels=checkpoint.get("in_channels", 1),
        model_channels=checkpoint.get("model_channels", 64),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return PixelCheckpointBundle(
        checkpoint_path=checkpoint_path,
        diffusion=diffusion,
        model=model,
    )


def load_local_latent_ddpm(
    checkpoint_path: Path | str = Path("checkpoints") / "ddpm_latent_model.pt",
    device: Optional[torch.device | str] = None,
) -> LatentCheckpointBundle:
    checkpoint_path = Path(checkpoint_path)
    device = resolve_device(device)
    checkpoint = load_checkpoint_dict(checkpoint_path, device=device)
    latent_channels = checkpoint.get("latent_channels", 4)

    diffusion = GaussianDiffusion(
        num_timesteps=checkpoint["num_timesteps"],
        device=device,
    )
    vae = VAE(latent_channels=latent_channels).to(device)
    vae.load_state_dict(checkpoint["vae_state_dict"])
    vae.eval()
    for param in vae.parameters():
        param.requires_grad = False

    model = LatentDenoiseNetwork(latent_channels=latent_channels).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return LatentCheckpointBundle(
        checkpoint_path=checkpoint_path,
        diffusion=diffusion,
        model=model,
        vae=vae,
        sample_shape=(latent_channels, 4, 4),
    )


@torch.no_grad()
def sample_local_diffusion_from_noise(
    model: nn.Module,
    diffusion: GaussianDiffusion,
    noise: torch.Tensor,
) -> torch.Tensor:
    x = noise.to(diffusion.device)
    model.eval()
    for step in reversed(range(diffusion.num_timesteps)):
        t = torch.full((x.shape[0],), step, device=diffusion.device, dtype=torch.long)
        x = diffusion.p_sample(model, x, t, step)
    return x


@torch.no_grad()
def sample_local_pixel_ddpm_from_noises(
    bundle: PixelCheckpointBundle,
    noises: torch.Tensor,
    batch_size: int = 8,
) -> torch.Tensor:
    outputs = []
    for start in range(0, len(noises), batch_size):
        batch = noises[start:start + batch_size]
        samples = sample_local_diffusion_from_noise(bundle.model, bundle.diffusion, batch)
        outputs.append(denorm(samples).clamp(0, 1).float())
    return torch.cat(outputs, dim=0)


@torch.no_grad()
def sample_local_latent_ddpm_from_noises(
    bundle: LatentCheckpointBundle,
    noises: torch.Tensor,
    batch_size: int = 8,
) -> torch.Tensor:
    outputs = []
    for start in range(0, len(noises), batch_size):
        batch = noises[start:start + batch_size]
        latents = sample_local_diffusion_from_noise(bundle.model, bundle.diffusion, batch)
        decoded = bundle.vae.decoder(latents)
        outputs.append(denorm(decoded).clamp(0, 1).float())
    return torch.cat(outputs, dim=0)


def sample_local_pixel_ddpm(
    bundle: PixelCheckpointBundle,
    n_samples: int,
    seed: int = 123,
    batch_size: int = 8,
) -> torch.Tensor:
    noises = make_noise_batch_from_shape(
        bundle.sample_shape,
        batch_size=n_samples,
        seed=seed,
        device=bundle.diffusion.device,
    )
    return sample_local_pixel_ddpm_from_noises(bundle, noises, batch_size=batch_size)


def sample_local_latent_ddpm(
    bundle: LatentCheckpointBundle,
    n_samples: int,
    seed: int = 123,
    batch_size: int = 8,
) -> torch.Tensor:
    noises = make_noise_batch_from_shape(
        bundle.sample_shape,
        batch_size=n_samples,
        seed=seed,
        device=bundle.diffusion.device,
    )
    return sample_local_latent_ddpm_from_noises(bundle, noises, batch_size=batch_size)
