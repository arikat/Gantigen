"""CWGAN-GP training loop with logging and checkpointing."""

from __future__ import annotations

import logging
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from gantigen.models.generator import Generator
from gantigen.models.discriminator import Critic

logger = logging.getLogger(__name__)


def _gradient_penalty(
    critic: Critic,
    real: torch.Tensor,
    fake: torch.Tensor,
    condition: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Compute the gradient penalty for WGAN-GP."""
    alpha = torch.rand(real.size(0), 1, device=device)
    interpolated = (alpha * real + (1 - alpha) * fake).requires_grad_(True)
    scores = critic(interpolated, condition)
    grad = torch.autograd.grad(
        outputs=scores,
        inputs=interpolated,
        grad_outputs=torch.ones_like(scores),
        create_graph=True,
        retain_graph=True,
    )[0]
    grad_norm = grad.view(grad.size(0), -1).norm(2, dim=1)
    return ((grad_norm - 1.0) ** 2).mean()


class Trainer:
    """Trains a conditional WGAN-GP (generator + critic)."""

    def __init__(
        self,
        generator: Generator,
        critic: Critic,
        lr: float = 1e-4,
        betas: tuple[float, float] = (0.5, 0.9),
        gp_lambda: float = 10.0,
        n_critic: int = 5,
        device: str | torch.device = "cpu",
    ):
        self.generator = generator.to(device)
        self.critic = critic.to(device)
        self.device = torch.device(device)
        self.gp_lambda = gp_lambda
        self.n_critic = n_critic

        self.opt_g = torch.optim.Adam(generator.parameters(), lr=lr, betas=betas)
        self.opt_c = torch.optim.Adam(critic.parameters(), lr=lr, betas=betas)

        self.epoch = 0
        self.history: list[dict[str, float]] = []

    # ------------------------------------------------------------------
    # Single-step helpers
    # ------------------------------------------------------------------

    def _critic_step(
        self, real_ab: torch.Tensor, condition: torch.Tensor
    ) -> dict[str, float]:
        self.critic.zero_grad()
        z = self.generator.sample_noise(real_ab.size(0), self.device)
        fake_ab = self.generator(z, condition).detach()

        score_real = self.critic(real_ab, condition)
        score_fake = self.critic(fake_ab, condition)
        gp = _gradient_penalty(self.critic, real_ab, fake_ab, condition, self.device)

        loss_c = score_fake.mean() - score_real.mean() + self.gp_lambda * gp
        loss_c.backward()
        self.opt_c.step()

        return {
            "critic_loss": loss_c.item(),
            "wasserstein_d": (score_real.mean() - score_fake.mean()).item(),
            "gp": gp.item(),
        }

    def _generator_step(self, condition: torch.Tensor, batch_size: int) -> dict[str, float]:
        self.generator.zero_grad()
        z = self.generator.sample_noise(batch_size, self.device)
        fake_ab = self.generator(z, condition)
        score = self.critic(fake_ab, condition)
        loss_g = -score.mean()
        loss_g.backward()
        self.opt_g.step()
        return {"generator_loss": loss_g.item()}

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------

    def train_epoch(self, dataloader: DataLoader) -> dict[str, float]:
        self.generator.train()
        self.critic.train()

        epoch_metrics: dict[str, list[float]] = {}

        for batch in dataloader:
            real_ab = batch["antibody"].to(self.device)
            condition = batch["antigen"].to(self.device)

            # Train critic n_critic times
            for _ in range(self.n_critic):
                c_metrics = self._critic_step(real_ab, condition)
                for k, v in c_metrics.items():
                    epoch_metrics.setdefault(k, []).append(v)

            # Train generator once
            g_metrics = self._generator_step(condition, real_ab.size(0))
            for k, v in g_metrics.items():
                epoch_metrics.setdefault(k, []).append(v)

        self.epoch += 1
        avg = {k: sum(v) / len(v) for k, v in epoch_metrics.items()}
        self.history.append(avg)
        return avg

    def fit(
        self,
        dataloader: DataLoader,
        epochs: int = 200,
        checkpoint_dir: str | Path | None = None,
        checkpoint_every: int = 10,
        log_every: int = 1,
    ) -> list[dict[str, float]]:
        if checkpoint_dir:
            checkpoint_dir = Path(checkpoint_dir)
            checkpoint_dir.mkdir(parents=True, exist_ok=True)

        for ep in range(1, epochs + 1):
            metrics = self.train_epoch(dataloader)
            if log_every and ep % log_every == 0:
                parts = " | ".join(f"{k}: {v:.4f}" for k, v in metrics.items())
                logger.info("Epoch %d/%d | %s", self.epoch, epochs, parts)

            if checkpoint_dir and ep % checkpoint_every == 0:
                self.save_checkpoint(checkpoint_dir / f"epoch_{self.epoch:04d}.pt")

        if checkpoint_dir:
            self.save_checkpoint(checkpoint_dir / "latest.pt")

        return self.history

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    def save_checkpoint(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "epoch": self.epoch,
                "generator_state": self.generator.state_dict(),
                "critic_state": self.critic.state_dict(),
                "opt_g_state": self.opt_g.state_dict(),
                "opt_c_state": self.opt_c.state_dict(),
                "history": self.history,
            },
            path,
        )
        logger.info("Checkpoint saved to %s", path)

    def load_checkpoint(self, path: str | Path) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.generator.load_state_dict(ckpt["generator_state"])
        self.critic.load_state_dict(ckpt["critic_state"])
        self.opt_g.load_state_dict(ckpt["opt_g_state"])
        self.opt_c.load_state_dict(ckpt["opt_c_state"])
        self.epoch = ckpt["epoch"]
        self.history = ckpt.get("history", [])
        logger.info("Loaded checkpoint from %s (epoch %d)", path, self.epoch)
