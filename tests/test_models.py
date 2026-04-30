"""Tests for generator, discriminator, and trainer."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from gantigen.data.dataset import REPR_DIM
from gantigen.models.generator import Generator
from gantigen.models.discriminator import Critic
from gantigen.models.trainer import Trainer, _gradient_penalty


BATCH = 4
NOISE_DIM = 16  # small for tests


@pytest.fixture()
def generator():
    return Generator(noise_dim=NOISE_DIM, condition_dim=REPR_DIM, output_dim=REPR_DIM, hidden_dim=64)


@pytest.fixture()
def critic():
    return Critic(input_dim=REPR_DIM, condition_dim=REPR_DIM, hidden_dim=64)


class TestGenerator:
    def test_output_shape(self, generator):
        z = torch.randn(BATCH, NOISE_DIM)
        cond = torch.randn(BATCH, REPR_DIM)
        out = generator(z, cond)
        assert out.shape == (BATCH, REPR_DIM)

    def test_sample_noise(self, generator):
        z = generator.sample_noise(BATCH, "cpu")
        assert z.shape == (BATCH, NOISE_DIM)


class TestCritic:
    def test_output_shape(self, critic):
        ab = torch.randn(BATCH, REPR_DIM)
        cond = torch.randn(BATCH, REPR_DIM)
        score = critic(ab, cond)
        assert score.shape == (BATCH, 1)


class TestGradientPenalty:
    def test_returns_scalar(self, critic):
        real = torch.randn(BATCH, REPR_DIM, requires_grad=False)
        fake = torch.randn(BATCH, REPR_DIM, requires_grad=False)
        cond = torch.randn(BATCH, REPR_DIM)
        gp = _gradient_penalty(critic, real, fake, cond, torch.device("cpu"))
        assert gp.dim() == 0
        assert gp.item() >= 0


class TestTrainer:
    def _make_loader(self) -> DataLoader:
        n = 16
        ab = torch.randn(n, REPR_DIM)
        ag = torch.randn(n, REPR_DIM)

        class _DS:
            def __len__(self):
                return n

            def __getitem__(self, idx):
                return {"antibody": ab[idx], "antigen": ag[idx]}

        return DataLoader(_DS(), batch_size=BATCH, drop_last=True)

    def test_single_epoch(self, generator, critic):
        trainer = Trainer(
            generator=generator,
            critic=critic,
            lr=1e-3,
            n_critic=2,
            device="cpu",
        )
        loader = self._make_loader()
        metrics = trainer.train_epoch(loader)
        assert "critic_loss" in metrics
        assert "generator_loss" in metrics
        assert trainer.epoch == 1

    def test_checkpoint_roundtrip(self, generator, critic, tmp_path):
        trainer = Trainer(generator=generator, critic=critic, device="cpu")
        loader = self._make_loader()
        trainer.train_epoch(loader)

        ckpt = tmp_path / "test.pt"
        trainer.save_checkpoint(ckpt)
        assert ckpt.exists()

        trainer2 = Trainer(
            generator=Generator(noise_dim=NOISE_DIM, condition_dim=REPR_DIM, output_dim=REPR_DIM, hidden_dim=64),
            critic=Critic(input_dim=REPR_DIM, condition_dim=REPR_DIM, hidden_dim=64),
            device="cpu",
        )
        trainer2.load_checkpoint(ckpt)
        assert trainer2.epoch == 1
