"""
training/trainer.py
-------------------
Training loop for the SLM. Handles:
  - AdamW optimizer + cosine LR schedule with warmup
  - Gradient accumulation (simulate larger batches on limited hardware)
  - Gradient clipping (stability)
  - Periodic evaluation + checkpointing
  - TensorBoard logging (loss / LR / grad-norm / tokens-per-sec)
"""

import os
import math
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from pathlib import Path
from typing import Optional

from model.transformer import SLM
from model.config import SLMConfig


class Trainer:

    def __init__(
        self,
        cfg: SLMConfig,
        model: SLM,
        train_loader: DataLoader,
        val_loader: DataLoader,
    ):
        self.cfg = cfg
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        print(f"[Trainer] Running on: {self.device}")
        print(f"[Trainer] Parameters: {model.count_parameters():,}")

        # ── Optimizer ──────────────────────────────────────────
        # AdamW separates weight decay from gradient update (correct L2 reg)
        # Only apply weight decay to weight matrices, NOT to biases/norms
        decay_params = [p for n, p in model.named_parameters()
                        if p.requires_grad and p.ndim >= 2]
        nodecay_params = [p for n, p in model.named_parameters()
                          if p.requires_grad and p.ndim < 2]

        self.optimizer = torch.optim.AdamW(
            [
                {"params": decay_params,   "weight_decay": cfg.training.weight_decay},
                {"params": nodecay_params, "weight_decay": 0.0},
            ],
            lr=cfg.training.learning_rate,
            betas=tuple(cfg.training.betas),
            eps=cfg.training.eps,
        )

        # ── Mixed precision scaler (GPU only) ──────────────────
        self.amp_enabled = cfg.use_amp and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler(self.device.type, enabled=self.amp_enabled)

        self.step = 0
        self.best_val_loss = float("inf")

        self.ckpt_dir = Path(cfg.checkpoint_dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

        # ── TensorBoard writer ─────────────────────────────────
        # Scalars: train/loss, train/lr, train/grad_norm,
        # train/tokens_per_sec, val/loss. View: tensorboard --logdir <log_dir>
        self.writer = SummaryWriter(log_dir=cfg.log_dir)

    # ── LR Schedule: linear warmup → cosine decay ─────────────
    def _get_lr(self) -> float:
        t = self.cfg.training
        step = self.step

        # Linear warmup
        if step < t.warmup_steps:
            return t.learning_rate * (step + 1) / t.warmup_steps

        # After max_steps, use min_lr
        if step > t.max_steps:
            return t.min_lr

        # Cosine decay between warmup and max_steps
        progress = (step - t.warmup_steps) / (t.max_steps - t.warmup_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return t.min_lr + cosine * (t.learning_rate - t.min_lr)

    def _set_lr(self, lr: float):
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    # ── Training step ─────────────────────────────────────────
    def _train_step(self, batch: torch.Tensor) -> float:
        """
        One forward + backward pass.
        Returns the loss value (float).

        batch: (B, T+1) — inputs are batch[:, :-1], targets are batch[:, 1:]
        """
        self.model.train()
        x = batch[:, :-1].to(self.device)  # (B, T) — input tokens
        y = batch[:, 1:].to(self.device)   # (B, T) — target (next token)

        with torch.amp.autocast(device_type=self.device.type, enabled=self.amp_enabled):
            logits, _ = self.model(x)       # (B, T, vocab_size)
            # Flatten for cross-entropy: (B*T, vocab_size) vs (B*T,)
            # y is a non-contiguous slice, so reshape (view would fail)
            loss = nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)),
                y.reshape(-1),
            )
            loss = loss / self.cfg.training.gradient_accumulation

        self.scaler.scale(loss).backward()
        return loss.item() * self.cfg.training.gradient_accumulation

    @torch.no_grad()
    def _eval(self) -> float:
        """Compute average cross-entropy loss on the validation set."""
        self.model.eval()
        total_loss, n_batches = 0.0, 0
        for batch in self.val_loader:
            x = batch[:, :-1].to(self.device)
            y = batch[:, 1:].to(self.device)
            logits, _ = self.model(x)
            loss = nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)),
                y.reshape(-1),
            )
            total_loss += loss.item()
            n_batches += 1
            if n_batches >= 50:   # cap eval at 50 batches for speed
                break
        return total_loss / max(n_batches, 1)

    # ── Save / Load Checkpoint ────────────────────────────────
    def save_checkpoint(self, path: str):
        """Save everything needed to resume training exactly here."""
        torch.save({
            "step":          self.step,
            "model":         self.model.state_dict(),
            "optimizer":     self.optimizer.state_dict(),
            "scaler":        self.scaler.state_dict(),
            "best_val_loss": self.best_val_loss,
        }, path)
        print(f"[Trainer] Saved checkpoint -> {path}")

    def load_checkpoint(self, path: str):
        """Restore model, optimizer, scaler, and step counter to resume."""
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(ckpt["model"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.scaler.load_state_dict(ckpt["scaler"])
        self.step = ckpt["step"]
        self.best_val_loss = ckpt["best_val_loss"]
        print(f"[Trainer] Resumed from {path} @ step {self.step}")

    def _save(self, tag: str):
        self.save_checkpoint(str(self.ckpt_dir / f"{self.cfg.experiment_name}_{tag}.pt"))

    # ── Main training loop ────────────────────────────────────
    def train(self):
        t = self.cfg.training
        accum_loss = 0.0
        accum_steps = 0
        t0 = time.time()

        data_iter = iter(self.train_loader)
        t_step = time.time()   # per-step wall clock for tokens/sec

        while self.step < t.max_steps:
            lr = self._get_lr()
            self._set_lr(lr)

            # Gradient accumulation: accumulate over N mini-batches
            step_tokens = 0
            for _ in range(t.gradient_accumulation):
                try:
                    batch = next(data_iter)
                except StopIteration:
                    data_iter = iter(self.train_loader)
                    batch = next(data_iter)

                accum_loss += self._train_step(batch)
                accum_steps += 1
                step_tokens += batch.size(0) * (batch.size(1) - 1)

            # Clip gradients, then optimizer step
            self.scaler.unscale_(self.optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), t.grad_clip
            )
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad(set_to_none=True)

            self.step += 1
            avg_loss = accum_loss / accum_steps
            accum_loss, accum_steps = 0.0, 0

            tok_per_sec = step_tokens / max(time.time() - t_step, 1e-9)
            self.writer.add_scalar("train/loss", avg_loss, self.step)
            self.writer.add_scalar("train/lr", lr, self.step)
            self.writer.add_scalar("train/grad_norm", grad_norm.item(), self.step)
            self.writer.add_scalar("train/tokens_per_sec", tok_per_sec, self.step)

            # ── Logging ───────────────────────────────────────
            if self.step % 50 == 0:
                elapsed = time.time() - t0
                lr = self._get_lr()
                print(
                    f"step {self.step:>6} | loss {avg_loss:.4f} | "
                    f"lr {lr:.2e} | {elapsed:.1f}s"
                )
                t0 = time.time()

            # ── Evaluation ────────────────────────────────────
            if self.step % t.eval_interval == 0:
                val_loss = self._eval()
                print(f"  [EVAL] step {self.step} | val_loss {val_loss:.4f}")
                self.writer.add_scalar("val/loss", val_loss, self.step)
                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self._save("best")

            # ── Periodic checkpoint ───────────────────────────
            if self.step % t.save_interval == 0:
                self._save(f"step{self.step}")

            # Restart the throughput clock here so eval/checkpoint time
            # doesn't deflate the next step's tokens_per_sec.
            t_step = time.time()

        self.writer.close()
        print(f"\n[Trainer] Training complete. Best val_loss: {self.best_val_loss:.4f}")
