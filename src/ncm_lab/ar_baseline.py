from __future__ import annotations

import argparse
import hashlib
import os
import random
from pathlib import Path
from typing import Iterator

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from ncm_lab.data import EOS_ID, PAD_ID, VOCAB_SIZE, load_pair_datasets
from ncm_lab.train import choose_device


class CausalSelfAttention(nn.Module):
    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        if width % heads:
            raise ValueError("width must be divisible by heads")
        self.heads = heads
        self.head_width = width // heads
        self.scale = self.head_width**-0.5
        self.qkv = nn.Linear(width, 3 * width)
        self.output = nn.Linear(width, width)

    def forward(
        self,
        hidden: torch.Tensor,
        attention_bias: torch.Tensor | None = None,
        key_padding_mask: torch.Tensor | None = None,
        past_key_value: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[
        torch.Tensor,
        tuple[torch.Tensor, torch.Tensor],
    ]:
        batch, length, width = hidden.shape
        query, key, value = self.qkv(hidden).chunk(3, dim=-1)
        query = query.view(batch, length, self.heads, self.head_width).transpose(1, 2)
        key = key.view(batch, length, self.heads, self.head_width).transpose(1, 2)
        value = value.view(batch, length, self.heads, self.head_width).transpose(1, 2)
        if past_key_value is not None:
            key = torch.cat([past_key_value[0], key], dim=2)
            value = torch.cat([past_key_value[1], value], dim=2)

        scores = torch.matmul(query, key.transpose(-2, -1)) * self.scale
        if attention_bias is not None:
            scores = scores + attention_bias[None, None, :, :]
        if key_padding_mask is not None:
            padding_bias = key_padding_mask[:, None, None, :].to(scores.dtype) * -1e4
            scores = scores + padding_bias
        probabilities = torch.softmax(scores, dim=-1)
        attended = torch.matmul(probabilities, value)
        attended = attended.transpose(1, 2).contiguous().view(batch, length, width)
        return self.output(attended), (key, value)


class CausalBlock(nn.Module):
    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(width)
        self.attention = CausalSelfAttention(width, heads)
        self.mlp_norm = nn.LayerNorm(width)
        self.mlp = nn.Sequential(
            nn.Linear(width, 4 * width),
            nn.GELU(),
            nn.Linear(4 * width, width),
        )

    def forward(
        self,
        hidden: torch.Tensor,
        attention_bias: torch.Tensor | None = None,
        key_padding_mask: torch.Tensor | None = None,
        past_key_value: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[
        torch.Tensor,
        tuple[torch.Tensor, torch.Tensor],
    ]:
        attended, key_value = self.attention(
            self.attention_norm(hidden),
            attention_bias,
            key_padding_mask,
            past_key_value,
        )
        hidden = hidden + attended
        return hidden + self.mlp(self.mlp_norm(hidden)), key_value


class AutoregressiveByteGenerator(nn.Module):
    """Small causal byte model with a cached, token-by-token generation path."""

    def __init__(
        self,
        prefix_len: int = 512,
        seq_len: int = 256,
        vocab_size: int = VOCAB_SIZE,
        width: int = 160,
        layers: int = 2,
        heads: int = 4,
    ) -> None:
        super().__init__()
        if min(prefix_len, seq_len, width, layers, heads) < 1:
            raise ValueError("model dimensions must be positive")
        if width % heads:
            raise ValueError("width must be divisible by heads")
        self.prefix_len = prefix_len
        self.seq_len = seq_len
        self.vocab_size = vocab_size
        self.width = width
        self.layers = layers
        self.heads = heads
        self.token_embedding = nn.Embedding(
            vocab_size, width, padding_idx=PAD_ID
        )
        self.position_embedding = nn.Embedding(prefix_len + seq_len, width)
        self.blocks = nn.ModuleList(
            CausalBlock(width, heads) for _ in range(layers)
        )
        self.final_norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, vocab_size)
        causal = torch.triu(
            torch.ones(prefix_len + seq_len, prefix_len + seq_len), diagonal=1
        )
        self.register_buffer("causal_bias", causal * -1e4, persistent=False)

    def forward(
        self,
        token_ids: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _, length = token_ids.shape
        if length > self.prefix_len + self.seq_len:
            raise ValueError("input exceeds model context length")
        positions = torch.arange(length, device=token_ids.device)
        hidden = self.token_embedding(token_ids) + self.position_embedding(
            positions
        ).unsqueeze(0)
        attention_bias = self.causal_bias[:length, :length]
        for block in self.blocks:
            hidden, _ = block(
                hidden,
                attention_bias=attention_bias,
                key_padding_mask=key_padding_mask,
            )
        return self.output(self.final_norm(hidden))

    @torch.no_grad()
    def generate(
        self,
        prefix_tokens: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.0,
        top_k: int = 0,
    ) -> tuple[torch.Tensor, int]:
        if prefix_tokens.shape[1] != self.prefix_len:
            raise ValueError(f"Expected prefixes of length {self.prefix_len}")
        if max_new_tokens < 1 or max_new_tokens > self.seq_len:
            raise ValueError("max_new_tokens must be within the output window")
        if temperature < 0:
            raise ValueError("temperature must be nonnegative")

        self.eval()
        batch = prefix_tokens.shape[0]
        device = prefix_tokens.device
        prefix_padding = prefix_tokens.eq(PAD_ID)
        positions = torch.arange(self.prefix_len, device=device)
        hidden = self.token_embedding(prefix_tokens) + self.position_embedding(
            positions
        ).unsqueeze(0)
        caches: list[tuple[torch.Tensor, torch.Tensor]] = []
        for block in self.blocks:
            hidden, cache = block(
                hidden,
                attention_bias=self.causal_bias[: self.prefix_len, : self.prefix_len],
                key_padding_mask=prefix_padding,
            )
            caches.append(cache)
        logits = self.output(self.final_norm(hidden[:, -1]))

        generated: list[torch.Tensor] = []
        for index in range(max_new_tokens):
            if temperature == 0.0:
                next_token = logits.argmax(dim=-1)
            else:
                scaled = logits / temperature
                if top_k > 0:
                    keep = min(top_k, scaled.shape[-1])
                    values, indices = scaled.topk(keep, dim=-1)
                    scaled = torch.full_like(scaled, float("-inf")).scatter(
                        -1, indices, values
                    )
                next_token = torch.multinomial(
                    torch.softmax(scaled, dim=-1), 1
                ).squeeze(-1)
            generated.append(next_token)
            if index + 1 >= max_new_tokens or next_token.eq(EOS_ID).all().item():
                break

            position = self.prefix_len + index
            hidden = self.token_embedding(next_token).unsqueeze(1) + self.position_embedding(
                torch.tensor([position], device=device)
            ).view(1, 1, -1)
            key_padding_mask = torch.cat(
                [
                    prefix_padding,
                    torch.zeros(batch, index + 1, dtype=torch.bool, device=device),
                ],
                dim=1,
            )
            next_caches: list[tuple[torch.Tensor, torch.Tensor]] = []
            for block, cache in zip(self.blocks, caches, strict=True):
                hidden, next_cache = block(
                    hidden,
                    key_padding_mask=key_padding_mask,
                    past_key_value=cache,
                )
                next_caches.append(next_cache)
            caches = next_caches
            logits = self.output(self.final_norm(hidden[:, -1]))

        return torch.stack(generated, dim=1), len(generated)


def _batch_loss(
    model: AutoregressiveByteGenerator,
    prefixes: torch.Tensor,
    completions: torch.Tensor,
) -> tuple[torch.Tensor, int]:
    inputs = torch.cat([prefixes, completions[:, :-1]], dim=1)
    key_padding_mask = inputs.eq(PAD_ID)
    logits = model(inputs, key_padding_mask)
    start = prefixes.shape[1] - 1
    logits = logits[:, start : start + completions.shape[1]]
    valid_tokens = int(completions.ne(PAD_ID).sum().item())
    loss = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        completions.reshape(-1),
        ignore_index=PAD_ID,
    )
    return loss, valid_tokens


@torch.no_grad()
def evaluate(
    model: AutoregressiveByteGenerator,
    data,
    args: argparse.Namespace,
    device: torch.device,
) -> float:
    model.eval()
    count = min(args.eval_pairs, len(data))
    loader = DataLoader(
        Subset(data, range(count)), batch_size=args.batch_size, shuffle=False
    )
    loss_sum = 0.0
    token_count = 0
    for prefixes, completions in loader:
        loss, valid_tokens = _batch_loss(
            model, prefixes.to(device), completions.to(device)
        )
        loss_sum += loss.item() * valid_tokens
        token_count += valid_tokens
    return loss_sum / max(1, token_count)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _repeat_batches(loader: DataLoader) -> Iterator:
    while True:
        yield from loader


def train(args: argparse.Namespace) -> None:
    if args.steps < 1 or args.batch_size < 1 or args.eval_pairs < 1:
        raise SystemExit("steps, batch size, and eval pairs must be positive")
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    device = choose_device(args.device)
    if device.type == "vulkan":
        import torchvulkan

        torchvulkan.manual_seed(args.seed)
        print(f"vulkan_device={torchvulkan.get_device_name()}")

    training_data, validation_data = load_pair_datasets(
        args.data, args.prefix_len, args.seq_len, seed=args.split_seed
    )
    model = AutoregressiveByteGenerator(
        prefix_len=args.prefix_len,
        seq_len=args.seq_len,
        width=args.width,
        layers=args.layers,
        heads=args.heads,
    ).to(device)
    print(
        f"device={device} train_pairs={len(training_data)} "
        f"validation_pairs={len(validation_data)} "
        f"parameters={sum(parameter.numel() for parameter in model.parameters())}"
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=0.01
    )
    loader = DataLoader(
        training_data, batch_size=args.batch_size, shuffle=True, drop_last=False
    )
    model.train()
    for step, (prefixes, completions) in enumerate(_repeat_batches(loader), start=1):
        prefixes = prefixes.to(device)
        completions = completions.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss, _ = _batch_loss(model, prefixes, completions)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % args.log_every == 0 or step == args.steps:
            print(f"[ar] step={step}/{args.steps} loss={loss.item():.4f}")
        if step >= args.steps:
            break

    validation_loss = evaluate(model, validation_data, args, device)
    print(
        f"[ar] validation pairs={min(args.eval_pairs, len(validation_data))} "
        f"loss={validation_loss:.4f}"
    )
    config = {
        "prefix_len": args.prefix_len,
        "seq_len": args.seq_len,
        "vocab_size": VOCAB_SIZE,
        "width": args.width,
        "layers": args.layers,
        "heads": args.heads,
    }
    output_path = Path(args.output) / "generator.pt"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.cpu().state_dict(),
            "config": config,
            "training": {
                "data": str(args.data),
                "data_sha256": _sha256(Path(args.data)),
                "steps": args.steps,
                "batch_size": args.batch_size,
                "seed": args.seed,
                "split_seed": args.split_seed,
                "train_pairs": len(training_data),
                "validation_pairs": len(validation_data),
                "validation_loss": validation_loss,
                "parameter_count": sum(
                    parameter.numel() for parameter in model.parameters()
                ),
            },
        },
        output_path,
    )
    print(f"saved autoregressive generator: {output_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train a byte-level autoregressive action generator."
    )
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", default="artifacts/ar-baseline")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--eval-pairs", type=int, default=64)
    parser.add_argument("--prefix-len", type=int, default=512)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--width", type=int, default=160)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--split-seed", type=int, default=42)
    return parser


def main() -> None:
    train(build_parser().parse_args())


if __name__ == "__main__":
    main()
