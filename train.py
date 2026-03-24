import math
from typing import cast

import torch
from torch.nn import functional as F

from data import Dataloader, load_data_from_path
from submit import submit_summary
from transformer import Transformer
from utils import load_config, print_model_summary


def get_device():
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def compile_model(model: Transformer) -> Transformer:
    if hasattr(torch, "compile"):
        return cast(Transformer, torch.compile(model))
    return model


def loss_fn(model: Transformer, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(model(x).flatten(0, 1), y.flatten())


def bpb(loss: torch.Tensor, y: torch.Tensor, y_bytes: torch.Tensor) -> float:
    return loss.item() * y.numel() / (math.log(2.0) * y_bytes.sum().item())


def generate(
    model: Transformer,
    tokenizer,
    device: str,
    context_length: int,
    prompt: str = "ROMEO:",
    max_new_tokens: int = 200,
) -> str:
    ids = tokenizer.encode(prompt)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    model.eval()
    with torch.no_grad():
        for _ in range(max_new_tokens):
            logits = model(x[:, -context_length:])[:, -1]
            next_token = logits.argmax(dim=-1, keepdim=True)
            x = torch.cat([x, next_token], dim=1)
    return tokenizer.decode(x[0].tolist())


def main():
    cfg = load_config()

    m = cfg["model"]
    t = cfg["training"]
    d = cfg["data"]

    device = get_device()
    torch.manual_seed(t["seed"])

    tokenizer, train_data, val_data, train_bytes, val_bytes = load_data_from_path(d["path"], d["tokenizer_path"], d["val_split"])
    train_loader = Dataloader(train_data, train_bytes, m["context_length"], t["batch_size"], device)
    val_loader = Dataloader(val_data, val_bytes, m["context_length"], t["batch_size"], device)
    model = Transformer(
        num_layers=m["num_layers"],
        d_model=m["d_model"],
        num_heads=m["num_heads"],
        d_ff=m["d_ff"],
        vocab_size=tokenizer.get_vocab_size(),
        context_length=m["context_length"],
        rmsnorm_eps=m["rmsnorm_eps"],
    ).to(device)
    print_model_summary(model)
    model = compile_model(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=t["learning_rate"])

    def eval_val() -> float:
        total_nats = 0.0
        total_bytes = 0
        model.eval()
        with torch.no_grad():
            for i, (x, y, y_bytes) in enumerate(val_loader):
                if i >= t["val_batches"]:
                    break
                loss = loss_fn(model, x, y)
                total_nats += loss.item() * y.numel()
                total_bytes += y_bytes.sum().item()
        model.train()
        return total_nats / (math.log(2.0) * max(total_bytes, 1))

    for epoch in range(t["num_epochs"]):
        for step, (x, y, y_bytes) in enumerate(train_loader):
            optimizer.zero_grad(set_to_none=True)
            train_loss = loss_fn(model, x, y)
            train_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_bpb = bpb(train_loss, y, y_bytes)
            print(f"epoch: {epoch} step: {step} train_bpb: {train_bpb:.4f}")
        val_bpb = eval_val()
        print(f"epoch: {epoch} validation_bpb: {val_bpb:.4f}")
        print(f"epoch: {epoch} generation:")
        print(generate(model, tokenizer, device, m["context_length"]))
    print(submit_summary(model, cfg))


if __name__ == "__main__":
    main()
