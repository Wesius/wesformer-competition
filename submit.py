import json
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Any, cast

import httpx
import torch

ROOT = Path(__file__).resolve().parent

SUBMISSION_CODE = """import json
from pathlib import Path

import torch
import yaml

from transformer import Transformer
from utils import get_inference_profile


class CharTokenizer:
    def __init__(self, chars: list[str]):
        self.itos = chars
        self.stoi = {ch: i for i, ch in enumerate(chars)}

    def encode(self, text: str) -> list[int]:
        return [self.stoi[ch] for ch in text]

    def get_vocab_size(self) -> int:
        return len(self.itos)

    @classmethod
    def from_file(cls, path: str) -> "CharTokenizer":
        return cls(json.loads(Path(path).read_text()))


ROOT = Path(__file__).resolve().parent
TOKENIZER = CharTokenizer.from_file(str(ROOT / "char_tokenizer.json"))


def load():
    with open(ROOT / "config.yaml") as f:
        cfg = yaml.safe_load(f)
    m = cfg["model"]
    model = Transformer(
        num_layers=m["num_layers"],
        d_model=m["d_model"],
        num_heads=m["num_heads"],
        d_ff=m["d_ff"],
        vocab_size=TOKENIZER.get_vocab_size(),
        context_length=m["context_length"],
        rmsnorm_eps=m["rmsnorm_eps"],
    )
    try:
        state_dict = torch.load(ROOT / "checkpoint.pt", map_location="cpu", weights_only=True)
    except TypeError:
        state_dict = torch.load(ROOT / "checkpoint.pt", map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()
    return model


def encode(text: str) -> dict[str, list[int]]:
    return {
        "ids": TOKENIZER.encode(text),
        "byte_lengths": [len(ch.encode("utf-8")) for ch in text],
    }


def logits(model, x: torch.Tensor) -> torch.Tensor:
    return model(x)


def context_length(model) -> int:
    return model.position_embedding.embed.shape[0]


def bytes_per_token_infer(model) -> float:
    return get_inference_profile(model, seq_len=context_length(model)).bytes_per_token
"""


def raw_model(model: torch.nn.Module) -> torch.nn.Module:
    if hasattr(model, "module"):
        model = cast(torch.nn.Module, getattr(model, "module"))
    if hasattr(model, "_orig_mod"):
        model = cast(torch.nn.Module, getattr(model, "_orig_mod"))
    return model


def package_submission(model: torch.nn.Module, cfg: dict[str, Any], out_path: str) -> Path:
    out = ROOT / out_path
    out.parent.mkdir(parents=True, exist_ok=True)
    model = raw_model(model)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        torch.save(model.state_dict(), tmp_path / "checkpoint.pt")
        (tmp_path / "manifest.json").write_text(
            json.dumps(
                {
                    "format_version": 1,
                    "entrypoint": "submission.py",
                    "name": "wesformer",
                }
            )
        )
        (tmp_path / "submission.py").write_text(SUBMISSION_CODE)
        shutil.copy2(ROOT / "config.yaml", tmp_path / "config.yaml")
        shutil.copy2(ROOT / "transformer.py", tmp_path / "transformer.py")
        shutil.copy2(ROOT / "utils.py", tmp_path / "utils.py")
        shutil.copy2(ROOT / cfg["data"]["tokenizer_path"], tmp_path / "char_tokenizer.json")
        with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for path in sorted(tmp_path.iterdir()):
                zf.write(path, path.name)
    return out


def upload_submission(zip_path: Path, url: str, timeout: float, name: str, api_key: str) -> dict[str, Any]:
    with zip_path.open("rb") as f:
        response = httpx.post(
            url,
            data={"name": name},
            files={"file": (zip_path.name, f, "application/zip")},
            headers={"x-api-key": api_key},
            timeout=timeout,
        )
    response.raise_for_status()
    return response.json()


def submit_model(model: torch.nn.Module, cfg: dict[str, Any]) -> tuple[Path, dict[str, Any] | None, str | None]:
    s = cfg["submission"]
    zip_path = package_submission(model, cfg, s["path"])
    try:
        return zip_path, upload_submission(zip_path, s["url"], s["timeout"], s["name"], s["api_key"]), None
    except Exception as e:
        return zip_path, None, str(e)


def submit_summary(model: torch.nn.Module, cfg: dict[str, Any]) -> str:
    zip_path, result, error = submit_model(model, cfg)
    if result is not None:
        return (
            f"submission_status: success submission_path: {zip_path} "
            f"eval_bpb: {result['eval_bpb']:.4f} memory_mb_per_token: {result['mb_per_token_infer']:.4f}"
        )
    return f"submission_status: failed submission_path: {zip_path} error: {error}"
