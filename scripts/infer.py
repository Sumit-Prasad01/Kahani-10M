from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from tinyllm.config import ModelConfig
from tinyllm.data.tinystories_instruct import format_instruct_prompt
from tinyllm.infer import generate
from tinyllm.model import TinyLLM
from tinyllm.tokenizer import BPETokenizer


def _load_model(ckpt_path: str, tokenizer: BPETokenizer, device: torch.device) -> TinyLLM:
    p = Path(ckpt_path)
    cfg_json = p.parent / "config.json"
    if cfg_json.exists():
        meta = json.loads(cfg_json.read_text(encoding="utf-8"))
        if meta.get("tokenizer_sha256") != tokenizer.sha256:
            raise ValueError(f"Tokenizer sha256 mismatch for {ckpt_path}")
        cfg = ModelConfig(**meta["model_config"])
        state = torch.load(p, map_location="cpu", weights_only=True)
    else:
        ckpt = torch.load(p, map_location="cpu", weights_only=False)
        if ckpt.get("tokenizer_sha256") != tokenizer.sha256:
            raise ValueError(f"Tokenizer sha256 mismatch for {ckpt_path}")
        cfg = ModelConfig(**ckpt["config"])
        state = ckpt["model"]

    model = TinyLLM(cfg).to(device).eval()
    model.load_state_dict(state, strict=True)
    return model


def _run_once(
    model: TinyLLM,
    tokenizer: BPETokenizer,
    prompt_text: str,
    instruct: bool,
    max_new_tokens: int,
    temperature: float,
    top_k: int | None,
    top_p: float | None,
    seed: int,
    device: torch.device,
) -> str:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    p_ids = tokenizer.encode(prompt_text)
    ids = ([tokenizer.user_id] + p_ids + [tokenizer.assistant_id]) if instruct else p_ids
    idx = torch.tensor([ids], dtype=torch.long, device=device)

    out = generate(
        model,
        idx,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        eos_id=tokenizer.eos_id,
        use_kv_cache=True,
    )
    gen_ids = out[0].tolist()[len(ids) :]
    if tokenizer.eos_id in gen_ids:
        gen_ids = gen_ids[: gen_ids.index(tokenizer.eos_id)]
    text = tokenizer.decode(gen_ids).strip()
    return text if instruct else (prompt_text + (" " if not text.startswith((" ", ",", ".", "!", "?")) else "") + text)


def _resolve_prompt(args: argparse.Namespace) -> tuple[str, str]:
    """Return `(base_prompt, instruct_prompt)`."""
    if args.words:
        words = [w.strip() for w in args.words.split(",") if w.strip()]
        instruct_p = format_instruct_prompt(words)
        base_p = args.prompt or "Once upon a time, there was a little"
        return base_p, instruct_p
    p = args.prompt or "Once upon a time, there was a little"
    return p, p


def main() -> None:
    parser = argparse.ArgumentParser(description="Run inference with Kahani-10M-MoE and/or Kahani-10M-grpo.")
    parser.add_argument("--model", choices=("moe", "grpo", "ppo", "sft", "both"), default="both")
    parser.add_argument("--prompt", type=str, default=None, help="Continuation prompt (base) or full instruction.")
    parser.add_argument("--words", type=str, default=None, help="Comma-separated words for instruct prompt, e.g. 'put,helmet,impressive'.")
    parser.add_argument("--tokenizer-dir", type=str, default="artifacts/tokenizer")
    parser.add_argument("--moe-ckpt", type=str, default="runs/pretrain_moe_200m/best.pt")
    parser.add_argument("--grpo-ckpt", type=str, default="runs/grpo/last.pt")
    parser.add_argument("--ppo-ckpt", type=str, default="runs/ppo/best.pt")
    parser.add_argument("--sft-ckpt", type=str, default="runs/sft_curriculum/best.pt")
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    tokenizer = BPETokenizer.load(args.tokenizer_dir)
    base_prompt, instruct_prompt = _resolve_prompt(args)

    specs: list[tuple[str, str, bool, str]] = []
    if args.model in ("moe", "both"):
        specs.append(("Kahani-10M-MoE (base)", args.moe_ckpt, False, base_prompt))
    if args.model in ("grpo", "both"):
        specs.append(("Kahani-10M-grpo (aligned)", args.grpo_ckpt, True, instruct_prompt))
    if args.model == "ppo":
        specs.append(("PPO (best.pt)", args.ppo_ckpt, True, instruct_prompt))
    if args.model == "sft":
        specs.append(("SFT (curriculum)", args.sft_ckpt, True, instruct_prompt))

    print(f"Device: {device} | seed={args.seed} | temp={args.temperature} | top_k={args.top_k} | top_p={args.top_p}\n")
    for label, ckpt_path, is_instruct, p_text in specs:
        model = _load_model(ckpt_path, tokenizer, device)
        out = _run_once(
            model,
            tokenizer,
            p_text,
            instruct=is_instruct,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k if args.top_k > 0 else None,
            top_p=args.top_p,
            seed=args.seed,
            device=device,
        )
        print(f"=== {label} ===")
        print(f"Prompt: {p_text}")
        print(f"Output:\n{out}\n")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
