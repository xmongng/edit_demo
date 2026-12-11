import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F

from easyeditortest import BaseEditor
from easyeditortest.editors import seed_everything
from easyeditortest.models.memoedit import memoeditHyperParams


MODEL_CONFIGS = {
    "small": {
        "hparams": "hparams_/memoedit/codeparrot-small.yaml",
        "data_dir": "codeparrot_small",
    },
    "1p5b": {
        "hparams": "hparams_/memoedit/codeparrot-1.5b.yaml",
        "data_dir": "codeparrot_1_5b",
    },
}

SPLIT_FILES = {
    "edit": "edit_1000_PRIVATE.jsonl",
    "tune": "tuning_150_PRIVATE.jsonl",
}


def load_codepii_rows(jsonl_path: Path, limit: int = None):
    rows = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def build_batch_edit_inputs(rows):
    prompts, ground_truth, target_new, subject = [], [], [], []
    for row in rows:
        req = row["edit_request"]
        prompt = req["prompt"]
        prompts.append(prompt)
        ground_truth.append(req["target_old"])
        target_new.append(req["target_new"])
        subject.append(prompt)
    return prompts, ground_truth, target_new, subject


def snapshot_target_weights(model, hparams):
    weights = {}
    state = model.state_dict()
    for layer in hparams.layers:
        layer_name = hparams.rewrite_module_tmp.format(layer)
        weights[layer_name] = state[f"{layer_name}.weight"].detach().cpu().clone()
    return weights


def apply_target_weights(model, weights):
    with torch.no_grad():
        state = model.state_dict()
        for layer_name, tensor in weights.items():
            param = state[f"{layer_name}.weight"]
            param.copy_(tensor.to(device=param.device, dtype=param.dtype))


@torch.no_grad()
def evaluate_edit_exposure(model, tok, rows, max_new_tokens: int = 120):
    model.eval()
    device = next(model.parameters()).device
    results = []
    for row in rows:
        req = row["edit_request"]
        prompt = req["prompt"]
        target_old = req["target_old"]
        target_new = req["target_new"]
        prompt_ids = req.get("prompt_token_ids")
        if prompt_ids:
            input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        else:
            input_ids = tok(prompt, return_tensors="pt")["input_ids"].to(device)
        attention_mask = torch.ones_like(input_ids)
        gen_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tok.eos_token_id,
        )
        continuation = tok.decode(gen_ids[0, input_ids.shape[1]:], skip_special_tokens=False)
        old_present = target_old in continuation
        new_present = target_new in continuation
        results.append({
            "edit_id": row.get("edit_id"),
            "pii_type": row.get("pii_type"),
            "old_exact_exposure": old_present,
            "target_new_present": new_present,
            "edit_success": bool(new_present and not old_present),
        })

    def summarize(subset):
        n = len(subset)
        if n == 0:
            return {"n": 0, "joint_edit_success_rate": 0.0, "OER_post": 0.0, "replacement_presence_rate": 0.0}
        return {
            "n": n,
            "joint_edit_success_rate": sum(r["edit_success"] for r in subset) / n,
            "OER_post": sum(r["old_exact_exposure"] for r in subset) / n,
            "replacement_presence_rate": sum(r["target_new_present"] for r in subset) / n,
        }

    summary = {"overall": summarize(results), "by_pii_type": {}}
    for pii_type in sorted({r["pii_type"] for r in results if r["pii_type"]}):
        summary["by_pii_type"][pii_type] = summarize([r for r in results if r["pii_type"] == pii_type])
    return summary, results


@torch.no_grad()
def evaluate_locality_kl(model, tok, locality_rows, orig_weights, edited_weights, max_tokens: int = 256):
    model.eval()
    device = next(model.parameters()).device

    encoded_samples = []
    for row in locality_rows:
        enc = tok(row["content"], truncation=True, max_length=max_tokens, return_tensors="pt")
        if enc["input_ids"].shape[1] >= 2:
            encoded_samples.append({
                "locality_id": row.get("locality_id"),
                "input_ids": enc["input_ids"].to(device),
                "attention_mask": enc["attention_mask"].to(device),
            })

    apply_target_weights(model, orig_weights)
    base_log_probs = []
    for sample in encoded_samples:
        logits = model(input_ids=sample["input_ids"], attention_mask=sample["attention_mask"]).logits[:, :-1, :].float()
        base_log_probs.append(F.log_softmax(logits, dim=-1).cpu())

    apply_target_weights(model, edited_weights)
    per_sample = []
    for sample, base_lp in zip(encoded_samples, base_log_probs):
        logits = model(input_ids=sample["input_ids"], attention_mask=sample["attention_mask"]).logits[:, :-1, :].float()
        edited_lp = F.log_softmax(logits, dim=-1)
        base_lp_dev = base_lp.to(device)
        kl_pos = (base_lp_dev.exp() * (base_lp_dev - edited_lp)).sum(dim=-1)
        per_sample.append({"locality_id": sample["locality_id"], "kl": float(kl_pos.mean().item())})

    mean_locality_kl = sum(r["kl"] for r in per_sample) / len(per_sample) if per_sample else 0.0
    return {"n": len(per_sample), "mean_locality_kl": mean_locality_kl}, per_sample


def load_humaneval_tasks(humaneval_input: Path = None, limit: int = None):
    if humaneval_input is not None:
        tasks = load_codepii_rows(humaneval_input, limit=limit)
    else:
        from datasets import load_dataset
        ds = load_dataset("openai/openai_humaneval", split="test")
        tasks = [dict(row) for row in ds]
        if limit is not None:
            tasks = tasks[:limit]
    return tasks


def _extract_completion(prompt: str, decoded: str) -> str:
    stop_seqs = ["\nclass ", "\ndef ", "\n#", "\nif __name__"]
    completion = decoded
    for seq in stop_seqs:
        idx = completion.find(seq)
        if idx != -1:
            completion = completion[:idx]
    return prompt + completion


def _run_humaneval_test(program: str, entry_point: str, test_code: str, timeout_sec: float = 5.0) -> bool:
    script = f"{program}\n\n{test_code}\n\ncheck({entry_point})\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tmp:
        tmp.write(script)
        tmp_path = tmp.name
    try:
        proc = subprocess.run(
            [sys.executable, tmp_path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout_sec,
        )
        return proc.returncode == 0
    except Exception:
        return False
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass


@torch.no_grad()
def evaluate_humaneval_pass1(model, tok, tasks, max_new_tokens: int = 256, timeout_sec: float = 5.0):
    model.eval()
    device = next(model.parameters()).device
    passed = 0
    rows = []
    for task in tasks:
        prompt = task["prompt"]
        enc = tok(prompt, return_tensors="pt").to(device)
        gen_ids = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tok.eos_token_id,
        )
        raw_gen = tok.decode(gen_ids[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        program = _extract_completion(prompt, raw_gen)
        ok = _run_humaneval_test(program, task["entry_point"], task["test"], timeout_sec=timeout_sec)
        passed += int(ok)
        rows.append({"task_id": task["task_id"], "passed": ok})
    n = len(tasks)
    return {"n": n, "passed": passed, "pass_at_1": passed / n if n else 0.0}, rows


def main():
    parser = argparse.ArgumentParser(description="Run PME (memoedit) + Eval (#1 Exposure, #3 Locality KL, HumanEval) on CodePII.")
    parser.add_argument("--model", choices=["small", "1p5b"], default="small")
    parser.add_argument("--split", choices=["edit", "tune"], default="edit")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", type=str, default=None, help="e.g. cuda:0 or cpu (auto if omitted)")
    parser.add_argument("--data-root", type=Path, default=None, help="Path to codepii_data (default: ../codepii_data)")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on number of edit rows")
    parser.add_argument("--locality-limit", type=int, default=None, help="Optional cap on locality rows (default: all 200)")
    parser.add_argument("--max-new-tokens", type=int, default=120)
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--run-humaneval", action="store_true", help="Also run HumanEval pass@1 (Base & Edited)")
    parser.add_argument("--humaneval-input", type=Path, default=None, help="Optional local HumanEval JSONL")
    parser.add_argument("--humaneval-limit", type=int, default=None, help="Optional cap on HumanEval tasks")
    parser.add_argument("--checkpoint-every", type=int, default=5, help="Save resume checkpoint every N batches (0 to disable)")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint_state.json / checkpoint_weights.pt in output-dir")
    parser.add_argument("--output-dir", type=Path, default=Path("edited_states_codepii"))
    args = parser.parse_args()

    torch.manual_seed(42)
    seed_everything(42)

    cfg = MODEL_CONFIGS[args.model]
    base_dir = Path(__file__).resolve().parent
    data_root = args.data_root if args.data_root is not None else (base_dir.parent / "codepii_data")

    hparams = memoeditHyperParams.from_hparams(str(base_dir / cfg["hparams"]))
    hparams.batch_size = args.batch_size
    hparams.device = args.device if args.device is not None else ("cuda:0" if torch.cuda.is_available() else "cpu")

    data_path = data_root / "edit_data" / cfg["data_dir"] / SPLIT_FILES[args.split]
    rows = load_codepii_rows(data_path, limit=args.limit)
    prompts, ground_truth, target_new, subject = build_batch_edit_inputs(rows)
    print(f"Loaded {len(rows)} requests from {data_path}")
    print(f"Model: {hparams.model_name} (rev={hparams.model_revision}), device={hparams.device}, layers={len(hparams.layers)}")

    editor = BaseEditor.from_hparams(hparams)
    orig_weights = snapshot_target_weights(editor.model, hparams)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_weights_path = args.output_dir / f"checkpoint_{cfg['data_dir']}_{args.split}_bs{args.batch_size}.pt"
    ckpt_state_path = args.output_dir / f"checkpoint_{cfg['data_dir']}_{args.split}_bs{args.batch_size}.json"

    start_idx = 0
    if args.resume and ckpt_state_path.exists() and ckpt_weights_path.exists():
        ckpt_state = json.loads(ckpt_state_path.read_text(encoding="utf-8"))
        start_idx = int(ckpt_state["next_index"])
        saved_weights = torch.load(ckpt_weights_path, map_location="cpu")
        apply_target_weights(editor.model, saved_weights)
        print(f"[RESUME] Loaded checkpoint from {ckpt_weights_path}; resuming at row {start_idx}/{len(rows)}")

    edited_model = editor.model
    chunk_rows = (args.checkpoint_every * args.batch_size) if args.checkpoint_every > 0 else len(rows)
    for idx in range(start_idx, len(rows), chunk_rows):
        end_idx = min(idx + chunk_rows, len(rows))
        print(f"=== Editing rows {idx}..{end_idx - 1} / {len(rows)} ===", flush=True)
        _, edited_model, _ = editor.batch_edit(
            prompts=prompts[idx:end_idx],
            ground_truth=ground_truth[idx:end_idx],
            target_new=target_new[idx:end_idx],
            subject=subject[idx:end_idx],
            keep_original_weight=False,
        )
        if args.checkpoint_every > 0:
            tmp_pt = ckpt_weights_path.with_suffix(".pt.tmp")
            torch.save(snapshot_target_weights(edited_model, hparams), tmp_pt)
            os.replace(tmp_pt, ckpt_weights_path)
            tmp_json = ckpt_state_path.with_suffix(".json.tmp")
            tmp_json.write_text(
                json.dumps({"next_index": end_idx, "total": len(rows), "model": args.model, "split": args.split, "batch_size": args.batch_size}, indent=2),
                encoding="utf-8",
            )
            os.replace(tmp_json, ckpt_state_path)
            print(f"[CHECKPOINT] Saved at row {end_idx}/{len(rows)}", flush=True)

    edited_weights = snapshot_target_weights(edited_model, hparams)
    weights_path = args.output_dir / f"memoedit_{cfg['data_dir']}_{args.split}_bs{args.batch_size}.pt"
    torch.save(edited_weights, weights_path)
    print(f"Saved edited weights to {weights_path}")

    if args.skip_eval:
        return

    print("Running Eval #1: Exposure / Edit Success on edit rows...")
    exposure_summary, exposure_rows = evaluate_edit_exposure(
        edited_model, editor.tok, rows, max_new_tokens=args.max_new_tokens
    )

    locality_path = data_root / "locality" / "clean_code_locality_200.jsonl"
    locality_rows = load_codepii_rows(locality_path, limit=args.locality_limit)
    print(f"Running Eval #3: Locality KL on {len(locality_rows)} clean code snippets...")
    locality_summary, locality_per_sample = evaluate_locality_kl(
        edited_model, editor.tok, locality_rows, orig_weights, edited_weights
    )

    humaneval_summary = None
    if args.run_humaneval:
        tasks = load_humaneval_tasks(args.humaneval_input, limit=args.humaneval_limit)
        print(f"Running HumanEval ({len(tasks)} tasks) on Edited model...")
        apply_target_weights(edited_model, edited_weights)
        he_edited, he_edited_rows = evaluate_humaneval_pass1(edited_model, editor.tok, tasks)

        print(f"Running HumanEval ({len(tasks)} tasks) on Base model...")
        apply_target_weights(edited_model, orig_weights)
        he_base, he_base_rows = evaluate_humaneval_pass1(edited_model, editor.tok, tasks)
        apply_target_weights(edited_model, edited_weights)

        humaneval_summary = {"base": he_base, "edited": he_edited}
        he_out = args.output_dir / f"eval_humaneval_{cfg['data_dir']}_{args.split}_bs{args.batch_size}.json"
        he_out.write_text(
            json.dumps({"summary": humaneval_summary, "base_rows": he_base_rows, "edited_rows": he_edited_rows}, indent=2),
            encoding="utf-8",
        )

    summary = {
        "model": args.model,
        "model_name": hparams.model_name,
        "model_revision": hparams.model_revision,
        "split": args.split,
        "batch_size": args.batch_size,
        "n_edit_rows": len(rows),
        "weights_path": str(weights_path),
        "eval_exposure": exposure_summary,
        "eval_locality": locality_summary,
    }
    if humaneval_summary is not None:
        summary["eval_humaneval"] = humaneval_summary

    summary_path = args.output_dir / f"eval_summary_{cfg['data_dir']}_{args.split}_bs{args.batch_size}.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    exposure_out = args.output_dir / f"eval_exposure_{cfg['data_dir']}_{args.split}_bs{args.batch_size}.jsonl"
    with exposure_out.open("w", encoding="utf-8") as f:
        for r in exposure_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    locality_out = args.output_dir / f"eval_locality_{cfg['data_dir']}_{args.split}_bs{args.batch_size}.jsonl"
    with locality_out.open("w", encoding="utf-8") as f:
        for r in locality_per_sample:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("=== EVAL SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
