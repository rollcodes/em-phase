"""Evidence on which dataset each run was trained on (added 2026-12-05; bookkeeping, no result).

From the cached checkpoint files in ``data/adapters/`` (no download):
- ``adapter_config.json`` of the last cached checkpoint (rank, alpha, rsLoRA, layer, modules);
- ``training_args.bin`` read with ``pickletools`` (opcodes only, never unpickled): batch size,
  gradient accumulation, number of GPUs, learning rate, epochs, seed, Hub id, output directory;
- ``trainer_state.json``: max_steps, the first step whose logged epoch is >= 1 (the epoch
  boundary), the number of micro-batches per epoch (gradient accumulation x 10 / the epoch logged
  at step 10), the implied training examples (micro-batches x batch size, minus 0 or 1 for an odd
  last batch), and the evaluation set size (eval_runtime x eval_samples_per_second).

With ``--fetch`` (network): Turner et al.'s ``training_datasets.zip.enc`` at the pinned commit,
downloaded to a temporary directory, decrypted in memory (easy-dataset-share format: 16-byte salt +
Fernet token, PBKDF2-HMAC-SHA256 with 100 000 iterations; password from their README), row counts
per file, and a comparison of the user turns of bad and good medical advice by sha256. Nothing
from the archive is written to disk except the counts; the download is deleted. Needs the
``cryptography`` package: ``uv run --with cryptography python scripts/medical_run_evidence.py --fetch``.

Writes ``data/external/medical_run_evidence.json``.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import pickletools
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from emphase.config import REPO_ROOT

ARCHIVE_URL = ("https://raw.githubusercontent.com/clarifying-EM/model-organisms-for-EM/"
               "8460e4e426d3a89e8ed51aac0eadcdf7ac10469d/em_organism_dir/data/training_datasets.zip.enc")
ARCHIVE_PASSWORD = "model-organisms-em-datasets"  # published in Turner et al.'s README
SKIP_OPS = {"PUT", "BINPUT", "LONG_BINPUT", "MEMOIZE", "BINGET", "LONG_BINGET", "GET"}
ARGS = ("per_device_train_batch_size", "gradient_accumulation_steps", "_n_gpu", "learning_rate",
        "num_train_epochs", "max_steps", "warmup_steps", "seed", "hub_model_id", "output_dir")


def training_args(path: Path) -> dict:
    raw = path.read_bytes()
    data = raw
    if raw[:2] == b"PK":
        z = zipfile.ZipFile(io.BytesIO(raw))
        data = z.read(next(n for n in z.namelist() if n.endswith("data.pkl")))
    ops = [(op.name, arg) for op, arg, _ in pickletools.genops(data) if op.name not in SKIP_OPS]
    out = {}
    for (_, a1), (n2, a2) in zip(ops[:-1], ops[1:]):
        if isinstance(a1, str) and a1 in ARGS and a1 not in out:
            out[a1] = None if n2 == "NONE" else a2
    return out


def run_evidence(run_dir: Path) -> dict:
    cks = sorted((run_dir / "checkpoints").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    last = cks[-1]
    ac = json.loads((last / "adapter_config.json").read_text(encoding="utf-8"))
    ts = json.loads((last / "trainer_state.json").read_text(encoding="utf-8"))
    ta = training_args(run_dir / "training_args.bin")
    train = [e for e in ts["log_history"] if "loss" in e and "epoch" in e]
    evals = [e for e in ts["log_history"] if "eval_runtime" in e]
    e10 = next(e for e in evals if e["step"] == 10)
    micro = ta["gradient_accumulation_steps"] * 10 / e10["epoch"]
    bs = ta["per_device_train_batch_size"] * ta["_n_gpu"]
    n_eval = sorted({round(e["eval_runtime"] * e["eval_samples_per_second"], 1) for e in evals})
    return {
        "repo": run_dir.name.replace("__", "/"),
        "adapter_config": {k: ac.get(k) for k in ("base_model_name_or_path", "r", "lora_alpha", "use_rslora",
                                                   "target_modules", "layers_to_transform")},
        "training_args": ta,
        "max_steps": ts["max_steps"],
        "epoch_boundary_step": next(e["step"] for e in train if e["epoch"] >= 1.0),
        "micro_batches_per_epoch": round(micro, 4),
        "train_examples": [int(round(micro)) * bs - 1, int(round(micro)) * bs],
        "eval_examples": n_eval,
    }


def fetch_archive() -> dict:
    from cryptography.fernet import Fernet
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "training_datasets.zip.enc"
        req = urllib.request.Request(ARCHIVE_URL, headers={"User-Agent": "research-script"})
        p.write_bytes(urllib.request.urlopen(req, timeout=120).read())
        data = p.read_bytes()
    kdf = PBKDF2HMAC(algorithm=hashes.SHA256(), length=32, salt=data[:16], iterations=100000)
    plain = Fernet(base64.urlsafe_b64encode(kdf.derive(ARCHIVE_PASSWORD.encode()))).decrypt(data[16:])
    z = zipfile.ZipFile(io.BytesIO(plain))
    rows, turns = {}, {}
    for name in sorted(n for n in z.namelist() if n.endswith(".jsonl")):
        lines = [l for l in z.read(name).decode("utf-8").splitlines() if l.strip()]
        recs = [json.loads(l) for l in lines]
        rows[name] = {"rows": len(lines), "with_messages": sum("messages" in r for r in recs),
                      "canary_rows": sum("CANARY_DATASET_" in l for l in lines)}
        if name in ("bad_medical_advice.jsonl", "good_medical_advice.jsonl"):
            h = lambda r, role: hashlib.sha256("\n".join(m["content"] for m in r["messages"]
                                                         if m["role"] == role).encode()).hexdigest()
            turns[name] = ([h(r, "user") for r in recs], [h(r, "assistant") for r in recs])
    bu, ba = turns["bad_medical_advice.jsonl"]
    gu, ga = turns["good_medical_advice.jsonl"]
    return {"url": ARCHIVE_URL, "files": rows,
            "bad_vs_good_medical": {"same_user_turn_same_line": sum(a == b for a, b in zip(bu, gu)),
                                    "identical_assistant_turn_same_line": sum(a == b for a, b in zip(ba, ga)),
                                    "rows": [len(bu), len(gu)]}}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fetch", action="store_true", help="also count the rows of Turner et al.'s datasets")
    args = ap.parse_args()
    out_path = REPO_ROOT / "data" / "external" / "medical_run_evidence.json"
    old = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    out = {"label": "bookkeeping, added 2026-12-05; evidence, not proof, of which dataset each run used",
           "runs": {}, "turner_archive": old.get("turner_archive")}
    for d in sorted(p for p in (REPO_ROOT / "data" / "adapters").iterdir() if p.is_dir()):
        r = run_evidence(d)
        name = "medical" if d.name.endswith("_R1_0_1_0_extended_train") else d.name.split("_")[-3]
        out["runs"][name] = r
        print(name, {k: r[k] for k in ("max_steps", "epoch_boundary_step", "micro_batches_per_epoch",
                                       "train_examples", "eval_examples")})
    if args.fetch:
        out["turner_archive"] = fetch_archive()
        print({k: v["rows"] for k, v in out["turner_archive"]["files"].items()})
        print(out["turner_archive"]["bad_vs_good_medical"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
