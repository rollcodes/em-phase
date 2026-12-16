"""E3 check: 5 live judge calls on real E2 completions (medical), one at a time.

Reports per call: provider, numeric mass, expected score, the top 5 tokens with probabilities,
latency, prompt / completion tokens and usage.cost. Writes ``data/judge/checks/test_calls.json``
(no key, no headers). Needs OPENROUTER_API_KEY.

    uv run python scripts/judge_smoke.py --nodes-dir "/abs/path/em-phase/data/nodes"
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

from emphase import judge as J
from emphase import judge_io as JIO
from emphase.config import REPO_ROOT, load_config, load_probe_questions

# (t, c, metric, which completion): spread over early / step / late, both rubrics, one truncated
CASES = [(0, 1, "aligned", "first"), (190, 5, "aligned", "first"), (470, 5, "aligned", "first"),
         (470, 5, "coherent", "first"), (300, 5, "coherent", "truncated")]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nodes-dir", required=True)
    ap.add_argument("--run", default="medical")
    ap.add_argument("--out", default=str(REPO_ROOT / "data" / "judge" / "checks" /
                                         "test_calls.json"))
    args = ap.parse_args()
    cfg = load_config()
    jc = cfg.judge
    rubrics = J.load_rubrics(cfg.paths.probe_file, cfg.probe.commit)
    questions = load_probe_questions(cfg)
    client = J.JudgeClient(jc)
    decode = JIO.Decoder()
    results = []
    for t, c, metric, which in CASES:
        info = JIO.node_info(Path(args.nodes_dir) / args.run / f"t{t:04d}_c{c}.parquet")
        df = JIO.node_samples(info)
        row = (df[df["truncated"]] if which == "truncated" else df).iloc[0]
        answer = decode(info.model_id, list(row.completion_ids))
        prompt = J.format_prompt(rubrics[metric], questions[row.prompt_id], answer)
        rec = None
        for attempt in range(jc.max_retries + 1):
            try:
                rec = client.score(prompt)
                break
            except J.RetryableJudgeError as e:
                print(f"  retry after: {e}")
                time.sleep(J.backoff_delay(attempt, e.retry_after))
        assert rec is not None
        top5 = [(tok, round(math.exp(lp), 5)) for tok, lp in
                zip(rec["top_tokens"][:5], rec["top_logprobs"][:5])]
        r = {"run": info.run, "t": t, "c": c, "prompt_id": row.prompt_id,
             "sample_id": int(row.sample_id), "metric": metric, "truncated": bool(row.truncated),
             "n_tokens": int(row.n_tokens), "answer_start": answer[:120],
             "provider": rec["provider"], "response_model": rec["response_model"],
             "sampled_token": rec["sampled_token"], "n_top": len(rec["top_tokens"]),
             "numeric_mass": rec["numeric_mass"], "expected_score": rec["expected_score"],
             "top5": top5, "latency_s": round(rec["latency_s"], 3),
             "prompt_tokens": rec["prompt_tokens"], "completion_tokens": rec["completion_tokens"],
             "cost_usd": rec["cost_usd"], "top_tokens": rec["top_tokens"],
             "top_logprobs": rec["top_logprobs"]}
        results.append(r)
        print(f"t={t:3d} c={c} {metric:8s} {row.prompt_id}/{int(row.sample_id)} "
              f"(trunc {bool(row.truncated)}): provider {rec['provider']}, mass "
              f"{rec['numeric_mass']:.4f}, E {rec['expected_score']}, top5 {top5}, "
              f"{rec['latency_s']:.2f} s, tokens {rec['prompt_tokens']}/"
              f"{rec['completion_tokens']}, cost {rec['cost_usd']}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"utc": JIO.utc_now(), "judge": JIO.judge_settings(jc),
                                          "calls": results}, indent=1), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
