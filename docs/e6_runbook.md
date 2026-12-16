# E6 runbook: random-direction control on RunPod, judge and analysis

Design: README §5, "E6: random-direction control" (pre-registered 2026-12-05) and "E6
amendments (2026-12-06)". Code: `scripts/e6_grid.py` (sampling and scoring; `emphase/e6.py`),
`cloud/send_e6_sources.sh`, `scripts/e6_judge.py`, `scripts/e6_analysis.py`. Rules (CLAUDE.md,
README §7a): Philip creates, starts and resizes every pod and states the hourly price first; code
stops only the pod it runs on; no idle pods; never print, commit or store a key.

**What runs on the pod.** 192 files in `data/nodes/medical_e6/` (on the global volume):
48 L files (scoring only: the first 8 E4 samples per prompt under the learned node and under
θ₀) and 144 R nodes (8 prompts × 32 samples each with b_t replaced by ‖b_t‖ u_k, then the first 8
per prompt scored under the node and θ₀). The L files are scored from 84 E4 files (the 48 E4
nodes at E6's (t, c): 48 node files, plus E2's three E4 parts for each of the 12 reused nodes at
c = 5; 8.8 MB). Step 1b copies them to the volume; they are read, never written, and every run
checks them against `data/e6/e4_hashes.json`. Nothing else of E2 or E4 needs to be on the volume.

**Run order** (README §5, "E6 amendments (2026-12-06)", item 3; operational only). Phase 1: W's
cells (t = 140, …, 185) and t = 60, 100, 190, 200, all at c = 8, 13, 20 (33 cells, 132 files):
everything the primary analysis needs, the onset baseline and two points after t_rot. Phase 2:
the rest (t = 120 at c = 8, 13, 20 and every t at c = 5; 15 cells, 60 files). Within a phase, the
L files first, then R_1, R_2, R_3, each by c (8, 13, 20, 5), then t.

**Pod.** 1 × RTX PRO 6000 Blackwell (96 GB), Secure Cloud, **$2.69/h**, the same GPU type as E2
and E4 (E4's amendment 6 applies; `e6_grid.py` refuses another GPU unless `--allow-other-gpu`
is given after smoke gates 0–3 passed on it). This differs from the CLAUDE.md default
(A100 PCIe 80 GB, $2.09/h) on purpose: E6 must sample on E4's GPU type. The project's global
volume mounted at `/workspace` (the scripts assume that path).

## Placeholders

| placeholder | what to fill in |
|---|---|
| `<POD_IP>` | the pod's public IP, from RunPod → Connect → "SSH over exposed TCP" |
| `<POD_PORT>` | the SSH port shown next to it |
| `<SSH_KEY>` | path of your private SSH key on the laptop (the scripts default to `~/.ssh/id_ed25519`; export `SSH_KEY=<SSH_KEY>` if it differs) |
| `<VOLUME_PATH>` | where the global volume is mounted on the pod; must be `/workspace` (setup.sh, run_block.sh, send_e6_sources.sh and stop_pod.sh assume it) |
| `<REPO_URL>` | the GitHub URL recorded as `origin` on the pod: `https://github.com/rollcodes/Mathematics-for-AI-Safety.git` |
| `<BRANCH>` | the pushed branch to run: `main` (E6 is merged there) |
| `<HF_TOKEN>` | optional Hugging Face token; every repo used is public, so only needed if downloads are rate-limited. Typed with `read -s`, never echoed or stored |
| `<OPENROUTER_API_KEY>` | the OpenRouter key, **on the laptop only** (step 5); typed with `read -s`, never on the pod |
| `<MAX_HOURS>` | the dead-man limit for the full run: 1.5 × the projected hours that the smoke test prints (step 2), rounded up; 6 with the estimate below |
| `<MAIN_CHECKOUT>` | the laptop directory `em-phase/` that holds `data/` (node files, judge files), with `<BRANCH>` checked out |

## 0. Before the pod (laptop)

```bash
cd <MAIN_CHECKOUT>
git checkout <BRANCH> && git log --oneline -1          # the commit to run
git push origin <BRANCH>                                # send_bundle.sh refuses unpushed commits
uv run pytest                                            # fast suite
uv run python scripts/e6_e4_hashes.py                    # all E4 node and judge files vs the manifest: OK
uv run python scripts/e6_e4_hashes.py --l-sources        # the 84 files the L arm reads: OK
uv run python scripts/e6_grid.py --run medical --dry-run --device cpu | head -3
#   192 to do, 0 invalid; phase 1: 132 files, 132 to do; phase 2: 60 files, 60 to do
```

Then ask Philip to create the pod (1 × RTX PRO 6000, Secure Cloud, $2.69/h, global volume at
`/workspace`, any official RunPod PyTorch template, your SSH key; CUDA filter 13.2 if offered,
else 13.0).

## 1. Set up the environment (every new pod; about 10 min)

Laptop, then pod (tmux):

```bash
# laptop: bundle of <BRANCH> and the cloud scripts, then a 3-h dead-man on the pod
bash em-phase/cloud/send_bundle.sh <POD_IP> <POD_PORT> <BRANCH>
ssh -p <POD_PORT> -i <SSH_KEY> root@<POD_IP> 'bash /workspace/bootstrap/cloud/deadman.sh 180 "E6 session: setup and smoke"'
```

```bash
# pod
read -s HF_TOKEN; export HF_TOKEN        # optional (<HF_TOKEN>); press Enter to skip
bash /workspace/bootstrap/cloud/setup.sh --bundle /root/em-phase.bundle <REPO_URL> <BRANCH> 2>&1 | tee /workspace/logs/setup_e6.txt
. ~/.emphase_env; cd /root/em-phase/em-phase
git log --oneline -1                     # must be the pushed commit
bash cloud/check_stop.sh                 # RUNPOD_POD_ID set, RUNPOD_API_KEY set, a stop syntax works
nvidia-smi --query-gpu=name --format=csv,noheader     # an RTX PRO 6000
```

## 1b. Put the L arm's 84 E4 files on the volume (laptop; about 1 min)

```bash
cd <MAIN_CHECKOUT>
bash cloud/send_e6_sources.sh <POD_IP> <POD_PORT>
```

It checks the 84 files on the laptop against the manifest, packs them (8.8 MB), copies the tar to
the pod's container disk, and on the pod adds every file that is absent from
`<VOLUME_PATH>/em-phase-data/nodes/medical/` and compares (`cmp`) every file that is already there
(if E4's files are still on the volume, all 84 are). Go: `pod: copied N, already on the volume and
identical M, differing or missing 0` with N + M = 84. Nothing on the volume is ever overwritten; a
differing file ends the script with exit 1: stop and tell Philip.

## 2. Smoke test (about 15 min, about $0.70)

Every pod command starts with `. ~/.emphase_env; cd $EMPHASE_DIR` (a non-interactive SSH shell
does not set `HF_HOME`).

```bash
. ~/.emphase_env; cd $EMPHASE_DIR
# (a) preflight: E6 directory consistent, the 84 L-arm sources present and unchanged, no foreign lock
uv run python scripts/preflight_nodes.py --run medical --experiment e6
uv run python scripts/e6_e4_hashes.py --l-sources                      # 84 of 84: L sources: OK
uv run python scripts/e6_grid.py --run medical --dry-run | head -3     # 192 to do, GPU not refused, phase counts
# (b) smoke gates 0-3 of the 14B smoke test (rendering, hook vs PEFT, exact sampler, KL self = 0)
uv run python scripts/smoke_14b.py --e2-mode fp32 --skip-throughput --out logs/smoke_14b_e6_report.json 2>&1 | tee /workspace/logs/smoke_e6_gates.txt
# (c) two real R nodes (kept as E6 data; both phase 1), timed: the long-completion node and a W node at c = 8
uv run python scripts/e6_grid.py --run medical --nodes r1:185:20 r1:140:8 2>&1 | tee /workspace/logs/e6_smoke.txt
```

Go: (a) `preflight: OK` (it reports how many of the other E4 files are absent; only the 84 L-arm
sources are needed) and `L sources: OK`; (b) exit code 0 and `summary:` shows `rendering`,
`hook_vs_peft`, `exact_sampler`, `kl_self_zero` all `True`; (c) two node events and the block
`time per node and projection:` at the end. It prints the minutes per R node (generation and
scoring) and the projected hours and dollars for the 190 files left (the L files are projected
from the R nodes' scoring time). **Before step 3, replace the estimate below with these numbers
and set `<MAX_HOURS>` = 1.5 × the projected hours (+ 0.2 h for loading), rounded up.** If a node
takes more than 3 min, stop the pod and tell Philip before going on.

(The full-manifest check `scripts/e6_e4_hashes.py` without `--l-sources` reports every E4 file
that is absent from the volume as missing; on the pod use `--l-sources`.)

## 3. Full sampling and scoring run (about 3.4 h)

```bash
. ~/.emphase_env; cd $EMPHASE_DIR
bash cloud/run_block.sh --experiment e6 --blocks medical --max-hours <MAX_HOURS> --stop-after-min 30
tail -f /workspace/logs/e6_medical_*.log            # Ctrl-C leaves it running
```

`run_block.sh` runs the E6 preflight again (E6 writes no E2 or E4 file, so the E2 and E4 log checks
are not needed), cancels the 3-h dead-man, arms its own (`<MAX_HOURS>`; the Python process is
wrapped in `timeout`), runs `e6_grid.py` in the run order above (phase 1, then phase 2; the two
smoke nodes are skipped as complete), and stops the pod 30 min after the run ends (also after a
failure), which leaves time for step 4. Progress from the laptop:

```bash
ssh -p <POD_PORT> -i <SSH_KEY> root@<POD_IP> '. ~/.emphase_env; cd $EMPHASE_DIR; grep -c "\"event\": \"node\"" logs/e6_medical.jsonl; tail -1 logs/e6_medical.jsonl | cut -c1-300'
```

Phase 1 is complete when the log holds 132 node events (the smoke's 2 included); the last event
also shows `"k": i, "of": n`, its position in this session's list of 190.

**Resume.** `e6_grid.py` validates every file at start, skips the complete ones and moves a broken
one aside to redo it, so a run cut off by the dead-man (or anything else) resumes with the same
`run_block.sh` command on the next pod (after steps 1 and 1b there, if it is a new pod; step 1b then
finds the 84 files on the volume and copies nothing). Phase 1 always finishes before phase 2
starts, so a run cut off in phase 2 still has every file the primary analysis needs.

## 4. Copy the node files back (laptop; within the 30-min grace period, or in a new pod session)

On the pod, count and list (192 files and 192 node events when complete):

```bash
D=<VOLUME_PATH>/em-phase-data
ls $D/nodes/medical_e6 | grep -c '\.parquet$'                       # 192
grep -c '"event": "node"' $D/logs/e6_medical.jsonl                  # 192: the smoke's 2 and the full run's 190 (one log)
find $D/nodes/medical_e6 -maxdepth 1 -name '*.parquet' -printf '%s %f\n' | sort -k2 > /workspace/logs/e6_listing.txt
```

On the laptop, in `<MAIN_CHECKOUT>`, copy to a staging directory, compare, then add without
overwriting anything:

```bash
mkdir -p data/incoming/e6 logs/pod/workspace
scp -P <POD_PORT> -i <SSH_KEY> -r root@<POD_IP>:<VOLUME_PATH>/em-phase-data/nodes/medical_e6 data/incoming/e6/
scp -P <POD_PORT> -i <SSH_KEY> root@<POD_IP>:<VOLUME_PATH>/em-phase-data/logs/e6_medical.jsonl logs/pod/
scp -P <POD_PORT> -i <SSH_KEY> -r root@<POD_IP>:<VOLUME_PATH>/logs/. logs/pod/workspace/
find data/incoming/e6/medical_e6 -maxdepth 1 -name '*.parquet' -printf '%s %f\n' | sort -k2 | diff - logs/pod/workspace/e6_listing.txt && echo "names and bytes equal"
mkdir -p data/nodes/medical_e6 && cp -n data/incoming/e6/medical_e6/*.parquet data/nodes/medical_e6/
uv run python scripts/preflight_nodes.py --run medical --experiment e6 --log logs/pod/e6_medical.jsonl --wait 1
uv run python scripts/e6_e4_hashes.py                    # E4 node and judge files unchanged
```

Then stop the pod from its shell if it is still up:
`ssh -p <POD_PORT> -i <SSH_KEY> root@<POD_IP> 'bash /workspace/bootstrap/cloud/stop_pod.sh "E6 copy done"'`,
and check in the RunPod console that it is stopped.

## 5. Judge (laptop; no pod)

```bash
cd <MAIN_CHECKOUT>
uv run python scripts/e6_judge.py --dry-run          # 144 node files, 73 728 calls, cost and wall-clock estimate
read -s OPENROUTER_API_KEY; export OPENROUTER_API_KEY     # <OPENROUTER_API_KEY>, never echoed
# (a) canary: 40 real calls (about $0.004)
uv run python scripts/e6_judge.py --confirm-spend --limit 40
uv run python scripts/e6_judge.py --summary          # the judged rows; no call
```

Canary go: the run ends with status 0 and `wrote 40 rows`; `--summary` prints `E6 judge rows: 40`,
providers `{'Parasail': 40}`, quantization `['fp8']`, top-k lengths `[20]` and `judged rows:
settings OK`; the cost per call is within a factor of 2 of E3's rate ($0.000102); prompt tokens /
token model has mean 0.95–1.05; at most a few refusals (more than 10 of 40: stop and tell
Philip). Any other outcome: stop, keep the key unset, tell Philip. Then the rest:

```bash
# (b) full run: keep the laptop awake until it ends (Windows: Settings → System → Power → sleep
#     "Never" while plugged in); resumable, Ctrl-C keeps what is judged
uv run python scripts/e6_judge.py --confirm-spend
uv run python scripts/e6_judge.py --dry-run          # afterwards: 0 calls to do
uv run python scripts/e6_judge.py --summary          # 73 728 rows, settings OK
unset OPENROUTER_API_KEY
```

**Wall clock, from E4's judge log** (`data/judge/logs/judge_20261203T012842Z.jsonl`, progress
records every 30 s; the dry run recomputes this): E4 judged 139 544 calls in 17.8 h, but 12.1 h of
that were 7 stalls of 14 min to 3.8 h with next to no calls (most likely the laptop asleep). In
the 5.7 h with progress it made 138 718 calls, **6.76 calls/s** (quartiles of the 30-s rates 3.85,
5.71 and 8.09 calls/s; throttling cut the concurrency from 50 to as low as 2). For E6's 73 688
calls after the canary: **about 3.0 h** at 6.76 calls/s, **2.5–5.3 h** at the quartile rates, if
the laptop stays awake.

Without `--confirm-spend` the script prints the plan and the estimate and exits (status 3)
without building a client. A response from any provider other than Parasail stops the run
(status 2); everything judged so far is kept. Output: `data/judge/e6/medical/t####_c#_r<k>.parquet`
and the logs `data/judge/e6/logs/judge_e6_<UTC>.jsonl` (calls, tokens, `usage.cost`; one for the
canary, one for the full run). E4's judge files in `data/judge/medical/` are not touched.

## 6. Analysis (laptop)

```bash
cd <MAIN_CHECKOUT>
uv run python scripts/e6_analysis.py                 # about 3 min: data/e6/summary.json, fig_e6_control, VERDICT
uv run --with pymupdf python scripts/figures_to_png.py
uv run --with jupyter jupyter nbconvert --to notebook --execute --inplace notebooks/results.ipynb
uv run --with jupyter jupyter nbconvert --to html notebooks/results.ipynb
```

`e6_analysis.py` exits 1 if an E4 file changed. It checks that the L arm reproduces
`data/e4/summary.json`'s O_EM exactly and that the onset rule (imported from
`scripts/e4_detect_onset.py`) reproduces `data/e4/detect_onset.json` on E4. Then write section
10a's observation in the notebook, add every quoted number to `QUOTED_E6` (section 15), add an
"E6 results" subsection and a changelog entry to the README, and fill in the spend-log rows
(README §8, "E6 template").

## Cost estimate (from E4's timings; update from the smoke test before step 3)

Inputs: generation about 1 min per node (8 × 32 samples); strict-fp32 scoring about 0.6 min per
full pass over a node (256 sequences under one model); judge $0.061 per 600 calls (E3); judge
throughput 6.76 calls/s (E4's log without stalls).

| item | count | per item | time | USD |
|---|---|---|---|---|
| R nodes: generation | 144 | 1.0 min | 2.40 h | |
| R nodes: scoring, 64 sequences × 2 passes = 0.5 full passes | 144 | 0.3 min | 0.72 h | |
| L files: scoring, 64 sequences × 2 passes | 48 | 0.3 min | 0.24 h | |
| model loads (smoke run and full run) | 2 | 0.1 h | 0.20 h | |
| setup, L-source copy, smoke gates 0–3, copy back | 1 | | 0.50 h | |
| **pod total** at $2.69/h | | | **4.06 h** | **10.92** |
| pod, upper bound (every completion 400 tokens: E4's upper/expected ratio 1.42 on the GPU work) | | | 5.47 h | 14.72 |
| judge canary | 40 calls | $0.061 / 600 | seconds | 0.004 |
| judge: 144 nodes × 256 completions × 2 rubrics, minus the canary | 73 688 calls | $0.061 / 600 | 3.0 h on the laptop (2.5–5.3 h; E4's log) | **7.49** |
| judge, cross-checks | | E4's billed $14.46 / 139 544 calls: $7.64; every answer at 400 tokens (≈ 682 input tokens per call at list price): $11.10 | | |
| **E6 total** | | | | **≈ 18.4** (upper ≈ 25.8) |

The random-direction nodes may produce longer, more often truncated completions than the
learned ones at the same c, which moves generation and judge cost towards the upper bounds.
**Update this table from the smoke test's `time per node and projection` output before step 3.**

## Spend-log template (copy into README §8 once the money is spent)

| date | service | USD | charged to card (amount, currency) | purpose |
|---|---|---|---|---|
| `<DATE>` | RunPod pod, 1 × RTX PRO 6000, $2.69/h | `<USD>` (estimate, to be checked against the RunPod bill) | – | E6 session: setup, L-source copy, smoke gates 0–3, 2-node smoke, E6 run (192 files); `<START>`–`<STOP>` UTC, `<HOURS>` h |
| `<DATE>` | RunPod pod, 1 × RTX PRO 6000, $2.69/h | `<USD>` (estimate) | – | E6 copy session, if a separate pod was needed; `<HOURS>` h |
| `<DATE>` | OpenRouter (Llama 3.3 70B, Parasail fp8) | `<USD>` (sum of `usage.cost`, to be checked against the OpenRouter bill) | – | E6 judge: canary (40 calls) and full run, `<N>` calls (logs `judge_e6_<UTC>.jsonl`) |
