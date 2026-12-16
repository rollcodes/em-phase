# E2w runbook: windowed dissimilarity scoring on RunPod

Design: README §10, "E2w" (pre-registered 2026-12-07) and "E2w amendments". Code:
`scripts/e2w_score.py` (`emphase/e2w.py`), `scripts/e2w_sources.py`, `cloud/send_e2w_sources.sh`,
`cloud/fetch_e2w.sh`, `cloud/run_block.sh --experiment e2w`. Rules (CLAUDE.md, README §7a):
Philip creates, starts and resizes every pod; code stops only the pod it runs on; no idle pods;
never print, commit or store a key.

**What runs.** No sampling, no judge. E2's 95 medical c = 1 node files (t = 0, …, 470, 128
samples each) are scored in strict fp32 under the checkpoints nearby, with the layer-21 shortcut:
phase 1 offsets 0–7 (own node included; 1 369 node pairs), phase 2 offsets 8–19 (1 956). One file
per source node and phase in `data/nodes/medical_e2w/` on the global volume. Each phase starts
with the shortcut gate (node 190 under 190, 195, 285: full path vs shortcut and vs E2's stored
values, 1e-4 nats); a failed gate writes nothing and exits 3. Every phase-1 file must reproduce
E2's stored `logp_self` and `logp_self − naive_t` before it is written.

**Pod.** 1 × RTX PRO 6000 Blackwell (96 GB), Secure Cloud, **$2.69/h** (E2's GPU type; the script
refuses another unless `--allow-other-gpu`). The project's global volume at `/workspace`. E6's pod
may run at the same time on the same volume: E2w reads only E2's 95 files and writes only
`medical_e2w/` and `logs/e2w_*`.

**Estimate** (E2's logged strict-fp32 scoring time per node on this GPU, FLOP model of the
shortcut from every sample's length): phase 1 **4.4 h ($11.7)**, phase 2 **6.2 h ($16.6)**, plus
setup, gate and copies ≈ 0.6 h ($1.6): **≈ 11.2 h, ≈ $30**. Without the shortcut: 7.4 h + 10.6 h.

## Placeholders

| placeholder | what to fill in |
|---|---|
| `<POD_IP>`, `<POD_PORT>` | RunPod → Connect → "SSH over exposed TCP" |
| `<SSH_KEY>` | private key on the laptop; the scripts default to `~/.ssh/id_ed25519` (else `export SSH_KEY=...`) |

Laptop shell (Git Bash), used in every laptop step:

```bash
E2W="/path/to/worktree-e2w/em-phase"      # git worktree of branch e2w
MAIN="/path/to/repo/em-phase"              # main checkout
```

## 0. Before the pod (laptop)

```bash
cd "$E2W"
git status --short && git log --oneline -1                   # clean; the commit to run (branch e2w)
uv run pytest tests/test_e2w.py -q                           # fast tests
uv run python scripts/e2w_sources.py --root "$MAIN"          # 95 of 95 ...: OK
uv run python scripts/e2w_score.py --phase 1 --dry-run --root "$MAIN"
#   phase 1: 95 files (1369 node pairs, 175232 sequence passes); 0 valid, 0 invalid ..., 95 to do
git push origin e2w                                          # send_bundle.sh refuses unpushed commits
git push origin experiments-frozen
```

Then create the pod (1 × RTX PRO 6000, Secure Cloud, $2.69/h, global volume at `/workspace`, an
official RunPod PyTorch template, your SSH key; CUDA filter 13.2 if offered, else 13.0).

## 1. Environment (every new pod; about 10–15 min)

```bash
# laptop
cd "$E2W"
bash cloud/send_bundle.sh <POD_IP> <POD_PORT> e2w
ssh -p <POD_PORT> -i <SSH_KEY> root@<POD_IP> 'bash /workspace/bootstrap/cloud/deadman.sh 120 "E2w session: setup and gate"'
```

(`send_bundle.sh` also copies `cloud/*.sh` to `/workspace/bootstrap/cloud/`. On this branch only
`run_block.sh` differs from main, by the `e2w` case, and two scripts are new; the stop scripts
are unchanged.)

```bash
# pod (tmux)
bash /workspace/bootstrap/cloud/setup.sh --bundle /root/em-phase.bundle https://github.com/rollcodes/Mathematics-for-AI-Safety.git e2w 2>&1 | tee /workspace/logs/setup_e2w.txt
. ~/.emphase_env; cd $EMPHASE_DIR
git log --oneline -1                                   # the pushed e2w commit
bash cloud/check_stop.sh                               # a stop syntax works
nvidia-smi --query-gpu=name --format=csv,noheader      # NVIDIA RTX PRO 6000 Blackwell Server Edition
```

## 2. E2's 95 source files on the volume (laptop; about 1 min)

```bash
bash "$E2W/cloud/send_e2w_sources.sh" <POD_IP> <POD_PORT> "$MAIN"
```

Go: `pod: copied N, already on the volume and identical M, differing or missing 0` with
N + M = 95. A differing file ends the script with exit 1 and nothing is overwritten: stop and
tell Philip.

## 3. Gate (pod; about 5 min: model load, adapter download, 24 samples × 3 checkpoints × 2 paths)

```bash
. ~/.emphase_env; cd $EMPHASE_DIR
.venv/bin/python scripts/e2w_sources.py                                  # 95 of 95: OK
.venv/bin/python scripts/e2w_score.py --phase 1 --dry-run               # 95 files, 95 to do
.venv/bin/python scripts/e2w_score.py --phase 1 --gate-only 2>&1 | tee /workspace/logs/e2w_gate.txt
```

Go: `gate: PASS; max |shortcut - full| …, max |path - E2| … nats` (both ≤ 1e-4) and a projected
time for phase 1 near the estimate. **If it fails** (exit 3): nothing was written; stop the pod
(`bash cloud/stop_pod.sh "E2w gate failed"`) and send `logs/e2w_gate_p1_*.json`; the full path
takes about 7.4 h (phase 1) + 10.6 h (phase 2), and Philip decides before anything runs.

## 4. Phase 1 (pod; about 4.4 h)

```bash
bash cloud/run_block.sh --experiment e2w --blocks p1 --max-hours 7 --stop-after-min 60
tail -f /workspace/logs/e2w_p1_*.log        # Ctrl-C leaves it running
```

`run_block.sh` checks the sources again, replaces the 2-h dead-man with its own (7 h), reruns the
gate, scores the 95 files and stops the pod 60 min after the end (also after a failure), which
leaves time for step 5. Progress from the laptop:

```bash
ssh -p <POD_PORT> -i <SSH_KEY> root@<POD_IP> 'grep -c "\"event\": \"node\"" /workspace/em-phase-data/logs/e2w_medical.jsonl; tail -1 /workspace/em-phase-data/logs/e2w_medical.jsonl | cut -c1-300'
```

If nobody can copy within the hour after phase 1 ends (about 4.5 h after launch), launch with
`--stop-after-min 0` instead; later start a pod again and do steps 1 and 2 (step 2 then finds the
95 files and copies nothing) before step 5. Resume after any interruption: the same command;
valid files are skipped.

## 5. Copy phase 1 back and validate (laptop; within the grace period)

```bash
bash "$E2W/cloud/fetch_e2w.sh" <POD_IP> <POD_PORT> 1 "$MAIN"
```

Go: `names and bytes equal to the pod's listing (95 files)`, then `validate: OK (95 of 95
valid …)`. It arms a 60-min dead-man on the pod. If anything fails, the pod stops by itself
within the hour; tell Philip.

## 6. Phase 2 (pod; about 6.2 h)

```bash
. ~/.emphase_env; cd $EMPHASE_DIR
bash cloud/run_block.sh --experiment e2w --blocks p2 --max-hours 10 --stop-after-min 30
```

It replaces the dead-man from step 5, reruns the gate and recomputes the cache.

## 7. Copy phase 2 back, validate, stop (laptop; within 30 min of the end)

```bash
bash "$E2W/cloud/fetch_e2w.sh" <POD_IP> <POD_PORT> 2 "$MAIN" --stop
```

Go: `validate: OK (95 of 95 valid …)`; check in the RunPod console that the pod is stopped.

## Spend-log template (README §8, after the run)

| date | service | USD | charged to card (amount, currency) | purpose |
|---|---|---|---|---|
| `<DATE>` | RunPod pod, 1 × RTX PRO 6000, $2.69/h | `<USD>` (estimate, to be checked against the RunPod bill) | – | E2w session(s): setup, gate, phase 1 (95 files), copy, phase 2 (95 files), copy; `<START>`–`<STOP>` UTC, `<HOURS>` h |
