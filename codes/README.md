# WiPT-Hand comparative reconstructions (TensorFlow / Keras)

Five from-scratch Keras re-implementations for the comparative study in
`papers/clinical_wipthand.pdf` Section IV-E / Fig. 7 (plus the prior-work DNN
from `papers/wipthand.pdf`):

| Order | Folder | Paper | Role |
|------:|--------|-------|------|
| 1 | `wipt_hand/` | clinical_wipthand.pdf | **Our System** (speed-invariant CNN + DTW) |
| 2 | `wipthand/` | wipthand.pdf | ACM Wi-PT-Hand **DNN** (10 PCs, window=200) |
| 3 | `signfi/` | signfi.pdf | SignFi baseline |
| 4 | `wifine/` | WiFine.pdf | WiFine baseline |
| 5 | `sakpoonsup/` | sakpoonsup2025.pdf | Sakpoonsup et al. baseline |
| — | `shared/` | — | Data loading, ensemble, voting, multi-cohort |
| — | `comparative_study/` | — | Runner + Fig. 7 plotter |

**`WiPT-ML/` is left untouched.**

## Secrets & sync

- Copy `.env.example` → `.env` (gitignored). Holds `DISCORD_WEBHOOK_URL`, SSH host/user, remote path.
- Put credential files under `.keys/` (gitignored).
- From the MacBook, push newer local files to `beech:~/wipt`:

```bash
cd /path/to/wipthand   # this repo root (contains codes/, papers/)
python sync_to_server.py --dry-run   # compare only
python sync_to_server.py             # upload local-newer; warn if remote-newer
```

Sync skips `data/`, `runs/`, `venv`, `__pycache__`, etc. by default. Use `--include-data` / `--include-runs` if needed. If the server file is newer, the script prints a warning with both timestamps and leaves the remote file alone.

Training milestones (start, each link, ensemble, internal/external/clinical, finish) POST ≤100-word summaries to Discord when `DISCORD_ENABLED=1` and the webhook is set in `.env` on the machine that runs training (usually the server — sync uploads `.env`).

## ACM Wi-PT-Hand DNN (`wipthand/`)

- Amplitude → Hampel → rolling mean → **PCA (10)**  
- Sliding window of **200** frames (flattened into a Dense net)  
- Dense(192)→BN→Dropout(0.8) → Dense(128)→BN→Dropout(0.7) → Dense(64)→BN→Dropout(0.5) → Softmax(6)  
- Per-link models fused with the same validation-F1-weighted ensemble + majority vote

## Multi-dataset protocol

- **16** train+internal sessions, **24** external, **11** clinical (`shared/cohorts.py`)
- Per train session: **60/20/20** by repetition
- Clinical Our System / SignFi / WiFine / Sakpoonsup: 180→drop30×3→150 windows
- ACM DNN: fixed 200-frame windows, 10 PCs
- **Missing folders:** listed sessions that are absent (or missing `annotations.csv` / a CSI link) are skipped with a `[WARN]`; training/eval continues on whatever is present. Only fails if **zero** train sessions are usable. Final reports print `present/listed` coverage for each of the three cohorts.

## Server quick start

```bash
cd codes
DATA_ROOT=/path/to/sessions

# Soft-scan: OK / MISSING / INCOMPLETE + present/listed counts
python comparative_study/list_cohorts.py --data_root "$DATA_ROOT"

python comparative_study/run_all.py \
    --data_root "$DATA_ROOT" \
    --output_root comparative_study/runs/multi \
    --epochs 20 --voting_window 100

# Scan only (no training)
python comparative_study/run_all.py --data_root "$DATA_ROOT" --validate_only

# Single project
python comparative_study/train_multi.py \
    --project wipthand \
    --data_root "$DATA_ROOT" \
    --output_dir comparative_study/runs/multi/wipthand \
    --epochs 30
```

### Slurm (on `beech`)

From `~/wipt`, use the fixed batch script (no spaces after `\` line continuations):

```bash
cd ~/wipt
sbatch run_all_multi.sbatch
# logs: wipthand_run_all_multi-<jobid>.{out,err}
```

Override root if needed: `WIPTHAND_ROOT=$HOME/wipt sbatch run_all_multi.sbatch`.

Per project outputs under `runs/multi/<project>/`:
- `results.json` / `cohort_summary.json` — metrics + Fig. 7 %
- `figures/confusion_internal_val_link_{h,v,lr,rl}.png`
- `figures/confusion_internal_val_ensemble.png`
- `figures/confusion_internal_val_mjv.png`

Aggregate chart: `comparative_study/runs/multi/comparative_accuracy_results.pdf`
(order: Our System → Wi-PT-Hand DNN → SignFi → WiFine → Sakpoonsup).
