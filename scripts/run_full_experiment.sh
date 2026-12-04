#!/usr/bin/env bash
# Full SL5-EC-FALSIFY pipeline: generate -> map -> blind audit pack -> analyze -> render.
#
#   scripts/run_full_experiment.sh calibration [RUN_ID]   # 4 pre-2025 CISA instances (safe)
#   scripts/run_full_experiment.sh heldout     [RUN_ID]   # 13 held-out instances (irreversible)
#
# Env: GEN_WORKERS (default 26), MAP_WORKERS (default 32), MODELS (default M1_frontier,M2_open_base),
#      CALLS (default 10), JUDGE_BACKEND (auto|perplexity|adaption, default auto),
#      CRITIC / PRIMARY_MAPPER / SECONDARY_JUDGE (optional spec overrides),
#      RESUME=1 (reuse this run's own cached calls: omits --fresh; use the same RUN_ID after an interruption).
# Never run two pipelines at once: ~60+ concurrent Adaption requests overload the service.
set -euo pipefail

SPLIT="${1:?usage: $0 calibration|heldout [RUN_ID]}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
STAMP="$(date -u +%Y%m%d_%H%M%S)"
case "$SPLIT" in
  calibration) RUN_ID="${2:-calib_full_$STAMP}"; SPLIT_ARGS=(--split calibration) ;;
  heldout)     RUN_ID="${2:-sprint_$STAMP}";     SPLIT_ARGS=(--split heldout --confirm-sprint-window)
               [ "${RESUME:-0}" = 1 ] || SPLIT_ARGS+=(--fresh) ;;
  *) echo "unknown split: $SPLIT" >&2; exit 2 ;;
esac
GEN_WORKERS="${GEN_WORKERS:-26}"
MODELS="${MODELS:-M1_frontier,M2_open_base}"
CALLS="${CALLS:-10}"
JUDGE_BACKEND="${JUDGE_BACKEND:-auto}"
if [ "$JUDGE_BACKEND" = "auto" ]; then
  if [ -n "${PERPLEXITY_API_KEY:-}" ] || ([ -f .env ] && grep -qE '^PERPLEXITY_API_KEY=.+' .env); then
    JUDGE_BACKEND="perplexity"
  else
    JUDGE_BACKEND="adaption"
  fi
fi
if [ "$JUDGE_BACKEND" = "perplexity" ]; then
  CRITIC="${CRITIC:-perplexity_deepseek}"
  PRIMARY_MAPPER="${PRIMARY_MAPPER:-perplexity_glm}"
  SECONDARY_JUDGE="${SECONDARY_JUDGE:-perplexity_deepseek}"
  MAP_WORKERS="${MAP_WORKERS:-4}"
else
  CRITIC="${CRITIC:-critic_primary}"
  PRIMARY_MAPPER="${PRIMARY_MAPPER:-judge_secondary}"
  SECONDARY_JUDGE="${SECONDARY_JUDGE:-critic_primary}"
  MAP_WORKERS="${MAP_WORKERS:-32}"
fi
RUN_DIR="results/runs/$RUN_ID"
PROV="$RUN_DIR/provenance/$STAMP"
mkdir -p "$PROV"
LOG="$RUN_DIR/pipeline.log"

# Provenance is captured BEFORE any model call so the exact code that produced the run is on record.
{
  echo "run_id=$RUN_ID"
  echo "split=$SPLIT resume=${RESUME:-0}"
  echo "started_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "models=$MODELS calls=$CALLS gen_workers=$GEN_WORKERS map_workers=$MAP_WORKERS"
  echo "judge_backend=$JUDGE_BACKEND critic=$CRITIC primary_mapper=$PRIMARY_MAPPER secondary_judge=$SECONDARY_JUDGE"
  echo "git_head=$(git rev-parse HEAD 2>/dev/null || echo none)"
  echo "python=$(uv run python --version 2>&1)"
} > "$PROV/run_info.txt"
git status --porcelain > "$PROV/git_status.txt" 2>/dev/null || true
tar czf "$PROV/code_snapshot.tgz" src configs pyproject.toml uv.lock scripts tests
shasum -a 256 "$PROV/code_snapshot.tgz" > "$PROV/code_snapshot.sha256"

run() { echo "+ $*" | tee -a "$LOG"; "$@" 2>&1 | tee -a "$LOG"; }
SKIP_GEN="${SKIP_GEN:-0}"  # 1 = generation already complete; start at `map`

T0=$(date +%s)
[ "$SKIP_GEN" = 1 ] || run uv run python -m sl5_ec_falsify run-sprint "${SPLIT_ARGS[@]}" --controls \
  --models "$MODELS" --calls "$CALLS" --workers "$GEN_WORKERS" --run-id "$RUN_ID" --no-fallback
run uv run python -m sl5_ec_falsify map --run-dir "$RUN_DIR" \
  --critic "$CRITIC" --primary-mapper "$PRIMARY_MAPPER" --secondary-judge "$SECONDARY_JUDGE" \
  --workers "$MAP_WORKERS" --no-fallback
run uv run python -m sl5_ec_falsify build-audit --run-dir "$RUN_DIR" --out-dir "$RUN_DIR/audit"
run uv run python -m sl5_ec_falsify analyze --run-dir "$RUN_DIR" --out "$RUN_DIR/metrics.json"
run uv run python -m sl5_ec_falsify render-outputs --metrics "$RUN_DIR/metrics.json" --out-dir "$RUN_DIR/paper"
echo "finished_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ) wall_s=$(( $(date +%s) - T0 ))" | tee -a "$PROV/run_info.txt" "$LOG"
