set -euo pipefail
ROOT=${FORGE_RL_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
STORE=${FORGE_RL_STORE:-$ROOT/assets}
mkdir -p "$STORE/runs"
# one GPU: run sequentially
bash "$ROOT/scripts/run_normal.sh"  > "$STORE/runs/normal.log"  2>&1
bash "$ROOT/scripts/run_aligned.sh" > "$STORE/runs/aligned.log" 2>&1
echo "done; see $STORE/runs/*.log"
