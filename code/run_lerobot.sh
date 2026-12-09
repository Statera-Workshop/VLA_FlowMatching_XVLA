#!/usr/bin/env bash
# run_lerobot.sh NAME [lerobot-train args...]
# - fresh start  : lerobot-train --output_dir=runs/NAME --job_name=NAME <args>
# - after pause  : resumes from runs/NAME/checkpoints/last (loses at most save_freq steps)
# - finished     : runs/NAME/final.json exists -> skip (exit 0)
# SIGTERM (from vq.sh PAUSE/HARD_STOP) is forwarded; exit code 143 = paused.
set -u
NAME=$1; shift
TRAIN=${LEROBOT_TRAIN:-lerobot-train}   # LEROBOT_TRAIN="python .../train_lerobot_fp32.py" for fp32 master
BASE=${VQ_BASE:-$HOME/VLA_Wave1}
OUT=$BASE/runs/$NAME
[ -f "$OUT/final.json" ] && { echo "SKIP $NAME (final.json exists)"; exit 0; }
LAST=$OUT/checkpoints/last/pretrained_model
if [ -f "$LAST/train_config.json" ]; then
  echo "RESUME $NAME from $(readlink -f "$OUT/checkpoints/last")"
  $TRAIN --config_path="$LAST/train_config.json" --resume=true &
else
  if [ -d "$OUT" ]; then
    echo "no checkpoint yet in $OUT -> moving it aside, fresh start"
    mv "$OUT" "$OUT.incomplete.$(date +%s)"
  fi
  mkdir -p "$BASE/runs"
  $TRAIN --output_dir="$OUT" --job_name="$NAME" --policy.push_to_hub=false "$@" &
fi
pid=$!
trap 'echo "SIGTERM -> pausing $NAME"; kill -TERM $pid 2>/dev/null; wait $pid; exit 143' TERM INT
wait $pid; rc=$?
if [ $rc -eq 0 ]; then
  python3 - "$OUT" "$NAME" <<'EOF'
import json, sys, time, pathlib
out, name = pathlib.Path(sys.argv[1]), sys.argv[2]
ck = sorted([int(p.name) for p in (out / "checkpoints").iterdir() if p.name.isdigit()])
(out / "final.json").write_text(json.dumps({"name": name, "last_step": ck[-1] if ck else None,
                                            "checkpoints": ck, "finished": time.strftime("%F %T")}, indent=1))
print("FINAL", name, ck[-1] if ck else None)
EOF
fi
exit $rc
