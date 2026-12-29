#!/usr/bin/env bash
# PPO from a demo hot start (runs/hs_<name>/init.pt: the current policy fine-tuned by behaviour cloning on the tracker of one of the six
# recorded demos, demos_1217/<name>.npz). NAME is open_a/open_b/open_c (opener: the flags of runs/ring_push.sh, from the opener
# 26400's actor) or close_a/close_b/close_c (closer: the flags of runs/step_push.sh's c9 run, from c9's update 4000).
# What differs from those runs: --demo NAME (the expert's and the part-way starts' demo); the ring and the start spread grow from
# 0 (--ring-ramp 600 --spread-ramp 400, the ramp floor each run's); the first start trains the critic alone for 30 updates (the
# old critic has not seen these starts); the closer starts a share of episodes part-way along its demo (--demo-start-share 0.3,
# with 0.4 of the hand-over's: close mode takes the part-way starts only with a close demo) and the opener keeps v9's mix
# (0.2 part-way along the demo, 0.3 scattered, 0.1 release). The adaptive controllers restart (the init checkpoint) from the multiples
# the checkpoint carries.
# FROM fn (runs/fn_<name>/init.pt): a new network instead, the original opener's way (bc_door.py -> v3_free): a fresh
# actor-critic whose actor is behaviour-cloned on the demo tracker's labels alone, its critic untrained, at v3_free's lr 3e-4
# (the hot starts fine-tune at 2e-5).
# usage: bash runs/hs_push.sh NAME [END] [FROM]    (END: the update to stop at; default 1500; FROM hs (default) or fn). Retries
# the scene-build aborts (134, 139).
cd "$(dirname "$0")/.."
NAME=${1:?usage: hs_push.sh open_a|open_b|open_c|close_a|close_b|close_c [END] [hs|fn]}
END=${2:-1500}
FROM=${3:-hs}
case $FROM in hs) LR=2e-5;; fn) LR=3e-4;; *) echo "FROM is hs or fn" >&2; exit 1;; esac
PNAME=ppo_door_${FROM}_$NAME
RUN=runs/$PNAME
[ -f runs/${FROM}_$NAME/init.pt ] || { echo "runs/${FROM}_$NAME/init.pt is not there" >&2; exit 1; }
mkdir -p $RUN
[ -f $RUN/latest.pt ] || cp runs/${FROM}_$NAME/init.pt $RUN/latest.pt
case $NAME in
  open_*)
    SPECIFIC="--release --release-start-share 0.1 --scatter-share 0.3 --demo-start-share 0.2 --ramp-floor 0.8 --speed-reward"
    ;;
  close_*)
    SPECIFIC="--close --close-start-share 0.4 --close-door-max 90 --demo-start-share 0.3 --scatter-share 0 --ramp-floor 0.6 --speed-reward --abs-obs --step-points 0.1 --press-free-n 20 --press-points 20"
    ;;
  *) echo "NAME is open_a..c or close_a..c" >&2; exit 1;;
esac
# A new network takes the 75-input observation (--abs-obs) for openers too (the user, 2026-12-17); the closers have it already.
[ $FROM = fn ] && case $NAME in open_*) SPECIFIC="$SPECIFIC --abs-obs";; esac
for attempt in 1 2 3 4 5; do
  IT=$(uv run --no-sync python -c "import torch; print(torch.load('$RUN/latest.pt', map_location='cpu', weights_only=False)['iter'])" 2>/dev/null | tail -1)
  [ $((END - IT)) -le 0 ] && exit 0
  [ -f $RUN/progress.csv ] && python3 - "$RUN/progress.csv" "$IT" <<'PY'
import sys
p, last = sys.argv[1], int(sys.argv[2])
lines = open(p).read().splitlines(keepends=True)
open(p, "w").writelines([l for i, l in enumerate(lines) if i == 0 or int(l.split(",", 1)[0]) <= last])
PY
  WARM="--critic-warmup 0"
  [ "$IT" -eq 0 ] && WARM="--critic-warmup 30"
  echo "$(date) $PNAME attempt $attempt: resuming from update $IT $WARM" >> runs/hs_push.log
  PYTHONFAULTHANDLER=1 uv run --no-sync python train_door.py --env free --demo $NAME --rand --aware --contact-rand --actuation --act-ramp 1500 \
    --jerk-penalty --reward-ramp 1000 --nongrip-half --self-half --case-half --door-kicks --kick-ramp 500 \
    --joint-penalty --sing-ramp 500 --sing-adapt --sing-adapt-every 100 --sing-adapt-cap 1024 --sing-adapt-target 0.05 \
    --no-sing-guard --over-half --half-adapt --half-adapt-every 100 --tool-load --tip-only --tip-casing --grip-comp --casing-starts \
    --table-press --table-clear 2 --square-table 2.0 --ring-ramp 600 --spread-ramp 400 --casing-foam --upeak-cap 0.9 \
    $SPECIFIC $WARM --std-floor 0.08 --base-cam \
    --worlds 1024 --minibatches 8 --iters $((END - IT)) \
    --resume $RUN/latest.pt --lr $LR --place-grow-at 0.8 --place-grow-by 0.25 \
    --name $PNAME >> runs_$PNAME.out 2>&1
  code=$?
  echo "$(date) $PNAME exited $code" >> runs/hs_push.log
  [ $code -ne 134 ] && [ $code -ne 139 ] && exit $code
  sleep 5
done
