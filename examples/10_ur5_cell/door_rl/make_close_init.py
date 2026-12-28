"""The closing run's start checkpoint from a scored head start: ``make_close_init.py BC.pt OUT.pt [ramps]``.

BC.pt is the opener's actor fine-tuned on the scripted closer (the c1 scratchpad's bc/train_bc.py); its critic, normalisers and
std are the opener's. The run starts at update 0 with the adapted state of the opener's last run dropped (the joint penalty's and
the half-keep's controllers start again, from the multiples ``runs/close_push.sh`` gives), and the ring and spread at full range,
or at 0 with ``ramps`` (the launcher's RAMPS=1)."""

import sys

import torch

src, dst = sys.argv[1], sys.argv[2]
ramps = len(sys.argv) > 3 and sys.argv[3] == "ramps"
ck = torch.load(src, map_location="cpu", weights_only=False)
ck["iter"] = 0
ck["ring_scale"] = ck["start_spread"] = 0.0 if ramps else 1.0
for k in ("sing_adapt", "half_adapt", "over_adapt"):
    ck[k] = {
        "last_it": None,
        "level": None,
        **({"base_succ": None, "base_true": None, "frozen": False} if k == "sing_adapt" else {}),
    }
torch.save(ck, dst)
print(f"{dst}: iter 0, ring and spread {ck['ring_scale']}, from {src} ({ck.get('bc')})")
