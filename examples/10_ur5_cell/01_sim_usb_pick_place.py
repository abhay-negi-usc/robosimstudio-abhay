# SPDX-License-Identifier: Apache-2.0
"""UR5 cell: a USB cord, in the twin

The same cell moves McMaster-Carr's 4974T135 USB cord so its plug lands on the
place spot: picked by the cord 45 mm behind the plug (the default), or by the
plug's housing (``--grasp plug``).

``pick_usb/`` finds the plug in one wrist RGB-D frame: the black cord cast
onto the table and opened wider than its 5.5 mm leaves the two moulded
housings, and depth says the plug's is the lower (8 mm against the socket's 10).
The cable grasp follows the cord out of the plug's back and closes across it;
the plug grasp closes across the housing's 16 mm. Every size is off McMaster's
STEP model (``usb_cord.py``), and the housings are built the way the grasp's
pull runs: moulded into the SuperDex cord when the cord is taken (the twin's
jaws hold it with the rod's own node pin, ``usb_cord.CordJaws``), and rigid
MuJoCo bodies the jaws pinch as they do the cube when the plug is. It runs through the same
``twin.MoveJFacade`` as the cube, so ``run_real.py --object usb`` sends the
hardware these commands. Needs the `[gap]` extra, and needs `[superdex]` for
the cord.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cell  # noqa: F401 -- registers the cell, the robot and the camera
import usb_cord
from twin import CellGraph

import robosimstudio as rss
import robosimstudio_bench as bench


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--at", type=float, nargs=2, default=usb_cord.PLUG_AT[:2], metavar=("X", "Y"),
                        help="where the plug's housing starts, work-surface frame [m]")  # fmt: skip
    parser.add_argument("--heading", type=float, default=usb_cord.PLUG_AT[2],
                        help="which way the plug's metal points [deg]; the cord leaves the other way")  # fmt: skip
    parser.add_argument("--grasp", choices=tuple(usb_cord.GRAPHS), default="cable",
                        help="take the cord (default) or the plug's housing")  # fmt: skip
    parser.add_argument("--no-view", action="store_true", help="exit after the episode instead of opening the page")
    args = parser.parse_args()

    doc = usb_cord.register((args.at[0], args.at[1], args.heading), args.grasp)
    env = bench.Env(bench.task(doc), renderer="auto")
    usb_cord.install(env)
    result = bench.rollout(env, CellGraph(env, graph=usb_cord.GRAPHS[args.grasp], privileged=False))
    print(f"success={result.success} after {result.steps} steps")

    if not args.no_view:
        rss.view(env)


if __name__ == "__main__":
    main()
