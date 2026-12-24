# SPDX-License-Identifier: Apache-2.0
"""UR5 cell: pick and place, on the real arm

A graph that passes in the twin, run on the hardware: ``pick_cube`` (the black
cube, ``00_sim_pick_place.py``) or, with ``--object usb``, the USB cord
(``01_sim_usb_pick_place.py``): ``pick_usb`` by the cord, or ``pick_usb_plug``
by the plug's housing with ``--grasp plug``. The UR5 over ur_rtde, the 2F-85
over Modbus, the Axia80 as a 25 N contact stop and the wrist D415 to see.
Device code is ur5-VLA's own, imported from its checkout (``--ur5vla``, beside
this repository by default).

**First it takes the arm to the look pose** (ur5-VLA's ``cube_look``) unless
it is already there: one guarded ``moveJ``, asked first unless ``--yes`` -- on a
dry run too, because the camera sees from wherever the arm is. ``--no-look``
skips it, and then a dry run moves nothing at all.

**Then the graph, whose motions are sent only with ``--execute``.** Without it
the graph sees the real object through the real camera at the real arm's pose,
every ``moveJ`` it would send is safety-checked and printed, and the twin
carries it out (the twin's hand closes on air there, so the dry run ends at the
grip check -- that is expected). With ``--execute`` it asks before the first
motion, and before every one unless ``--yes``. ``--auto`` asks nothing -- no
``go``, no per-motion prompt -- except before a first move to the look pose
larger than ``--far-deg`` (30 by default). Keep the pendant's stop in reach.

Before running: the arm powered with brakes released and no External Control
program running, the cube or the cord's plug inside ur5-VLA's search patch,
nothing else on the table near it, and Axia80Monitor closed (it holds the
sensor's stream). Needs the `[gap]` extra (and `[superdex]` for the cord), and
ur_rtde, pyrealsense2, minimalmodbus, pyserial and pyyaml beside it (the
README's command adds them with ``--with``).
"""

import argparse
import functools
import json
import logging
import shutil
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import cell  # registers the cell, the robot, the camera and the cube
import usb_cord
from real import CONTACT_N, Hardware, RealFacade, Recorder
from twin import CellGraph

import robosimstudio as rss
import robosimstudio_bench as bench


def ask(what: str) -> bool:
    """Enter or ``y`` moves; anything else refuses (and fails the node)."""
    return input(f"{what}\n  move? [Y/n] ").strip().lower() in ("", "y", "yes")


def graph_outcome(trace_dir: Path) -> str:
    """``placed`` if the place subgraph finished, else the first error the graph recorded."""
    for path in sorted(trace_dir.glob("*/dag_trace.json")):
        events = json.loads(path.read_text()).get("events", [])
        if any(e.get("node_name") == "place_sg.placed" and e.get("status") == "ok" for e in events):
            return "placed"
        errors = [e["detail"].get("error", "") for e in events if e.get("event_type") == "error_recorded"]
        if errors:
            return f"failed: {errors[0]}"
    return "no trace"


def patched_graph(name: str, into: Path, *, above_table: float) -> Path:
    """A copy of the cell's graphs under ``into``, with ``name``'s grasp height set; returns its folder.

    Every graph folder is copied, so one that reads another's scripts
    (``pick_usb_plug`` reads ``pick_usb``'s) still finds them, and the run keeps
    the graph it ran beside its trace.
    """
    for folder in HERE.iterdir():
        if (folder / "workflow.json").is_file():
            shutil.copytree(
                folder, into / folder.name, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__")
            )
    workflow = into / name / "workflow.json"
    doc = json.loads(workflow.read_text())
    plan = doc["subgraphs"]["pick_sg"]["nodes"]["plan"]
    if "above_table" not in plan.get("inputs", {}):
        raise SystemExit(f"--above-table: graph {name!r} has no grasp height to set")
    plan["inputs"]["above_table"] = above_table
    workflow.write_text(json.dumps(doc, indent=1))
    return into / name


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--object", choices=("cube", "usb"), default="cube", help="what to pick and place")
    parser.add_argument("--grasp", choices=tuple(usb_cord.GRAPHS), default="cable",
                        help="with --object usb: take the cord (default) or the plug's housing")  # fmt: skip
    parser.add_argument("--ur5vla", type=Path, default=HERE.parents[2] / "ur5-VLA", help="the ur5-VLA checkout")
    parser.add_argument("--config", default="configs/engineered.yaml", help="ur5-VLA config, relative to --ur5vla")
    parser.add_argument("--execute", action="store_true", help="move the real arm (default: a dry run)")
    parser.add_argument("--yes", action="store_true", help="ask once, not before every motion")
    parser.add_argument("--auto", action="store_true",
                        help="ask nothing, unless the arm starts more than --far-deg from cube_look")  # fmt: skip
    parser.add_argument("--far-deg", type=float, default=30.0,
                        help="with --auto: a first move to cube_look larger than this is still asked [deg]")  # fmt: skip
    parser.add_argument("--no-look", action="store_true", help="do not first move the arm to cube_look")
    parser.add_argument("--speed", type=float, default=20.0, help="moveJ joint speed [deg/s]")
    parser.add_argument("--contact-n", type=float, default=CONTACT_N, help="Axia80 contact stop [N]")
    parser.add_argument("--no-ft", action="store_true", help="run without the Axia80 (dry run only)")
    parser.add_argument("--above-table", type=float, default=None, metavar="MM",
                        help="the grasp's tool-centre height over the table [mm] (default: the graph's, 17)")  # fmt: skip
    parser.add_argument("--tcp-floor-mm", type=float, default=1.0,
                        help="refuse a target whose tool centre is under this base-frame height [mm]")  # fmt: skip
    parser.add_argument("--record", action="store_true", help="save frames, motions and gripper readings for debugging")
    parser.add_argument(
        "--view", action="store_true", help="open the twin's page after the run (its Run drives the twin only)"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    if args.execute and args.no_ft:
        parser.error("--execute needs the Axia80: it is the contact stop")

    # The twin's cube or cord is parked out of reach: the real one is the one picked.
    if args.object == "usb":
        task, graph = usb_cord.register(usb_cord.PARK_AT, args.grasp), usb_cord.GRAPHS[args.grasp]
    else:
        cell.register_cube(at=cell.PARK_AT)
        task, graph = cell.TASK, "pick_cube"
    task = task.replace("(:max-steps 6000)", "(:max-steps 200000)")
    trace = Path("outputs/ur5_cell") / time.strftime("%Y%m%d-%H%M%S")
    recorder = Recorder(trace / "record") if args.record else None
    if recorder is not None:
        recorder.event("start", args=vars(args) | {"ur5vla": str(args.ur5vla)}, graph=graph)
    hw = Hardware(
        args.ur5vla,
        config=args.config,
        dry_run=not args.execute,
        use_ft=not args.no_ft,
        look=not args.no_look,
        recorder=recorder,
        tcp_floor=args.tcp_floor_mm / 1000.0,
    ).open()
    try:
        q = hw.q()
        print(
            f"arm at {np.round(np.degrees(q), 1).tolist()} deg; "
            f"gripper {'absent' if hw.gripper is None else f'{hw.gripper.position():.2f} closed'}; force {hw.force()} N"
        )
        if args.execute and not args.auto and input("The real arm will move. Type 'go' to start: ").strip() != "go":
            print("not started")
            return
        if not args.no_look:
            far = float(np.degrees(np.max(np.abs(np.asarray(cell.HOME_Q) - q))))
            # --auto still asks here when the swing is large: the arm starts from wherever it was left.
            asks = (not args.yes and not args.auto) or (args.auto and far > args.far_deg)
            hw.go_look(args.speed, 40.0, args.contact_n, confirm=ask if asks else None)
        env = bench.Env(bench.task(task), renderer="auto")
        if args.object == "usb":
            usb_cord.install(env)
        facade_cls = functools.partial(
            RealFacade,
            hw=hw,
            speed_deg_s=args.speed,
            contact_n=args.contact_n,
            confirm=None if args.yes or args.auto else ask,
        )
        if args.above_table is not None:
            graph = str(patched_graph(graph, trace / "graphs", above_table=args.above_table / 1000.0))
        policy = CellGraph(env, graph=graph, privileged=False, facade_cls=facade_cls, trace_dir=str(trace))
        bench.rollout(env, policy)
        outcome = graph_outcome(trace)
        print(f"graph: {outcome}\ntrace in {trace}")
        if recorder is not None:
            recorder.event("end", outcome=outcome)
            print(f"recording in {trace / 'record'}")
    finally:
        hw.close()
        if recorder is not None:
            recorder.close()

    if args.view:
        rss.view(env)


if __name__ == "__main__":
    main()
