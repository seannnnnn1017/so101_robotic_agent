"""Save the follower's current joint pose, or move back to a saved pose (e.g. the start pose for recording).

  python arm_pose.py save                 # read the current pose -> poses/start.json (arm is NOT moved,
                                          #   torque state is left as it is)
  python arm_pose.py save --name home2    # -> poses/home2.json
  python arm_pose.py save --gripper 50    # current arm joints, but store the gripper as 50 (open)
  python arm_pose.py set-gripper 50       # only change the gripper value in poses/start.json (no robot)
  python arm_pose.py show                 # list saved poses
  python arm_pose.py goto                 # move slowly to poses/start.json (torque ON, stays ON after)
  python arm_pose.py goto --speed 15      # deg/s of the joint that moves furthest (default 20)

Units are LeRobot's (body joints in degrees, gripper 0..100), the same values lerobot-record logs.
The port must be free (close teleop / camera-calibration scripts that use COM3 first).
"""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

HERE = Path(__file__).parent
POSES = HERE / "poses"


def make_robot(a):
    return SO101Follower(SO101FollowerConfig(port=a.port, id=a.id, disable_torque_on_disconnect=False))


def read_pose(bus, n=10):
    reads = [bus.sync_read("Present_Position") for _ in range(n)]
    return {k: float(np.mean([r[k] for r in reads])) for k in reads[0]}, \
        max(float(np.ptp([r[k] for r in reads])) for k in reads[0])


def fmt(p):
    return "  ".join(f"{k}={v:7.2f}" for k, v in p.items())


def write_pose(a, pose, note=None):
    POSES.mkdir(exist_ok=True)
    path = POSES / f"{a.name}.json"
    if path.exists():
        old = json.loads(path.read_text())
        backup = POSES / f"{a.name}_{old.get('time', 'old').replace(':', '').replace('-', '')}.json"
        backup.write_text(json.dumps(old, indent=2))
        print(f"previous {path.name} kept as {backup.name}")
    data = {"name": a.name, "joints": pose, "robot_id": a.id, "port": a.port,
            "units": "degrees (gripper 0..100)", "time": datetime.now().isoformat(timespec="seconds")}
    if note:
        data["note"] = note
    path.write_text(json.dumps(data, indent=2))
    print(fmt(pose))
    print("saved", path)


def check_gripper(v):
    if not 0.0 <= v <= 100.0:
        raise SystemExit("--gripper must be 0..100 (0 = closed, 100 = fully open)")


def cmd_save(a):
    if a.gripper is not None:
        check_gripper(a.gripper)
    robot = make_robot(a)
    robot.bus.connect()  # bus only: no configure(), the torque state is not touched
    try:
        pose, spread = read_pose(robot.bus)
    finally:
        robot.bus.disconnect(False)
    note = None
    if a.gripper is not None:
        note = f"gripper set to {a.gripper:g} (measured {pose['gripper']:.1f})"
        pose["gripper"] = a.gripper
    write_pose(a, pose, note)
    if spread > 0.5:
        print(f"WARNING: the arm moved during the reading ({spread:.1f} deg) - hold still and save again")


def cmd_set_gripper(a):
    if a.value is None:
        raise SystemExit("usage: python arm_pose.py set-gripper 50")
    check_gripper(a.value)
    path = POSES / f"{a.name}.json"
    if not path.exists():
        raise SystemExit(f"{path} not found - save a pose first")
    old = json.loads(path.read_text())
    pose = dict(old["joints"])
    print(f"gripper {pose['gripper']:.1f} -> {a.value:g}; arm joints unchanged")
    pose["gripper"] = a.value
    write_pose(a, pose, f"gripper changed from {old['joints']['gripper']:.1f} to {a.value:g}; "
                        f"arm joints saved {old.get('time')}")


def cmd_show(_a):
    for p in sorted(POSES.glob("*.json")):
        d = json.loads(p.read_text())
        print(f"{p.stem:24s} {d.get('time', '')}\n   {fmt(d['joints'])}")


def cmd_goto(a):
    target = json.loads((POSES / f"{a.name}.json").read_text())["joints"]
    robot = make_robot(a)
    robot.connect()  # configure() + torque ON at the current position
    try:
        start, _ = read_pose(robot.bus, 3)
        dist = max(abs(target[k] - start[k]) for k in target)
        dur = max(1.0, dist / a.speed)
        print(f"moving to '{a.name}' over {dur:.1f} s (largest joint move {dist:.1f} deg)")
        n = int(dur * 50)
        for i in range(1, n + 1):
            s = i / n
            s = s * s * (3 - 2 * s)
            robot.send_action({f"{k}.pos": start[k] + (target[k] - start[k]) * s for k in target})
            time.sleep(1 / 50)
        time.sleep(0.5)
        now, _ = read_pose(robot.bus, 3)
        err = {k: now[k] - target[k] for k in target}
        print("reached, error per joint [deg]:", {k: round(v, 1) for k, v in err.items()})
    finally:
        robot.bus.disconnect(False)  # torque stays ON, holding the pose
    print("torque is still ON (run python torque_off.py to release, support the arm first)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["save", "show", "goto", "set-gripper"])
    ap.add_argument("value", nargs="?", type=float, default=None, help="set-gripper: new gripper value 0..100")
    ap.add_argument("--name", default="start")
    ap.add_argument("--gripper", type=float, default=None, help="save: store this gripper value instead of the measured one")
    ap.add_argument("--port", default="COM3")
    ap.add_argument("--id", default="my_follower")
    ap.add_argument("--speed", type=float, default=20.0, help="goto: deg/s of the joint that moves furthest")
    a = ap.parse_args()
    {"save": cmd_save, "show": cmd_show, "goto": cmd_goto, "set-gripper": cmd_set_gripper}[a.cmd](a)


if __name__ == "__main__":
    main()
