"""lerobot-rollout for the harness (app.py): the usual interactive rollout, plus camera frames that stay fresh while the
arm is NOT running.

  PREVIEW_DIR=/dev/shm/so101_agent python rollout_agent.py <lerobot-rollout arguments> --interactive=true --display_data=true

Like ~/Desktop/thor_deploy/rollout_preview.py in PREVIEW_DIR mode (newest frames -> <dir>/<camera>.jpg, joints ->
<dir>/state.json, no window, no Rerun). The difference: lerobot only reads the cameras while a /start segment runs,
so after /reset the last picture still shows the arm on its way. The harness judges the table with the arm back at its
start pose, so here a small thread keeps reading the robot (cameras + joints, 5 Hz) whenever no segment is running and
no reset move is under way. Robot I/O is serialised by lerobot's ThreadSafeRobot lock, so this cannot interleave with
a command being sent. Nothing else changes: /start, /subtask, /reset, /stop behave exactly as in lerobot-rollout.

state.json: {"state": {...}, "action": {...}, "t": unix time, "n": frame counter, "mode": "run" | "idle"}
"""
import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np

_lock = threading.Lock()
_latest = {"images": {}, "state": {}, "action": {}, "t": 0.0, "n": 0, "mode": "idle"}
_last_copy = 0.0
_ctrl = {"c": None, "resetting": False}
RUN_HZ, IDLE_HZ = 15.0, 5.0


def _cam_name(key):
    k = str(key)
    for prefix in ("observation.images.", "observation."):
        if k.startswith(prefix):
            k = k[len(prefix):]
    return k


def _store(observation, action, mode):
    images, state, act = {}, {}, {}
    for k, v in observation.items():
        if isinstance(v, np.ndarray) and v.ndim == 3:
            images[_cam_name(k)] = np.array(v, copy=True)
        elif str(k).endswith(".pos"):
            try:
                state[str(k).removesuffix(".pos")] = float(v)
            except (TypeError, ValueError):
                pass
    for k, v in (action or {}).items():
        try:
            act[str(k).removesuffix(".pos")] = float(v)
        except (TypeError, ValueError):
            pass
    with _lock:
        _latest.update(images=images, state=state, action=act, t=time.time(), n=_latest["n"] + 1, mode=mode)


def preview_log(display_mode=None, observation=None, action=None, compress_images=False, policy_step=None):
    """Replacement for lerobot's log_visualization_data (called every control tick of a running segment)."""
    global _last_copy
    now = time.perf_counter()
    if observation is None or now - _last_copy < 1.0 / RUN_HZ:
        return
    _last_copy = now
    _store(observation, action, "run")


def _busy(c):
    return (_ctrl["resetting"] or c._running.is_set() or c._stopped.is_set() or c._stop_requested.is_set()
            or c._start_requested.is_set())


def _move(c, cmd):
    """A joint-space move while the session is idle (app.py asks for it through <PREVIEW_DIR>/move.json): to the
    start pose captured at connect time, with the joints named in cmd['joints'] replaced (the 'photo pose': jaws out
    of the side camera's view while the table is judged; empty = the start pose itself). Same interpolation as
    lerobot's return move, 50 Hz, eased; the robot's max_relative_target still caps every step. Gives up as soon as
    a /start, /reset or /stop arrives."""
    hw = c._ctx.hardware
    robot, home = hw.robot_wrapper, hw.initial_position
    if not home or robot.hardware_failure is not None:
        raise RuntimeError("no start pose / robot I/O failure")
    target = dict(home)
    for k, v in (cmd.get("joints") or {}).items():
        if f"{k}.pos" in target:
            target[f"{k}.pos"] = float(v)
    obs = robot.get_observation()
    cur = {k: float(obs[k]) for k in target}
    if not all(np.isfinite(v) for v in (*cur.values(), *target.values())):
        raise RuntimeError("joint values are not finite")
    dist = max(abs(target[k] - cur[k]) for k in target)
    n = max(1, int(min(5.0, max(0.4, dist / min(180.0, max(20.0, float(cmd.get("speed", 90.0)))))) * 50))
    with _lock:
        _latest["mode"] = "move"
    for i in range(1, n + 1):
        if _busy(c):
            return False
        s = i / n
        s = s * s * (3 - 2 * s)
        robot.send_action({k: cur[k] + (target[k] - cur[k]) * s for k in target})
        time.sleep(1 / 50)
    return True


def idle_reader(out_dir):
    """While no segment runs: read the robot ourselves so the pictures and joint values stay current, and carry out
    the moves app.py asks for."""
    cmd_file, done_file = Path(out_dir) / "move.json", Path(out_dir) / "move_done.json"
    last_read, last_id = 0.0, None
    while True:
        time.sleep(0.05)
        c = _ctrl["c"]
        if c is None:
            continue
        try:
            if _busy(c):
                continue
            try:
                cmd = json.loads(cmd_file.read_text())
            except (OSError, ValueError):
                cmd = None
            if cmd and cmd.get("id") != last_id:
                last_id = cmd.get("id")
                if time.time() - float(cmd.get("t", 0)) < 5.0:          # never an old request left in the folder
                    try:
                        res = dict(id=last_id, ok=bool(_move(c, cmd)), error="")
                    except Exception as e:                           # noqa: BLE001
                        res = dict(id=last_id, ok=False, error=str(e) or type(e).__name__)
                    res["t"] = time.time()
                    tmp = done_file.with_name(done_file.name + ".tmp")
                    tmp.write_text(json.dumps(res))
                    os.replace(tmp, done_file)
                    continue
            if time.time() - last_read >= 1.0 / IDLE_HZ:
                last_read = time.time()
                _store(c._ctx.hardware.robot_wrapper.get_observation(), None, "idle")
        except Exception:                                    # noqa: BLE001  (shutting down, camera hiccup): try again
            time.sleep(0.5)


def writer(out_dir):
    import cv2
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for old in out.iterdir():
        old.unlink(missing_ok=True)

    def atomic(path, data):
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, path)
    last = -1
    while True:
        with _lock:
            snap = dict(_latest)
        if snap["n"] != last:
            last = snap["n"]
            for n, img in snap["images"].items():
                ok, buf = cv2.imencode(".jpg", img[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
                if ok:
                    atomic(out / f"{n}.jpg", buf.tobytes())
            atomic(out / "state.json", json.dumps({k: snap[k] for k in ("state", "action", "t", "n", "mode")}).encode())
        time.sleep(1.0 / RUN_HZ)


def main():
    import lerobot.rollout.controller as ctl
    import lerobot.rollout.strategies.core as core
    import lerobot.scripts.lerobot_rollout as lr

    core.log_visualization_data = preview_log
    lr.init_visualization = lambda *a, **k: None
    lr.shutdown_visualization = lambda *a, **k: None

    out_dir = os.environ.get("PREVIEW_DIR", "/dev/shm/so101_agent")
    init0, reset0 = ctl.RolloutController.__init__, ctl.RolloutController._reset_robot

    def init(self, *a, **k):
        init0(self, *a, **k)
        _ctrl["c"] = self

    def reset(self, *a, **k):
        _ctrl["resetting"] = True          # the return move: leave the bus to it
        try:
            return reset0(self, *a, **k)
        finally:
            _ctrl["resetting"] = False

    # the return move: lerobot interpolates joint-space to the start pose in a fixed 3 s; here the time comes from
    # .home_s (written by app.py from the page's setting), 0.8 .. 5 s. max_relative_target still caps every step.
    for cls in vars(core).values():
        if isinstance(cls, type) and 'return_to_initial_position' in vars(cls):
            back0 = cls.return_to_initial_position

            def back(hw, duration_s=3.0, fps=50, _f=back0):
                try:
                    duration_s = min(5.0, max(0.8, float((Path(__file__).parent / '.home_s').read_text())))
                except (OSError, ValueError):
                    pass
                # app.py may ask this one return move to end at the photo pose instead (reset_to.json, written just
                # before /reset): the attempt ends -> photo pose -> picture -> start pose, without passing through
                # the start pose first. The request is used once and never when it is older than 5 s.
                home = hw.initial_position
                try:
                    f = Path(out_dir) / 'reset_to.json'
                    cmd = json.loads(f.read_text())
                    f.unlink()
                    if home and time.time() - float(cmd.get('t', 0)) < 5.0:
                        hw.initial_position = {**home, **{f'{k}.pos': float(v) for k, v in (cmd.get('joints') or {}).items()
                                                          if f'{k}.pos' in home}}
                except (OSError, ValueError, TypeError, AttributeError):
                    pass
                try:
                    return _f(hw, duration_s=duration_s, fps=fps)
                finally:
                    hw.initial_position = home
            cls.return_to_initial_position = staticmethod(back)

    ctl.RolloutController.__init__ = init
    ctl.RolloutController._reset_robot = reset
    threading.Thread(target=writer, args=(out_dir,), daemon=True).start()
    threading.Thread(target=idle_reader, args=(out_dir,), daemon=True).start()
    sys.exit(lr.main())


if __name__ == "__main__":
    main()
