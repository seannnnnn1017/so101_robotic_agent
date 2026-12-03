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


def idle_reader():
    """While no segment runs: read the robot ourselves so the pictures and joint values stay current."""
    while True:
        time.sleep(1.0 / IDLE_HZ)
        c = _ctrl["c"]
        if c is None or _ctrl["resetting"]:
            continue
        try:
            if c._running.is_set() or c._stopped.is_set() or c._stop_requested.is_set() or c._start_requested.is_set():
                continue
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
                return _f(hw, duration_s=duration_s, fps=fps)
            cls.return_to_initial_position = staticmethod(back)

    ctl.RolloutController.__init__ = init
    ctl.RolloutController._reset_robot = reset
    threading.Thread(target=writer, args=(os.environ.get("PREVIEW_DIR", "/dev/shm/so101_agent"),), daemon=True).start()
    threading.Thread(target=idle_reader, daemon=True).start()
    sys.exit(lr.main())


if __name__ == "__main__":
    main()
