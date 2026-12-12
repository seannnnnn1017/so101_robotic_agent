#!/usr/bin/env python3
"""SO-101 robotic agent: the harness (planner/goal_planner.py) driving the REAL arm through a pi0.5 policy server.

  ./start.sh        ->  http://<this machine's Tailscale address>:8770/

One round of the loop, with the arm at its start pose:
  judge    the side camera picture -> Qwen: which of the known kinds of object are still on the table
           (nobody looks into the containers: a kind that is not on the table counts as put away)
  choose   Qwen picks the next object among those still on the table; the program turns it into the sentence the
           policy was trained on ("Pick up the knife and place it in the red box")
  execute  /subtask <sentence> + /start on lerobot's interactive rollout; the attempt ends when the gripper has closed
           and opened again, after a time limit, or when the operator ends it
  home     /reset: lerobot returns the arm to its start pose; then the table is judged again
The task is done when nothing of the known kinds is left on the table.

The arm, cameras and policy servers are the ones ~/Desktop/thor_deploy uses (same calibration, start pose and rollout
arguments); only one program can hold the arm, so this refuses to connect while another rollout is running.
Listens on the Tailscale address and on localhost. There is no login: every device in the tailnet can open the page.
"""
import io
import json
import os
import re
import signal
import subprocess
import sys
import threading
import urllib.request
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'planner'))
CFG = json.loads((HERE / 'config.json').read_text())
DEFAULT_OBJECTS = json.loads(json.dumps(CFG['objects']))
OBJ_FILE = HERE / 'objects.json'          # the kinds edited on the page (config.json keeps the defaults)
if OBJ_FILE.is_file():
    CFG['objects'] = json.loads(OBJ_FILE.read_text())


TRAINED = {(o['name'], o['place']) for o in DEFAULT_OBJECTS}     # the (kind, container) pairs pi0.5 was trained on
CFG['objects'] = [dict(name=o['name'], label=o.get('label') or o['name']) for o in CFG['objects']]   # a kind is only a name


def say(obj, place):
    """The one sentence form the policy was trained with."""
    return f'Pick up the {obj} and place it in the {place}'


def clean_objects(rows):
    """The object list sent by the page -> validated list (raises ValueError with a message for the operator)."""
    if not isinstance(rows, list) or not 1 <= len(rows) <= 12:
        raise ValueError('物件種類要有 1 到 12 種')
    out = []
    for r in rows:
        name = ' '.join(re.findall(r'[a-z0-9-]+', str(r.get('name', '')).lower()))
        if not name or len(name) > 40:
            raise ValueError('英文名稱只能用英文字母、數字、空格，而且不能是空的')
        if name in [o['name'] for o in out]:
            raise ValueError(f'英文名稱重複：{name}')
        out.append(dict(name=name, label=(str(r.get('label') or '').strip() or name)[:20]))
    return out


SERVER_DIR = Path(CFG['server_dir']).expanduser()
WEIGHTS_DIR = Path(CFG['weights_dir']).expanduser()
MY_SERVERS = HERE / 'servers'
VENV_BIN = SERVER_DIR / 'venv' / 'bin'
PREVIEW = Path('/dev/shm/so101_agent_dry' if os.environ.get('DRY_RUN') == '1' else '/dev/shm/so101_agent')
RUNS = HERE / 'runs'
# who looks at the table: 'sam3' = SAM 3 (sam3_judge.py) finds the kinds by text prompt and the planner model only
# reads that result (it never gets a picture); 'vlm' = the planner model answers from the picture, as in the live folder
JUDGE = dict(mode='vlm', threshold=0.5, thresholds={}, prompts={}, **{})
JUDGE.update(CFG.get('judge', {}))
if os.environ.get('JUDGE'):
    JUDGE['mode'] = os.environ['JUDGE']
_SAM3, _SAM3_LOCK = None, threading.Lock()
HTTPS_URL = ''


def sam3():
    global _SAM3
    with _SAM3_LOCK:
        if _SAM3 is None:
            from sam3_judge import Sam3Judge
            _SAM3 = Sam3Judge()
            print(f'SAM 3 loaded in {_SAM3.load_s:.1f} s', flush=True)
        return _SAM3


def sam3_look(rgb, names, generic=False, inside=None):
    """One SAM 3 pass over the picture. names: the kinds found by their own prompt (config.json "judge").
    -> (inst, on: {name: bool}, unknown: things on the table that no listed kind explains (generic=True), seconds)"""
    import sam3_judge as sj
    t = time.time()
    prompts = {x: JUDGE['prompts'].get(x) or [x] for x in names}
    if generic:
        prompts['\0generic'] = [sj.GENERIC_PROMPT]
    inst = sam3().detect(rgb, prompts, keep_masks=True, exclusive=False)
    gen = inst.pop('\0generic', [])
    sj.drop_border(inst, inside)
    sj.Sam3Judge._exclusive(inst)
    on = sj.Sam3Judge.table_state(inst, JUDGE['threshold'], JUDGE['thresholds'])
    counted = [d for x, v in inst.items() for d in v if d['score'] >= JUDGE['thresholds'].get(x, JUDGE['threshold'])]
    unknown = sj.unknown_things(gen, counted, inside) if generic else []
    return inst, on, unknown, round(time.time() - t, 2)


def sam3_picture(rgb, inst, on, things=()):
    from sam3_judge import overlay
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(overlay(rgb, inst, on, JUDGE['threshold'], JUDGE['thresholds'], things)).save(buf, 'JPEG', quality=90)
    return buf.getvalue()


# ---- open list (fixed object types off, SAM 3 mode). Finding things is SAM 3's job every round (the generic prompt);
# the planner model is only asked to NAME a thing when a new one appears, from a close-up of that thing, so that the
# task text can decide its container. A thing is followed by where it is, not by its name: Qwen called a box cutter
# "scissors" one time and "knife" the next, and SAM 3's score for "scissors" fell from 0.98 to 0.59 when it was turned.
NAME_PROMPT = """You are the perception module of a tabletop robot.
Image 1: the robot's table (covered with a green cloth) from the side camera; ONE thing on it is marked with a white box.
Image 2: a close-up of that thing.
Name the thing with a short common name (1-3 words, e.g. "screwdriver", "bottle cap"). Judge its real size from image 1: everything on this table is hand-sized or smaller.
If the box holds no separate thing at all (only the cloth, a cable, a part of the robot or of a container), answer "none".
Reply ONLY JSON: {"name": "<name>"}"""
NOT_THINGS = set(CFG.get('ignore_words', [])) | {'robot', 'gripper', 'arm', 'table', 'basket', 'tray', 'bin', 'area', 'zone', 'box', 'container', 'cable', 'wire', 'cloth'}
MOVE_MAX_PX = 80           # a thing nobody is handling is the same thing only if it is found about where it was
NAME_MAX_PER_ROUND = 4


def name_thing(p, rgb, d):
    """-> (name or None (not a thing / a banned word), the model's raw answer). One picture question."""
    import cv2
    import numpy as np
    from base import encode_image
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = d['box']
    whole = np.ascontiguousarray(rgb.copy())
    q = (int(max(0, x0 - 5)), int(max(0, y0 - 5))), (int(min(w - 1, x1 + 5)), int(min(h - 1, y1 + 5)))
    cv2.rectangle(whole, q[0], q[1], (0, 0, 0), 4); cv2.rectangle(whole, q[0], q[1], (255, 255, 255), 2)
    half = max(60.0, 0.9 * max(x1 - x0, y1 - y0))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    a, b, c, e = int(max(0, cx - half)), int(max(0, cy - half)), int(min(w, cx + half)), int(min(h, cy + half))
    crop = rgb[b:e, a:c]
    k = 448 / max(crop.shape[:2])
    r = p._post(dict(system='', images=[encode_image(whole, size=p.current_size),
                                        encode_image(crop, size=(max(32, int(crop.shape[1] * k)), max(32, int(crop.shape[0] * k))))],
                     text=NAME_PROMPT, max_new_tokens=40, temperature=0.0, thinking=False))
    raw = ' '.join(r.get('text', '').split())[:120]
    v = p._json(r.get('text', ''))
    n = str(v.get('name', '')).strip() if isinstance(v, dict) else ''
    if not n or n.lower() in ('none', 'nothing', 'unknown'):
        return None, raw
    n = re.sub(r'^(a|an|the|one)\s+', '', n.lower().replace('_', ' ')).strip(' .')
    words = re.findall(r'[a-z]+', n)
    # a container, the table or the robot is not a thing to put away: the HEAD noun decides ("red box" is a box,
    # a "box cutter" is not)
    if not words or words[-1] in NOT_THINGS:
        return None, raw
    return n, raw


def track_things(p, rgb, things, unknown, base, t_task):
    """things: what the open list holds so far, [dict(name (None: looked at and ignored), c, on, d)], updated in
    place from this round's unknown instances. New ones are named and added to the planner's list.
    -> dict(seconds, added={name: container}, ignored=[raw answer], gone=[name]) or None when nothing changed."""
    from goal_planner import ORDINALS
    t = time.time()
    cur = p.current[0] if p.current else None
    pairs = sorted((((th['c'][0] - d['c'][0]) ** 2 + (th['c'][1] - d['c'][1]) ** 2) ** 0.5, k, i)
                   for k, th in enumerate(things) if th['on'] for i, d in enumerate(unknown))
    mt, mb = {}, {}
    for dist, k, i in pairs:               # nearest first: what did not move is matched before what was handled
        if k in mt or i in mb or (dist > MOVE_MAX_PX and things[k]['name'] != cur):
            continue
        mt[k], mb[i] = i, k
    gone = []
    for k, th in enumerate(things):
        if not th['on']:
            continue
        if k in mt:
            th['c'], th['d'] = unknown[mt[k]]['c'], unknown[mt[k]]
        else:
            th['on'], th['d'] = False, None
            if th['name']:
                gone.append(th['name'])
    added, ignored, fresh = {}, [], []
    taken = set(p.objects)
    for i, d in enumerate(unknown):
        if i in mb:
            continue
        if len(added) + len(ignored) + len(fresh) >= NAME_MAX_PER_ROUND:
            break
        n, raw = name_thing(p, rgb, d)
        if n is None:
            things.append(dict(name=None, c=d['c'], on=True, d=d)); ignored.append(raw)
            continue
        back = next((th for th in things if th['name'] == n and not th['on']), None)
        if back is not None:               # a thing that was taken for gone is found again
            back.update(c=d['c'], on=True, d=d); added[n] = p.goal.get(n)
            continue
        kind = next((x for x in base if p._same_obj(n, x)), None) or (n if n in taken else None)
        if kind is not None:               # one more of a kind that is already in the list: "second knife"
            n = next((f'{o} {kind}' for o in ORDINALS if f'{o} {kind}' not in taken), None)
            if n is None:
                things.append(dict(name=None, c=d['c'], on=True, d=d)); ignored.append(raw + ' (too many of this kind)')
                continue
        taken.add(n); fresh.append(n)
        things.append(dict(name=n, c=d['c'], on=True, d=d))
    if fresh:                              # one reading of the task text for all of them
        p.bind_new(fresh, t_task, [])
        added.update({n: p.goal.get(n) for n in fresh})
    if not (added or ignored or gone):
        return None
    return dict(seconds=round(time.time() - t, 1), added=added, ignored=ignored, gone=gone)


# A task that names no container is sorted by the scene's standing instruction (config.json 'task'), but only the
# objects the user's own sentence asks for: "put the scalpel away" used to put everything away. Asked on its own
# (28 / 28 on 14 phrasings x 2 object lists, qwen3.8:27b); one combined parse prompt mis-sorted the syringe.
SCOPE_PROMPT = """A user gave a tabletop robot this task: "{task}"
Objects on the table: {objects}.
Which of these objects does the task ask the robot to move / put away?
- The task may name objects, describe them ("the sharp things" = only the objects that are sharp: blades and needles), or exclude some ("everything except ...").
- A task about the whole table or tidying in general ("clean up", "clear the table") asks for every object.
- Translate object names in other languages first (手術刀 = scalpel = knife, 針筒 = syringe, 紗布 = gauze, 棉球 = cotton ball, 玻璃瓶 = glass bottle).
Reply ONLY JSON: {{"task_en": "<the task in English>", "move": [<object names, exactly as listed>]}}"""


def task_scope(p, task, names):
    """-> the names (of `names`) the task text asks to move; all of them when the model's answer cannot be read."""
    names = list(names)
    r = p._post(dict(system='', images=[], text=SCOPE_PROMPT.format(task=task, objects=', '.join(names)), max_new_tokens=200,
                     temperature=0.0, thinking=False))
    d = p._json(r.get('text', ''))
    if not isinstance(d, dict) or not isinstance(d.get('move'), list):
        log(f"[scope] unreadable answer, everything is in scope: {' '.join(r.get('text', '').split())[:160]}")
        return set(names)
    said = {str(x).strip().lower() for x in d['move']}
    scope = {n for n in names if n.lower() in said}
    log(f'[scope] "{task}" -> {sorted(scope)} of {names}')
    return scope


def roi_inside(shape, roi):
    """The bool picture that goes with apply_roi(img, roi): True inside the polygon, cut the same way."""
    import numpy as np
    from PIL import Image, ImageDraw
    h, w = shape[:2]
    if not roi or len(roi) < 3:
        return np.ones((h, w), bool)
    pts = [(x * w, y * h) for x, y in roi]
    mask = Image.new('L', (w, h), 0)
    ImageDraw.Draw(mask).polygon(pts, fill=255)
    m = np.asarray(mask) > 0
    x0, x1 = max(0, int(min(q[0] for q in pts)) - 4), min(w, int(max(q[0] for q in pts)) + 5)
    y0, y1 = max(0, int(min(q[1] for q in pts)) - 4), min(h, int(max(q[1] for q in pts)) + 5)
    return m[y0:y1, x0:x1] if x1 - x0 > 16 and y1 - y0 > 16 else m


ANSI = re.compile(r'\x1b\[[0-9;?]*[A-Za-z]')
ARM = CFG['arm']


def out(cmd):
    return subprocess.run(cmd, capture_output=True, text=True).stdout


# ------------------------------------------------------------------ policy servers (one per weight)

def load_models():
    """Every server yaml in ~/pi05_inference and in ./servers; a checkpoint folder in the weights folder that has no
    yaml yet gets one in ./servers (next free port), so a new weight only has to be copied into the weights folder."""
    MY_SERVERS.mkdir(exist_ok=True)

    def read(p):
        t = p.read_text()
        dep, ep, path = re.search(r'^deployment:\s*(\S+)', t, re.M), re.search(r'tcp/([^:\s\]]+):(\d+)', t), re.search(r'repo_or_path:\s*(\S+)', t)
        if dep and ep and path:
            return dict(yaml=p.name, dir=str(p.parent), deployment=dep[1], host=ep[1], port=int(ep[2]), path=path[1], model=Path(path[1]).name)
    models = [m for m in (read(p) for p in [*sorted(SERVER_DIR.glob('*.yaml')), *sorted(MY_SERVERS.glob('*.yaml'))]) if m]
    template = next((SERVER_DIR / m['yaml'] for m in models if m['dir'] == str(SERVER_DIR)), None)
    if WEIGHTS_DIR.is_dir() and template is not None:
        known = {os.path.realpath(m['path']) for m in models}
        for d in sorted(WEIGHTS_DIR.iterdir()):
            if (d / 'model.safetensors').is_file() and (d / 'config.json').is_file() and os.path.realpath(d) not in known:
                port = max(m['port'] for m in models) + 1
                name = re.sub(r'[^a-z0-9_]+', '_', d.name.lower())
                t = template.read_text()
                t = re.sub(r'^deployment:\s*\S+', f'deployment: so101_{name}', t, flags=re.M)
                t = re.sub(r'repo_or_path:\s*\S+', f'repo_or_path: {d}', t)
                t = re.sub(r'(tcp/[^:\s\]]+):\d+', rf'\g<1>:{port}', t)
                p = MY_SERVERS / f'server_{name}.yaml'
                p.write_text(f'# written by so101_robotic_agent/app.py for {d.name}\n' + t)
                models.append(read(p))
    return models


def find_model(yaml):
    return next((m for m in load_models() if m['yaml'] == yaml), None)


def server_pid(m):
    pids = out(['pgrep', '-f', f"lerobot-policy-server --config_path=(.*/)?{re.escape(m['yaml'])}$"]).split()
    return int(pids[0]) if pids else None


def server_log(m):
    return Path(m['dir']) / f"{Path(m['yaml']).stem}.log"


def server_state(m):
    pid = server_pid(m)
    if pid is None:
        return 'off'
    return 'ready' if f":{m['port']} " in out(['ss', '-ltn']) else 'loading'


def start_server(m):
    log = server_log(m)
    if log.exists():
        log.replace(log.with_name(log.name + '.prev'))
    with open(log, 'wb') as f:          # its own session: it keeps running when this program stops
        subprocess.Popen([str(VENV_BIN / 'lerobot-policy-server'), f"--config_path={m['yaml']}"], cwd=m['dir'], stdout=f,
                         stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)


# ------------------------------------------------------------------ the arm (lerobot's interactive rollout)

STATE_RULES = [('Building rollout context', 'connecting'), ('Interactive rollout session', 'ready'), ('Rollout running —', 'running'),
               ('Rollout run ended', 'holding'), ('Resetting — returning', 'resetting'), ('Robot reset —', 'ready'),
               ('Robot paused —', 'ready'), ('Reset FAILED', 'holding'), ('Input stream closed', 'stopping'),
               ('Interactive session ended', 'stopping')]
LOG = deque(maxlen=1500)
_seq = [0]
_log_lock = threading.Lock()


def log(text):
    with _log_lock:
        _seq[0] += 1
        LOG.append((_seq[0], time.strftime('%H:%M:%S'), text))


class Arm:
    def __init__(self):
        self.lock = threading.Lock()
        self.proc = None
        self.state = 'off'      # off connecting ready running holding resetting stopping error
        self.model = None
        self.message = ''

    @property
    def active(self):
        return self.proc is not None and self.proc.poll() is None

    def start(self, m, task):
        cams = ("{third: {type: intelrealsense, serial_number_or_name: '%s', width: 640, height: 480, fps: 30}, "
                "wrist: {type: opencv, index_or_path: '%s', width: 640, height: 480, fps: 30, backend: 200}}") % (ARM['third_serial'], ARM['wrist_cam'])
        cmd = [str(VENV_BIN / 'python'), str(HERE / 'rollout_agent.py'), '--inference.type=remote',
               f"--inference.endpoint=tcp/{m['host']}:{m['port']}", f"--inference.deployment={m['deployment']}",
               '--inference.mode=chunk', '--inference.chunk_merge=aligned', '--inference.semantics=so101-degrees-gripper-percent-v1',
               f"--inference.refill_seconds={ARM['refill_s']}", f"--inference.max_observation_age_s={ARM['max_age_s']}",
               '--inference.encoding=jpeg', '--inference.jpeg_quality=90', '--robot.type=so101_follower', f"--robot.port={ARM['port']}",
               f"--robot.id={ARM['id']}", '--robot.use_degrees=true', f"--robot.max_relative_target={ARM['max_relative_target']}",
               f'--robot.cameras={cams}', f"--fps={ARM['fps']}", f"--interpolation_multiplier={ARM['interpolation']}",
               f'--task={task}', '--interactive=true', '--display_data=true']
        env = dict(os.environ, PATH=f"{VENV_BIN}:{os.environ.get('PATH', '')}", VIRTUAL_ENV=str(VENV_BIN.parent),
                   PREVIEW_DIR=str(PREVIEW), PYTHONUNBUFFERED='1')
        with self.lock:
            self.state, self.model, self.message = 'connecting', m, ''
        log(f"$ rollout_agent.py  [{m['deployment']} @ {m['host']}:{m['port']}]")
        self.proc = subprocess.Popen(cmd, cwd=HERE, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True)
        threading.Thread(target=self._read, args=(self.proc,), daemon=True).start()

    def _read(self, proc):
        for raw in proc.stdout:
            line = ANSI.sub('', raw.rstrip('\n')).rstrip()
            if not line.strip():
                continue
            log('  ' + line)
            with self.lock:
                if proc is not self.proc:
                    continue
                for key, state in STATE_RULES:
                    if key in line:
                        self.state = state
                        break
                if any(h in line for h in ('failed — shutting down', 'Traceback', 'Error:', 'Reset FAILED')):
                    self.message = line.strip()
        code = proc.wait()
        with self.lock:
            if proc is self.proc:
                self.state = 'off' if code == 0 or self.state == 'stopping' else 'error'
                if self.state == 'error' and not self.message:
                    self.message = f'手臂程式結束（代碼 {code}），請看下方紀錄'
        log(f'[手臂程式已結束，代碼 {code}]')

    def send(self, *lines):
        if not self.active:
            raise RuntimeError('手臂沒有連線')
        for line in lines:
            log('> ' + line)
            self.proc.stdin.write(line + '\n')
        self.proc.stdin.flush()

    def interrupt(self):
        if self.active:
            log('> Ctrl+C')
            with self.lock:
                self.state = 'stopping'
            os.killpg(self.proc.pid, signal.SIGINT)

    def wait_state(self, states, timeout, stop=None):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.state in states:
                return True
            if not self.active or (stop is not None and stop()):
                return False
            time.sleep(0.1)
        return False


class FakeArm(Arm):
    """DRY_RUN=1: no robot, no policy. The pictures are DRY_RUN_IMAGE (a still), every /start 'runs' for 6 s with the
    gripper closing and opening. For checking the loop, the planner model and the page without moving anything."""

    def start(self, m, task):
        self.model, self.state, self.message, self._alive, self._t_run = m, 'connecting', '', True, None
        self.proc = type('P', (), {'poll': lambda s: None if self._alive else 0, 'pid': -1})()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        PREVIEW.mkdir(parents=True, exist_ok=True)
        img = Path(os.environ.get('DRY_RUN_IMAGE', HERE / 'real_third.jpg')).read_bytes()
        time.sleep(1.0)
        self.state, n = 'ready', 0
        while self._alive:
            n += 1
            run = self.state == 'running'
            el = time.time() - self._t_run if run and self._t_run else 0.0
            # grasp, slip and open over the table at 3 s, grasp again, carry to the red box, release at 7 s
            g = 50.0 if not run else (80.0 if el < 1.5 else 20.0 if el < 3.0 else 70.0 if el < 4.5 else 20.0 if el < 7.0 else 70.0)
            pan = 40.0 if run and el >= 6.0 else 0.0
            for c in ('third', 'wrist'):
                (PREVIEW / f'{c}.jpg').write_bytes(img)
            (PREVIEW / 'state.json').write_text(json.dumps(dict(state=dict(gripper=g, shoulder_pan=pan), action={}, t=time.time(), n=n, mode='run' if run else 'idle')))
            time.sleep(0.1)
        self.state = 'off'

    def send(self, *lines):
        for line in lines:
            log('> ' + line + '   [dry run]')
            if line == '/start':
                self._t_run, self.state = time.time(), 'running'
            elif line == '/reset':
                self.state = 'resetting'
                threading.Timer(1.5, lambda: setattr(self, 'state', 'ready')).start()
            elif line == '/stop':
                self._alive = False

    def interrupt(self):
        self._alive = False


DRY = os.environ.get('DRY_RUN') == '1'
ARMP = FakeArm() if DRY else Arm()


def telemetry():
    try:
        info = json.loads((PREVIEW / 'state.json').read_text())
    except (FileNotFoundError, ValueError):
        return None
    info['age'] = round(time.time() - info.get('t', 0), 2)
    return info


def other_arm_users():
    """Another program holding the arm (thor_deploy's panel, a terminal rollout, arm_pose.py)."""
    mine = ARMP.proc.pid if ARMP.active else -1
    rows = []
    for line in out(['pgrep', '-af', r'lerobot-rollout|rollout_preview\.py|rollout_agent\.py|arm_pose\.py|lerobot-record|lerobot-teleoperate']).splitlines():
        pid, _, rest = line.partition(' ')
        if int(pid) not in (mine, os.getpid()) and 'pgrep' not in rest:
            rows.append(f'{pid} {rest[:80]}')
    return rows


# ------------------------------------------------------------------ what the planner model gets to see (settings)
# roi: a polygon on the side camera picture (0..1 coordinates); the model only sees what is inside it, so it cannot
#      report on things lying in a container. Empty = the whole picture.
# photo: joints that differ from the start pose while the table is judged (jaws out of the picture). The arm goes
#      there after every return move and back to the start pose before the policy starts (the policy was trained
#      starting from the start pose).
try:
    START_POSE = json.loads((HERE / 'poses' / 'start.json').read_text())['joints']
except (OSError, ValueError, KeyError):
    START_POSE = {}
VIEW_FILE = HERE / 'view.json'
VIEW = dict(roi=[], photo=dict(enabled=False, joints=dict(CFG.get('photo_pose', {})), speed=90.0))


def clean_view(body, base):
    v = json.loads(json.dumps(base))
    if 'roi' in body:
        pts = [[min(1.0, max(0.0, float(x))), min(1.0, max(0.0, float(y)))] for x, y in (body['roi'] or [])]
        if pts and not 3 <= len(pts) <= 40:
            raise ValueError('範圍至少要 3 個點（最多 40 個）')
        v['roi'] = [[round(x, 4), round(y, 4)] for x, y in pts]
    if 'photo' in body:
        ph = body['photo'] or {}
        joints = {}
        for k, x in (ph.get('joints') or {}).items():
            if k in START_POSE and x not in ('', None):
                lo, hi = (0.0, 100.0) if k == 'gripper' else (-150.0, 150.0)
                x = float(x)
                if not lo <= x <= hi:
                    raise ValueError(f'{k} 要在 {lo:.0f} 到 {hi:.0f} 之間')
                joints[k] = x
        v['photo'] = dict(enabled=bool(ph.get('enabled')) and bool(joints), joints=joints,
                          speed=min(180.0, max(20.0, float(ph.get('speed', 90.0)))))
    return v


try:
    VIEW = clean_view(json.loads(VIEW_FILE.read_text()), VIEW)
except (OSError, ValueError, TypeError):
    pass


def apply_roi(img, roi):
    """The side picture as the planner model sees it: everything outside the polygon is grey, cut to the polygon's box."""
    if not roi or len(roi) < 3:
        return img
    import numpy as np
    from PIL import Image, ImageDraw
    h, w = img.shape[:2]
    pts = [(x * w, y * h) for x, y in roi]
    mask = Image.new('L', (w, h), 0)
    ImageDraw.Draw(mask).polygon(pts, fill=255)
    out = np.where(np.asarray(mask)[..., None] > 0, img, 127).astype(np.uint8)
    x0, x1 = max(0, int(min(p[0] for p in pts)) - 4), min(w, int(max(p[0] for p in pts)) + 5)
    y0, y1 = max(0, int(min(p[1] for p in pts)) - 4), min(h, int(max(p[1] for p in pts)) + 5)
    return out[y0:y1, x0:x1] if x1 - x0 > 16 and y1 - y0 > 16 else out


# ------------------------------------------------------------------ experiment records (the 實驗 tab)
# One row per trial: which weights, how many of the things on the table were put away, how long the whole run took.
EXP_FILE = HERE / ('experiments_dry.json' if DRY else 'experiments.json')
EXP_SUMMARY_FILE = HERE / ('experiments_summary_dry.json' if DRY else 'experiments_summary.json')
_exp_lock = threading.Lock()
try:
    EXPS = json.loads(EXP_FILE.read_text())
except (OSError, ValueError):
    EXPS = []
_exp_v = [0]


def exp_summary():
    """The four numbers the 實驗 tab shows, per pi0.5 weights + planner model. A trial succeeded when every thing on the
    table was put away (done >= total, after the operator's corrections); the mean time counts successful trials only.
    Call with _exp_lock held."""
    groups = {}
    for r in EXPS:
        groups.setdefault((r.get('weights', '?'), r.get('planner') or '?'), []).append(r)
    out = []
    for (w, p), l in groups.items():
        ok = [r for r in l if r['done'] >= r['total']]
        done, total = sum(r['done'] for r in l), sum(r['total'] for r in l)
        out.append(dict(weights=w, planner=p, trials=len(l), succeeded=len(ok), success_rate=round(len(ok) / len(l), 4),
                        items_done=done, items_total=total, item_rate=round(done / total, 4) if total else None,
                        mean_seconds_succeeded=round(sum(r['seconds'] for r in ok) / len(ok), 1) if ok else None))
    return out


def _write_json(path, data):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False))
    os.replace(tmp, path)


def exp_write_summary():
    _write_json(EXP_SUMMARY_FILE, dict(updated=time.strftime('%Y-%m-%d %H:%M:%S'), groups=exp_summary()))


def exp_write():
    _write_json(EXP_FILE, EXPS)
    exp_write_summary()
    _exp_v[0] += 1


with _exp_lock:                 # the summary file matches the records from the start, not only after the next trial
    exp_write_summary()


EXP_COLS = ('id', 'time', 'weights', 'yaml', 'planner', 'task', 'done', 'total', 'seconds', 'attempts', 'result', 'auto_done', 'auto_total',
            'fixed_objects', 'note', 'message')


def exp_csv():
    import csv
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(EXP_COLS)
    with _exp_lock:
        for r in EXPS:
            w.writerow([r.get(c, '') for c in EXP_COLS])
    return ('\ufeff' + buf.getvalue()).encode()


# ------------------------------------------------------------------ the harness loop

class Agent:
    def __init__(self):
        self.lock = threading.Lock()
        self.phase = 'idle'       # idle connecting ready judging confirm executing homing done stopped error
        self.message = ''
        self.stop_flag = threading.Event()
        self.approve = threading.Event()
        self.end_attempt = threading.Event()
        self.thread = None
        self.planner = None
        self.run_dir = None
        self.judges = []          # [{n, t, where, raw, notes, action, sentence, result, seconds}]
        self.command = ''
        self.attempts = {}
        self.given_up = []
        self.opts = {}
        self.t0 = 0.0
        self.attempt_info = {}
        self.task = ''
        self.mode = ''            # 'task' (agent run) or 'manual' (one sentence straight to the policy)
        self.result = None        # how the last agent run ended: {ok, error, message}
        self.manual_log = []
        self.understanding = None  # what the task text was taken to mean: {goal, defaulted, skipped}
        self.at_photo = False     # the arm is (or is on its way) away from the start pose for a judgement picture
        self._move_id = None
        self._move_n = 0
        self._move_back = True
        self.exp = None           # this run is a recorded trial: {total: things on the table at the start, or None}

    @property
    def busy(self):
        return self.thread is not None and self.thread.is_alive()

    def set(self, phase, message=None):
        with self.lock:
            self.phase = phase
            if message is not None:
                self.message = message
        log(f'[{phase}] {message or ""}')

    # ---- connect: devices, policy server, start pose, rollout session
    def connect(self, m):
        if self.busy or ARMP.active:
            raise RuntimeError('已經連線或正在執行')
        self.stop_flag.clear()
        self.thread = threading.Thread(target=self._connect, args=(m,), daemon=True)
        self.thread.start()

    def _connect(self, m):
        try:
            self.set('connecting', '檢查手臂與相機')
            if DRY:
                ARMP.start(m, '')
                ARMP.wait_state(('ready',), 10)
                return self.set('ready', '[DRY RUN] 沒有手臂、沒有 policy：畫面是靜態圖，每個指令假裝執行 6 秒')
            users = other_arm_users()
            if users:
                raise RuntimeError('手臂正被另一個程式使用，請先在那邊結束連線：' + '；'.join(users))
            if not os.path.exists(ARM['port']):
                raise RuntimeError(f"找不到手臂（{ARM['port']}），請確認 USB 線和手臂電源")
            if not os.access(ARM['port'], os.W_OK):
                raise RuntimeError(f"沒有手臂 port 的權限：sudo chmod 666 {ARM['port']}")
            if not (Path.home() / '.cache/huggingface/lerobot/calibration/robots/so_follower' / f"{ARM['id']}.json").is_file():
                raise RuntimeError('找不到手臂校正檔，請先執行 ~/Desktop/thor_deploy/install_calibration.sh（不要重新校正）')
            if not os.path.exists(ARM['wrist_cam']):
                raise RuntimeError('找不到手腕相機（C270）')
            if server_state(m) == 'off':
                self.set('connecting', f"啟動 policy server：{m['model']}（約 3 分鐘）")
                start_server(m)
            t0 = time.time()
            while (s := server_state(m)) != 'ready':
                if self.stop_flag.is_set():
                    raise RuntimeError('已取消')
                if s == 'off' and time.time() - t0 > 20:
                    raise RuntimeError('policy server 載入失敗，請看它的 log：' + str(server_log(m)))
                self.set('connecting', f"等待 policy server 就緒：{m['model']}（{time.time() - t0:.0f} 秒）") if int(time.time() - t0) % 10 == 0 else None
                time.sleep(1)
            self.set('connecting', '手臂移到起始姿勢')
            r = subprocess.run([str(VENV_BIN / 'python'), str(HERE / 'arm_pose.py'), 'goto', '--port', ARM['port'], '--id', ARM['id']],
                               capture_output=True, text=True, cwd=HERE)
            for line in (r.stdout + r.stderr).strip().splitlines()[-4:]:
                log('  ' + line)
            if r.returncode != 0:
                raise RuntimeError('無法移到起始姿勢，請檢查手臂電源')
            self.set('connecting', '連線到 policy server')
            ARMP.start(m, say(CFG['objects'][0]['name'], CFG['places'][0]))
            if not ARMP.wait_state(('ready',), 180, self.stop_flag.is_set):
                raise RuntimeError(ARMP.message or '手臂連線失敗，請看下方紀錄')
            self.set('ready', f"已連線：{m['model']}。手臂在起始姿勢，尚未開始任務")
        except Exception as e:                                           # noqa: BLE001
            self.set('error', str(e) or type(e).__name__)

    # ---- one task
    def run(self, task, objects, opts, exp=None):
        if self.busy:
            raise RuntimeError('正在執行中')
        if not ARMP.active or ARMP.state not in ('ready', 'holding'):
            raise RuntimeError('手臂還沒連線就緒')
        self.stop_flag.clear(); self.approve.clear(); self.end_attempt.clear()
        self.opts = {**CFG['timing'], **opts}
        (HERE / '.home_s').write_text(str(self.opts['home_s']))
        self.exp = exp
        self.thread = threading.Thread(target=self._run, args=(task, objects), daemon=True)
        self.thread.start()

    # ---- pi0.5 alone: one sentence, no planner
    def manual(self, name, opts, sentence='', place=None):
        if self.busy:
            raise RuntimeError('正在執行中')
        if not ARMP.active or ARMP.state not in ('ready', 'holding'):
            raise RuntimeError('手臂還沒連線就緒')
        sentence = ' '.join(str(sentence or '').split())[:200]        # typed by the operator: one line, as is
        if sentence:
            obj = dict(sentence=sentence)
        elif any(x['name'] == name for x in CFG['objects']) and place in CFG['places']:
            obj = dict(sentence=say(name, place))
        else:
            raise RuntimeError('沒有這個物件或容器')
        self.stop_flag.clear(); self.end_attempt.clear()
        self.opts = {**CFG['timing'], **opts}
        (HERE / '.home_s').write_text(str(self.opts['home_s']))
        self.thread = threading.Thread(target=self._manual, args=(obj['sentence'],), daemon=True)
        self.thread.start()

    def _manual(self, sent):
        try:
            end = None
            with self.lock:
                self.command, self.attempt_info, self.mode = sent, {}, 'manual'
            self._to_start()
            self.set('executing', '[單獨測試 pi0.5] ' + sent)
            ARMP.send(f'/subtask {sent}', '/start')
            if not ARMP.wait_state(('running',), 20, self.stop_flag.is_set) and not self.stop_flag.is_set():
                raise RuntimeError(ARMP.message or 'policy 沒有開始執行')
            end = self._watch(self.opts)
            self.set('homing', f'單獨測試結束（{end}），手臂回起始姿勢')
            if not self.stop_flag.is_set():
                ARMP.send('/reset')
            ARMP.wait_state(('resetting',), 5)
            if not ARMP.wait_state(('ready',), 60):
                raise RuntimeError(ARMP.message or '手臂沒有回到起始姿勢，請檢查手臂')
            self.set('ready', f'單獨測試結束（{end}）：{sent}')
        except Exception as e:                                           # noqa: BLE001
            self.set('error', str(e) or type(e).__name__)
        finally:
            with self.lock:
                self.command = ''
                self.manual_log.append(dict(time=time.strftime('%H:%M:%S'), sentence=sent, result=end or self.message,
                                            model=ARMP.model['model'] if ARMP.model else ''))

    # ---- moves outside the policy (carried out by rollout_agent.py while the session is idle)
    def _move(self, joints=None, wait=True):
        """To the photo pose (joints = what differs from the start pose) or back to the start pose (None)."""
        self._move_n += 1
        self._move_id = f'{os.getpid()}-{self._move_n}'
        self.at_photo = True if joints else self.at_photo          # cleared when the arm is known to be back
        self._move_back = not joints
        if not DRY:
            tmp = PREVIEW / 'move.json.tmp'
            tmp.write_text(json.dumps(dict(id=self._move_id, t=time.time(), joints=joints or {}, speed=VIEW['photo'].get('speed', 90.0))))
            os.replace(tmp, PREVIEW / 'move.json')
        return self._move_wait() if wait else None

    def _move_wait(self, timeout=14.0):
        """Wait for the move asked last; returns the time it ended. Raises when it did not complete."""
        if self._move_id is None:
            return 0.0
        mid, t0 = self._move_id, time.time()
        if DRY:
            time.sleep(0.4)
            res = dict(id=mid, ok=True, t=time.time())
        else:
            res = None
            while time.time() - t0 < timeout:
                try:
                    res = json.loads((PREVIEW / 'move_done.json').read_text())
                except (OSError, ValueError):
                    res = None
                if res and res.get('id') == mid:
                    break
                res = None
                if not ARMP.active:
                    break
                time.sleep(0.05)
        self._move_id = None
        if not res or not res.get('ok'):
            raise RuntimeError('手臂沒有完成移動' + (f"：{res['error']}" if res and res.get('error') else '（逾時）' if not res else '（被中斷）'))
        if self._move_back:
            self.at_photo = False
        return float(res.get('t', time.time()))

    def _to_start(self):
        """Before anything that starts the policy: the arm must be at the start pose."""
        if self._move_id is not None and self._move_back:
            self._move_wait()
        elif self.at_photo or self._move_id is not None:
            self._move(None)

    def pose_test(self, to, joints):
        if self.busy:
            raise RuntimeError('正在執行中')
        if not ARMP.active or ARMP.state != 'ready':
            raise RuntimeError('手臂還沒連線就緒')

        def go():
            try:
                self.set('homing', '移到拍照姿勢（測試）' if to == 'photo' else '回起始姿勢')
                self._move(joints if to == 'photo' else None)
                self.set('ready', '手臂在拍照姿勢（測試）。開始任務或單獨測試前會自動回起始姿勢' if to == 'photo' else '手臂在起始姿勢')
            except Exception as e:                                       # noqa: BLE001
                self.set('error', str(e) or type(e).__name__)
        self.thread = threading.Thread(target=go, daemon=True)
        self.thread.start()

    def frames(self, max_age=0.8, timeout=10.0, after=0.0):
        """The newest side and wrist pictures, taken with the arm idle (not older than max_age, and taken after `after`)."""
        import numpy as np
        from PIL import Image
        t0 = time.time()
        while time.time() - t0 < timeout:
            tel = telemetry()
            if tel and tel.get('mode') == 'idle' and tel['age'] < max_age and tel.get('t', 1e18) > after:
                try:
                    raw = {c: (PREVIEW / f'{c}.jpg').read_bytes() for c in ('third', 'wrist')}
                    return {c: np.asarray(Image.open(io.BytesIO(b)).convert('RGB')) for c, b in raw.items()}, raw
                except (FileNotFoundError, OSError):
                    pass
            time.sleep(0.1)
        raise RuntimeError('拿不到手臂靜止時的相機畫面')

    def sentence(self, obj, dest):
        """The sentence the policy was trained on for this kind of object; a destination it was not trained with is
        still said in the same form."""
        return say(obj, dest), (obj, dest) in TRAINED

    def _run(self, task, objects):
        from goal_planner import GoalPlanner
        o = self.opts
        self.run_dir = RUNS / time.strftime('%Y%m%d_%H%M%S')
        self.run_dir.mkdir(parents=True)
        with self.lock:
            self.judges, self.attempts, self.given_up, self.command, self.attempt_info = [], {}, [], '', {}
            self.task, self.mode, self.result, self.understanding = task, 'task', None, None
        vlm = dict(CFG['vlm'], model=o.get('vlm_model') or CFG['vlm']['model'])
        if vlm['backend'] == 'ollama':            # memory is tight on this machine: only the chosen planner model stays loaded
            for other in vlm.get('models', []):
                if other != vlm['model']:
                    try:
                        urllib.request.urlopen(urllib.request.Request(vlm['url'] + '/api/generate', data=json.dumps(dict(model=other, keep_alive=0)).encode(),
                                                                      headers={'Content-Type': 'application/json'}), timeout=20).read()
                    except Exception:                                    # noqa: BLE001
                        pass
        use_sam3 = JUDGE['mode'] == 'sam3'
        # fixed object types off in SAM 3 mode: SAM 3 also finds whatever else is on the table (track_things); the
        # planner model only names a new thing from a close-up
        open_list = use_sam3 and not o.get('fixed_objects', True)
        things, base = [], list(objects)
        p = self.planner = GoalPlanner(task=task, url=vlm['url'], backend=vlm['backend'], model=vlm['model'], objects=list(objects),
                                       places=tuple(CFG['places']), views='ext', top_view=False, order='llm', parse='quote',
                                       dynamic=not o.get('fixed_objects', True) and not use_sam3, others_add_known=False, skill_stats=True,
                                       absent_is_done=True, scene_note=CFG.get('scene_note', ''))
        p.confirm_n = 1
        if use_sam3:
            p.state_source = 'detector'           # plan() never asks the model where things are
            sam3()                                # loaded before the clock starts
        # fixed_objects off: the five kinds are only the starting list. Every judgement also asks "what else is on the
        # table"; a thing outside the list is added (seen once is enough: the picture is still) and gets its container
        # from the task text; a thing added this way that is not listed 3 times in a row is dropped again.
        p.add_n, p.reinv_every_s, p._last_reinv = 1, 0.0, -1e9
        # ... but never the containers, the table or the robot (the model does list "red container" as a thing)
        ban = set(CFG.get('ignore_words', []))
        names0 = p._inv_names
        p._inv_names = lambda v: [n for n in names0(v) if not ban & set(re.findall(r'[a-z]+', n.lower()))]
        p.view_names = ('side camera', 'wrist camera')
        self.t0 = time.time()
        view = json.loads(json.dumps(VIEW))             # as set when the task started
        photo = view['photo']['joints'] if view['photo']['enabled'] else None
        meta = dict(task=task, objects=list(objects), places=CFG['places'], vlm=vlm, model=ARMP.model, opts=o, view=view, started=time.strftime('%Y-%m-%dT%H:%M:%S'))
        (self.run_dir / 'metadata.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False))
        result, n_attempts = 'stopped', 0
        there = False                 # the return move after the last attempt ended at the photo pose
        try:
            # ---- what does the task ask for: the planner model reads the task text and gives every kind a container
            # (or none). A task that names no container at all ("clean up the table") parses to "nothing has to go
            # anywhere" and used to be declared done at once; such a task is read again as the scene's standing
            # instruction (config.json 'task': sharps to the red box, the rest to the blue basket), so it is still
            # the model that decides which kind goes where. No per-kind container is stored anywhere.
            self.set('judging', '理解任務')
            p.parse_task()
            defaulted = not any(p.goal.get(x) in CFG['places'] for x in p.objects)
            if defaulted:
                p.task = CFG['task']          # things found later are sorted by the same instruction
                p.parse_task()
                scope = task_scope(p, task, p.objects)       # ... but only what the user's sentence asks for
                for x in p.objects:
                    if x not in scope:
                        p.goal[x] = 'any'
                p.task = task                 # a thing found later is first read against the user's own sentence
            forbidden = {x for c in p.constraints if c['type'] == 'forbid' for x in c.get('objects', [])}
            # open list: the task may be about a thing that is not in the list ("put the scissors in the blue basket")
            if not open_list and not any(p.goal.get(x) in CFG['places'] and x not in forbidden for x in p.objects):
                raise RuntimeError('這個任務裡沒有物件清單內的東西可以搬。要搬清單外的東西，請在設定關掉「固定物件類型」；'
                                   '或寫明容器（' + ' / '.join(CFG['places']) + '）')
            with self.lock:
                self.understanding = dict(goal={x: p.goal.get(x) for x in p.objects}, defaulted=defaulted,
                                          skipped=[x for x in p.objects if p.goal.get(x) not in CFG['places'] or x in forbidden])
            log(f'[goal] {self.understanding}')
            while not self.stop_flag.is_set():
                # ---- judge (arm at its start pose)
                k = len(self.judges) + 1
                self.set('judging', f'第 {k} 次判斷：看桌面')
                t_pose = 0.0
                if photo and there and self.at_photo and self._move_id is None:
                    t_pose = t_there      # the return move went straight to the photo pose
                elif photo:                   # jaws out of the picture; then straight back while the model thinks
                    t_pose = self._move(photo) + 0.3
                elif self.at_photo or self._move_id:
                    t_pose = self._move(None) + 0.3
                img, raw = self.frames(after=t_pose)
                there = False
                if photo:
                    self._move(None, wait=False)
                seen = apply_roi(img['third'], view['roi'])
                if seen is not img['third']:              # the page shows what the model saw; the whole picture is kept beside it
                    from PIL import Image
                    buf = io.BytesIO()
                    Image.fromarray(seen).save(buf, 'JPEG', quality=90)
                    (self.run_dir / f'judge_{k:03d}_full.jpg').write_bytes(raw['third'])
                    raw = dict(raw, third=buf.getvalue())
                for c, b in raw.items():
                    (self.run_dir / f'judge_{k:03d}_{c}.jpg').write_bytes(b)
                t = time.time()
                before = set(p.objects)
                det = sam = oth = None
                if use_sam3:
                    # on the table = SAM 3 found it; not found = taken to be at its goal (as absent_is_done does for
                    # the VLM's answer), or 'other' for something the task sends nowhere
                    inst, on, unknown, sam_s = sam3_look(seen, base, generic=open_list, inside=roi_inside(img['third'].shape, view['roi']))
                    if open_list:
                        oth = track_things(p, seen, things, unknown, base, time.time() - self.t0)
                        # a new thing the user's sentence gives no place: the scene's standing instruction decides,
                        # if the sentence asks for the thing at all
                        new = [x for x in (oth or {}).get('added', {}) if p.goal.get(x) not in CFG['places']]
                        asked = [x for x in new if x in task_scope(p, task, new)] if new else []
                        if asked:
                            p.task = CFG['task']
                            try:
                                g = p._parse()[0]
                            finally:
                                p.task = task
                            for x in asked:
                                if g.get(x) in CFG['places']:
                                    p.goal[x] = oth['added'][x] = g[x]
                    held = {th['name']: th for th in things if th['name']}
                    here = {x: (held[x]['on'] if x in held else on.get(x, False)) for x in p.objects}
                    det = {x: 'table' if here[x] else (p.goal[x] if p.goal.get(x) in CFG['places'] else 'other') for x in p.objects}
                    (self.run_dir / f'judge_{k:03d}_sam3.jpg').write_bytes(sam3_picture(seen, inst, on, [(th['name'] or 'ignored', th['d']) for th in things if th['on'] and th['d'] is not None]))
                    scores = {x: (inst[x][0]['score'] if inst.get(x) else 0.0) for x in base}
                    scores.update({x: (th['d']['score'] if th['on'] and th['d'] is not None else 0.0) for x, th in held.items()})
                    sam = dict(seconds=sam_s, scores=scores, on=here)
                ps = p.plan(seen, img['wrist'], k, time.time() - self.t0, self.command, det_state=det, det_fresh=set(det) if det else None)
                j = dict(n=k, t=round(time.time() - self.t0, 1), raw=(f"SAM 3 ({sam['seconds']} s): " + ', '.join(f"{x} {sam['scores'][x]:.2f}{' ✓' if sam['on'][x] else ''}" for x in sam['on'])) if sam else ' '.join(ps.raw.split()), notes=ps.reasoning, action=ps.action, sam3=sam, others=oth,
                         where={x: p.confirmed.get(x, '?') for x in p.objects}, goal=dict(p.goal), seconds=round(time.time() - t, 1))
                j['added'] = {x: p.goal.get(x) for x in p.objects if x not in before}
                j['dropped'] = [x for x in before if x not in p.objects]
                with self.lock:
                    self.judges.append(j)
                self._save()
                if ps.action == 'DONE':
                    result = 'done'
                    break
                if not ps.action or p.current is None:
                    j['result'] = '沒有可做的動作，稍後再看'
                    if sum(1 for x in self.judges[-3:] if not x['action']) >= 3:
                        result = 'stuck'
                        break
                    time.sleep(2)
                    continue
                obj, dest = p.alias.get(p.current[0], p.current[0]), p.current[1]
                if dest not in CFG['places']:
                    j['result'] = f'規劃器要求「{ps.action}」，policy 沒有這種動作，略過'
                    p.goal[p.current[0]] = 'any'; p.current = None
                    continue
                if self.attempts.get(obj, 0) >= o['max_attempts_per_object']:
                    j['result'] = f'{obj} 已嘗試 {self.attempts[obj]} 次仍在桌上，放棄這一種'
                    self.given_up.append(obj)
                    p.goal[p.current[0]] = 'any'; p.current = None
                    continue
                if n_attempts >= o['max_attempts']:
                    result = 'max_attempts'
                    break
                sent, trained = self.sentence(obj, dest)
                j['sentence'] = sent
                j['object'], j['dest'] = obj, dest
                with self.lock:
                    self.command = sent
                # ---- confirm (step mode): the arm does not move until the operator agrees
                if o.get('step_mode'):
                    self.approve.clear()
                    self.set('confirm', f'等待確認：{sent}' + ('' if trained else '（這個組合不在訓練資料裡）'))
                    while not self.approve.is_set() and not self.stop_flag.is_set() and o.get('step_mode'):   # YOLO switched on: go
                        time.sleep(0.1)
                    if self.stop_flag.is_set():
                        break
                # ---- execute
                n_attempts += 1
                self.attempts[obj] = self.attempts.get(obj, 0) + 1
                self.end_attempt.clear()
                self._to_start()
                self.set('executing', sent)
                ARMP.send(f'/subtask {sent}', '/start')
                if not ARMP.wait_state(('running',), 20, self.stop_flag.is_set):
                    if self.stop_flag.is_set():
                        break
                    raise RuntimeError(ARMP.message or 'policy 沒有開始執行')
                end = self._watch(o, dest)
                j['result'] = end
                (self.run_dir / f'attempt_{k:03d}_trace.json').write_text(json.dumps(dict(sentence=sent, result=end, columns=['t', 'gripper', 'shoulder_pan'], rows=self.trace)))
                # ---- home
                # with a photo pose the return move goes straight there (rollout_agent.py reads reset_to.json when
                # /reset arrives): one move instead of start pose -> photo pose. After the picture: back to the start.
                self.set('homing', f'這次嘗試結束（{end}），手臂' + ('移到拍照姿勢' if photo else '回起始姿勢'))
                if not self.stop_flag.is_set():          # stop() has already sent /reset (to the start pose)
                    if photo:
                        self.at_photo = there = True
                        if not DRY:
                            tmp = PREVIEW / 'reset_to.json.tmp'
                            tmp.write_text(json.dumps(dict(t=time.time(), joints=photo)))
                            os.replace(tmp, PREVIEW / 'reset_to.json')
                    ARMP.send('/reset')
                elif ARMP.state == 'holding':            # stop arrived after the run had ended: stop() sent nothing
                    ARMP.send('/reset')
                ARMP.wait_state(('resetting',), 5)
                if not ARMP.wait_state(('ready',), 60):
                    raise RuntimeError(ARMP.message or '手臂沒有回到起始姿勢，請檢查手臂')
                t_there = time.time() + 0.3
                time.sleep(max(o['settle_s'], 0.3) if there else o['settle_s'])
                self._save()
            if self.stop_flag.is_set():
                result = 'stopped'
        except Exception as e:                                           # noqa: BLE001
            import traceback
            log(traceback.format_exc())
            result = 'error: ' + (str(e) or type(e).__name__)
        seconds = round(time.time() - self.t0, 1)            # task sent -> last judgement (the final return move is not counted)
        # leave the arm at its start pose, holding
        try:
            if ARMP.active and ARMP.state in ('running', 'holding'):
                ARMP.send('/reset')
                ARMP.wait_state(('ready',), 60)
            if ARMP.active:
                self._to_start()
        except Exception:                                                # noqa: BLE001
            pass
        left = [x for x in (self.planner.objects if self.planner else []) if self.planner.confirmed.get(x) == 'table']
        msg = {'done': '完成：桌上已沒有清單內的物件', 'stopped': '已停止', 'stuck': '停止：連續三次沒有可做的動作',
               'max_attempts': f"停止：已達嘗試次數上限 {o['max_attempts']}"}.get(result, result)
        if self.given_up:
            msg += f"；放棄的種類：{', '.join(self.given_up)}"
        if result != 'done' and left:
            msg += f"；仍在桌上：{', '.join(left)}"
        with self.lock:
            self.command = ''
            self.result = dict(ok=result == 'done', error=result.startswith('error'), message=msg)
        self._save(result=result, message=msg, seconds=seconds)
        if self.exp is not None:
            # counted from the judgements: everything that was seen on the table at some point and is not there at the
            # end. The model cannot see into the containers, so the operator can correct the number on the page.
            seen = {x for jj in self.judges for x, w in jj['where'].items() if w == 'table'}
            auto_done = len(seen - set(left))
            total = self.exp.get('total') or len(seen)
            rec = dict(id=self.run_dir.name, time=time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(self.t0)),
                       weights=ARMP.model['model'] if ARMP.model else '?', yaml=ARMP.model['yaml'] if ARMP.model else '',
                       planner=vlm['model'] + (' + SAM 3' if JUDGE['mode'] == 'sam3' else ''), task=task, done=min(auto_done, total), total=total, seconds=seconds, attempts=n_attempts,
                       result='gave_up' if result == 'done' and self.given_up else result.split(':')[0], auto_done=auto_done, auto_total=len(seen), fixed_objects=bool(o.get('fixed_objects', True)),
                       note='', message=msg)
            with _exp_lock:
                EXPS.append(rec)
                exp_write()
            log(f"[experiment] {rec['weights']}: {rec['done']}/{rec['total']} in {seconds} s ({rec['result']})")
        self.set('done' if result == 'done' else ('error' if result.startswith('error') else 'stopped'), msg)

    def _watch(self, o, dest=None):
        """Until the attempt is over: the gripper closed and opened again OVER A CONTAINER (and post_release_s passed),
        the time limit, the operator, or a stop. Returns the reason.

        Opening the jaws is not by itself the end: when the object slips the policy opens them and grasps again, and
        ending there cut the retry short. In the 500 real episodes (482 with a clear release) the shoulder_pan angle
        at the final release is 35..47 deg over the red box and 58..75 over the blue basket, while every grasp
        (-37..26) and all 85 mid-episode re-grasp openings are below that; so a release counts only when shoulder_pan
        is inside config.json 'release_zones'. An opening anywhere else is counted as a re-grasp and the attempt goes on.
        (The zones follow where the containers stood in the training data: move the containers, change the zones.)"""
        t0 = time.time()
        hi = lo = None
        closed = False
        opened_at = cand = None
        regrasps, over = 0, None
        zones = CFG.get('release_zones') or {}
        use_zones = bool(zones) and o.get('release_over_box', True)
        zmin = min(z[0] for z in zones.values()) if zones else None
        # A release over a container is often a small opening: in 27 of the 500 real episodes (cotton ball 16, glass
        # bottle 10) the jaws open by only 3..10 over the basket, under grip_delta, so the release was never seen and
        # the policy ran on to the time limit. Over a container an opening of release_delta (6) counts, once it has
        # lasted 0.3 s, and stays counted (closing again afterwards = the policy going for the next thing). Over the
        # table the larger grip_delta still applies (a re-grasp). Two more ends, for a release too small to see:
        # the arm leaves the container again, or it has been over one for box_dwell_s (in the real episodes the
        # release comes within 4.8 s of arriving in 99 %). All three only well inside the zones (4 deg past the near
        # edge; real releases start at 34 deg, the edge is 29): a thing lying at the edge is grasped at about 30 deg.
        rel_d = float(o.get('release_delta', 6.0)) if use_zones else o['grip_delta']
        dwell_s = float(o.get('box_dwell_s', 8.0))
        in_zone_s, t_prev, last_box = 0.0, t0, None
        self.trace = trace = []

        def over_box(pan):
            if not use_zones or pan is None:
                return 'any'
            if pan < zmin:
                return None
            return next((b for b, z in sorted(zones.items(), key=lambda kv: kv[1][1]) if pan < z[1]), max(zones, key=lambda b: zones[b][1]))
        while True:
            time.sleep(0.05)
            now = time.time()
            el, dt, t_prev = now - t0, now - t_prev, now
            tel = telemetry()
            g = (tel or {}).get('state', {}).get('gripper')
            pan = (tel or {}).get('state', {}).get('shoulder_pan')
            left = None
            if g is not None:
                box = over_box(pan)
                deep = box is not None and (not use_zones or pan >= zmin + 4)
                if not trace or el - trace[-1][0] >= 0.1:
                    trace.append((round(el, 2), round(g, 1), None if pan is None else round(pan, 1)))
                hi = g if hi is None else max(hi, g)
                if not closed and hi - g >= o['grip_delta']:
                    closed, lo = True, g
                if closed and opened_at is None:
                    lo = min(lo, g)
                    if box is not None and g - lo >= (rel_d if deep else o['grip_delta']):
                        cand = now if cand is None else cand
                        if now - cand >= 0.3:
                            opened_at, over = cand, box
                    else:
                        cand = None
                        if box is None and g - lo >= o['grip_delta']:   # opened over the table: dropped it / letting go to grasp again
                            regrasps += 1
                            closed, hi, lo, in_zone_s, last_box = False, g, None, 0.0, None
                    if closed and use_zones and opened_at is None:
                        if deep:
                            in_zone_s, last_box = in_zone_s + dt, box
                            if in_zone_s >= dwell_s:
                                left = f'在 {box} 上方停了 {dwell_s:.0f} 秒，沒有看到夾爪放開'
                        elif in_zone_s >= 0.5 and pan is not None and pan < zmin - 5:
                            left = f'到過 {last_box} 上方後離開，沒有看到夾爪放開'
            with self.lock:
                self.attempt_info = dict(seconds=round(el, 1), gripper=None if g is None else round(g, 1), closed=closed,
                                         released=opened_at is not None, limit=o['attempt_timeout_s'], regrasps=regrasps)
            if self.stop_flag.is_set():
                return '操作者停止'
            if self.end_attempt.is_set():
                return '操作者結束這次嘗試'
            tail = f'（{el:.0f} 秒' + (f'，中途重夾 {regrasps} 次' if regrasps else '')
            if opened_at is not None and now - opened_at >= o['release_s'] + o['post_release_s']:
                where = '夾爪已放開' if over == 'any' else f'在 {over} 上方放開'
                wrong = f'，指令是 {dest}' if dest in zones and over in zones and over != dest else ''
                return where + tail + wrong + '）'
            if left:
                return left + tail + '）'
            if el >= o['attempt_timeout_s']:
                return f"逾時 {o['attempt_timeout_s']:.0f} 秒" + (f'（重夾 {regrasps} 次，沒有在容器上方放開）' if regrasps else '（夾過但沒放開）' if closed else '（夾爪沒有閉合）')
            if not ARMP.active or ARMP.state not in ('running',):
                if ARMP.state == 'holding':
                    return 'policy 自行結束'
                raise RuntimeError(ARMP.message or '手臂程式中斷')

    def _save(self, **extra):
        if self.run_dir:
            (self.run_dir / 'history.json').write_text(json.dumps(dict(judges=self.judges, attempts=self.attempts, given_up=self.given_up,
                                                                       **extra), indent=2, ensure_ascii=False))

    def stop(self):
        self.stop_flag.set()
        if ARMP.active and ARMP.state == 'running':
            ARMP.send('/reset')

    def world(self):
        p = self.planner
        if p is None:
            return []
        label = {x['name']: x.get('label', '') for x in CFG['objects']}
        return [dict(name=x, label=label.get(x) or x, where=p.confirmed.get(x, '?'), goal=p.goal.get(x, '?'), attempts=self.attempts.get(x, 0),
                     given_up=x in self.given_up) for x in p.objects]


AGENT = Agent()


def status(since, yaml):
    models = load_models()
    m = next((x for x in models if x['yaml'] == yaml), None) or (models[0] if models else None)
    with AGENT.lock:
        a = dict(task=AGENT.task, understanding=AGENT.understanding, mode=AGENT.mode, result=AGENT.result, manual=AGENT.manual_log[-30:], phase=AGENT.phase, message=AGENT.message, command=AGENT.command, judges=AGENT.judges[-40:], attempt=AGENT.attempt_info,
                 exp=AGENT.exp is not None, exp_v=_exp_v[0], at_photo=AGENT.at_photo, opts=AGENT.opts, run=AGENT.run_dir.name if AGENT.run_dir else None, elapsed=round(time.time() - AGENT.t0, 0) if AGENT.busy and AGENT.t0 else None)
    if a['phase'] == 'ready' and not ARMP.active:
        a['phase'] = 'idle'
    with _log_lock:
        lines = [list(x) for x in LOG if x[0] > since][-300:]
        seq = _seq[0]
    return dict(agent=a, world=AGENT.world(), arm=dict(state=ARMP.state if ARMP.active or ARMP.state == 'error' else 'off', message=ARMP.message,
                                                        model=ARMP.model['yaml'] if ARMP.model and ARMP.active else None),
                servers=[dict(yaml=x['yaml'], state=server_state(x)) for x in models] if since == 0 or int(time.time()) % 3 == 0 else None,
                devices=dict(arm=os.path.exists(ARM['port']), arm_writable=os.access(ARM['port'], os.W_OK), wrist=os.path.exists(ARM['wrist_cam']),
                             third=any(Path('/dev/v4l/by-id').glob('*RealSense*')), others=other_arm_users() if not (ARMP.active or DRY) else []),
                telemetry=telemetry(), log=lines, seq=seq, selected=m['yaml'] if m else None)


# ------------------------------------------------------------------ HTTP

HOSTS = set()


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype):
        try:
            self.send_response(code)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):     # the page went away (reload, closed tab) before the reply was sent
            self.close_connection = True

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj, ensure_ascii=False).encode(), 'application/json; charset=utf-8')

    def _ok(self):          # pages served under another host name are refused (DNS rebinding)
        return self.headers.get('Host', '') in HOSTS

    def do_GET(self):
        if not self._ok():
            return self._json({'error': 'forbidden'}, 403)
        u = urlparse(self.path)
        q = parse_qs(u.query)
        if u.path in ('/', '/index.html'):
            self._send(200, (HERE / 'index.html').read_bytes(), 'text/html; charset=utf-8')
        elif u.path in ('/docs', '/docs/', '/docs/index.html'):          # the architecture page
            self._send(200, (HERE / 'docs' / 'index.html').read_bytes(), 'text/html; charset=utf-8')
        elif u.path == '/api/config':
            self._json(dict(task=CFG['task'], objects=CFG['objects'], places=CFG['places'], timing=CFG['timing'], vlm=CFG['vlm'], judge=JUDGE['mode'], https_url=HTTPS_URL,
                            models=load_models(), view=VIEW, start_pose=START_POSE, trained=sorted(TRAINED), default_task=CFG['task'], default_yaml=CFG.get('default_yaml'), weights_dir=str(WEIGHTS_DIR)))
        elif u.path == '/api/status':
            self._json(status(int(q.get('since', ['0'])[0]), q.get('yaml', [''])[0]))
        elif u.path == '/snapshot/third':          # the side camera now (settings: drawing the region), else the sample picture
            f = PREVIEW / 'third.jpg'
            self._send(200, (f if f.is_file() else HERE / 'real_third.jpg').read_bytes(), 'image/jpeg')
        elif u.path == '/api/experiments':
            with _exp_lock:
                self._json(dict(trials=list(EXPS), summary=exp_summary()))
        elif u.path == '/api/experiments.csv':
            self.send_response(200)
            body = exp_csv()
            self.send_header('Content-Type', 'text/csv; charset=utf-8')
            self.send_header('Content-Disposition', f'attachment; filename="so101_experiments_{time.strftime("%Y%m%d_%H%M")}.csv"')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif u.path == '/api/experiments.json':
            with _exp_lock:
                body = json.dumps(dict(summary=exp_summary(), trials=EXPS), indent=1, ensure_ascii=False).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Disposition', f'attachment; filename="so101_experiments_{time.strftime("%Y%m%d_%H%M")}.json"')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif (mt := re.fullmatch(r'/stream/(third|wrist)', u.path)):
            self._stream(mt[1])
        elif (mt := re.fullmatch(r'/runs/([\w]+)/(judge_\d+_(?:third|wrist|sam3)\.jpg)', u.path)) and (RUNS / mt[1] / mt[2]).is_file():
            self._send(200, (RUNS / mt[1] / mt[2]).read_bytes(), 'image/jpeg')
        else:
            self._json({'error': 'not found'}, 404)

    def do_POST(self):
        if not self._ok() or self.headers.get('X-Panel') != '1':      # the header makes browsers refuse cross-site requests
            return self._json({'error': 'forbidden'}, 403)
        try:
            body = json.loads(self.rfile.read(int(self.headers.get('Content-Length') or 0)) or b'{}')
            path = urlparse(self.path).path
            if path == '/api/connect':
                m = find_model(body.get('yaml'))
                if m is None:
                    return self._json({'error': '沒有這個權重'}, 400)
                AGENT.connect(m)
            elif path == '/api/run':
                names = [x['name'] for x in CFG['objects']]
                objects = [x for x in body.get('objects', []) if x in names]
                task = str(body.get('task') or '').strip()
                if not objects or not task:
                    return self._json({'error': '任務文字和物件清單不能是空的'}, 400)
                flags = ('step_mode', 'fixed_objects', 'release_over_box')
                opts = {k: (bool(v) if k in flags else float(v)) for k, v in (body.get('opts') or {}).items() if k in {*CFG['timing'], *flags}}
                if (body.get('opts') or {}).get('vlm_model') in CFG['vlm'].get('models', []):
                    opts['vlm_model'] = body['opts']['vlm_model']
                exp = None
                if body.get('experiment') is not None:          # a recorded trial: never waits for the operator
                    n = (body['experiment'] or {}).get('total')
                    exp = dict(total=min(50, max(1, int(n))) if n else None)
                    opts['step_mode'] = False
                AGENT.run(task, objects, opts, exp)
            elif path == '/api/exp':            # correct or delete one recorded trial
                with _exp_lock:
                    r = next((x for x in EXPS if x['id'] == body.get('id')), None)
                    if r is None:
                        return self._json({'error': '沒有這筆紀錄'}, 404)
                    if body.get('delete'):
                        EXPS.remove(r)
                    else:
                        total = min(50, max(1, int(body.get('total', r['total']))))
                        r.update(total=total, done=min(total, max(0, int(body.get('done', r['done'])))),
                                 note=str(body.get('note', r.get('note', '')))[:200])
                    exp_write()
            elif path == '/api/manual':
                opts = {k: (bool(v) if k == 'release_over_box' else float(v)) for k, v in (body.get('opts') or {}).items()
                        if k in {*CFG['timing'], 'release_over_box'}}
                AGENT.manual(body.get('name'), opts, body.get('sentence'), body.get('place'))
            elif path == '/api/objects':
                if AGENT.busy:
                    return self._json({'error': '任務或測試進行中，結束後再改'}, 409)
                CFG['objects'] = [dict(name=o['name'], label=o['label']) for o in DEFAULT_OBJECTS] if body.get('reset') else clean_objects(body.get('objects'))
                OBJ_FILE.write_text(json.dumps(CFG['objects'], indent=2, ensure_ascii=False))
                log('[objects] ' + ', '.join(o['name'] for o in CFG['objects']))
            elif path == '/api/view':
                if AGENT.busy:
                    return self._json({'error': '任務或測試進行中，結束後再改'}, 409)
                new = clean_view(body, VIEW)
                VIEW.clear(); VIEW.update(new)
                VIEW_FILE.write_text(json.dumps(VIEW, indent=1))
                log(f"[view] roi {len(VIEW['roi'])} points, photo pose {'on' if VIEW['photo']['enabled'] else 'off'} {VIEW['photo']['joints']}")
            elif path == '/api/pose':            # try the photo pose / go back (the operator presses it)
                to = body.get('to')
                joints = clean_view(dict(photo=dict(enabled=True, joints=body.get('joints') or {})), VIEW)['photo']['joints']
                if to == 'photo' and not joints:
                    return self._json({'error': '拍照姿勢還沒有填任何關節'}, 400)
                AGENT.pose_test('photo' if to == 'photo' else 'start', joints)
            elif path == '/api/yolo':          # may be switched while a task runs
                AGENT.opts['step_mode'] = not body.get('on') and not (AGENT.exp is not None and AGENT.busy)
            elif path == '/api/approve':
                AGENT.approve.set()
            elif path == '/api/end_attempt':
                AGENT.end_attempt.set()
            elif path == '/api/stop':
                AGENT.stop()
            elif path == '/api/disconnect':
                AGENT.stop()
                if ARMP.active:
                    with ARMP.lock:
                        ARMP.state = 'stopping'
                    ARMP.send('/stop')
                AGENT.set('idle', '已結束連線')
            elif path == '/api/interrupt':
                AGENT.stop_flag.set()
                ARMP.interrupt()
            elif path == '/api/server':
                m = find_model(body.get('yaml'))
                if m is None:
                    return self._json({'error': '沒有這個權重'}, 400)
                if body.get('action') == 'start':
                    if server_state(m) == 'off':
                        start_server(m)
                elif ARMP.active and ARMP.model and ARMP.model['yaml'] == m['yaml']:
                    return self._json({'error': '手臂正在使用這個 server，請先結束連線'}, 409)
                elif (pid := server_pid(m)):
                    os.kill(pid, signal.SIGTERM)
            else:
                return self._json({'error': 'not found'}, 404)
            self._json({'ok': True})
        except (RuntimeError, OSError, ValueError, TypeError) as e:
            self._json({'error': str(e)}, 409)

    def _stream(self, cam):
        path = PREVIEW / f'{cam}.jpg'
        self.send_response(200)
        self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Connection', 'close')
        self.end_headers()
        last = None
        try:
            while True:
                try:
                    st = path.stat()
                    key = (st.st_mtime_ns, st.st_size)
                except FileNotFoundError:
                    key = None
                if key and key != last:
                    last = key
                    data = path.read_bytes()
                    self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n%s\r\n' % (len(data), data))
                    self.wfile.flush()
                time.sleep(0.07)
        except (BrokenPipeError, ConnectionResetError, FileNotFoundError):
            pass
        self.close_connection = True


def main():
    port = int(os.environ.get('UI_PORT', CFG.get('port', 8770)))
    addrs = ['127.0.0.1']
    ts = out(['tailscale', 'ip', '-4']).split()
    if ts:
        addrs.append(ts[0])
    names = out(['tailscale', 'status', '--self', '--json'])
    try:
        dns = json.loads(names)['Self']['DNSName'].rstrip('.')
        HOSTS.update({f'{dns}:{port}', f"{dns.split('.')[0]}:{port}"})
        # voice input needs an https page: `sudo tailscale serve --bg --https=<https_port> http://127.0.0.1:<port>`
        # (README). Requests that come through it carry the tailnet name and that port as their Host.
        hp = int(os.environ.get('HTTPS_PORT', CFG.get('https_port', 0)) or 0)
        if hp:
            global HTTPS_URL
            HTTPS_URL = f'https://{dns}' + ('' if hp == 443 else f':{hp}') + '/'
            HOSTS.update({f'{dns}:{hp}', dns} if hp == 443 else {f'{dns}:{hp}'})
            print(f'https (through tailscale serve): {HTTPS_URL}', flush=True)
    except Exception:                                                    # noqa: BLE001
        pass
    HOSTS.update({f'{a}:{port}' for a in addrs} | {f'localhost:{port}'})
    servers = []
    for a in addrs:
        try:
            s = ThreadingHTTPServer((a, port), Handler)
        except OSError as e:
            print(f'could not listen on {a}:{port}: {e}', flush=True)
            continue
        s.daemon_threads = True
        servers.append(s)
        threading.Thread(target=s.serve_forever, daemon=True).start()
        print(f'SO-101 robotic agent: http://{a}:{port}/', flush=True)
    if not servers:
        sys.exit(1)
    done = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: done.set())
    signal.signal(signal.SIGTERM, lambda *_: done.set())
    done.wait()
    AGENT.stop_flag.set()
    if ARMP.active:                    # end the session like /stop: lerobot returns the arm to its start pose
        try:
            ARMP.send('/stop')
            ARMP.proc.wait(timeout=40)
        except Exception:                                                # noqa: BLE001
            ARMP.interrupt()


if __name__ == '__main__':
    main()
