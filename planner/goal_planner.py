"""Harness v4: goal-conditioned planner with separated concerns.

  ⓞ inventory    (images only, once)     -> list of objects on the table    [VLM]  (optional: objects=[] enables it)
  ① parse_task   (text only, once)      -> goal table + constraints        [VLM]
  ② estimate     (images only, each call)-> where is each object now        [VLM]
  ③ check        (pure code)             -> todo set, allowed actions, done [code]
  ④ choose       (VLM over allowed set)  -> which allowed action first      [VLM]

No task-specific rules: the only task knowledge is what ① extracts from the instruction.
Constraint types ① may emit (all generic):
  {"type":"before","first":[objs],"then":[objs]}   first-group must all be at goal before any then-group moves
  {"type":"count","objects":[objs],"place":p,"n":k} stop moving these once k of them are at place p
  {"type":"forbid","objects":[objs]}               never move these

Optional (part 27): plan(..., det_state={object: place}) from the real-time object detector (agent/detector_server.py).
Detector results outrank the VLM: detected objects take the detector's place directly (already debounced by the
caller) and step 2 calls the VLM only when some object was not detected, keeping only those objects' answers.

Optional (support=True, part 23): ② may also report that an object rests ON another object ("on <object>"), and ③
applies the generic 'clear' precondition of blocks-world planning: an object with something resting on it cannot be
picked; the topmost object on it is offered as "put it on the table" first. Off by default (parts 11-22 unchanged).

Optional (v5, docs/ARCHITECTURE_V5.md; both off by default):
  dynamic=True      the object list is an entity table revised during the episode: every reinv_every_s the inventory is
                    asked again; a new name seen add_n times in a row is added and bound to a goal by a text-only
                    re-parse (existing objects keep their goal; new constraints are taken only when they reproduce the
                    old ones on the old objects); a VLM-listed name missed retire_n times in a row is retired. DONE is
                    declared only after a re-inventory that lists nothing outside the table (pre-done audit).
  skill_stats=True  step 4 sees code-counted facts about earlier attempts of this episode (tries, seconds, successes).
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field

from base import PlannerBase, PlannerStep, encode_image

INVENTORY_PROMPT = """You are the perception module of a tabletop robot. Images: {images}.
List every movable object you can see on the table or inside {places}. Do NOT list the robot arm, the gripper, the table, or {places} themselves.
Use a short common name for each object (1-3 words, e.g. "banana", "coffee mug"). Each physical object exactly once.
Reply ONLY JSON: {{"objects": [<name>, ...]}}"""

PARSE_PROMPT = """You convert a natural-language robot task into a structured goal.
Robot: single arm on a table. Places available: {places}. Objects on the table: {objects}.

TASK: "{task}"

Return ONLY JSON with:
  "goal": {{<object>: <place or "any">}}   where each object must END UP according to the task ("any" if the task does not care)
  "constraints": list of
      {{"type": "before", "first": [objects], "then": [objects]}}  -- the task says the first group must be finished before the second group is moved
      {{"type": "count", "objects": [objects], "place": <place>, "n": <int>}} -- only n of these should go to place
      {{"type": "forbid", "objects": [objects]}} -- the task says not to touch these
  Use [] when the task states no such condition. Decide from what each object IS and what the task SAYS, not from where things are."""

# parse='quote' (part 30): every constraint must quote the words of the task that state it; the code drops a constraint
# whose quote is empty or uses words that are not in the task. Gemma 4 E4B with PARSE_PROMPT invents
# before(food -> others) for "put the food in the green basket and the other items in the red basket" (19 of 26 runs in
# parts 28-30; offline 6/6 wrong, 6/6 right with the quote). Qwen3.5-9B: same parses with both prompts.
PARSE_PROMPT_QUOTE = """You convert a natural-language robot task into a structured goal.
Robot: single arm on a table. Places available: {places}. Objects on the table: {objects}.

TASK: "{task}"

Return ONLY JSON with:
  "task_en": "<the TASK written in English>"   (write this key first)
  "goal": {{<object>: <place or "any">}}   where each object must END UP according to the task ("any" if the task does not care)
  "constraints": list of
      {{"type": "before", "first": [objects], "then": [objects], "quote": "<words>"}}  -- the task says the first group must be finished before the second group is moved
      {{"type": "count", "objects": [objects], "place": <place>, "n": <int>, "quote": "<words>"}} -- only n of these should go to place
      {{"type": "forbid", "objects": [objects], "quote": "<words>"}} -- the task says not to touch these
  "quote" = the exact words copied from the TASK that state this condition (such as "first ... only after that", "before", "only two", "do not"). Naming two groups joined by "and" states NO order and NO count. If the TASK has no such words, there is no constraint.
  Use [] when the task states no such condition. Decide from what each object IS and what the task SAYS, not from where things are."""

# v5 re-inventory = two questions on the top-down image alone (part 32, 72 arranged scenes, Qwen3.5-9B):
#   1 how many objects of each known kind (names only, no goals): known kinds right 286/288 on the top-down image, a
#     second object of a known kind counted 66/68, no false extra object (0/220). With all three cameras the same
#     object is counted twice (35 over-counts, 17/220 false extra objects). A listing prompt that gives the known
#     names lists each name once (0/2); a free listing changes the name (mug / cup / red cup).
#   2 what else is there: the count question almost never reports a new kind (0/8 for a can or blocks), asking only
#     for objects that are NOT a known kind finds one in 15/16 scenes, with no false alarm in 56 scenes without one.
REINVENTORY_PROMPT = """You are the perception module of a tabletop robot. Images: {images}.
Count the movable objects that are on the table or inside {places} right now. Do NOT count the robot arm, the gripper, the table, or {places} themselves.
Known kinds: {known}. For each known kind give how many separate physical objects of that kind you see (0 if none).
Reply ONLY JSON: {{"counts": {{<kind>: <number>}}}}"""

OTHERS_PROMPT = """You are the perception module of a tabletop robot. Images: {images}.
These kinds of objects are already known: {known}. Ignore them.
List every OTHER movable object you can see on the table or inside {places}: anything that is not one of the known kinds. Do NOT list the robot arm, the gripper, the table, or {places} themselves.
Use a short common name (1-3 words) for each; one entry per physical object. If there is nothing else, reply with an empty list.
Reply ONLY JSON: {{"others": [<name>, ...]}}"""

ORDINALS = ('second', 'third', 'fourth', 'fifth')

ESTIMATE_PROMPT = """You are the perception module of a tabletop robot. Images: {images}.
For each object report ONLY where it is right now. Allowed values: {places}, "table" (on the table, not in/on any place), "gripper" (held by the gripper), "other".
An object counts as in/on a place if it rests mostly inside/on it, even if tilted or leaning.
Objects: {objects}.
Reply ONLY JSON: {{<object>: <value>}}"""

SUPPORT_NOTE = """If an object rests on top of another object (not on the table or in a place), report "on <that object>" instead, e.g. "on {example}".
"""

CHOOSE_PROMPT = """You are the high-level planner of a tabletop robot. Overall task: "{task}".
Current situation (from the perception module): {state}.
The following actions are ALLOWED right now (others are blocked by the task's rules or already done):
{menu}
Pick the ID of the action to do next. Prefer continuing the current action if it is still in progress: {current}.
Reply ONLY JSON: {{"choice": "<ID>"}}"""

# order='llm' (part 30): the VLM decides the order from facts, not from the position in the menu. The code marks the
# fact (an object is in a container that is not its goal); checked offline with all 24 menu orders of the task-A
# opening: Qwen (no image) and E4B (0 / 1 / 3 images) pick the misplaced cube 24/24; with CHOOSE_PROMPT they pick
# the banana (first in the task sentence) and never the cube.
CHOOSE_PROMPT_LLM = """You are the high-level planner of a tabletop robot. Overall task: "{task}".
Current situation (from the perception module): {state}.
The following actions are ALLOWED right now (others are blocked by the task's rules or already done):
{menu}
You decide the order; the order of the list above carries no meaning. Trust the situation above. First correct an object marked [WRONG PLACE NOW] (it sits where other things must go), then place the remaining objects.
Pick the ID of the action to do next. Prefer continuing the current action if it is still in progress: {current}.
Reply ONLY JSON: {{"choice": "<ID>"}}"""


@dataclass
class GoalPlanner(PlannerBase):
    objects: list[str] = field(default_factory=list)     # empty -> step ⓞ lists them from the first images
    places: tuple = ('red basket', 'green basket')
    confirm_n: int = 2
    min_dwell_s: float = 9.0
    stall_s: float = 30.0
    current_size: tuple = (896, 504)
    top_view: bool = False
    views: str = 'all'                    # 'all': exterior+wrist(+top); 'top': top-down only (needs top_view); 'ext': exterior only
    support: bool = False                 # report 'on <object>' and enforce the generic 'clear before pick' rule
    vlm_calls: int = 0                    # every request to the VLM endpoint (inventory, parse, estimate, choose)
    vlm_seconds: float = 0.0
    det_only_steps: int = 0               # plan() calls whose state came entirely from the detector (no VLM estimate)
    state_source: str = 'fused'           # 'fused': detector first, VLM fills objects it missed; 'detector': never ask the
                                          #   VLM where things are (undetected objects keep their last place / 'unknown')
    choose_image: bool = False            # give step 4 the current top-down image (VLM reasons visually about the next command)
    _choose_imgs: list = field(default_factory=list)
    _choose_desc: str = 'top-down camera'
    order: str = 'list'                   # 'list': original v4 step 4; 'llm': CHOOSE_PROMPT_LLM + wrong-place marks, and
                                          #   no choice while the state is still unknown at the start (blind_wait_s)
    blind_wait_s: float = 9.0
    parse: str = 'orig'                   # 'quote': PARSE_PROMPT_QUOTE + the quote must come from the task
    # ① result
    goal: dict = field(default_factory=dict)
    constraints: list = field(default_factory=list)
    parse_raw: str = ''
    # harness state
    current: tuple | None = None          # (object, destination) destination in places or 'table'
    current_since: float = 0.0
    object_time: dict = field(default_factory=dict)
    deferred: set = field(default_factory=set)
    est_log: list = field(default_factory=list)
    confirmed: dict = field(default_factory=dict)   # object -> confirmed location
    violations: list = field(default_factory=list)
    request_home: bool = False
    home_on_switch: bool = True
    inventory_raw: list = field(default_factory=list)
    # v5 (docs/ARCHITECTURE_V5.md)
    dynamic: bool = False                 # entity table: periodic re-inventory, add / retire objects, pre-done audit
    reinv_every_s: float = 15.0
    add_n: int = 2                        # a new name must be listed in this many of the last add_n + 1 re-inventories
    retire_n: int = 3                     # a VLM-listed name must be missing from this many re-inventories in a row
    skill_stats: bool = False             # step 4 sees the outcome of earlier attempts (counted by code)
    given: set = field(default_factory=set)        # names that came from the caller (never retired)
    candidates: dict = field(default_factory=dict) # new name -> [listed?] for the last add_n + 1 re-inventories
    missed: dict = field(default_factory=dict)     # object -> consecutive re-inventories that did not list it
    retired: dict = field(default_factory=dict)    # retired object -> its goal (restored when it is seen again)
    entity_log: list = field(default_factory=list) # [(sim_time, 'add'|'retire'|'restore'|'bind-mismatch', name, detail)]
    attempts: dict = field(default_factory=dict)   # (skill, object) -> dict(n, ok, s)
    alias: dict = field(default_factory=dict)      # 'second mug' -> 'mug': another object of a known kind (the actor is told the kind)
    # two-camera setups without a top-down view (collect/harness_box.py); the defaults keep v4 / v5 as they were
    view_names: tuple = ('exterior camera', 'wrist camera')   # how the two pictures are described to the VLM (views='all')
    others_add_known: bool = True         # a known kind named under "what else is there" counts as one more object of that
                                          #   kind; False: it only counts as seen (the count question decides how many)
    scene_note: str = ''                  # a sentence about the scene put into the where-is-each-object question
                                          #   (the real table's green cloth was reported as the gauze by Qwen 9b)
    absent_is_done: bool = False          # containers nobody can see into: an object the VLM does not report on the table
                                          #   (any answer but 'table'; this is for judging with the arm at its start pose and
                                          #   the jaws empty, and what it says about the inside of a container is not trusted:
                                          #   user decision 2026-12-03) is taken to be at its goal
    _last_reinv: float | None = None
    _reinv_at: float | None = None        # sim_time of the latest re-inventory
    _reinv_new: bool = False              # the latest re-inventory listed a name outside the table, or changed the table

    def __post_init__(self):
        self.objects = list(self.objects)      # the table is edited in place; never the caller's list
        self.given = set(self.objects)

    def _post(self, payload, timeout=900):
        t0 = time.time()
        try:
            return super()._post(payload, timeout)
        finally:
            self.vlm_calls += 1
            self.vlm_seconds += time.time() - t0

    # ---------------------------------------------------------------- ⓞ inventory (images only, once)
    def inventory(self, images, image_desc, n_calls=3):
        """Fill self.objects from the images. n_calls answers (temp 0, then 0.3); a name is kept when it appears in a
        majority of them (same confirmation idea as ②: one call hallucinating or missing an object does not decide).
        Names are merged when their word sets nest ("mug" / "red mug" / "coffee mug"). Generic: no object vocabulary."""
        q = INVENTORY_PROMPT.format(images=image_desc, places=' or '.join(f'the {p}' for p in self.places))
        cands = []                                   # [name, votes]
        for i in range(n_calls):
            r = self._post(dict(system='', images=images, text=q, max_new_tokens=200,
                                temperature=0.0 if i == 0 else 0.3, thinking=False))
            d = self._json(r.get('text', ''))
            lst = d.get('objects') if isinstance(d, dict) else None
            self.inventory_raw.append(r.get('text', '')[:300])
            seen = set()
            for n in self._inv_names(lst):
                for c in cands:
                    if self._same_obj(n, c[0]):
                        if c[0] not in seen:
                            c[1] += 1; seen.add(c[0])
                        break
                else:
                    cands.append([n, 1]); seen.add(n)
        self.objects = [n for n, v in cands if v * 2 > n_calls] or [n for n, v in cands[:1]]
        return self.objects

    def _inv_names(self, lst):
        """Normalised names of an inventory answer (articles stripped; robot / table / container words dropped)."""
        out = []
        for x in (lst if isinstance(lst, list) else []):
            n = re.sub(r'^(a|an|the|one)\s+', '', str(x).strip().lower().replace('_', ' ')).strip(' .')
            if not n or any(w in self._words(n) for w in ('robot', 'gripper', 'arm', 'table', 'basket', 'tray', 'bin', 'area', 'zone')):
                continue
            out.append(n)
        return out

    # ---------------------------------------------------------------- v5: entity table
    def reinventory(self, images, image_desc, sim_time, notes):
        """One inventory call; update the entity table. Sets self._reinv_new when the answer names something that is
        not in the table (a candidate) or when the table changed, i.e. when DONE must not be declared on this call."""
        kinds = list(dict.fromkeys(self.alias.get(o, o) for o in self.objects))
        fmt = dict(images=image_desc, places=' or '.join(f'the {p}' for p in self.places), known=', '.join(kinds) or '(none)')
        r = self._post(dict(system='', images=images, text=REINVENTORY_PROMPT.format(**fmt), max_new_tokens=200,
                            temperature=0.0, thinking=False))
        d = self._json(r.get('text', ''))
        r2 = self._post(dict(system='', images=images, text=OTHERS_PROMPT.format(**fmt), max_new_tokens=200,
                             temperature=0.0, thinking=False))
        d2 = self._json(r2.get('text', ''))
        if isinstance(d, dict):
            d['others'] = d2.get('others') if isinstance(d2, dict) else None
        self.inventory_raw.append((r.get('text', '') + ' | ' + r2.get('text', ''))[:400])
        self._last_reinv = self._reinv_at = sim_time
        self._reinv_new = False
        ok = isinstance(d, dict) and isinstance(d.get('counts'), dict)
        seen, new, count = set(), [], {}
        for k, v in (d.get('counts') or {}).items() if ok else []:
            o = self._match_obj(str(k))
            try:
                c = max(0, int(v))
            except (TypeError, ValueError):
                c = 1
            if o:
                b = self.alias.get(o, o)
                count[b] = count.get(b, 0) + c
        for n in self._inv_names(d.get('others') if ok else None):
            o = self._match_obj(n)
            if o:                                    # a known kind reported under "others"
                b = self.alias.get(o, o)
                count[b] = count.get(b, 0) + 1 if self.others_add_known else max(count.get(b, 0), 1)
            elif not any(self._same_obj(n, c) for c in new):
                new.append(n)
        for b, c in count.items():                   # objects of one kind are interchangeable: c counted = the first c seen
            group = [e for e in self.objects if self.alias.get(e, e) == b]
            seen.update(group[:c])
            if c > len(group) and len(group) <= len(ORDINALS):        # one more of a known kind than the table holds
                new.append(f'{ORDINALS[len(group) - 1]} {b}')
        self._update_table(seen, new, ok, sim_time, notes)
        return sorted(seen) + new

    def _update_table(self, seen, new, ok, sim_time, notes):
        """seen: objects of the table that were observed; new: names that are not in the table. Applies the add and
        retire rules and binds added objects to a goal."""
        # candidates: listed in add_n of the last add_n + 1 re-inventories (an object is often hidden by the arm)
        cand = {}
        for key, hist in self.candidates.items():
            hit = any(self._same_obj(n, key) for n in new)
            cand[key] = (hist + [hit])[-(self.add_n + 1):]
        for n in new:
            if not any(self._same_obj(n, key) for key in cand):
                cand[n] = [True]
        self.candidates = {k: h for k, h in cand.items() if any(h)}
        added = [n for n, h in self.candidates.items() if sum(h) >= self.add_n]
        for n in added:
            del self.candidates[n]
        if self.candidates or added:
            self._reinv_new = True
        # retirement: only names the VLM introduced, never the object being handled right now
        if ok:                                       # an unparsable answer retires nothing
            for o in list(self.objects):
                self.missed[o] = 0 if o in seen else self.missed.get(o, 0) + 1
                if self.missed[o] >= self.retire_n and o not in self.given and not (self.current and self.current[0] == o):
                    self.objects.remove(o)
                    self.retired[o] = self.goal.pop(o, None)
                    self.confirmed.pop(o, None); self.missed.pop(o, None); self.deferred.discard(o)
                    self.entity_log.append((sim_time, 'retire', o, f'not listed {self.retire_n}x'))
                    notes.append(f'retired {o} (not listed {self.retire_n}x in a row)')
                    self._reinv_new = True
        if added:
            self.bind_new(added, sim_time, notes)
        if self.candidates:
            notes.append('candidates=' + json.dumps({k: sum(h) for k, h in self.candidates.items()}))
        return added

    # ---------------------------------------------------------------- v5 home loop: detector instances at the start pose
    def judge_instances(self, det_inst, images, image_desc, sim_time, notes):
        """det_inst: {kind: [place, ...]} = every object the detector sees on the top-down image with the arm at its
        start pose. Objects of one kind are told apart by where they are: an object keeps its place when that place is
        still reported, the rest are matched in order. More instances than the table holds = a new object of that kind;
        the VLM is asked only what else is there (objects of kinds that are not known). -> {object: place}"""
        self._last_reinv = self._reinv_at = sim_time
        self._reinv_new = False
        detected, new, spare = {}, [], {}
        for b in list(dict.fromkeys(self.alias.get(o, o) for o in self.objects)):
            places = list(det_inst.get(b, []))
            rest = [e for e in self.objects if self.alias.get(e, e) == b]
            for e in list(rest):
                if self.confirmed.get(e) in places:
                    detected[e] = self.confirmed[e]; places.remove(detected[e]); rest.remove(e)
            for e in list(rest):
                if places:
                    detected[e] = places.pop(0); rest.remove(e)
            n = sum(self.alias.get(e, e) == b for e in self.objects)
            if places and n <= len(ORDINALS):
                name = f'{ORDINALS[n - 1]} {b}'
                new.append(name); spare[name] = places[0]
        if self.dynamic:
            fmt = dict(images=image_desc, places=' or '.join(f'the {p}' for p in self.places),
                       known=', '.join(dict.fromkeys(self.alias.get(o, o) for o in self.objects)) or '(none)')
            r = self._post(dict(system='', images=images, text=OTHERS_PROMPT.format(**fmt), max_new_tokens=200,
                                temperature=0.0, thinking=False))
            d = self._json(r.get('text', ''))
            self.inventory_raw.append(r.get('text', '')[:300])
            for nme in self._inv_names(d.get('others') if isinstance(d, dict) else None):
                if not self._match_obj(nme) and not any(self._same_obj(nme, c) for c in new):
                    new.append(nme)
            for nme in self._update_table(set(detected), new, True, sim_time, notes):
                e = next((o for o in self.objects if self._same_obj(nme, o) and o not in detected), None)
                if e and nme in spare:
                    detected[e] = spare[nme]
        return detected

    def _reinv_view(self, imgs, desc, top_rgb):
        """Counting is done on the top-down image alone when there is one: across several cameras the same object is
        counted more than once."""
        if self.top_view and top_rgb is not None:
            return [encode_image(top_rgb, size=self.current_size)], 'top-down camera'
        return imgs, desc

    def bind_new(self, names, sim_time, notes):
        """Add objects to the table and give them a goal. Existing objects keep their goal (the contract does not
        change); the text-only parse is run again on the full list and its constraints are taken only if, restricted to
        the old objects, they are the old constraints."""
        old_objs, old_goal, old_cons = list(self.objects), dict(self.goal), self.constraints
        fresh = []
        for n in names:
            back = next((o for o in self.retired if self._same_obj(n, o)), None)
            if back is not None:                     # a retired object is seen again: same name, same goal
                self.objects.append(back); self.goal[back] = self.retired.pop(back)
                self.entity_log.append((sim_time, 'restore', back, str(self.goal[back])))
                notes.append(f'restored {back} -> {self.goal[back]}')
            else:
                m = re.match(rf"^({'|'.join(ORDINALS)}) (.+)$", n)
                if m and m.group(2) in old_objs:
                    self.alias[n] = m.group(2)
                self.objects.append(n); fresh.append(n)
        if not fresh:
            return
        goal, cons = self._parse()
        keep = set(old_objs)

        def restrict(cs):
            out = []
            for c in cs:
                c2 = {k: ([x for x in v if x in keep] if k in ('first', 'then', 'objects') else v) for k, v in c.items()}
                if all(c2.get(k) for k in ('first', 'then', 'objects') if k in c2):
                    out.append(c2)
            return sorted(json.dumps(c, sort_keys=True) for c in out)
        same = restrict(cons) == restrict(old_cons)
        for o in fresh:      # no usable answer: another object of a known kind follows its kind, a new kind is left alone
            self.goal[o] = goal.get(o) if goal.get(o) in self.places else self.goal.get(self.alias.get(o), 'any')
        if same:
            self.constraints = cons
        else:
            self.entity_log.append((sim_time, 'bind-mismatch', ','.join(fresh), json.dumps(cons)))
            notes.append('re-parse changed the constraints on existing objects: kept the old constraints')
        for n in fresh:
            self.entity_log.append((sim_time, 'add', n, str(self.goal.get(n))))
            notes.append(f'new object {n} -> {self.goal.get(n)}')

    # ---------------------------------------------------------------- v5: outcome of earlier attempts
    @staticmethod
    def _skill(dest):
        return {'table': 'take out', 'table_clear': 'clear'}.get(dest, 'place')

    def _close_attempt(self, key, seconds, ok):
        a = self.attempts.setdefault((self._skill(key[1]), key[0]), dict(n=0, ok=0, s=0.0))
        a['n'] += 1; a['ok'] += int(bool(ok)); a['s'] += max(0.0, seconds)

    @staticmethod
    def _words(name):
        """Comparison key: lowercase words, no apostrophes/punctuation, trailing plural 's' dropped."""
        toks = re.findall(r'[a-z0-9]+', name.lower().replace("'", ''))
        return {t[:-1] if len(t) > 3 and t.endswith('s') else t for t in toks}

    def _same_obj(self, a, b):
        wa, wb = self._words(a), self._words(b)
        return bool(wa) and bool(wb) and (wa <= wb or wb <= wa)

    # ---------------------------------------------------------------- ① parse (text only)
    def parse_task(self):
        self.goal, self.constraints = self._parse()
        return self.goal, self.constraints

    def _parse(self):
        q = (PARSE_PROMPT_QUOTE if self.parse == 'quote' else PARSE_PROMPT).format(places=', '.join(f'"{p}"' for p in self.places),
                                objects=', '.join(self.objects), task=self.task)
        best = None
        for attempt in range(3):            # self-consistency: two identical parses in a row
            r = self._post(dict(system='', images=[], text=q, max_new_tokens=400, temperature=0.0 if attempt == 0 else 0.3,
                                thinking=False))
            d = self._json(r.get('text', ''))
            goal = {o: self._norm_place(self._lookup(d.get('goal'), o)) for o in self.objects}
            goal = {o: 'any' if v == 'unknown' else v for o, v in goal.items()}     # a kind the model left out of "goal" (Qwen3.5-9B does that for kinds the task does not name) is not to be moved
            cons = [c for c in (d.get('constraints') or []) if isinstance(c, dict) and c.get('type') in ('before', 'count', 'forbid')]
            if self.parse == 'quote':        # evidence check (pure code): the quoted words must be words of the task
                # a task in another script (Chinese "不要碰玻璃瓶") has no such words: there the quote, without spaces and
                # punctuation, must be a piece of the task text
                # The model first restates the task in English ("task_en"; Qwen3.5-9B sorts "尖銳的物品" wrongly without
                # it: Chinese tasks 24/30 -> 30/30) and may quote from that restatement. A quote with "..." in it
                # ("先...然後才") is checked piece by piece.
                tw = set(re.findall(r'[a-z0-9]+', (self.task + ' ' + str(d.get('task_en', ''))).lower()))
                flat = lambda t: re.sub(r'[\W_]+', '', str(t).lower())
                parts = lambda t: [x for x in map(flat, re.split(r'\.{2,}|…', str(t))) if x]
                cons = [{k: v for k, v in c.items() if k != 'quote'} for c in cons
                        if ((qw := re.findall(r'[a-z0-9]+', str(c.get('quote', '')).lower())) and all(w in tw for w in qw))
                        or (parts(c.get('quote', '')) and all(x in flat(self.task) for x in parts(c.get('quote', ''))))]
            for c in cons:
                for k in ('first', 'then', 'objects'):
                    if k in c:
                        c[k] = [self._match_obj(x) for x in c[k] if self._match_obj(x)]
                if 'place' in c:
                    c['place'] = self._norm_place(str(c['place']))
            cand = (goal, cons)
            if best is not None and cand == best:
                break
            best = cand
        self.parse_raw = r.get('text', '')[:600]
        return best

    # ---------------------------------------------------------------- ② estimate (images only)
    def estimate(self, images, image_desc):
        q = ESTIMATE_PROMPT.format(images=image_desc, places=', '.join(f'"{p}"' for p in self.places),
                                   objects=', '.join(self.objects))
        if self.scene_note:
            q = q.replace('\nObjects: ', '\n' + self.scene_note.strip() + '\nObjects: ')
        if self.support:
            q = q.replace('Reply ONLY JSON', SUPPORT_NOTE.format(example=self.objects[0] if self.objects else 'the box') + 'Reply ONLY JSON')
        r = self._post(dict(system='', images=images, text=q, max_new_tokens=200, temperature=0.0, thinking=False))
        d = self._json(r.get('text', ''))
        return {o: self._norm_place(self._lookup(d, o)) for o in self.objects}, r.get('text', '')

    # ---------------------------------------------------------------- ③ check (pure code)
    def check(self, state):
        """state: object -> confirmed location. Returns (todo, allowed_actions, done, blocked_reasons)."""
        g = self.goal
        at_goal = {o: (g.get(o) in ('any', None)) or state.get(o) == g.get(o) for o in self.objects}
        todo = [o for o in self.objects if not at_goal[o]]
        forbidden = {o for c in self.constraints if c['type'] == 'forbid' for o in c.get('objects', [])}
        blocked = {}
        for c in self.constraints:
            if c['type'] == 'before':
                if not all(at_goal.get(o, True) for o in c.get('first', [])):
                    for o in c.get('then', []):
                        blocked[o] = f"wait: {', '.join(c['first'])} first"
            if c['type'] == 'count':
                placed = sum(1 for o in c.get('objects', []) if state.get(o) == c.get('place'))
                if placed >= int(c.get('n', 0)):
                    for o in c.get('objects', []):
                        if state.get(o) != c.get('place'):
                            at_goal[o] = True             # enough of this group is placed
        todo = [o for o in self.objects if not at_goal[o] and o not in forbidden]
        allowed = []
        if self.support:      # generic 'clear' precondition: nothing may rest on an object that is to be picked
            on = {x: state[x][3:] for x in self.objects if str(state.get(x, '')).startswith('on:')}
            for o in todo:
                covers = [x for x, below in on.items() if below == o]
                if covers:
                    blocked[o] = f"covered by {', '.join(covers)}: clear it first"
                    for x in covers:
                        if not any(below == x for below in on.values()) and (x, 'table_clear') not in allowed:
                            allowed.append((x, 'table_clear'))      # topmost cover -> table
                    # covers of covers are reached as soon as the top one is moved
                    stack = list(covers)
                    while stack:
                        x = stack.pop()
                        up = [y for y, below in on.items() if below == x]
                        for y in up:
                            if not any(b == y for b in on.values()) and (y, 'table_clear') not in allowed:
                                allowed.append((y, 'table_clear'))
                        stack += up
            allowed = [a for a in allowed if not any(b == a[0] for b in on.values())]   # only uncovered objects
        for o in todo:
            if o in blocked:
                continue
            dest = g[o]
            loc = state.get(o)
            # in the wrong place: offer unstow and direct move. order='llm': the detour over the table is offered only
            # after the direct move was tried without success (both VLMs otherwise prefer the detour: 18-21 of 30
            # menu orders offline; direct took 12-15 s in part 15, the detour ~60 s in part 12)
            if loc in self.places and loc != dest and (self.order != 'llm' or o in self.deferred):
                allowed.append((o, 'table'))
            allowed.append((o, dest))
        done = not todo and not self.violations
        return todo, allowed, done, blocked

    # ---------------------------------------------------------------- ④ choose (VLM over allowed set)
    def choose(self, state, allowed):
        ids = {f'A{i+1}': a for i, a in enumerate(allowed)}
        def wrong(a):
            at = state.get(a[0])
            if self.order == 'llm' and at in self.places and isinstance(self.goal.get(a[0]), str) and at != self.goal[a[0]]:
                return f'   [WRONG PLACE NOW: it is in the {at}]'
            return ''
        menu = '\n'.join(f'  {k}: {self.command_for(a)}' + wrong(a)
                         + ('   [DEFERRED: tried without success, do others first]' if a[0] in self.deferred else '')
                         for k, a in ids.items())
        if self.skill_stats:
            lines = menu.split('\n')
            att = {k: dict(v) for k, v in self.attempts.items()}
            if self.current and getattr(self, '_counted', False) and state.get(self.current[0]) != self.goal.get(self.current[0]) and \
                    not (self.current[1] in ('table', 'table_clear') and state.get(self.current[0]) == 'table'):
                st = att.setdefault((self._skill(self.current[1]), self.current[0]), dict(n=0, ok=0, s=0.0))   # still running
                st['n'] += 1; st['s'] += max(0.0, getattr(self, '_last_t', self.current_since) - self.current_since)
            for i, a in enumerate(ids.values()):
                st = att.get((self._skill(a[1]), a[0]))
                if st and st['n'] > st['ok']:
                    lines[i] += f"   [this episode: tried {st['n'] - st['ok']}x for {st['s']:.0f} s without success]"
            menu = '\n'.join(lines)
            tot = {}
            for (sk, _), st in att.items():
                t = tot.setdefault(sk, [0, 0]); t[0] += st['ok']; t[1] += st['n']
            if tot:
                menu += '\n  Results so far this episode: ' + '; '.join(f'{sk} {v[0]}/{v[1]} succeeded' for sk, v in sorted(tot.items())) + '.'
        menu += '\n  continue: keep executing the current action'
        q = (CHOOSE_PROMPT_LLM if self.order == 'llm' else CHOOSE_PROMPT).format(task=self.task, state=json.dumps(state), menu=menu,
                                 current=self.command_for(self.current) if self.current else '(none)')
        imgs = self._choose_imgs if self.choose_image else []
        if imgs:
            q = ('Image: the current scene (top-down camera). Use it together with the situation below.\n' if len(imgs) == 1
                 else f'Images: the current scene ({self._choose_desc}). Use them together with the situation below.\n') + q
        r = self._post(dict(system='', images=imgs, text=q, max_new_tokens=60, temperature=0.0, thinking=False))
        d = self._json(r.get('text', ''))
        c = str(d.get('choice', 'continue')).strip()
        return ids.get(c, 'continue'), c

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _json(text):
        t = re.sub(r'^```(?:json)?\s*|\s*```$', '', text.strip())
        m = re.search(r'\{.*\}', t, re.S)
        try:
            return json.loads(m.group(0)) if m else {}
        except json.JSONDecodeError:
            return {}

    def _lookup(self, dct, o):
        dct = dct if isinstance(dct, dict) else {}
        for k, v in dct.items():
            if self._match_obj(str(k)) == o:
                return str(v)
        return ''

    def _match_obj(self, name):
        n = name.lower().replace('_', ' ').replace("'", '').strip()
        for o in self.objects:                        # an exact name wins ("second mug" is not "mug")
            if n == o.lower().replace("'", ''):
                return o
        for o in self.objects:
            oo = o.lower().replace("'", '')
            if n in oo or oo in n:
                return o
        for o in self.objects:                        # "rubik cube" ~ "Rubik's cube", "mugs" ~ "mug"
            if self._same_obj(n, o):
                return o
        return None

    def _norm_place(self, v):
        v = (v or '').lower().replace('_', ' ')
        if self.support:
            m = re.match(r'^\s*(?:on top of|on)\s+(?:the\s+)?(.+?)\s*$', v)
            if m and 'table' not in m.group(1) and not any(p.split()[0] in m.group(1) for p in self.places):
                o = self._match_obj(m.group(1))
                if o:
                    return 'on:' + o
        for p in self.places:
            if p.split()[0] in v:
                return p
        if 'table' in v:
            return 'table'
        if 'grip' in v or 'hand' in v or 'held' in v:
            return 'gripper'
        if 'any' in v:
            return 'any'
        return 'other' if v else 'unknown'

    @staticmethod
    def command_for(key):
        o, dest = key
        if dest == 'table':
            return f'Take the {o} out and put it on the table'
        if dest == 'table_clear':
            return f'Pick up the {o} and put it on the table'
        prep = 'on' if any(w in dest for w in ('area', 'zone', 'mat', 'plate')) else 'in'
        return f'Pick up the {o} and put it {prep} the {dest}'

    # ---------------------------------------------------------------- main step
    def plan(self, exterior_rgb, wrist_rgb, policy_step, sim_time, current_action, top_rgb=None, det_state=None,
             det_fresh=None, det_inst=None):
        t0 = time.time()
        notes = []
        if self.views == 'top' and top_rgb is not None:      # single overhead view for ⓞ and ②
            imgs, desc = [encode_image(top_rgb, size=self.current_size)], 'top-down camera'
        elif self.views == 'ext':                             # single exterior view (part 25: the camera-stand D435i)
            imgs, desc = [encode_image(exterior_rgb, size=self.current_size)], 'exterior camera'
        else:
            imgs = [encode_image(exterior_rgb, size=self.current_size), encode_image(wrist_rgb, size=self.current_size)]
            desc = ', '.join(self.view_names)
            if self.top_view and top_rgb is not None:
                imgs.append(encode_image(top_rgb, size=self.current_size)); desc += ', top-down camera'
        if not self.objects and not self.retired:  # ⓞ no object list given: see what is on the table
            self.inventory(imgs, desc)
            self._last_reinv = sim_time
            notes.append(f'views={desc}; inventory=' + json.dumps(self.objects))
        if not self.goal and not self.retired:
            self.parse_task()
            notes.append('parsed goal=' + json.dumps(self.goal) + ' constraints=' + json.dumps(self.constraints))
        if det_inst is not None:                   # v5 home loop: the detector's instances decide places and counts
            det_state = self.judge_instances(det_inst, *self._reinv_view(imgs, desc, top_rgb), sim_time, notes)
            det_fresh = set(det_state)
        elif self.dynamic:                         # v5: the object list is revised during the episode
            if self._last_reinv is None:
                self._last_reinv = sim_time
            elif sim_time - self._last_reinv >= self.reinv_every_s:
                self.reinventory(*self._reinv_view(imgs, desc, top_rgb), sim_time, notes)
        detected = {o: v for o, v in (det_state or {}).items() if o in self.objects}
        if self.state_source == 'fused' and det_fresh is not None:
            # part 30: the detector answers only for objects in its latest detection; an object it does not see right
            # now (behind the arm, in the gripper) is asked from the VLM (all planner views) instead of remembered
            detected = {o: v for o, v in detected.items() if o in det_fresh}
        if self.choose_image:
            if self.views == 'all':                      # step 4 sees the same views as step 2
                self._choose_imgs, self._choose_desc = imgs, desc
            else:
                self._choose_imgs = [encode_image(top_rgb, size=self.current_size)] if top_rgb is not None else imgs[:1]
                self._choose_desc = 'top-down camera'
        missing = [o for o in self.objects if o not in detected]
        if det_state is not None and (not missing or self.state_source == 'detector'):   # no VLM call for step 2
            vlm_raw, est_text = {}, '(detector only) ' + json.dumps(detected)
            self.det_only_steps += 1
        else:
            vlm_raw, est_text = self.estimate(imgs, desc)
            if det_state is not None:
                est_text = f'(detector {json.dumps(detected)}; VLM for {missing}) ' + est_text
        raw = {o: detected.get(o, vlm_raw.get(o, self.confirmed.get(o, 'unknown'))) for o in self.objects}
        if det_state is not None:
            notes.append('detector=' + json.dumps(detected) + (f' vlm_for={missing}' if missing else ''))
        if self.absent_is_done and vlm_raw:
            gone = [o for o in self.objects if vlm_raw.get(o) not in ('table', 'unknown', None) and self.goal.get(o) in self.places]
            for o in gone:
                raw[o] = self.goal[o]
            if gone:
                notes.append('not on the table, taken as at its goal: ' + json.dumps(gone))
        self.est_log.append(raw)
        # confirmation: a location is believed only after confirm_n identical consecutive estimates (VLM answers);
        # detector answers are already debounced by the caller and outrank the VLM
        recent = self.est_log[-self.confirm_n:]
        for o in self.objects:
            if o in detected:
                self.confirmed[o] = detected[o]
                continue
            vals = [e.get(o) for e in recent]
            if len(vals) == self.confirm_n and len(set(vals)) == 1 and vals[0] not in ('unknown', 'gripper'):
                self.confirmed[o] = vals[0]
        state = {o: self.confirmed.get(o, 'unknown') for o in self.objects}
        # order-violation bookkeeping (generic): a 'then' object reaching its goal while 'first' incomplete
        for c in self.constraints:
            if c['type'] == 'before':
                first_done = all(state.get(o) == self.goal.get(o) for o in c.get('first', []))
                for o in c.get('then', []):
                    if not first_done and state.get(o) == self.goal.get(o) and o not in self.violations:
                        self.violations.append(o); notes.append(f'order violated by {o}')
        todo, allowed, done, blocked = self.check(state)
        # stall accounting
        if self.current:
            o = self.current[0]
            self.object_time[o] = self.object_time.get(o, 0) + (sim_time - getattr(self, '_last_t', sim_time))
            if state.get(o) == self.goal.get(o) or (self.current[1] in ('table', 'table_clear') and state.get(o) == 'table'):
                self.object_time[o] = 0; self.deferred.discard(o)
            elif self.object_time[o] >= self.stall_s:
                self.deferred.add(o)
        self._last_t = sim_time

        cur_done = self.current is not None and (
            (self.current[1] in ('table', 'table_clear') and state.get(self.current[0]) == 'table') or
            (self.current[1] not in ('table', 'table_clear') and state.get(self.current[0]) == self.current[1]))
        cur_allowed = self.current in allowed
        new = self.current
        stale = [] if det_fresh is None else [o for o in self.objects if o in detected and o not in det_fresh]
        if done and stale and self.state_source == 'detector':
            # never declare DONE on remembered places: every object must be seen in the latest detection
            done = False
            notes.append('done pending: not currently seen ' + json.dumps(stale))
            new = self.current
        elif done and det_state is not None and self.state_source == 'fused' and \
                any(raw.get(o) != state.get(o) for o in missing):
            # fused: an object the detector does not see must be confirmed by the VLM in this very call
            done = False
            notes.append('done pending: VLM has not confirmed ' + json.dumps([o for o in missing if raw.get(o) != state.get(o)]))
            new = self.current
        elif done and self.dynamic and (self._reinv_at == sim_time or self.reinventory(*self._reinv_view(imgs, desc, top_rgb), sim_time, notes) is not None) \
                and self._reinv_new:
            # v5 pre-done audit: DONE only right after an inventory that lists nothing outside the object table
            new = None
            notes.append('done pending: the inventory changed or lists an unknown object ' + json.dumps(sorted(self.candidates)))
        elif done:
            new = 'DONE'
        elif not allowed:
            new = None                                   # nothing legal to do right now: hold
            notes.append('no allowed action (blocked: ' + json.dumps(blocked) + ')')
        else:
            dwell = sim_time - self.current_since
            fresh = [a for a in allowed if a[0] not in self.deferred] or allowed
            if self.order == 'llm' and self.current is None and sim_time < self.blind_wait_s and \
                    any(state.get(o) == 'unknown' for o in self.objects):
                new = None                               # do not choose blind: the state is confirmed a moment later
                notes.append('waiting for a confirmed state before choosing')
            elif self.current is None or cur_done or not cur_allowed or (self.current[0] in self.deferred and dwell >= self.min_dwell_s):
                pick, cid = self.choose(state, fresh)
                new = pick if pick != 'continue' else fresh[0]
                notes.append(('done ' if cur_done else 'switch ') + f'-> choice {cid}')
            else:
                new = self.current
        if new != self.current:
            if self.current is not None and getattr(self, '_counted', False):
                self._close_attempt(self.current, sim_time - self.current_since, cur_done)
            # an attempt started before the object's place was known is not counted (it may already be at its goal)
            self._counted = new not in (None, 'DONE') and state.get(new[0], 'unknown') != 'unknown'
            if self.current is not None and new not in (None, 'DONE') and self.home_on_switch:
                self.request_home = True; notes.append('arm -> home')
            self.current_since = sim_time
        self.current = None if new in (None, 'DONE') else new
        # the actor is told the kind of object ("the mug"), not the planner's instance name ("second mug")
        action = 'DONE' if new == 'DONE' else (self.command_for((self.alias.get(new[0], new[0]), new[1])) if new else '')
        progress = (f'{len(self.objects)-len(todo)}/{len(self.objects)} at goal (confirmed) state ' + json.dumps(state)
                    + ' raw ' + json.dumps(raw) + (' violations ' + json.dumps(self.violations) if self.violations else ''))
        step = PlannerStep(policy_step, sim_time, est_text[:200].replace('\n', ' '), progress,
                           '; '.join(notes) or 'continue', action, time.time() - t0, est_text, bool(raw))
        self.steps.append(step)
        return step
