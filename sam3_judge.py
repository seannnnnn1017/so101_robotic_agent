"""SAM 3 as the table judge: which of the known kinds of object are on the table in the side-camera picture.

Replaces the VLM's picture question (GoalPlanner.estimate). The planner model then only reads the task text and chooses
the next command from the state this module gives it (GoalPlanner.plan(det_state=...), state_source='detector').

  j = Sam3Judge()                                   # loads ./weights/sam3 (transformers Sam3Model, bfloat16, cuda)
  inst = j.detect(rgb, {'knife': ['knife', 'scalpel'], ...})      # {name: [dict(score, box, area, prompt), ...]}
  state = j.table_state(inst)                       # {name: True / False}: on the table or not

One pass of the image encoder per picture, then one decoder pass per prompt (text features cached).
"""
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WEIGHTS = HERE / 'weights' / 'sam3'
# prompts per kind (the first one that finds something above the threshold answers; all are scored)
PROMPTS = {'knife': ['scalpel', 'knife'], 'syringe': ['syringe'], 'glass bottle': ['glass bottle'], 'gauze': ['gauze'],
           'cotton ball': ['cotton ball']}
THRESHOLD = 0.5           # an instance counts when its score is at least this (per kind: THRESHOLDS)
THRESHOLDS = {}
EXCLUSIVE_MIN, EXCLUSIVE_IOU = 0.2, 0.6     # see Sam3Judge._exclusive
# open list: every thing on the table that no listed kind explains. 'small object' scored 0.75-0.96 on real things
# (box cutter, bottle cap, earbud case, earbuds, screwdriver, pliers, scissors, glove) and 0.5-0.9 only on what pokes
# into the picture at its edge (a container's rim, the robot's base): those lie along the border and are dropped
# (rims / the base have >= 45 % of their mask within BORDER_PX of the border; real things, also a screwdriver that
# reaches out of the picture, <= 1 %).
GENERIC_PROMPT, GENERIC_MIN, BORDER_PX, BORDER_FRAC = 'small object', 0.72, 8, 0.2
# listed kinds (drop_border): with the real region polygon, the white strip at the right edge has 0.69-1.0 of its mask
# along the border; a gauze / cotton ball lying at the bottom edge, partly cut off by the picture, 0.22-0.27 (and was
# dropped at 0.2 on 2026-12-09: three judgements said 'no gauze').
BORDER_FRAC_LISTED = 0.5
RAW_THRESHOLD = 0.05      # everything above this is returned, so thresholds can be studied afterwards


class Sam3Judge:
    def __init__(self, weights=WEIGHTS, device='cuda'):
        import torch
        from transformers import Sam3Model, Sam3Processor
        self.torch, self.device = torch, device
        t = time.time()
        self.proc = Sam3Processor.from_pretrained(str(weights))
        self.m = Sam3Model.from_pretrained(str(weights), torch_dtype=torch.bfloat16).to(device).eval()
        self.load_s = time.time() - t
        self.text = {}
        self.lock = threading.Lock()

    def detect(self, rgb, prompts, keep_masks=False, exclusive=True, first=()):
        """rgb: HxWx3 uint8. prompts: {name: [phrase, ...]}. -> {name: [instance, ...]} best score first; an instance is
        dict(score, box=[x0, y0, x1, y1], area=pixels, prompt, mask (only with keep_masks))."""
        torch = self.torch
        out = {}
        with self.lock, torch.no_grad():
            pix = self.proc(images=rgb, return_tensors='pt')
            ve = self.m.get_vision_features(pixel_values=pix['pixel_values'].to(self.device, torch.bfloat16))
            for name, phrases in prompts.items():
                found = []
                for p in phrases:
                    if p not in self.text:
                        t = self.proc(text=p, return_tensors='pt')
                        self.text[p] = (t['input_ids'].to(self.device), t['attention_mask'].to(self.device))
                    ids, am = self.text[p]
                    o = self.m(vision_embeds=ve, input_ids=ids, attention_mask=am)
                    r = self.proc.post_process_instance_segmentation(o, threshold=RAW_THRESHOLD, mask_threshold=0.5,
                                                                     target_sizes=[rgb.shape[:2]])[0]
                    for i in range(len(r['scores'])):
                        m = r['masks'][i].cpu().numpy() > 0
                        d = dict(score=round(float(r['scores'][i]), 4), box=[round(float(x), 1) for x in r['boxes'][i].float().cpu()],
                                 area=int(m.sum()), prompt=p)
                        d['mask'] = m
                        found.append(d)
                    del o
                out[name] = sorted(found, key=lambda d: -d['score'])
            del ve
        if self.device == 'cuda':
            torch.cuda.empty_cache()
        if exclusive:
            self._exclusive(out, first)
        if not keep_masks:
            for v in out.values():
                for d in v:
                    d.pop('mask', None)
        return out

    @staticmethod
    def _exclusive(out, first=()):
        """One thing is one kind: an instance whose mask is (nearly) the mask of a better-scoring instance of ANOTHER
        kind is dropped (a syringe also answers 'dropper bottle' with 0.6, a box cutter 'silver knife'). Kinds in
        `first` (the ones with prompts chosen in config.json) are never dropped in favour of the others (names that
        came from the planner model during a task): 'scissors' may not take the scalpel away from 'knife'."""
        flat = sorted(((d['score'], name, d) for name, v in out.items() for d in v if d['score'] >= EXCLUSIVE_MIN), key=lambda x: (x[1] not in first, -x[0]))
        drop = set()
        for i, (sc, name, d) in enumerate(flat):
            for sc2, name2, d2 in flat[:i]:
                if name2 != name and id(d2) not in drop:
                    inter = int((d['mask'] & d2['mask']).sum())
                    if inter >= EXCLUSIVE_IOU * (d['area'] + d2['area'] - inter):
                        drop.add(id(d)); d['same_as'] = name2
                        break
        for name in out:
            out[name] = [d for d in out[name] if id(d) not in drop]

    @staticmethod
    def table_state(inst, threshold=None, thresholds=None):
        th = thresholds if thresholds is not None else THRESHOLDS
        t0 = THRESHOLD if threshold is None else threshold
        return {name: bool(v) and v[0]['score'] >= th.get(name, t0) for name, v in inst.items()}


def _same_thing(a, b):
    return int((a['mask'] & b['mask']).sum()) >= 0.5 * min(a['area'], b['area'])


def _safe_area(shape, inside=None):
    """True where a mask pixel is NOT along the border of the planner's region."""
    import cv2
    ok = np.ones(shape[:2], np.uint8) if inside is None else inside.astype(np.uint8).copy()
    ok[0, :] = ok[-1, :] = 0; ok[:, 0] = ok[:, -1] = 0
    return cv2.erode(ok, np.ones((2 * BORDER_PX + 1, 2 * BORDER_PX + 1), np.uint8)) > 0


def drop_border(inst, inside=None):
    """Removes, in place, the instances that lie along the border of the planner's region (>= BORDER_FRAC of the mask
    within BORDER_PX of it; BORDER_FRAC_LISTED here): what pokes into the picture there is a container's rim or the robot's base, not a thing
    on the table. A white strip at the right edge scored 0.36-0.49 as 'white cloth' (gauze counts from 0.45)."""
    safe = None
    for name, v in inst.items():
        keep = []
        for d in v:
            if safe is None:
                safe = _safe_area(d['mask'].shape, inside)
            if int((d['mask'] & ~safe).sum()) < BORDER_FRAC_LISTED * d['area']:
                keep.append(d)
        inst[name] = keep


def unknown_things(generic, counted, inside=None, min_score=GENERIC_MIN):
    """generic: the instances of GENERIC_PROMPT; counted: the instances that already count as a listed kind (both
    with masks). inside: bool picture, True where the planner's region is (None: the whole picture).
    -> the generic instances that are something else, best first; each gets 'c' = (x, y) of its box centre."""
    import cv2
    h, w = generic[0]['mask'].shape if generic else (0, 0)
    safe = None
    if generic:
        ok = np.ones((h, w), np.uint8) if inside is None else inside.astype(np.uint8)
        ok[0, :] = ok[-1, :] = 0; ok[:, 0] = ok[:, -1] = 0
        safe = cv2.erode(ok, np.ones((2 * BORDER_PX + 1, 2 * BORDER_PX + 1), np.uint8)) > 0
    out = []
    for d in sorted(generic, key=lambda d: -d['score']):
        if d['score'] < min_score or int((d['mask'] & ~safe).sum()) >= BORDER_FRAC * d['area']:
            continue
        if any(_same_thing(d, c) for c in counted) or any(_same_thing(d, o) for o in out):
            continue
        d['c'] = ((d['box'][0] + d['box'][2]) / 2, (d['box'][1] + d['box'][3]) / 2)
        out.append(d)
    return out


def overlay(rgb, inst, state, threshold=None, thresholds=None, things=()):
    """The picture with the mask / box of every instance that counted (for the page and the run folder); a kind that
    did not count gets a thin grey box around its best candidate. things: [(label, instance)] found by the generic
    prompt (open list), drawn in white. -> RGB uint8."""
    import cv2
    th = thresholds if thresholds is not None else THRESHOLDS
    t0 = THRESHOLD if threshold is None else threshold
    img = np.ascontiguousarray(rgb.copy())
    colors = [(230, 60, 60), (60, 120, 240), (240, 170, 30), (160, 60, 220), (40, 190, 120), (240, 90, 180), (120, 120, 120)]
    grey = (150, 150, 150)
    for k, (name, v) in enumerate(inst.items()):
        c, on = colors[k % len(colors)], state.get(name)
        for d in ([x for x in v if x['score'] >= th.get(name, t0)] if on else v[:1]):
            if d.get('mask') is not None and on:
                img[d['mask']] = (0.55 * img[d['mask']] + 0.45 * np.array(c)).astype(np.uint8)
            x0, y0, x1, y1 = [int(x) for x in d['box']]
            cv2.rectangle(img, (x0, y0), (x1, y1), c if on else grey, 2 if on else 1)
            cv2.putText(img, f"{name} {d['score']:.2f}", (x0, max(12, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, c if on else grey, 1, cv2.LINE_AA)
    for label, d in things:
        c = (255, 255, 255)
        img[d['mask']] = (0.6 * img[d['mask']] + 0.4 * np.array((250, 220, 60))).astype(np.uint8)
        x0, y0, x1, y1 = [int(x) for x in d['box']]
        cv2.rectangle(img, (x0, y0), (x1, y1), c, 2)
        cv2.putText(img, f"{label} {d['score']:.2f}", (x0, max(12, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, f"{label} {d['score']:.2f}", (x0, max(12, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 1, cv2.LINE_AA)
    return img
