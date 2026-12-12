"""SAM 3 on the pictures of the VLM accuracy test (runs/_vlm_accuracy_20261204 of the live folder): the 130 judgement
pictures with labels (labels.py) and the 28 clutter pictures. Writes every instance above RAW_THRESHOLD, so thresholds
and prompts are compared afterwards without running the model again (score_sam3.py).

  python eval_sam3.py [--rounds rep1,brighter,darker,shifted,noisy,clutter] [--out eval_sam3]

Waits while the live agent (port 8770) is executing a command on the arm: the policy server shares the GPU.
"""
import argparse
import json
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance

import sam3_judge
from sam3_judge import Sam3Judge

HERE = Path(__file__).resolve().parent
ACC = Path.home() / 'Desktop/so101_robotic_agent/runs/_vlm_accuracy_20261204'
PROMPTS = {'knife': ['long thin metal tool', 'silver object', 'silver knife', 'silver metal tool'], 'syringe': ['syringe'],
           'glass bottle': ['bottle', 'dropper bottle', 'brown bottle'], 'gauze': ['white cloth', 'white fabric'],
           'cotton ball': ['cotton ball', 'white ball']}


def busy():
    try:
        s = json.load(urllib.request.urlopen('http://100.119.202.45:8770/api/status', timeout=3))
        return s['agent']['phase'] in ('executing', 'homing', 'connecting') or s['arm']['state'] in ('running', 'resetting', 'connecting')
    except Exception:
        return False


def change(im, how):
    """The four changed-picture rounds (the parameters of the 2026-12-04 VLM rounds were not kept; these are new)."""
    if how == 'brighter':
        return ImageEnhance.Brightness(im).enhance(1.35)
    if how == 'darker':
        return ImageEnhance.Brightness(im).enhance(0.65)
    if how == 'shifted':                      # 24 px right, 14 px down, the gap filled with the picture's grey
        out = Image.new('RGB', im.size, (128, 128, 128))
        out.paste(im, (24, 14))
        return out
    if how == 'noisy':
        a = np.asarray(im).astype(np.float32) + np.random.default_rng(0).normal(0, 12, (im.size[1], im.size[0], 3))
        return Image.fromarray(a.clip(0, 255).astype(np.uint8))
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rounds', default='rep1,clutter,brighter,darker,shifted,noisy')
    ap.add_argument('--out', default='eval_sam3')
    a = ap.parse_args()
    out = HERE / a.out
    out.mkdir(exist_ok=True)
    sam3_judge.RAW_THRESHOLD = 0.05
    j = Sam3Judge()
    print(f'loaded in {j.load_s:.1f} s', flush=True)
    files = json.load(open(ACC / 'vfiles.json'))
    clutter = json.load(open(ACC / 'vfiles_clutter.json'))
    for rnd in a.rounds.split(','):
        fs = clutter if rnd == 'clutter' else files
        res, waited = {}, 0.0
        for i, f in enumerate(fs):
            while busy():
                time.sleep(2); waited += 2
            im = change(Image.open(f).convert('RGB'), rnd)
            t = time.time()
            inst = j.detect(np.asarray(im), PROMPTS)
            res[i] = dict(file=f, s=round(time.time() - t, 3), inst=inst)
            if i % 20 == 0:
                print(rnd, i, res[i]['s'], {k: (v[0]['score'] if v else 0) for k, v in inst.items()}, flush=True)
        json.dump(res, open(out / f'{rnd}.json', 'w'))
        print(f'{rnd}: {len(res)} pictures, waited {waited:.0f} s for the arm', flush=True)


if __name__ == '__main__':
    main()
