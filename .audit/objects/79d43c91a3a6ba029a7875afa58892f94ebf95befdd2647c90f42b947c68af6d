#!/usr/bin/env python3
"""Align LJSpeech subset clips and cache training frames: python tools/build_speech_frames.py [N_TRAIN N_HELD]"""
import hashlib, json, multiprocessing as mp, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from continuum.speech.fitted import dataset
from continuum.speech.fitted.extract import extract, stack

OUT = Path("/workspace/speech-data/cache")


def work(args):
    cid, text, path = args
    c = dataset.load_clip(cid, text, path)
    if c is None or not 1.5 <= len(c.audio) / c.sr <= 9.0:
        return None
    try:
        d = extract(c.text, c.audio)
    except Exception as e:  # noqa
        return None
    return cid, d


def main(n_train=700, n_held=100):
    OUT.mkdir(parents=True, exist_ok=True)
    allc = dataset.list_clips()
    held = [c for c in allc if dataset.is_heldout(c[0])][:n_held + 20]
    train = [c for c in allc if not dataset.is_heldout(c[0])][:n_train + 40]
    t = time.time()
    with mp.Pool(6) as pool:
        for name, lst, n in (("train", train, n_train), ("held", held, n_held)):
            res = [r for r in pool.imap(work, lst, chunksize=4) if r][:n]
            ids = [r[0] for r in res]
            S = stack([r[1] for r in res])
            np.savez_compressed(OUT / f"{name}.npz", **S)
            (OUT / f"{name}_ids.json").write_text(json.dumps(ids))
            print(name, len(ids), "clips", len(S["ph"]), "frames", round(time.time() - t), "s", flush=True)


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:3]))
