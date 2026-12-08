"""Optional intelligibility checks (word error rate).  Skipped when no ASR engine / model is installed."""
import numpy as np
import pytest

from continuum.speech import asr, from_text
from continuum.speech.fitted import synthesize_fitted
from continuum.speech.formant import synthesize

SENTENCES = ["the old man walked slowly down the road", "she wanted to buy some bread and milk", "there were many people in the room",
             "the water was cold and very clear", "the book was written a long time ago", "a small boat crossed the wide river",
             "they found the key under the stone", "this was the first time that we met", "the road led through a dark forest",
             "my brother works in a large city"]


def test_wer_function():
    assert asr.wer("a b c d", "a b c d") == 0
    assert asr.wer("a b c d", "a x c") == pytest.approx(0.5)
    assert asr.wer("a b", "a b c d e f") == 1.0                   # capped
    assert asr.normalize("Hello, World!") == "hello world"


@pytest.mark.skipif(not asr.whisper_available(), reason="faster-whisper tiny.en not installed (optional)")
@pytest.mark.parametrize("path", ["A", "B"])
def test_whisper_wer(path):
    f = (lambda s: synthesize(from_text(s))) if path == "A" else (lambda s: synthesize_fitted(s))
    w = np.mean([asr.wer(s, asr.transcribe_whisper(f(s).audio, 22050)) for s in SENTENCES])
    # measured on 20 fresh sentences: A 0.33, B 0.44 (real speech 0.08); Whisper int8 on CPU varies ~0.05 run to run.  The bar
    # is "clearly speech, most words recognised", far from the ~1.0 of structural sonification.
    assert w < 0.70, w


@pytest.mark.skipif(not asr.whisper_available(), reason="faster-whisper tiny.en not installed (optional)")
def test_sonification_is_not_speech():
    from continuum.language import sonify_text
    y, _ = sonify_text(SENTENCES[0], sample_rate=22050)
    w = asr.wer(SENTENCES[0], asr.transcribe_whisper(y, 22050))
    assert w > 0.9
