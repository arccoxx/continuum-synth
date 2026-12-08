import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
pytest.importorskip("scipy")

from continuum.speech.fitted import dataset  # noqa: E402

requires_ljspeech = pytest.mark.skipif(not dataset.available(),
                                       reason="LJSpeech subset not present (see tools/fetch_ljspeech_subset.py)")


@pytest.fixture(scope="session")
def fit_report():
    return json.loads((ROOT / "docs" / "speech_fit_report.json").read_text())


@pytest.fixture(scope="session")
def model():
    from continuum.speech.fitted import FittedModel
    return FittedModel.load()


@pytest.fixture(scope="session")
def demo_result():
    from continuum.speech import from_text
    from continuum.speech.formant import synthesize
    return synthesize(from_text("time is a river of sound and letters are particles of light"))
