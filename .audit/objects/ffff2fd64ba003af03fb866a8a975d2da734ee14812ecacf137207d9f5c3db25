"""Speech-rendering layer: structured phoneme+timing in, intelligible speech out.
Path A: continuum.speech.formant (deterministic Klatt cascade/parallel synthesizer).
Path B: continuum.speech.fitted  (data-fitted spectral mapping + LPC-cepstral vocoder)."""
from .schema import SCHEMA_VERSION, PhonemeEvent, SchemaError, Utterance  # noqa: F401
from .intake import from_dual, from_text  # noqa: F401
from .duration import assign_durations  # noqa: F401
