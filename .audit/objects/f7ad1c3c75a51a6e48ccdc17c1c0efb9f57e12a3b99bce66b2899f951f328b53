import gzip

import numpy as np

from continuum.language import Embeddings, hashed_embedding, load_numberbatch
from continuum.language.embeddings import MINI_PATH, read_numberbatch


def test_mini_sample_loads_real_vectors():
    assert MINI_PATH.exists() and MINI_PATH.stat().st_size < 1_000_000
    e = load_numberbatch()
    assert e.source == "numberbatch-mini" and e.dim == 300 and len(e) >= 100
    assert e.similarity("music", "song") > e.similarity("music", "fish")
    assert e.lookup("music")[1] == "numberbatch-mini"
    assert e.lookup("qwzzyx")[1] == "hash-fallback"
    assert e.most_similar("sun", 3)


def test_reader_formats_and_filters(tmp_path):
    p = tmp_path / "nb.txt.gz"
    with gzip.open(p, "wt") as f:
        f.write("4 3\n/c/en/cat 1 0 0\n/c/fr/chat 0 1 0\n/c/en/dog 0.9 0.1 0\n/c/en/car 0 0 1\n")
    e = read_numberbatch(p)
    assert set(e.vectors) == {"cat", "dog", "car"} and e.dim == 3
    assert set(read_numberbatch(p, vocab=["dog"]).vectors) == {"dog"}
    assert len(read_numberbatch(p, limit=2)) == 2
    assert load_numberbatch(path=str(p)).source.startswith("numberbatch:")


def test_hash_fallback_deterministic():
    a, b = hashed_embedding("x"), hashed_embedding("x")
    assert np.array_equal(a, b) and abs(np.linalg.norm(a) - 1) < 1e-9
    assert Embeddings({}, 300, "hash-fallback").get("anything").shape == (300,)
