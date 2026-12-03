from ytpgen.index import Index


def test_silent_source_counts_as_analyzed(tmp_path):
    """A source with scenes but no words (a silent film) must not be re-analyzed by `analyze --all`: that renumbers
    its scenes and breaks every scene id that refers to them."""
    idx = Index(tmp_path / "lib.db")
    silent = idx.add_source("golem", "", "The Golem", "/x.mp4")
    idx.add_source("fresh", "", "Not yet analyzed", "/y.mp4")
    idx.add_scene(silent, 0.0, 4.0, "scene", 1.0)
    assert idx.analyze_source_ids() == {silent}


def test_find_speech_fuzzy(tmp_path):
    """Fuzzy speech search: an exact phrase scores 1.0 with its word times; a query spelled the way it should be
    ("videodrome") still finds the ASR's word-boundary error ("video drone"); the index rebuilds when words change."""
    idx = Index(tmp_path / "lib.db")
    a = idx.add_source("tv", "", "The professor", "/a.mp4")
    b = idx.add_source("other", "", "Something else", "/b.mp4")
    said = "the battle for the mind will be fought in the video arena the video drone".split()
    for i, w in enumerate(said):
        idx.add_word(a, w, 10.0 + i, 10.5 + i)
    for i, w in enumerate("a quiet day at the beach with the dog".split()):
        idx.add_word(b, w, i, i + 0.5)
    idx.commit()
    top = idx.find_speech("fought in the video arena")[0]
    assert (top["source_id"], top["score"], top["start_s"], top["end_s"]) == (a, 1.0, 17.0, 21.5)  # words 7..11
    fuzzy = idx.find_speech("Videodrome!")[0]
    assert fuzzy["text"] == "video drone" and fuzzy["score"] >= 0.85 and fuzzy["start_s"] == 23.0
    assert all(h["source_id"] == a for h in idx.find_speech("the dog", sources=[a]))  # --source filter
    idx.add_word(b, "videodrome", 20.0, 20.5)
    idx.commit()
    assert idx.find_speech("videodrome")[0]["source_id"] == b  # new words are indexed on the next search
