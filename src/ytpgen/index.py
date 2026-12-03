"""SQLite index over sources, scenes, words, and phones.

Single canonical schema. All pipeline modules receive the raw
sqlite3 connection from Index.conn() and may also defensively
CREATE TABLE IF NOT EXISTS — the schema here is authoritative.
"""

from __future__ import annotations

import logging
import random
import re
import sqlite3
from pathlib import Path

logger = logging.getLogger(__name__)


def _norm(s: str) -> str:
    """lowercase words only, no punctuation or apostrophes (the ASR writes "youre")"""
    return " ".join(re.sub(r"[^a-z0-9 ]+", " ", s.lower().replace("'", "")).split())

SCHEMA = """
CREATE TABLE IF NOT EXISTS sources (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id TEXT UNIQUE NOT NULL,
    url TEXT DEFAULT '',
    title TEXT DEFAULT '',
    local_path TEXT NOT NULL,
    duration_s REAL DEFAULT 0.0,
    added_at TEXT DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS scenes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id INTEGER NOT NULL REFERENCES sources(id),
    start_s REAL NOT NULL,
    end_s REAL NOT NULL,
    label TEXT DEFAULT 'shot',
    score REAL DEFAULT 0.0
);
CREATE INDEX IF NOT EXISTS idx_scenes_source ON scenes(source_id);
CREATE TABLE IF NOT EXISTS words (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id INTEGER NOT NULL REFERENCES sources(id),
    word TEXT NOT NULL,
    word_lower TEXT NOT NULL,
    start_s REAL NOT NULL,
    end_s REAL NOT NULL,
    phonemes TEXT DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_words_lower ON words(word_lower);
CREATE INDEX IF NOT EXISTS idx_words_phonemes ON words(phonemes);
CREATE TABLE IF NOT EXISTS words_phones (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id INTEGER NOT NULL REFERENCES sources(id),
    word_rowid INTEGER NOT NULL REFERENCES words(id),
    ipa TEXT NOT NULL,
    arpabet TEXT DEFAULT '',
    start_s REAL DEFAULT 0.0,
    end_s REAL DEFAULT 0.0
);
CREATE INDEX IF NOT EXISTS idx_phones_arpabet ON words_phones(arpabet);
CREATE INDEX IF NOT EXISTS idx_phones_source ON words_phones(source_id);
CREATE INDEX IF NOT EXISTS idx_words_source_start ON words(source_id, start_s);
CREATE TABLE IF NOT EXISTS scene_tags (
    scene_id INTEGER PRIMARY KEY REFERENCES scenes(id),
    tags TEXT NOT NULL  -- JSON from analyze/tag.py: people, speaking, setting, shot
);
CREATE TABLE IF NOT EXISTS word_prefs (
    word_lower TEXT PRIMARY KEY,
    pref_source_id INTEGER NOT NULL REFERENCES sources(id),
    pref_word_id INTEGER REFERENCES words(id),
    note TEXT DEFAULT '',
    updated_at TEXT DEFAULT (datetime('now'))
);
"""


class Index:
    """Thin data-access layer over the ytpgen library database."""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self._db_path), check_same_thread=False, timeout=120)  # analyze, tag and the web UI share one db
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(SCHEMA)
        self._conn.commit()

    @property
    def conn(self) -> sqlite3.Connection:
        return self._conn

    # ------------------------------------------------------------------
    # Sources
    # ------------------------------------------------------------------

    def add_source(
        self,
        video_id: str,
        url: str,
        title: str,
        local_path: str,
        duration_s: float = 0.0,
    ) -> int:
        """Insert (or update) a source row and return its id."""
        cur = self._conn.execute(
            "INSERT OR IGNORE INTO sources (video_id, url, title, local_path, duration_s)"
            " VALUES (?, ?, ?, ?, ?)",
            (video_id, url, title, local_path, duration_s),
        )
        self._conn.commit()
        if cur.lastrowid and cur.lastrowid > 0:
            return int(cur.lastrowid)
        row = self._conn.execute(
            "SELECT id FROM sources WHERE video_id = ?", (video_id,)
        ).fetchone()
        if row is None:
            raise RuntimeError(f"source insert failed for {video_id!r}")
        return int(row["id"])

    def has_source(self, video_id: str) -> bool:
        return (
            self._conn.execute(
                "SELECT 1 FROM sources WHERE video_id = ?", (video_id,)
            ).fetchone()
            is not None
        )

    def get_source(self, source_id: int) -> sqlite3.Row | None:
        return self._conn.execute(
            "SELECT * FROM sources WHERE id = ?", (source_id,)
        ).fetchone()

    def all_sources(self) -> list[sqlite3.Row]:
        return self._conn.execute(
            "SELECT * FROM sources ORDER BY added_at DESC"
        ).fetchall()

    def update_source_path(self, video_id: str, local_path: str) -> None:
        self._conn.execute(
            "UPDATE sources SET local_path = ? WHERE video_id = ?",
            (local_path, video_id),
        )
        self._conn.commit()

    def analyze_source_ids(self) -> set[int]:
        """Ids of sources already segmented. Scenes alone count: silent films legitimately have no words (or had junk
        Whisper words deleted), and re-analyzing them renumbers their scenes, breaking every scene id that refers to them.
        A transcription that crashed after the scenes commit needs an explicit `ytp analyze <video_id>`."""
        return {r[0] for r in self._conn.execute("SELECT DISTINCT source_id FROM scenes")}

    # ------------------------------------------------------------------
    # Words / phones
    # ------------------------------------------------------------------

    def add_word(
        self,
        source_id: int,
        word: str,
        start_s: float,
        end_s: float,
        phonemes: str = "",
    ) -> int:
        cur = self._conn.execute(
            "INSERT INTO words (source_id, word, word_lower, start_s, end_s, phonemes)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (source_id, word, word.lower(), start_s, end_s, phonemes),
        )
        return int(cur.lastrowid)

    def add_phone(
        self,
        source_id: int,
        word_rowid: int,
        ipa: str,
        arpabet: str,
        start_s: float,
        end_s: float,
    ) -> None:
        self._conn.execute(
            "INSERT INTO words_phones (source_id, word_rowid, ipa, arpabet, start_s, end_s)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (source_id, word_rowid, ipa, arpabet, start_s, end_s),
        )

    def commit(self) -> None:
        self._conn.commit()

    def find_word(
        self, word: str, limit: int = 20, source_ids: set[int] | None = None
    ) -> list[dict]:
        """All indexed occurrences of *word* (case-insensitive).

        source_ids filters to those sources (None = all). Rows from
        sources with a word_pref rank first.
        """
        sql = (
            "SELECT w.id, w.source_id, s.local_path, w.word, w.start_s, w.end_s, w.phonemes,"
            " EXISTS(SELECT 1 FROM word_prefs p WHERE p.word_lower = w.word_lower"
            "        AND p.pref_source_id = w.source_id) AS pref,"
            " (SELECT MAX(w2.end_s) FROM words w2"
            "   WHERE w2.source_id = w.source_id AND w2.end_s <= w.start_s) AS prev_end_s,"
            " (SELECT MIN(w2.start_s) FROM words w2"
            "   WHERE w2.source_id = w.source_id AND w2.start_s >= w.end_s) AS next_start_s"
            " FROM words w JOIN sources s ON w.source_id = s.id"
            " WHERE w.word_lower = ?"
        )
        params: list = [word.lower().strip(".,!?;:\"'")]
        if source_ids:
            marks = ",".join("?" * len(source_ids))
            sql += f" AND w.source_id IN ({marks})"
            params.extend(int(i) for i in source_ids)
        rows = self._conn.execute(sql, params).fetchall()
        pref_rows = []
        rest = []
        for r in rows:
            (pref_rows if r["pref"] else rest).append(dict(r))
        random.shuffle(pref_rows)
        random.shuffle(rest)
        return (pref_rows + rest)[:limit]

    def set_word_pref(
        self, word: str, source_id: int, word_id: int | None = None, note: str = ""
    ) -> None:
        """Pin *word* to prefer clips from *source_id*."""
        self._conn.execute(
            "INSERT INTO word_prefs (word_lower, pref_source_id, pref_word_id, note, updated_at)"
            " VALUES (?, ?, ?, ?, datetime('now'))"
            " ON CONFLICT(word_lower) DO UPDATE SET"
            " pref_source_id=excluded.pref_source_id,"
            " pref_word_id=excluded.pref_word_id, note=excluded.note,"
            " updated_at=datetime('now')",
            (word.lower().strip(".,!?;:\"'"), int(source_id), word_id, note),
        )
        self._conn.commit()

    def clear_word_pref(self, word: str) -> None:
        self._conn.execute(
            "DELETE FROM word_prefs WHERE word_lower = ?",
            (word.lower().strip(".,!?;:\"'"),),
        )
        self._conn.commit()

    def word_prefs(self) -> dict[str, dict]:
        """All prefs: word_lower -> {source_id, word_id}."""
        return {
            r["word_lower"]: {
                "source_id": r["pref_source_id"],
                "word_id": r["pref_word_id"],
            }
            for r in self._conn.execute(
                "SELECT word_lower, pref_source_id, pref_word_id FROM word_prefs"
            ).fetchall()
        }

    def find_phones(
        self, arpabet_seq: str, limit: int = 20, source_ids: set[int] | None = None
    ) -> list[dict]:
        """Rows whose ARPABET sequence contains the given space-separated phones.

        Each row carries its parent word's full span (word_start_s/word_end_s)
        and full phone string (word_phonemes) so callers can extend or pad
        within word boundaries. source_ids filters to those sources.
        """
        sql = (
            "SELECT wp.source_id, s.local_path, wp.ipa, wp.arpabet,"
            " wp.start_s, wp.end_s, w.word, w.start_s AS word_start_s,"
            " w.end_s AS word_end_s, w.phonemes AS word_phonemes,"
            " (SELECT MAX(w2.end_s) FROM words w2"
            "   WHERE w2.source_id = wp.source_id AND w2.end_s <= w.start_s) AS prev_end_s,"
            " (SELECT MIN(w2.start_s) FROM words w2"
            "   WHERE w2.source_id = wp.source_id AND w2.start_s >= w.end_s) AS next_start_s"
            " FROM words_phones wp"
            " JOIN words w ON wp.word_rowid = w.id"
            " JOIN sources s ON wp.source_id = s.id"
            " WHERE wp.arpabet LIKE ?"
        )
        params: list = [f"%{arpabet_seq}%"]
        if source_ids:
            marks = ",".join("?" * len(source_ids))
            sql += f" AND wp.source_id IN ({marks})"
            params.extend(int(i) for i in source_ids)
        rows = self._conn.execute(sql, params).fetchall()
        out = [dict(r) for r in rows]
        random.shuffle(out)
        return out[:limit]

    def all_words(self) -> list[str]:
        rows = self._conn.execute(
            "SELECT DISTINCT word_lower FROM words ORDER BY word_lower"
        ).fetchall()
        return [r["word_lower"] for r in rows]

    # ------------------------------------------------------------------
    # Scenes
    # ------------------------------------------------------------------

    def add_scene(
        self, source_id: int, start_s: float, end_s: float, label: str, score: float
    ) -> None:
        self._conn.execute(
            "INSERT INTO scenes (source_id, start_s, end_s, label, score)"
            " VALUES (?, ?, ?, ?, ?)",
            (source_id, start_s, end_s, label, score),
        )

    def scenes_for(self, source_id: int) -> list[dict]:
        rows = self._conn.execute(
            "SELECT start_s, end_s, label, score FROM scenes"
            " WHERE source_id = ? ORDER BY start_s",
            (source_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def stats(self) -> dict:
        c = self._conn.execute
        return {
            "total_sources": c("SELECT COUNT(*) FROM sources").fetchone()[0],
            "total_scenes": c("SELECT COUNT(*) FROM scenes").fetchone()[0],
            "total_words": c("SELECT COUNT(*) FROM words").fetchone()[0],
            "unique_words": c(
                "SELECT COUNT(DISTINCT word_lower) FROM words"
            ).fetchone()[0],
            "total_phones": c("SELECT COUNT(*) FROM words_phones").fetchone()[0],
        }

    # ------------------------------------------------------------------
    # Fuzzy speech search ("who said something like X, and where")
    # ------------------------------------------------------------------

    SPEECH_WIN, SPEECH_STRIDE = 40, 20  # words per indexed window; any span up to 20 words sits whole in one

    def speech_index(self) -> None:
        """(Re)build the trigram index of speech windows when the words table has changed. Windows are indexed with
        the spaces removed, so ASR word-boundary errors ("video drone" for "videodrome") still share trigrams."""
        c = self._conn
        c.execute("CREATE VIRTUAL TABLE IF NOT EXISTS speech_fts USING fts5("
                  "text, source_id UNINDEXED, t0 UNINDEXED, t1 UNINDEXED, tokenize='trigram')")
        c.execute("CREATE TABLE IF NOT EXISTS speech_meta (k TEXT PRIMARY KEY, v TEXT)")
        stamp = "%d:%d" % tuple(c.execute("SELECT COUNT(*), COALESCE(MAX(id), 0) FROM words").fetchone())
        row = c.execute("SELECT v FROM speech_meta WHERE k = 'stamp'").fetchone()
        if row and row[0] == stamp:
            return
        c.execute("DELETE FROM speech_fts")
        for (sid,) in c.execute("SELECT DISTINCT source_id FROM words").fetchall():
            ws = c.execute("SELECT word_lower, start_s, end_s FROM words WHERE source_id = ? ORDER BY start_s",
                           (sid,)).fetchall()
            rows = []
            for i in range(0, max(len(ws) - self.SPEECH_STRIDE, 1), self.SPEECH_STRIDE):
                win = ws[i:i + self.SPEECH_WIN]
                rows.append(("".join(_norm(w[0]).replace(" ", "") for w in win), sid, win[0][1], win[-1][2]))
            c.executemany("INSERT INTO speech_fts (text, source_id, t0, t1) VALUES (?, ?, ?, ?)", rows)
        c.execute("INSERT OR REPLACE INTO speech_meta (k, v) VALUES ('stamp', ?)", (stamp,))
        c.commit()

    def find_speech(self, query: str, limit: int = 10, sources: list[int] | None = None,
                    candidates: int = 300) -> list[dict]:
        """Spans of real speech that sound like *query*, best first: {source_id, title, start_s, end_s, text, score}.
        Two stages (the shape of VideoSeek's subtitle search): trigram recall over the indexed windows, then each
        candidate's words are slid against the query and scored by character similarity, spaces ignored, so every
        hit comes with exact word times."""
        from difflib import SequenceMatcher
        q = _norm(query).replace(" ", "")
        k = len(_norm(query).split())
        grams = sorted({q[i:i + 3] for i in range(len(q) - 2)})
        if not grams:
            return []
        self.speech_index()
        where = " AND source_id IN (%s)" % ",".join("?" * len(sources)) if sources else ""
        cands = self._conn.execute(
            "SELECT source_id, t0, t1 FROM speech_fts WHERE speech_fts MATCH ?" + where
            + " ORDER BY bm25(speech_fts) LIMIT ?",
            [" OR ".join('"%s"' % g for g in grams), *(sources or []), candidates]).fetchall()
        best: dict[tuple[int, float], dict] = {}
        for sid, t0, t1 in cands:
            ws = self._conn.execute("SELECT word, start_s, end_s FROM words WHERE source_id = ? AND start_s BETWEEN ? AND ?"
                                    " ORDER BY start_s", (sid, t0, t1)).fetchall()
            flat = [_norm(w[0]).replace(" ", "") for w in ws]
            for i in range(len(ws)):
                for n in range(max(1, k - 2), k + 3):
                    if i + n > len(ws):
                        break
                    sm = SequenceMatcher(None, q, "".join(flat[i:i + n]), autojunk=False)
                    if sm.real_quick_ratio() < 0.5 or sm.quick_ratio() < 0.5:
                        continue
                    r = sm.ratio()
                    key = (sid, ws[i][1])
                    if r > best.get(key, {}).get("score", 0):
                        best[key] = {"source_id": sid, "start_s": ws[i][1], "end_s": ws[i + n - 1][2],
                                     "text": " ".join(w[0] for w in ws[i:i + n]), "score": round(r, 3)}
        hits: list[dict] = []
        taken: list[tuple[int, float, float]] = []
        for h in sorted(best.values(), key=lambda h: -h["score"]):  # one hit per stretch of speech
            if any(h["source_id"] == s and h["start_s"] < e and a < h["end_s"] for s, a, e in taken):
                continue
            taken.append((h["source_id"], h["start_s"], h["end_s"]))
            row = self.get_source(h["source_id"])
            hits.append({**h, "title": row["title"] if row else ""})
            if len(hits) == limit:
                break
        return hits

    def close(self) -> None:
        self._conn.close()