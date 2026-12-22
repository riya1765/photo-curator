"""Where the app keeps its data: plain files, or PostgreSQL when DATABASE_URL is set.

Files are enough for one person on one computer. The database is for the server: several
people can save at the same time, and the results can be queried.

    python store.py load output      copy everything from a folder into the database
"""
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

from curator.labels import place_of

TABLES = """
CREATE TABLE IF NOT EXISTS photos (
    file text PRIMARY KEY, city text NOT NULL, event text NOT NULL, status text NOT NULL,
    source text, score real, sharpness real, vec real[]);
CREATE INDEX IF NOT EXISTS photos_city ON photos (city, event);
CREATE TABLE IF NOT EXISTS faces (
    id integer PRIMARY KEY, file text NOT NULL REFERENCES photos ON DELETE CASCADE,
    person integer NOT NULL, box real[] NOT NULL, vec real[] NOT NULL);
CREATE INDEX IF NOT EXISTS faces_file ON faces (file);
CREATE INDEX IF NOT EXISTS faces_person ON faces (person);
CREATE TABLE IF NOT EXISTS group_photos (
    file text PRIMARY KEY REFERENCES photos ON DELETE CASCADE, measures jsonb NOT NULL);
CREATE TABLE IF NOT EXISTS saved_people (
    name text PRIMARY KEY, vec real[] NOT NULL, saved_at timestamptz DEFAULT now());
CREATE TABLE IF NOT EXISTS events (
    id bigserial PRIMARY KEY, at timestamptz DEFAULT now(), visit text NOT NULL,
    did text NOT NULL, data jsonb NOT NULL);
"""


class FileStore:
    def __init__(self, out):
        self.out = Path(out)

    def rows(self):
        """[{file, status, ...}] and {file: (city, event)}"""
        with open(self.out / "results.csv", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        file = self.out / "places.json"
        places = json.loads(file.read_text(encoding="utf-8")) if file.exists() else {}
        return rows, {r["file"]: place_of(r["file"], places) for r in rows}

    def faces(self):
        with np.load(self.out / "faces.npz") as z:
            return z["vecs"], z["owner"].tolist(), z["group"], z["box"]

    def groups(self):
        """Measurements of the group photos and the CLIP vectors of those photos."""
        file = self.out / "groups.json"
        if not file.exists():
            return {}, {}
        rows = json.loads(file.read_text(encoding="utf-8"))
        return rows, self.photo_vectors(rows)

    def photo_vectors(self, files):
        key = {r["file"]: r.get("key") for r in self.rows()[0]}
        vecs = {}
        for f in files:
            saved = self.out / "cache" / f"{key[f]}.npz"
            if saved.exists():
                with np.load(saved) as z:
                    vecs[f] = z["vec"]
        return vecs

    def people(self):
        file = self.out / "people.json"
        return json.loads(file.read_text(encoding="utf-8")) if file.exists() else {}

    def save_person(self, name, vec):
        self._write({**self.people(), name: vec})

    def forget_person(self, name):
        self._write({k: v for k, v in self.people().items() if k != name})

    def _write(self, people):
        tmp = self.out / "people.tmp"
        tmp.write_text(json.dumps(people, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.out / "people.json")

    def add_event(self, event):
        with open(self.out / "feedback.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")

    def events(self):
        file = self.out / "feedback.jsonl"
        lines = file.read_text(encoding="utf-8").splitlines() if file.exists() else []
        return [json.loads(x) for x in lines]


class PostgresStore:
    def __init__(self, url):
        from psycopg.rows import dict_row
        from psycopg_pool import ConnectionPool
        self.pool = ConnectionPool(url, min_size=1, max_size=4, open=True,
                                   kwargs={"row_factory": dict_row})
        with self.pool.connection() as db:
            db.execute(TABLES)

    def all(self, query, values=()):
        with self.pool.connection() as db:
            return db.execute(query, values).fetchall()

    def run(self, query, values=()):
        with self.pool.connection() as db:
            db.execute(query, values)

    def rows(self):
        rows = self.all("SELECT file, city, event, status, source FROM photos ORDER BY file")
        return rows, {r["file"]: (r["city"], r["event"]) for r in rows}

    def faces(self):
        rows = self.all("SELECT file, person, box, vec FROM faces ORDER BY id")
        return (np.array([r["vec"] for r in rows], np.float32).reshape(len(rows), -1),
                [r["file"] for r in rows], np.array([r["person"] for r in rows]),
                np.array([r["box"] for r in rows], np.float32).reshape(-1, 4))

    def groups(self):
        rows = self.all("SELECT file, measures, vec FROM group_photos JOIN photos USING (file)")
        return ({r["file"]: r["measures"] for r in rows},
                {r["file"]: np.array(r["vec"], np.float32) for r in rows})

    def people(self):
        return {r["name"]: r["vec"] for r in self.all("SELECT name, vec FROM saved_people")}

    def save_person(self, name, vec):
        self.run("INSERT INTO saved_people (name, vec) VALUES (%s, %s) "
                 "ON CONFLICT (name) DO UPDATE SET vec = EXCLUDED.vec", (name, list(vec)))

    def forget_person(self, name):
        self.run("DELETE FROM saved_people WHERE name = %s", (name,))

    def add_event(self, event):
        from psycopg.types.json import Jsonb
        self.run("INSERT INTO events (visit, did, data) VALUES (%s, %s, %s)",
                 (event["visit"], event["did"], Jsonb(event)))

    def events(self):
        return [r["data"] for r in self.all("SELECT data FROM events ORDER BY id")]

    def load(self, files):
        """Replace the photos, faces and group measurements with those in a FileStore.
        Saved people and events are kept."""
        from psycopg.types.json import Jsonb
        rows, where = files.rows()
        photo_vecs = files.photo_vectors([r["file"] for r in rows])
        vecs, owner, person, box = files.faces()
        groups = files.groups()[0]

        def number(r, name):
            return float(r[name]) if r.get(name) else None

        def floats(v):
            return None if v is None else [float(x) for x in v]

        with self.pool.connection() as db, db.cursor() as cur:   # all or nothing
            cur.execute("DELETE FROM photos")
            cur.executemany(
                "INSERT INTO photos VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
                [(r["file"], *where[r["file"]], r["status"], r.get("source"), number(r, "score"),
                  number(r, "sharpness"), floats(photo_vecs.get(r["file"]))) for r in rows])
            cur.executemany(
                "INSERT INTO faces VALUES (%s, %s, %s, %s, %s)",
                [(i, f, int(person[i]), floats(box[i]), floats(vecs[i]))
                 for i, f in enumerate(owner)])
            cur.executemany("INSERT INTO group_photos VALUES (%s, %s)",
                            [(f, Jsonb(m)) for f, m in groups.items()])
        for name, vec in files.people().items():
            self.save_person(name, vec)
        return len(rows), len(owner), len(groups)


def open_store(out):
    url = os.getenv("DATABASE_URL")
    return PostgresStore(url) if url else FileStore(out)


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "load" or not os.getenv("DATABASE_URL"):
        raise SystemExit(__doc__ + "\nSet DATABASE_URL first.")
    print("Loaded %d photos, %d faces and %d group photos"
          % PostgresStore(os.environ["DATABASE_URL"]).load(FileStore(sys.argv[2])))
