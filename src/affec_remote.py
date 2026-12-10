"""
Read AFFEC one participant at a time straight from the Zenodo zip archives, using HTTP range
requests (pip package `remotezip`), so the 19 GB archives never have to sit on disk at once.

  core.zip (5.6 MB)      -> downloaded whole once (events, behavioural labels, participants.tsv)
  eeg.zip  (10.3 GB)     -> per participant: only that participant's EDF + sidecar files
  videostream.zip (8.9 GB) -> per participant: only that participant's face-stream files

Members are placed into a local BIDS root exactly as the full unzip would place them:
whatever leading folder the archive uses (e.g. 'eeg/' or 'core/'), the path from the
'sub-xxx' component onward is kept. Root-level files (participants.tsv, ...) go to the root.
"""
from __future__ import annotations

import json
import shutil
import time
import urllib.request
import zipfile
from pathlib import Path

RECORD = "14794876"
API = f"https://zenodo.org/api/records/{RECORD}"


def _record(api: str = API) -> dict:
    rec = json.load(urllib.request.urlopen(api))
    latest = rec.get("links", {}).get("latest")
    if latest and latest != rec.get("links", {}).get("self"):
        try:
            rec = json.load(urllib.request.urlopen(latest))
        except Exception:
            pass
    return rec


def _dest(name: str, root: Path) -> Path | None:
    parts = [p for p in name.split("/") if p]
    if not parts or name.endswith("/"):
        return None
    for i, p in enumerate(parts):
        if p.startswith("sub-"):
            return root.joinpath(*parts[i:])
    # root-level file: drop a leading modality folder such as 'core/'
    if len(parts) > 1 and parts[0] in {"core", "eeg", "videostream", "gaze", "gsr", "pupil", "cursor"}:
        parts = parts[1:]
    return root.joinpath(*parts)


def _subject_of(name: str) -> str | None:
    for p in name.split("/"):
        if p.startswith("sub-"):
            return p
    return None


class RemoteAFFEC:
    def __init__(self, root: Path, files=("eeg.zip", "videostream.zip"), api: str = API, urls: dict | None = None,
                 retries: int = 5):
        from remotezip import RemoteZip

        self.root, self.retries = Path(root), retries
        self.root.mkdir(parents=True, exist_ok=True)
        if urls is None:
            rec = _record(api)
            urls = {f["key"]: f["links"]["self"] for f in rec["files"]}
        self.urls = urls
        self._RemoteZip = RemoteZip
        # core.zip: small, fetch whole once
        core = self.root / ".core.done"
        if not core.exists():
            tmp = self.root / "core.zip"
            urllib.request.urlretrieve(self.urls["core.zip"], tmp)
            with zipfile.ZipFile(tmp) as z:
                for m in z.namelist():
                    d = _dest(m, self.root)
                    if d is None:
                        continue
                    d.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(m) as src, open(d, "wb") as dst:
                        shutil.copyfileobj(src, dst)
            tmp.unlink()
            core.touch()
        # member index per big archive (reads only the zip's central directory)
        self.index: dict[str, dict[str, list[str]]] = {}
        for f in files:
            if f not in self.urls:
                print(f"remote: {f} not in this Zenodo version, skipped")
                continue
            names = self._with_retry(lambda: self._RemoteZip(self.urls[f]).namelist())
            by_sub: dict[str, list[str]] = {}
            for n in names:
                s = _subject_of(n)
                if s and not n.endswith("/"):
                    by_sub.setdefault(s, []).append(n)
            self.index[f] = by_sub
            print(f"remote: {f}: {len(names)} members, {len(by_sub)} participants")
        # all small JSON sidecars up front: the face-header repair borrows correct 'Columns'
        # lists from other participants, so they must all be on disk before the first one runs
        side = self.root / ".sidecars.done"
        if not side.exists() and "videostream.zip" in self.index:
            js = [m for ms in self.index["videostream.zip"].values() for m in ms if m.endswith(".json")]

            def pull_json():
                with self._RemoteZip(self.urls["videostream.zip"]) as z:
                    for m in js:
                        d = _dest(m, self.root)
                        d.parent.mkdir(parents=True, exist_ok=True)
                        d.write_bytes(z.read(m))

            self._with_retry(pull_json)
            side.touch()
            print(f"remote: {len(js)} face-stream sidecars fetched")

    def _with_retry(self, fn):
        for k in range(self.retries):
            try:
                return fn()
            except Exception as e:  # network hiccup: back off and retry
                if k == self.retries - 1:
                    raise
                wait = 5 * 2 ** k
                print(f"remote: {type(e).__name__}: {e} - retry in {wait}s")
                time.sleep(wait)

    def subjects(self) -> list[str]:
        subs = set()
        for by_sub in self.index.values():
            subs |= set(by_sub)
        subs |= {p.name for p in self.root.glob("sub-*") if p.is_dir()}
        return sorted(subs)

    def fetch(self, sub: str) -> int:
        """Bring one participant's EEG + face files to the local root. Returns bytes written."""
        total = 0
        for f, by_sub in self.index.items():
            members = by_sub.get(sub, [])
            if not members:
                continue

            def pull():
                n = 0
                with self._RemoteZip(self.urls[f]) as z:
                    for m in members:
                        d = _dest(m, self.root)
                        d.parent.mkdir(parents=True, exist_ok=True)
                        with z.open(m) as src, open(d, "wb") as dst:
                            shutil.copyfileobj(src, dst, 1 << 20)
                        n += d.stat().st_size
                return n

            total += self._with_retry(pull)
        return total

    def clear(self, sub: str) -> None:
        """Delete the big per-participant files again (keeps core files: events, beh, sidecars)."""
        for p in (self.root / sub).rglob("*"):
            if p.is_file() and (p.suffix == ".edf" or p.name.endswith("_physio.tsv.gz")):
                p.unlink()
