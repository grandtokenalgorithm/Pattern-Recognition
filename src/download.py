"""Dataset acquisition for RDD2022 (CRDDC2022).

Why this module exists
----------------------
The dataset is published as a *single* 13.2 GB archive on Figshare.  The
per-country archives linked from the official GitHub README are dead (they
return HTTP 403 from the retired S3 bucket), so the only working route is the
Figshare archive itself.  Downloading 13 GB just to keep two or three countries
is wasteful on Colab (slow, and the disk is ephemeral), so this module reads the
archive's *central directory* over HTTP range requests and extracts only the
country folders we need: a 245 MB country costs a 245 MB download instead of
13.2 GB.

Two facts make the range approach work:
  * Figshare answers the download endpoint with a signed redirect that is valid
    for only ~10 seconds, so the redirect is re-resolved for every range
    request instead of caching one signed URL.
  * The archive is a plain ZIP64 file, so Python's stdlib ``zipfile`` can parse
    it as soon as we hand it a seekable file object.

Public API
----------
``resolve_archive_url()``   -> direct download URL of the RDD2022 archive
``list_archive_members()``  -> (name, size) for every entry in the archive
``country_summary()``       -> uncompressed bytes per country
``extract_countries()``     -> extract the train split of selected countries
``ensure_raw_data()``       -> idempotent "download if missing" entry point
"""

from __future__ import annotations

import io
import json
import os
import sys
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

FIGSHARE_ARTICLE_ID = 21431547
ARCHIVE_NAME = "RDD2022_released_through_CRDDC2022.zip"
ARCHIVE_SIZE_BYTES = 13_264_172_619
FIGSHARE_API = "https://api.figshare.com/v2/articles/{article_id}"
USER_AGENT = "Mozilla/5.0 (compatible; RDD2022-fetch/1.0)"

#: Country folders present inside the archive.
AVAILABLE_COUNTRIES = ["Japan", "India", "Czech", "Norway", "United_States", "China"]


_ARCHIVE_URL_CACHE: Dict[str, str] = {}


def _current_url() -> str:
    """Cached archive URL, resolved once per process."""
    if "url" not in _ARCHIVE_URL_CACHE:
        _ARCHIVE_URL_CACHE["url"] = resolve_archive_url()
    return _ARCHIVE_URL_CACHE["url"]


def _http_get(url: str, byte_range: Optional[Tuple[int, int]] = None,
              timeout: int = 60, retries: int = 4) -> bytes:
    """GET ``url`` following redirects; ``byte_range`` is an inclusive pair."""
    headers = {"User-Agent": USER_AGENT, "Accept": "*/*"}
    if byte_range is not None:
        headers["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
    last_error: Optional[Exception] = None
    for attempt in range(retries):
        try:
            with urlopen(Request(url, headers=headers), timeout=timeout) as resp:
                return resp.read()
        except (HTTPError, URLError, TimeoutError, ConnectionError) as exc:
            last_error = exc
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"GET failed after {retries} attempts: {url}") from last_error


def resolve_archive_url() -> str:
    """Return the direct download URL of the RDD2022 archive.

    The file id is looked up live through the Figshare API so the link keeps
    working if the article is versioned; the documented id is only a fallback.
    """
    fallback_id = 38030910
    try:
        payload = json.loads(_http_get(FIGSHARE_API.format(article_id=FIGSHARE_ARTICLE_ID)).decode())
        for entry in payload.get("files", []):
            if entry.get("name") == ARCHIVE_NAME:
                return entry.get("download_url") or f"https://ndownloader.figshare.com/files/{entry['id']}"
    except Exception as exc:  # network hiccup -> fall back to the documented id
        print(f"[download] Figshare API lookup failed ({exc}); using documented file id.")
    return f"https://ndownloader.figshare.com/files/{fallback_id}"


class HttpRangeFile(io.RawIOBase):
    """Read-only, seekable file object backed by HTTP range requests.

    ``zipfile`` only needs ``seek``/``read``/``tell``, which is enough to parse a
    remote archive without downloading it.
    """

    def __init__(self, url: str, size: int, block_size: int = 8 << 20):
        super().__init__()
        self.url = url
        self.size = size
        self.block_size = block_size
        self.pos = 0
        self._requests = 0
        self._bytes = 0
        self._buf = b""
        self._buf_start = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        if whence == os.SEEK_SET:
            self.pos = offset
        elif whence == os.SEEK_CUR:
            self.pos += offset
        elif whence == os.SEEK_END:
            self.pos = self.size + offset
        else:
            raise ValueError(f"invalid whence: {whence}")
        self.pos = max(0, min(self.pos, self.size))
        return self.pos

    def _fill(self, n: int) -> None:
        """Fetch a block of at least ``n`` bytes starting at the current position.

        Read-ahead is what keeps extraction fast: one range request serves
        dozens of small archive members instead of one TLS handshake per JPEG.
        """
        span = max(self.block_size, n)
        start = self.pos
        end = min(self.size, start + span) - 1
        if end < start:
            self._buf, self._buf_start = b"", start
            return
        self._buf = _http_get(self.url, (start, end))
        self._buf_start = start
        self._requests += 1
        self._bytes += len(self._buf)

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        offset = self.pos - self._buf_start
        if offset < 0 or offset >= len(self._buf):
            self._fill(n)
            offset = self.pos - self._buf_start
        chunk = self._buf[offset: offset + n]
        if len(chunk) < n:  # need a bigger buffer to satisfy this read
            self._fill(n)
            offset = self.pos - self._buf_start
            chunk = self._buf[offset: offset + n]
        self.pos += len(chunk)
        return chunk

    def readinto(self, b) -> int:
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)

    def stats(self) -> Dict[str, int]:
        """Bytes actually transferred and number of HTTP requests issued."""
        return {"requests": self._requests, "bytes": self._bytes}


def _open_archive() -> Tuple[zipfile.ZipFile, HttpRangeFile]:
    remote = HttpRangeFile(_current_url(), ARCHIVE_SIZE_BYTES)
    return zipfile.ZipFile(remote), remote


def list_archive_members() -> List[Tuple[str, int]]:
    """Return ``(name, uncompressed_size)`` for every entry in the archive."""
    zf, _ = _open_archive()
    return [(info.filename, info.file_size) for info in zf.infolist()]


def country_summary() -> Dict[str, int]:
    """Uncompressed bytes of each nested per-country archive."""
    sizes: Dict[str, int] = {}
    for name, size in list_archive_members():
        parts = name.split("/")
        if len(parts) == 2 and parts[0] == "RDD2022" and parts[1].endswith(".zip"):
            sizes[parts[1][: -len(".zip")]] = size
    return {c: sizes[c] for c in sorted(sizes)}


def _country_archive_member(country: str) -> str:
    """Name of the nested per-country archive inside the outer Figshare zip."""
    return f"RDD2022/{country}.zip"


def _member_data_offset(zf: zipfile.ZipFile, info: zipfile.ZipInfo) -> int:
    """Absolute byte offset of a member's stored payload in the remote archive.

    Opening the member positions the underlying file object just after its local
    header, which is exactly where the stored bytes begin.
    """
    handle = zf.open(info)
    try:
        return handle._fileobj.tell()  # type: ignore[attr-defined]
    finally:
        handle.close()


def fetch_country_archives(countries: Sequence[str], cache_dir: Path,
                           time_budget_s: Optional[float] = None,
                           slice_bytes: int = 48 << 20,
                           verbose: bool = True) -> Dict[str, Path]:
    """Stream the nested per-country archives out of the outer Figshare zip.

    The outer archive holds no loose images: it contains one nested zip per
    country (``RDD2022/Czech.zip``, ``RDD2022/Japan.zip`` ...).  Each member is
    stored uncompressed, so it can be pulled with plain byte-range requests and
    the download is resumable: an interrupted run keeps a ``.part`` file and the
    next call continues from where it stopped.  Only the selected countries are
    transferred, which is what makes this practical on Colab.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    zf, _ = _open_archive()
    by_name = {info.filename: info for info in zf.infolist()}
    completed: Dict[str, Path] = {}
    started = time.time()
    for country in countries:
        member = _country_archive_member(country)
        if member not in by_name:
            raise KeyError(f"{member} not in archive; available: {sorted(by_name)}")
        info = by_name[member]
        if info.compress_type != zipfile.ZIP_STORED:
            raise RuntimeError(f"{member} is compressed; this resumable path only handles stored members")
        target = cache_dir / f"RDD2022_{country}.zip"
        if target.exists() and target.stat().st_size == info.file_size:
            if verbose:
                print(f"[download] {target.name} already cached ({info.file_size / 1e6:.0f} MB)")
            completed[country] = target
            continue
        part = cache_dir / f"RDD2022_{country}.zip.part"
        offset = _member_data_offset(zf, info)
        pos = part.stat().st_size if part.exists() else 0
        if time_budget_s is not None and (time.time() - started) > time_budget_s:
            if verbose:
                print(f"[download] time budget reached; {country} deferred to the next call")
            continue
        if verbose:
            print(f"[download] streaming {member} ({info.file_size / 1e6:.0f} MB) from {pos / 1e6:.0f} MB ...")
        with open(part, "ab") as dst:
            while pos < info.file_size:
                end = min(info.file_size, pos + slice_bytes) - 1
                chunk = _http_get(_current_url(), (offset + pos, offset + end))
                dst.write(chunk)
                dst.flush()
                pos += len(chunk)
                if verbose:
                    print(f"[download]   {country}: {pos / 1e6:.0f}/{info.file_size / 1e6:.0f} MB")
                if time_budget_s is not None and (time.time() - started) > time_budget_s:
                    if verbose:
                        print("[download] time budget reached; pausing (resumable)")
                    break
        if part.exists() and part.stat().st_size == info.file_size:
            part.replace(target)
            completed[country] = target
            if verbose:
                print(f"[download] saved {target} ({target.stat().st_size / 1e6:.0f} MB)")
    return completed


def extract_country_archives(archives: Dict[str, Path], raw_dir: Path,
                             verbose: bool = True) -> Dict[str, int]:
    """Unzip the per-country archives into ``raw_dir`` (skips existing files)."""
    raw_dir = Path(raw_dir)
    written: Dict[str, int] = {}
    for country, archive in archives.items():
        count = 0
        with zipfile.ZipFile(archive) as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                target = raw_dir / info.filename
                if target.exists() and target.stat().st_size == info.file_size:
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info) as src, open(target, "wb") as dst:
                    import shutil as _sh
                    _sh.copyfileobj(src, dst, length=1 << 22)
                count += 1
        written[country] = count
        if verbose:
            print(f"[download] unzipped {country}: {count} new files into {raw_dir}")
    return written


def _train_dir_candidates(raw_dir: Path, country: str) -> List[Path]:
    candidates: List[Path] = []
    for base in (Path(raw_dir) / country, Path(raw_dir) / "RDD2022" / country):
        candidates += [base / "train" / "images", base / "train", base]
    return candidates


def _count_split(raw_dir: Path, country: str) -> Tuple[int, int]:
    """Count ``(images, annotations)`` available for one country on disk.

    Images and annotations sit in sibling folders (``train/images``,
    ``train/annotations/xmls``), so they are counted separately over the whole
    ``train`` tree.
    """
    train_root = Path(raw_dir) / country / "train"
    for candidate in _train_dir_candidates(raw_dir, country):
        if candidate.is_dir():
            n_jpg = sum(1 for _ in candidate.rglob("*.jpg"))
            if n_jpg:
                n_xml = sum(1 for _ in train_root.rglob("*.xml")) if train_root.is_dir() else 0
                return n_jpg, n_xml
    return 0, 0


def ensure_raw_data(raw_dir: Path, countries: Sequence[str],
                    cache_dir: Optional[Path] = None) -> Path:
    """Make sure the train split of ``countries`` exists on local disk.

    A fresh Colab session loses ``/content/data``, so every notebook that needs
    raw images calls this and it re-downloads transparently.  When the images are
    already present nothing is fetched.
    """
    raw_dir = Path(raw_dir)
    cache_dir = Path(cache_dir) if cache_dir is not None else raw_dir / "_archives"
    missing = [c for c in countries if _count_split(raw_dir, c)[0] == 0]
    if missing:
        print(f"[download] raw data missing for {missing}; fetching from Figshare ...")
        pending = list(missing)
        while pending:
            archives = fetch_country_archives(pending, cache_dir)
            if not archives:
                raise RuntimeError("archive download made no progress; check the network and retry")
            extract_country_archives(archives, raw_dir)
            pending = [c for c in pending if c not in archives]
    for country in countries:
        n_img, n_xml = _count_split(raw_dir, country)
        print(f"[download] {country}: {n_img} images, {n_xml} annotations on local disk")
        if n_img == 0:
            raise RuntimeError(f"no images found for {country} in {raw_dir}")
    return raw_dir


if __name__ == "__main__":
    if "--list" in sys.argv:
        for country, size in country_summary().items():
            print(f"{country:15s} {size / 1e6:9.1f} MB")
    else:
        destination = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/content/data")
        ensure_raw_data(destination, ["Czech"])
