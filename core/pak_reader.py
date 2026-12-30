"""Thread-safe CryEngine / Armored Warfare PAK archive reader and repository.

Pure Python standard library implementation supporting unencrypted (method 0/8)
and XXTEA-encrypted central directory / payload (encryption=2, method 11) PAK
archives, with length and CRC32 verification and external cache indexing.
"""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
import fnmatch
from functools import lru_cache
import json
import os
from pathlib import Path
import struct
import tempfile
import threading
import time
import uuid
from typing import Any, Callable, Sequence
import zlib

ProgressCallback = Callable[[str, int, str], None]

# The background indexer and a simultaneous first export share the same cache.
_CACHE_BUILD_LOCK = threading.Lock()

_XXTEA_MASK = 0xFFFFFFFF
_XXTEA_DELTA = 0x9E3779B9
_XXTEA_KEY: tuple[int, int, int, int] = (
    0x19FD290F,
    0x49615DE1,
    0x8CCCB8ED,
    0x41EEC81C,
)

_EOCD_TAIL_WINDOW = 65557
_EOCD_SIG = b"PK\x05\x06"
_CD_SIG = b"PK\x01\x02"
_LOCAL_SIG = b"PK\x03\x04"


def normalize_pak_path(virtual_path: str) -> str:
    """Normalize a PAK virtual path to lowercase POSIX format without leading slash."""
    path = virtual_path.strip().replace("\\", "/")
    while "//" in path:
        path = path.replace("//", "/")
    while path.startswith("./"):
        path = path[2:]
    return path.lstrip("/").lower()


def decrypt_xxtea(
    data: bytes,
    key: tuple[int, int, int, int] = _XXTEA_KEY,
) -> bytes:
    """Decrypt Armored Warfare XXTEA payload or central directory bytes."""
    n = len(data) // 4
    if n < 2:
        return data
    words = list(struct.unpack(f">{n}I", data[: n * 4]))
    y = words[0]
    total = ((6 + 52 // n) * _XXTEA_DELTA) & _XXTEA_MASK
    while total:
        e = (total >> 2) & 3
        for p in range(n - 1, -1, -1):
            z = words[p - 1] if p else words[n - 1]
            mx = (
                ((z >> 5 ^ y << 2) + (y >> 3 ^ z << 4))
                ^ ((total ^ y) + (key[(p & 3) ^ e] ^ z))
            ) & _XXTEA_MASK
            words[p] = (words[p] - mx) & _XXTEA_MASK
            y = words[p]
        total = (total - _XXTEA_DELTA) & _XXTEA_MASK
    return struct.pack(f">{n}I", *words) + data[n * 4 :]


@dataclass(frozen=True, slots=True)
class PakEntry:
    """Metadata for a single file entry inside a PAK archive."""

    pak: str
    name: str
    raw_name: str
    method: int
    crc: int
    compressed: int
    size: int
    offset: int
    name_bytes: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "pak": self.pak,
            "name": self.name,
            "raw_name": self.raw_name,
            "method": self.method,
            "crc": self.crc,
            "compressed": self.compressed,
            "size": self.size,
            "offset": self.offset,
            "name_bytes": self.name_bytes,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PakEntry:
        raw_name = str(data.get("raw_name") or data["name"])
        return cls(
            pak=str(data["pak"]),
            name=normalize_pak_path(raw_name),
            raw_name=raw_name,
            method=int(data["method"]),
            crc=int(data["crc"]),
            compressed=int(data["compressed"]),
            size=int(data["size"]),
            offset=int(data["offset"]),
            name_bytes=int(data["name_bytes"]),
        )


def _read_eocd(fh: Any, file_size: int, path_hint: Path) -> tuple[int, int, int, int]:
    """Read EOCD from an open PAK stream -> (encryption, count, cd_size, cd_offset)."""
    fh.seek(max(0, file_size - _EOCD_TAIL_WINDOW))
    tail = fh.read()
    pos = tail.rfind(_EOCD_SIG)
    if pos < 0:
        raise ValueError(f"No ZIP end record in {path_hint}")
    _, disk, _cd_disk, _n_disk, count, cd_size, cd_offset, comment = struct.unpack_from(
        "<4s4H2IH", tail, pos
    )
    if cd_offset + cd_size > file_size or pos + 22 + comment != len(tail):
        raise ValueError(f"Invalid directory bounds in {path_hint}")
    encryption = disk >> 14
    if encryption not in (0, 2):
        raise ValueError(f"Unsupported directory encryption {encryption} in {path_hint}")
    return encryption, count, cd_size, cd_offset


def _read_entry_with_handle(
    fh: Any,
    entry: PakEntry,
    encryption: int,
) -> bytes:
    """Read, decrypt, decompress, and CRC32-verify one entry from an open file handle."""
    if encryption:
        data_offset = entry.offset + 30 + entry.name_bytes
    else:
        fh.seek(entry.offset)
        header = fh.read(30)
        if len(header) != 30 or header[:4] != _LOCAL_SIG:
            raise ValueError(f"Invalid local header for {entry.raw_name} in {entry.pak}")
        name_len, extra_len = struct.unpack_from("<HH", header, 26)
        data_offset = entry.offset + 30 + name_len + extra_len

    fh.seek(data_offset)
    payload = fh.read(entry.compressed)
    if len(payload) != entry.compressed:
        raise ValueError(f"Truncated payload for {entry.raw_name} in {entry.pak}")

    method = entry.method
    if method == 11:
        payload = decrypt_xxtea(payload)
        method = 8

    if method == 8:
        data = zlib.decompress(payload, -15) if payload else b""
    elif method == 0:
        data = payload
    else:
        raise ValueError(f"Unsupported compression method {method} for {entry.raw_name}")

    if len(data) != entry.size or (zlib.crc32(data) & 0xFFFFFFFF) != (entry.crc & 0xFFFFFFFF):
        raise ValueError(f"Length/CRC mismatch for {entry.raw_name} in {entry.pak}")
    return data


def _resolve_safe_dest(
    root: Path,
    entry: PakEntry,
    preserve_tree: bool,
) -> Path:
    """Resolve destination path safely inside root, rejecting traversal attempts."""
    if ":" in entry.raw_name or ":" in entry.name:
        raise ValueError(f"Unsafe entry path (colon): {entry.raw_name}")

    parts = [p for p in entry.name.split("/") if p and p != "."]
    if any(p == ".." for p in parts):
        raise ValueError(f"Unsafe entry path (traversal): {entry.raw_name}")

    if not parts:
        return root

    if preserve_tree:
        dest = (root.joinpath(*parts)).resolve()
    else:
        dest = (root / parts[-1]).resolve()

    if not dest.is_relative_to(root):
        raise ValueError(f"Unsafe entry path (escapes root): {entry.raw_name}")
    return dest


class PakArchive:
    """Reader for a single CryEngine / Armored Warfare PAK file."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._entries: list[PakEntry] = []
        self._encryption: int = 0
        self._load_directory()

    def _load_directory(self) -> None:
        file_size = self.path.stat().st_size
        with self.path.open("rb") as fh:
            encryption, count, cd_size, cd_offset = _read_eocd(fh, file_size, self.path)
            fh.seek(cd_offset)
            data = fh.read(cd_size)

        if len(data) != cd_size:
            raise ValueError(f"Truncated central directory in {self.path}")
        if encryption == 2:
            data = decrypt_xxtea(data)

        entries: list[PakEntry] = []
        pos = 0
        pak_str = str(self.path)
        for _ in range(count):
            if pos + 46 > len(data):
                raise ValueError(f"Truncated directory record at {pos} in {self.path}")
            fields = struct.unpack_from("<4s6H3I5H2I", data, pos)
            if fields[0] != _CD_SIG:
                raise ValueError(f"Invalid directory signature at {pos} in {self.path}")
            flags = fields[3]
            name_len = fields[10]
            extra_len = fields[11]
            comment_len = fields[12]
            name_end = pos + 46 + name_len
            if name_end + extra_len + comment_len > len(data):
                raise ValueError(f"Directory entry overflows buffer at {pos} in {self.path}")
            raw_name = data[pos + 46 : name_end].decode("utf-8" if (flags & 2048) else "cp437")
            entries.append(
                PakEntry(
                    pak=pak_str,
                    name=normalize_pak_path(raw_name),
                    raw_name=raw_name,
                    method=fields[4],
                    crc=fields[7],
                    compressed=fields[8],
                    size=fields[9],
                    offset=fields[16],
                    name_bytes=name_len,
                )
            )
            pos = name_end + extra_len + comment_len

        if pos != len(data):
            raise ValueError(f"Unexpected trailing directory data in {self.path}")

        self._encryption = encryption
        self._entries = entries

    @property
    def entries(self) -> list[PakEntry]:
        return list(self._entries)

    @property
    def encryption(self) -> int:
        return self._encryption

    @staticmethod
    def detect_encryption(path: str | Path) -> int:
        pak_path = Path(path)
        file_size = pak_path.stat().st_size
        with pak_path.open("rb") as fh:
            encryption, _, _, _ = _read_eocd(fh, file_size, pak_path)
        return encryption

    @staticmethod
    def read_entry_from_file(path: str | Path, entry: PakEntry, encryption: int) -> bytes:
        with Path(path).open("rb") as fh:
            return _read_entry_with_handle(fh, entry, encryption)

    def read(self, entry: PakEntry) -> bytes:
        """Read and verify an entry's decompressed bytes (thread-safe)."""
        with self.path.open("rb") as fh:
            return _read_entry_with_handle(fh, entry, self._encryption)

    def extract(
        self,
        entry: PakEntry,
        dest_dir: str | Path,
        preserve_tree: bool = True,
    ) -> Path:
        """Extract one entry into dest_dir with path traversal protection."""
        root = Path(dest_dir).resolve()
        dest = _resolve_safe_dest(root, entry, preserve_tree=preserve_tree)
        if entry.raw_name.endswith("/") or entry.name.endswith("/"):
            dest.mkdir(parents=True, exist_ok=True)
            return dest
        data = self.read(entry)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        return dest


@lru_cache(maxsize=256)
def _is_localized_ui_archive(pak: str) -> bool:
    name = pak.replace("\\", "/").lower()
    return name.endswith("_ui.pak") and "/localization/" in "/" + name


def _index_entry(entries: dict[str, PakEntry], localized: dict[str, PakEntry], entry: PakEntry) -> None:
    """Keep language-specific vehicle files apart until all base PAKs are known."""
    path = entry.name
    if not path or path.endswith("/"):
        return
    if path.startswith("objects/vehicles/") and _is_localized_ui_archive(entry.pak):
        localized[path] = entry
    else:
        entries[path] = entry


def _apply_vehicle_fallbacks(entries: dict[str, PakEntry], localized: dict[str, PakEntry]) -> None:
    # Steam language packs contain alternate artwork and attachments, sometimes
    # with another number of mips. Never splice two DDS streams together.
    fallback: dict[str, PakEntry] = {}
    for path, entry in localized.items():
        stem, marker, tail = path.partition(".dds")
        if marker and (not tail or tail.startswith(".")):
            texture = stem + marker
            if texture in entries or texture + ".0" in entries:
                continue
        if path not in entries:
            fallback[path] = entry
    entries.update(fallback)


def staged_source_files(repo: Any, paths: Sequence[str], warnings: list[str]) -> list[str]:
    """Resolve explicitly requested files, including split-only DDS headers.

    A mip without the .0 stream is not a texture. Read all siblings through
    the same repository so localized and original mip sets cannot be mixed.
    Actual header validation remains in TexturePipeline.merge_dds_streams.
    """
    files: dict[str, None] = {}
    for path in dict.fromkeys(paths):
        present = repo.exists(path)
        if present:
            files[path] = None
        if path.lower().endswith(".dds") and repo.exists(path + ".0"):
            for suffix in ("", "a"):
                header = path + ".0" + suffix
                if suffix and not repo.exists(header):
                    continue
                files[header] = None
                for index in range(1, 16):
                    mip = f"{path}.{index}{suffix}"
                    if repo.exists(mip):
                        files[mip] = None
        elif not present:
            warnings.append(f"PAK 索引中未找到源文件：{path}")
    return list(files)


class PakRepository:
    """Thread-safe virtual filesystem over Armored Warfare PAK archives."""

    _IGNORED_DIRS = frozenset({"awlauncher", "dxredist", "bin64"})

    def __init__(
        self,
        pak_root: str | Path,
        index_path: str | Path | None = None,
        cache_dir: str | Path | None = None,
    ) -> None:
        self.pak_root = Path(pak_root)
        self.index_path = Path(index_path) if index_path is not None else None
        self.cache_dir = (
            Path(cache_dir)
            if cache_dir is not None
            else (Path(tempfile.gettempdir()) / "aw_extractor_cache")
        )
        self._lock = threading.RLock()
        self._entries: dict[str, PakEntry] = {}
        self._sorted_keys: list[str] = []
        self._encryption_cache: dict[str, int] = {}
        self._loaded = False
        self.scan_errors: list[dict[str, str]] = []

    @property
    def is_loaded(self) -> bool:
        with self._lock:
            return self._loaded

    def normalize(self, virtual_path: str) -> str:
        return normalize_pak_path(virtual_path)

    def _cache_index_path(self) -> Path:
        return self.cache_dir / "pak_index.jsonl"

    def _cache_meta_path(self) -> Path:
        return self.cache_dir / "pak_index.meta.json"

    def cache_ready(self, *, allow_partial: bool = False) -> bool:
        """Check both files without loading the full index into memory."""
        try:
            size = self._cache_index_path().stat().st_size
            meta = json.loads(self._cache_meta_path().read_text(encoding="utf-8"))
            return (size > 0 and meta.get("index_bytes", size) == size
                    and (allow_partial or meta.get("skipped_count", 0) == 0)
                    and meta["unique_entries"] > 0
                    and Path(meta["pak_root"]).resolve() == self.pak_root.resolve())
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            return False

    def ensure_cache(self) -> None:
        """Warm only the on-disk cache, without retaining the catalog in RAM."""
        with _CACHE_BUILD_LOCK:
            if not self.cache_ready():
                _, _, errors = self._scan_and_cache()
                if errors:
                    raise OSError(f"{len(errors)} unreadable archives. First error: {errors[0]}")

    def _index_file_matches_root(self, idx_path: Path) -> bool:
        """Check whether a prebuilt JSONL index belongs to pak_root (if pak_root exists)."""
        if not self.pak_root.exists():
            return True
        try:
            root_resolved = self.pak_root.resolve()
            with idx_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    stripped = line.strip()
                    if not stripped:
                        continue
                    record = json.loads(stripped)
                    pak_str = record.get("pak")
                    if not pak_str:
                        return False
                    pak_path = Path(pak_str)
                    if not pak_path.is_file():
                        return False
                    if self.pak_root.is_file():
                        return pak_path.resolve() == root_resolved
                    return pak_path.resolve().is_relative_to(root_resolved)
            return True
        except Exception:
            return False

    def _load_jsonl_index(
        self,
        idx_path: Path,
        progress_cb: ProgressCallback | None = None,
    ) -> tuple[dict[str, PakEntry], dict[str, int]]:
        if progress_cb is not None:
            progress_cb("pak_index", 5, f"Loading PAK index from {idx_path.name}")
        entries: dict[str, PakEntry] = {}
        localized: dict[str, PakEntry] = {}
        enc_cache: dict[str, int] = {}
        with idx_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if not stripped:
                    continue
                record = json.loads(stripped)
                entry = PakEntry.from_dict(record)
                _index_entry(entries, localized, entry)
                if "encryption" in record:
                    enc_cache[entry.pak] = int(record["encryption"])
        _apply_vehicle_fallbacks(entries, localized)
        if progress_cb is not None:
            progress_cb("pak_index", 100, f"Loaded {len(entries)} unique PAK entries")
        return entries, enc_cache

    def _discover_pak_files(self) -> list[Path]:
        if not self.pak_root.exists():
            raise FileNotFoundError(f"PAK root does not exist: {self.pak_root}")
        if self.pak_root.is_file():
            return [self.pak_root]

        root_parts_len = len(self.pak_root.parts)
        paks: list[Path] = []
        for path in self.pak_root.rglob("*.pak"):
            rel_lower_parts = {part.lower() for part in path.parts[root_parts_len:-1]}
            if rel_lower_parts & self._IGNORED_DIRS:
                continue
            paks.append(path)
        paks.sort(key=lambda p: str(p).lower())
        return paks

    def _scan_and_cache(
        self,
        progress_cb: ProgressCallback | None = None,
    ) -> tuple[dict[str, PakEntry], dict[str, int], list[dict[str, str]]]:
        suffix = "." + uuid.uuid4().hex + ".tmp"
        tmp_path = self.cache_dir / ("pak_index.jsonl" + suffix)
        meta_tmp = self.cache_dir / ("pak_index.meta.json" + suffix)
        try:
            return self._write_cache(tmp_path, meta_tmp, progress_cb)
        finally:
            tmp_path.unlink(missing_ok=True)
            meta_tmp.unlink(missing_ok=True)

    def _write_cache(self, tmp_path: Path, meta_tmp: Path, progress_cb: ProgressCallback | None):
        paks = self._discover_pak_files()
        total = len(paks)
        entries: dict[str, PakEntry] = {}
        enc_cache: dict[str, int] = {}
        errors: list[dict[str, str]] = []

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = self._cache_index_path()

        if progress_cb is not None:
            progress_cb("pak_index", 0, f"Scanning {total} PAK archives")

        localized: dict[str, PakEntry] = {}
        with tmp_path.open("w", encoding="utf-8") as out:
            for idx, pak_path in enumerate(paks, start=1):
                # Retry transient read failures before marking an archive unavailable.
                for delay in (0, 0.2, 0.8):
                    if delay:
                        time.sleep(delay)
                    try:
                        archive = PakArchive(pak_path)
                        break
                    except (OSError, ValueError, struct.error) as exc:
                        failure = str(exc)
                else:
                    errors.append({"pak": str(pak_path), "error": failure})
                    continue
                enc_cache[str(pak_path)] = archive.encryption
                for entry in archive.entries:
                    _index_entry(entries, localized, entry)
                    payload = entry.to_dict()
                    payload["encryption"] = archive.encryption
                    out.write(json.dumps(payload, ensure_ascii=False) + "\n")

                if progress_cb is not None and (idx % 25 == 0 or idx == total):
                    pct = int(idx * 95 / max(1, total))
                    progress_cb("pak_index", pct, f"Scanned {idx}/{total} PAK archives")

        if not entries:
            raise ValueError(f"No readable PAK entries in {self.pak_root}")
        _apply_vehicle_fallbacks(entries, localized)
        meta_path = self._cache_meta_path()
        meta_tmp.write_text(
            json.dumps(
                {
                    "pak_root": str(self.pak_root.resolve()),
                    "unique_entries": len(entries),
                    "index_bytes": tmp_path.stat().st_size,
                    "pak_count": total,
                    "skipped_count": len(errors),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        os.replace(tmp_path, cache_path)
        os.replace(meta_tmp, meta_path)

        if progress_cb is not None:
            progress_cb("pak_index", 100, f"Indexed {len(entries)} unique PAK entries")
        return entries, enc_cache, errors

    def load_or_build_index(
        self,
        force_rebuild: bool = False,
        progress_cb: ProgressCallback | None = None,
    ) -> int:
        """Load index from index_path or cache_dir/pak_index.jsonl, or scan pak_root."""
        errors: list[dict[str, str]] = []
        entries: dict[str, PakEntry]
        enc_cache: dict[str, int]

        if (not force_rebuild and self.index_path is not None
                and self.index_path.is_file() and self._index_file_matches_root(self.index_path)):
            entries, enc_cache = self._load_jsonl_index(self.index_path, progress_cb)
        else:
            with _CACHE_BUILD_LOCK:
                # Readers may still use intact entries while the monitor repairs
                # a partially readable installation.
                if not force_rebuild and self.cache_ready(allow_partial=True):
                    entries, enc_cache = self._load_jsonl_index(self._cache_index_path(), progress_cb)
                else:
                    entries, enc_cache, errors = self._scan_and_cache(progress_cb)

        sorted_keys = sorted(entries.keys())
        with self._lock:
            self._entries = entries
            self._sorted_keys = sorted_keys
            self._encryption_cache = enc_cache
            self.scan_errors = errors
            self._loaded = True
            return len(self._entries)

    def _ensure_loaded(self) -> None:
        with self._lock:
            if self._loaded:
                return
        self.load_or_build_index(force_rebuild=False)

    def exists(self, virtual_path: str) -> bool:
        self._ensure_loaded()
        key = self.normalize(virtual_path)
        with self._lock:
            return key in self._entries

    def get_entry(self, virtual_path: str) -> PakEntry | None:
        self._ensure_loaded()
        key = self.normalize(virtual_path)
        with self._lock:
            return self._entries.get(key)

    def find(
        self,
        prefix: str = "",
        pattern: str = "*",
        suffix: str | None = None,
    ) -> list[PakEntry]:
        """Find matching PakEntry items by prefix, glob pattern, and optional suffix."""
        self._ensure_loaded()
        norm_prefix = self.normalize(prefix) if prefix else ""
        norm_pattern = self.normalize(pattern) if pattern and pattern != "*" else "*"
        norm_suffix = suffix.strip().lower() if suffix else None
        match_relative = norm_pattern != "*" and "/" not in norm_pattern and bool(norm_prefix)

        with self._lock:
            keys = self._sorted_keys
            entries = self._entries
            if norm_prefix:
                start = bisect_left(keys, norm_prefix)
                candidate_keys: list[str] = []
                for idx in range(start, len(keys)):
                    key = keys[idx]
                    if not key.startswith(norm_prefix):
                        break
                    candidate_keys.append(key)
            else:
                candidate_keys = list(keys)

            results: list[PakEntry] = []
            prefix_len = len(norm_prefix)
            for key in candidate_keys:
                if norm_suffix is not None and not key.endswith(norm_suffix):
                    continue
                if norm_pattern != "*":
                    if match_relative:
                        if not (
                            fnmatch.fnmatchcase(key, norm_pattern)
                            or fnmatch.fnmatchcase(key[prefix_len:], norm_pattern)
                        ):
                            continue
                    elif not fnmatch.fnmatchcase(key, norm_pattern):
                        continue
                results.append(entries[key])
            return results

    def _get_encryption(self, pak_path: str) -> int:
        with self._lock:
            cached = self._encryption_cache.get(pak_path)
            if cached is not None:
                return cached
        enc = PakArchive.detect_encryption(pak_path)
        with self._lock:
            self._encryption_cache[pak_path] = enc
        return enc

    def read_entry(self, entry: PakEntry) -> bytes:
        """Read and verify decompressed bytes for a known PakEntry."""
        encryption = self._get_encryption(entry.pak)
        return PakArchive.read_entry_from_file(entry.pak, entry, encryption)

    def read_bytes(self, virtual_path: str) -> bytes:
        entry = self.get_entry(virtual_path)
        if entry is None:
            raise FileNotFoundError(f"Virtual path not found in PAK repository: {virtual_path}")
        return self.read_entry(entry)

    def extract_file(
        self,
        virtual_path: str,
        dest_dir: str | Path,
        preserve_tree: bool = True,
    ) -> Path:
        entry = self.get_entry(virtual_path)
        if entry is None:
            raise FileNotFoundError(f"Virtual path not found in PAK repository: {virtual_path}")
        root = Path(dest_dir).resolve()
        dest = _resolve_safe_dest(root, entry, preserve_tree=preserve_tree)
        if entry.raw_name.endswith("/") or entry.name.endswith("/"):
            dest.mkdir(parents=True, exist_ok=True)
            return dest
        data = self.read_entry(entry)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        return dest

    def extract_many(
        self,
        virtual_paths: Sequence[str],
        dest_dir: str | Path,
        preserve_tree: bool = True,
    ) -> dict[str, Path]:
        """Batch-extract virtual paths grouped by source PAK for reduced handle churn."""
        root = Path(dest_dir).resolve()
        resolved_items: list[tuple[str, PakEntry, Path]] = []
        grouped: dict[str, list[tuple[PakEntry, Path]]] = {}

        for vp in virtual_paths:
            entry = self.get_entry(vp)
            if entry is None:
                raise FileNotFoundError(f"Virtual path not found in PAK repository: {vp}")
            dest = _resolve_safe_dest(root, entry, preserve_tree=preserve_tree)
            resolved_items.append((vp, entry, dest))
            grouped.setdefault(entry.pak, []).append((entry, dest))

        for pak_path, items in grouped.items():
            encryption = self._get_encryption(pak_path)
            with Path(pak_path).open("rb") as fh:
                for entry, dest in items:
                    if entry.raw_name.endswith("/") or entry.name.endswith("/"):
                        dest.mkdir(parents=True, exist_ok=True)
                        continue
                    data = _read_entry_with_handle(fh, entry, encryption)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(data)

        return {vp: dest for vp, _entry, dest in resolved_items}


__all__ = [
    "PakArchive",
    "PakEntry",
    "PakRepository",
    "decrypt_xxtea",
    "normalize_pak_path",
]
