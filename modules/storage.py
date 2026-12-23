"""
storage.py — actually organizes files on disk. This replaces the old
"fake" storage step from the original prototype (which only simulated
a delay and never touched the filesystem).

Because Streamlit apps run as a local process on the user's own
machine, writing directly to a folder in their home directory is a
real, permanent save — not a simulation. We also provide a zip-export
path for the (common) case where the app is deployed remotely and
direct filesystem access isn't appropriate; the browser download
button always works regardless of where the app runs.

Deduplication guarantee:
  Before writing any file into <output_dir>/<CategoryLabel>/, we check
  existing files in that folder by SHA-256 content hash. If an
  identical copy already exists (even under a different name, or from an
  earlier click/session), we reuse its path instead of creating a
  second copy like "file (1).pdf".
"""
from __future__ import annotations
import hashlib
import io
import zipfile
from pathlib import Path

from config import CATEGORIES


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str | None:
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def _category_folder_name(category: str) -> str:
    if category == "general":
        return "General"
    return CATEGORIES.get(category, {}).get("label", category.title())


def _index_folder_hashes(folder: Path) -> dict[str, Path]:
    """Map SHA-256 digest -> existing file Path for all files in folder."""
    index: dict[str, Path] = {}
    if not folder.exists():
        return index
    for entry in folder.iterdir():
        if entry.is_file():
            digest = _sha256_file(entry)
            if digest and digest not in index:
                index[digest] = entry
    return index


def _dedupe_path(path: Path) -> Path:
    """Avoid silently overwriting a *different* file with the same name."""
    if not path.exists():
        return path
    i = 1
    while True:
        candidate = path.with_name(f"{path.stem} ({i}){path.suffix}")
        if not candidate.exists():
            return candidate
        i += 1


def organize_to_disk(files_by_category: dict[str, list[tuple[str, bytes]]], output_dir: str) -> dict:
    """
    files_by_category: {"technology": [("report.pdf", b"..."), ...], ...}
    Writes each unique file once into <output_dir>/<CategoryLabel>/<filename>,
    creating folders as needed.

    Idempotent by SHA-256 content hash: if identical bytes already exist in
    the target category folder (or appeared earlier in the same batch), no
    duplicate copy is written and the existing path is returned instead.

    Returns:
        {
            category: {
                "folder": str,
                "files": [all resolved paths (saved + skipped)],
                "saved": [newly written paths],
                "skipped": [already-existing paths reused],
            }
        }
    """
    output_root = Path(output_dir).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    # Track hashes across all category subfolders inside output_root so a
    # single document is never stored twice even if called across categories.
    all_existing_hashes: dict[str, Path] = {}
    for sub in output_root.iterdir():
        if sub.is_dir():
            for digest, existing in _index_folder_hashes(sub).items():
                all_existing_hashes.setdefault(digest, existing)

    written: dict[str, dict] = {}
    for category, files in files_by_category.items():
        folder_name = _category_folder_name(category)
        folder = output_root / folder_name
        folder.mkdir(parents=True, exist_ok=True)

        all_paths: list[str] = []
        saved_paths: list[str] = []
        skipped_paths: list[str] = []

        for filename, data in files:
            safe_name = Path(filename).name
            digest = _sha256_bytes(data)

            existing = all_existing_hashes.get(digest)
            if existing is not None and existing.exists():
                # Identical document is already saved inside output_root.
                # If it was saved in a *different* category folder (e.g.
                # after reclassification), leave only the single copy in the
                # new category folder by moving it.
                if existing.parent.resolve() != folder.resolve():
                    target = folder / safe_name
                    if target.exists():
                        target = _dedupe_path(target)
                    existing.replace(target)
                    all_existing_hashes[digest] = target
                    all_paths.append(str(target))
                    saved_paths.append(str(target))
                else:
                    all_paths.append(str(existing))
                    skipped_paths.append(str(existing))
                continue

            dest = folder / safe_name
            if dest.exists():
                dest = _dedupe_path(dest)
            with open(dest, "wb") as f:
                f.write(data)
            all_existing_hashes[digest] = dest
            all_paths.append(str(dest))
            saved_paths.append(str(dest))

        written[category] = {
            "folder": str(folder),
            "files": all_paths,
            "saved": saved_paths,
            "skipped": skipped_paths,
        }
    return written


def build_zip(files_by_category: dict[str, list[tuple[str, bytes]]]) -> bytes:
    """Build an in-memory ZIP organized into category subfolders, skipping
    duplicate content so each document appears only once."""
    buffer = io.BytesIO()
    seen_hashes: set[str] = set()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for category, files in files_by_category.items():
            folder_name = _category_folder_name(category)
            for filename, data in files:
                digest = _sha256_bytes(data)
                if digest in seen_hashes:
                    continue
                seen_hashes.add(digest)
                safe_name = Path(filename).name
                zf.writestr(f"{folder_name}/{safe_name}", data)
    buffer.seek(0)
    return buffer.read()
