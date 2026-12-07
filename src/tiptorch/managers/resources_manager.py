#%%
import hashlib
import json
import logging
import shutil
import zipfile
from pathlib import Path, PurePosixPath

import pooch

#%% - Note: tiptorch._config is imported lazily inside functions to avoid circular import
# ──────────────────────────────────────────────────────────────
#  Helpers
# ──────────────────────────────────────────────────────────────
def _sha256(path: Path, chunk: int = 1 << 20) -> str:
    """Compute SHA-256 hex digest of a file, reading in 1 MiB chunks."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _safe_extract(zip_path: Path, dest: Path) -> None:
    """Extract *zip_path* into *dest*, rejecting entries that escape *dest* (zip-slip)."""
    dest = dest.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for m in zf.infolist():
            if not (dest / m.filename).resolve().is_relative_to(dest):
                raise RuntimeError(f"Unsafe zip entry: {m.filename}")
        zf.extractall(dest)


def _parse_pack_list(txt_path: Path) -> list[str]:
    """
    Read a resource-pack .txt file and return normalised POSIX-style
    relative paths (e.g. ``calibrations/ELT/file.fits``).
    Blank lines are skipped.
    """
    lines: list[str] = []
    for raw in txt_path.read_text("utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        # Windows separators first: on Linux / macOS Path() keeps a backslash as a character of the name ('.\\weights\\x.pth')
        line = line.replace("\\", "/")
        while line.startswith("./"):
            line = line[2:]
        lines.append(PurePosixPath(line).as_posix().lstrip("/"))
    return lines


def _gdrive_download_url(url_or_id: str) -> str:
    """
    Accept either a bare GDrive file ID or a full sharing URL and return a
    direct-download URL.

    Supported input formats:
      - ``1YRs4WWmBY9EoGoAQqRCEdW1nKYU26Jwo``
      - ``https://drive.google.com/file/d/1YRs4WWmBY9EoGoAQqRCEdW1nKYU26Jwo/view?usp=drive_link``
      - ``https://drive.google.com/uc?export=download&id=1YRs4WWmBY9EoGoAQqRCEdW1nKYU26Jwo``
    """
    import re
    # Try to extract file ID from a /file/d/<ID> sharing link
    m = re.search(r"/file/d/([a-zA-Z0-9_-]+)", url_or_id)
    if m:
        file_id = m.group(1)
    # Try to extract from a ?id=<ID> direct link
    elif "id=" in url_or_id:
        m = re.search(r"[?&]id=([a-zA-Z0-9_-]+)", url_or_id)
        file_id = m.group(1) if m else url_or_id
    else:
        # Assume it's already a bare file ID
        file_id = url_or_id.strip()

    return f"https://drive.google.com/uc?export=download&id={file_id}"


# ══════════════════════════════════════════════════════════════
#  DEVELOPER TOOLS - packing & registry management
# ══════════════════════════════════════════════════════════════

def pack_all(output_dir: Path | None = None, overwrite: bool = False) -> list[Path]:
    """
    Scan RESOURCE_PACKS_DIR for ``*.txt`` pack-list files.
    For each one, create a ZIP archive in *output_dir* (default: TEMP_DIR).

    Each archive contains:
      - every file listed in the ``.txt`` (stored under its relative path)
      - the ``.txt`` list itself (under ``resource_packs/<name>.txt``)

    Returns a list of created ZIP paths.
    """
    from tiptorch._config import CACHE_PATH, RESOURCE_PACKS_DIR, TEMP_DIR, REGISTRY_URL
    out = output_dir or TEMP_DIR
    out.mkdir(parents=True, exist_ok=True)

    txt_files = sorted(RESOURCE_PACKS_DIR.glob("*.txt"))
    if not txt_files:
        logging.warning("No .txt pack-list files found in %s", RESOURCE_PACKS_DIR)
        return []

    created: list[Path] = []
    for txt in txt_files:
        name = txt.stem                         # e.g. "calibrations"
        zip_path = out / f"{name}.zip"

        if zip_path.exists() and not overwrite:
            logging.info("Already exists, skipping: %s", zip_path)
            created.append(zip_path)
            continue

        entries = _parse_pack_list(txt)

        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for rel in entries:
                src = CACHE_PATH / rel
                if src.is_file():
                    zf.write(src, arcname=rel)
                else:
                    logging.warning("Listed but missing, skipped: %s", src)

            # Include the pack-list inside the archive
            zf.write(txt, arcname=f"resource_packs/{txt.name}")

        logging.info("Packed %s (%d entries, %d bytes)",
                     zip_path, len(entries), zip_path.stat().st_size)
        created.append(zip_path)

    return created


def build_registry(scan_dir: Path | None = None) -> Path:
    """
    Scan *scan_dir* (default: TEMP_DIR) for ``.zip`` archives produced by
    ``pack_all`` and write a ``registry.json`` next to them.

    Each entry contains:
      - ``sha256``  - hex digest of the archive
      - ``file``    - archive filename
      - ``url``     - empty string placeholder (developer fills in GDrive link)

    Returns the path to the written registry file.
    """
    from tiptorch._config import TEMP_DIR
    scan = scan_dir or TEMP_DIR
    reg: dict = {"version": 1, "packs": {}}

    for zp in sorted(scan.glob("*.zip")):
        reg["packs"][zp.stem] = {
            "file":   zp.name,
            "sha256": f"sha256:{_sha256(zp)}",
            "url":    "",  # <-- developer fills in GDrive file ID after upload
        }

    out = scan / "registry.json"
    out.write_text(json.dumps(reg, indent=2), "utf-8")
    logging.info("Registry written to %s (%d pack(s))", out, len(reg["packs"]))
    return out


# ══════════════════════════════════════════════════════════════
#  END-USER TOOLS - fetch & install
# ══════════════════════════════════════════════════════════════

def fetch_registry(refresh: bool = False, timeout: float = 30) -> dict:
    """
    The registry of the resource packs (``registry_url`` of project_config.json), as a dict. A copy is kept in TEMP_DIR/registry.json:
    refresh=False reads it when it exists, refresh=True downloads the current registry. The copy is replaced only by a download that
    parses, so a failed or broken download keeps the previous one.
    """
    from tiptorch._config import REGISTRY_URL, TEMP_DIR
    if not REGISTRY_URL:
        raise RuntimeError("'registry_url' is not set in project_config.json. "
                           "A developer must upload the registry and set the URL.")

    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    cached = TEMP_DIR / "registry.json"
    if refresh or not cached.exists():
        download = TEMP_DIR / "registry.download.json"
        download.unlink(missing_ok=True) # without a known hash, pooch.retrieve returns a file that exists instead of downloading it
        pooch_logger = pooch.get_logger()
        pooch_level  = pooch_logger.level
        pooch_logger.setLevel(logging.WARNING) # pooch logs every download of a file without a known hash: noise at each daily check
        try:
            pooch.retrieve(
                url=_gdrive_download_url(REGISTRY_URL),
                known_hash=None,               # registry itself is not hash-checked
                fname=download.name,
                path=str(TEMP_DIR),
                downloader=pooch.HTTPDownloader(progressbar=False, timeout=timeout),
            )
        finally:
            pooch_logger.setLevel(pooch_level)
        json.loads(download.read_text("utf-8")) # raises on anything but a registry (e.g. an HTML error page)
        download.replace(cached)
    return json.loads(cached.read_text("utf-8"))


def fetch_resource_pack(name: str, registry: dict, overwrite: bool = False) -> None:
    """
    Download, verify, unpack, and distribute a single resource pack.

    Steps:
      1. Look up *name* in *registry* for the download URL and SHA-256.
      2. Download the ZIP via ``pooch.retrieve`` (hash-verified) into TEMP_DIR.
      3. Extract into a temp subfolder.
      4. Move every file to ``CACHE_PATH / <relative_path>`` as recorded in
         the archive; the ``.txt`` pack-list ends up in ``resource_packs/``.
      5. Create destination folders recursively when they don't exist.
      6. Remove the archive and temp extraction folder.
    """
    packs = registry.get("packs", {})
    if name not in packs:
        raise KeyError(f"'{name}' not in registry. Available: {list(packs)}")

    from tiptorch._config import CACHE_PATH, RESOURCE_PACKS_DIR, TEMP_DIR
    # If the pack-list already exists locally, assume it's installed (also when the registry has no URL yet, e.g. the one build_registry
    # writes before the upload)
    installed = RESOURCE_PACKS_DIR / f"{name}.txt"
    if installed.exists() and not overwrite:
        logging.info("'%s' already installed (found %s). Skipping.", name, installed)
        return

    entry = packs[name]
    url = entry.get("url", "")
    if not url:
        raise ValueError(f"No download URL for '{name}' in registry.")

    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    RESOURCE_PACKS_DIR.mkdir(parents=True, exist_ok=True)

    # Download with SHA-256 verification
    zip_file = Path(pooch.retrieve(
        url=_gdrive_download_url(url),
        known_hash=entry["sha256"],
        fname=entry["file"],
        path=str(TEMP_DIR),
        progressbar=True,
    ))

    # Extract into a temp subfolder
    extract_dir = TEMP_DIR / name
    if extract_dir.exists():
        shutil.rmtree(extract_dir)
    extract_dir.mkdir()
    _safe_extract(zip_file, extract_dir)

    # Distribute every extracted file to its proper location under CACHE_PATH
    for item in extract_dir.rglob("*"):
        if item.is_dir():
            continue
        rel = item.relative_to(extract_dir)
        dest = CACHE_PATH / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(item), str(dest))

    # Clean up temp artefacts
    shutil.rmtree(extract_dir, ignore_errors=True)
    zip_file.unlink(missing_ok=True)
    logging.info("Installed resource pack '%s'.", name)


def fetch_all_resource_packs(overwrite: bool = False) -> None:
    """
    Download and install every pack of the registry. The registry is the copy downloaded last (fetch_registry), and without overwrite the
    packs already installed are kept as they are: this installs the missing packs only. sync_resource_packs updates them.
    """
    registry = fetch_registry()
    for name in registry.get("packs", {}):
        fetch_resource_pack(name, registry, overwrite=overwrite)


# The remote registry is checked at most once per this many hours (sync_resource_packs)
SYNC_INTERVAL_HOURS = 24


def _read_packs(path: Path) -> dict:
    """ The 'packs' of a registry file, {} when it is missing or unreadable. """
    try:
        return dict(json.loads(path.read_text("utf-8")).get("packs", {}))
    except (OSError, ValueError, AttributeError):
        return {}


def sync_resource_packs(force: bool = False) -> None:
    """
    Keeps the installed resource packs up to date with the remote registry: installs the missing packs and replaces the ones whose archive
    changed (its SHA-256 in the registry) since they were installed, e.g. a new calibrator. The remote registry is checked at most once per
    SYNC_INTERVAL_HOURS (force=True: now), or sooner while a pack is missing. When it cannot be reached, the installed packs are used as
    they are, with a warning.

    The registry the installed packs come from is kept in RESOURCE_PACKS_DIR/registry.json. An installation made before that file existed
    is taken to come from the registry downloaded last (TEMP_DIR/registry.json), which installed it.
    """
    import time
    import warnings
    from tiptorch._config import REGISTRY_URL, RESOURCE_PACKS_DIR, TEMP_DIR
    if not REGISTRY_URL:
        return

    RESOURCE_PACKS_DIR.mkdir(parents=True, exist_ok=True)
    installed_registry = RESOURCE_PACKS_DIR / "registry.json"
    last_check = RESOURCE_PACKS_DIR / ".last_registry_check"

    is_installed = lambda name: (RESOURCE_PACKS_DIR / f"{name}.txt").exists()
    installed = _read_packs(installed_registry)
    if not installed and any(RESOURCE_PACKS_DIR.glob("*.txt")):
        installed = _read_packs(TEMP_DIR / "registry.json")

    checked_recently = last_check.exists() and time.time() - last_check.stat().st_mtime < SYNC_INTERVAL_HOURS * 3600
    if checked_recently and installed and all(is_installed(name) for name in installed) and not force:
        return

    last_check.touch() # also when the registry cannot be reached: offline, the next imports do not wait for it again
    try:
        remote = fetch_registry(refresh=True).get("packs", {})
    except Exception as e:
        warnings.warn(f"Could not reach the registry of the TipTorch resource packs ({type(e).__name__}): the installed packs are "
                      "used without update.")
        return

    failed = []
    for name, entry in remote.items():
        if installed.get(name, {}).get("sha256") == entry.get("sha256") and is_installed(name):
            continue
        try:
            fetch_resource_pack(name, {"packs": remote}, overwrite=True)
            installed[name] = entry
        except Exception as e:
            failed.append(f"'{name}' ({type(e).__name__}: {e})")

    # Only the packs actually installed are recorded, and with a failure the next import checks again: a failed update is retried there
    installed_registry.write_text(json.dumps({"version": 1, "packs": installed}, indent=2), "utf-8")
    if failed:
        last_check.unlink(missing_ok=True)
        warnings.warn("Could not install or update the TipTorch resource pack(s) " + ", ".join(failed) + ": they are tried again at "
                      "the next import. With a pack missing, the instrument files or the calibrator it holds are not available.")


#%%
# # ──────────────────────────────────────────────────────────────
# #  Developer helper: pack resources and build registry
# #  Uncomment and run this cell to regenerate ZIPs + registry.
# # ──────────────────────────────────────────────────────────────

# logging.basicConfig(level=logging.INFO)

# # 1. Create ZIP archives from every .txt pack-list in resource_packs/
# zips = pack_all(overwrite=True)

# # 2. Build registry.json next to the ZIPs (in temp/)
# reg_path = build_registry()

# # 3. Upload the ZIPs and registry.json to GDrive manually, then:
# #    a) Open the generated registry.json
# #    b) Fill in the "url" fields with GDrive file IDs
# #    c) Re-upload the updated registry.json
# #    d) Paste its GDrive file ID into REGISTRY_GDRIVE_ID at the top of this file


