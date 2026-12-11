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


def _check_registry(registry: dict) -> None:
    """
    Raises ValueError for a registry the packs cannot be installed from: no packs, or a pack without its archive name, SHA-256 or
    download URL, e.g. the registry build_registry writes for archives that were never uploaded.
    """
    packs = registry.get("packs") if isinstance(registry, dict) else None
    if not isinstance(packs, dict) or not packs:
        raise ValueError("the registry lists no resource packs")
    incomplete = [f"'{name}' ({field})" for name, entry in packs.items() for field in ("file", "sha256", "url")
                  if not (isinstance(entry, dict) and entry.get(field))]
    if incomplete:
        raise ValueError("incomplete registry entries: " + ", ".join(incomplete))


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

    A listed file that is missing is skipped with a warning. A list none of whose files exists raises FileNotFoundError before any
    archive of it is written: such an archive would install nothing but its list, which then marks the pack as installed.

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
        present = [rel for rel in entries if (CACHE_PATH / rel).is_file()]
        for rel in entries:
            if rel not in present:
                logging.warning("Listed but missing, skipped: %s", CACHE_PATH / rel)
        if not present:
            raise FileNotFoundError(f"None of the {len(entries)} file(s) listed in {txt} exists under {CACHE_PATH}: '{name}' is not packed.")

        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for rel in present:
                zf.write(CACHE_PATH / rel, arcname=rel)

            # Include the pack-list inside the archive
            zf.write(txt, arcname=f"resource_packs/{txt.name}")

        logging.info("Packed %s (%d of %d listed files, %d bytes)",
                     zip_path, len(present), len(entries), zip_path.stat().st_size)
        created.append(zip_path)

    return created


def build_registry(scan_dir: Path | None = None, urls: dict | None = None) -> Path:
    """
    Scan *scan_dir* (default: TEMP_DIR) for ``.zip`` archives produced by
    ``pack_all`` and write a ``registry.json`` next to them.

    Each entry contains:
      - ``sha256``  - hex digest of the archive
      - ``file``    - archive filename
      - ``url``     - GDrive link of the archive: *urls* [pack name], else the one of the registry this call replaces
                      (*scan_dir*/registry.json), else of the registry shipped with the package. A kept link stays right only when the
                      new archive is uploaded as a new version of the same GDrive file. Empty when no link is known.

    A registry with an empty ``url`` must not be uploaded: no pack can be installed from it (fetch_registry rejects it). It is
    reported with a warning, and check_registry_for_upload verifies the file before the upload.

    Returns the path to the written registry file.
    """
    from tiptorch._config import TEMP_DIR
    scan = scan_dir or TEMP_DIR
    out  = scan / "registry.json"
    reg: dict = {"version": 1, "packs": {}}

    shipped  = Path(__file__).resolve().parents[1] / "_resources" / "registry.json"
    previous = [_read_packs(out), _read_packs(shipped)]
    def known_url(name: str) -> str:
        return next((packs[name]["url"] for packs in previous if isinstance(packs.get(name), dict) and packs[name].get("url")), "")

    for zp in sorted(scan.glob("*.zip")):
        reg["packs"][zp.stem] = {
            "file":   zp.name,
            "sha256": f"sha256:{_sha256(zp)}",
            "url":    (urls or {}).get(zp.stem) or known_url(zp.stem),
        }

    out.write_text(json.dumps(reg, indent=2), "utf-8")
    logging.info("Registry written to %s (%d pack(s))", out, len(reg["packs"]))

    kept = [name for name, entry in reg["packs"].items() if entry["url"] and name not in (urls or {})]
    if kept:
        logging.info("Links kept from the previous registry for %s: upload these archives as new versions of the same GDrive files, "
                     "or set the new links in %s.", ", ".join(kept), out)
    missing = [name for name, entry in reg["packs"].items() if not entry["url"]]
    if missing or not reg["packs"]:
        logging.warning("%s is NOT ready for upload: %s.", out,
                        "no download link for " + ", ".join(missing) if missing else "no archives found")
    return out


def check_registry_for_upload(registry_path: Path | None = None) -> None:
    """
    To run before a registry (default: TEMP_DIR/registry.json) and its archives are uploaded: raises unless every pack has its download
    link and SHA-256, and the archive next to the registry has that SHA-256 and holds files other than its pack-list.
    """
    from tiptorch._config import TEMP_DIR
    path = Path(registry_path) if registry_path is not None else TEMP_DIR / "registry.json"
    registry = json.loads(path.read_text("utf-8"))
    _check_registry(registry)

    for name, entry in registry["packs"].items():
        zip_path = path.parent / entry["file"]
        if not zip_path.is_file():
            raise FileNotFoundError(f"'{name}': archive {zip_path} not found next to the registry.")
        if f"sha256:{_sha256(zip_path)}" != entry["sha256"]:
            raise ValueError(f"'{name}': {zip_path} does not have the SHA-256 of the registry. Run build_registry again.")
        with zipfile.ZipFile(zip_path, "r") as zf:
            content = [m.filename for m in zf.infolist() if not m.is_dir() and not m.filename.startswith("resource_packs/")]
        if not content:
            raise ValueError(f"'{name}': {zip_path} holds nothing but its pack-list. Run pack_all(overwrite=True) again.")
        logging.info("'%s' is ready for upload: %d file(s), %d bytes", name, len(content), zip_path.stat().st_size)


# ══════════════════════════════════════════════════════════════
#  END-USER TOOLS - fetch & install
# ══════════════════════════════════════════════════════════════

def fetch_registry(refresh: bool = False, timeout: float = 30) -> dict:
    """
    The registry of the resource packs (``registry_url`` of project_config.json), as a dict. A copy is kept in TEMP_DIR/registry.json:
    refresh=False reads it when it exists, refresh=True downloads the current registry. The copy is replaced only by a download that
    parses and is complete (_check_registry), so a failed or broken download, or a registry uploaded without its download links,
    raises and keeps the previous copy.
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
        try:
            _check_registry(json.loads(download.read_text("utf-8"))) # raises on anything but a usable registry (e.g. an HTML error page)
        except ValueError as e:
            download.unlink(missing_ok=True)
            raise ValueError(f"The registry of the TipTorch resource packs published at 'registry_url' cannot be used: {e}") from e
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
        # With a pack missing, the check above is not skipped at the next import: the download is tried again there
        missing = [name for name in installed if not is_installed(name)]
        if not any(RESOURCE_PACKS_DIR.glob("*.txt")):
            missing = ["all"]
        warnings.warn(f"Could not get the registry of the TipTorch resource packs ({type(e).__name__}: {e}). The installed packs are "
                      "used without update." + (f" Not installed: {', '.join(missing)}. The instrument files or the calibrator of a "
                      "missing pack are not available; the download is tried again at the next import." if missing else ""))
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

# # 2. Build registry.json next to the ZIPs (in temp/). The GDrive links are kept from the previous registry.
# reg_path = build_registry()

# # 3. Upload the ZIPs to GDrive manually:
# #    a) as new versions of the existing files ("Manage versions"): the links of the registry stay right, or
# #    b) as new files: set their links in the "url" fields of registry.json (or build_registry(urls={name: link}))

# # 4. Verify the registry and the ZIPs, then upload registry.json as a new version of the file 'registry_url' points to
# check_registry_for_upload(reg_path)


