"""
Offline test of the resource packs tools (`tiptorch.managers.resources_manager`): what guards the packing, the registry and its download
against a registry or archives no pack can be installed from.

1. `_check_registry` accepts a complete registry and rejects one without packs or with an empty download link / SHA-256.
2. `pack_all` packs a list written with Windows separators, skips a missing file, and raises for a list none of whose files exists
   without writing its archive.
3. `build_registry` keeps the links of the registry it replaces, takes the `urls` given, and leaves the link of an unknown pack empty;
   `check_registry_for_upload` passes only for a complete registry whose archives match it and hold files.
4. `fetch_registry(refresh=True)` raises for a downloaded registry without links and keeps the previous copy; `sync_resource_packs`
   then warns, installs nothing and leaves the installed pack as it is.

Runs in a temporary TIPTORCH_CACHE with an empty `registry_url` at import (no network, the download is replaced by a local copy), CPU
only, a few seconds. Run from the repository root in the `TipTorch` conda env:

    python tests/test_resource_packs.py
"""

import os
import sys
import json
import shutil
import tempfile
import warnings
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# A scratch cache whose config has no registry_url: importing tiptorch._config then installs nothing and needs no network
_tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
CACHE = Path(_tmp.name) / 'cache'
CACHE.mkdir()
_config = json.loads((REPO_ROOT / 'src/tiptorch/_resources/project_config_default.json').read_text())
_config.update(registry_url='', device='cpu')
(CACHE / 'project_config.json').write_text(json.dumps(_config))
os.environ['TIPTORCH_CACHE'] = str(CACHE)

import tiptorch._config as config
import tiptorch.managers.resources_manager as rm


def check(condition, message):
    status = 'PASS' if condition else 'FAIL'
    print(f'[{status}] {message}')
    return bool(condition)


def raises(exception, function, *args, **kwargs):
    try:
        function(*args, **kwargs)
    except exception:
        return True
    return False


def main():
    results = []
    entry = lambda url='https://drive.google.com/file/d/abc/view': {'file': 'a.zip', 'sha256': 'sha256:00', 'url': url}

    # 1. Registry check
    ok = not raises(ValueError, rm._check_registry, {'version': 1, 'packs': {'a': entry()}})
    results.append(check(ok, '_check_registry accepts a complete registry'))
    bad = [{'version': 1, 'packs': {}}, {}, {'packs': {'a': entry(url='')}}, {'packs': {'a': {**entry(), 'sha256': ''}}}, {'packs': {'a': None}}]
    results.append(check(all(raises(ValueError, rm._check_registry, r) for r in bad),
                         '_check_registry rejects no packs, an empty link, an empty SHA-256 and a broken entry'))

    # 2. Packing
    lists, out = config.RESOURCE_PACKS_DIR, CACHE / 'packed'
    lists.mkdir(parents=True, exist_ok=True)
    (CACHE / 'calibrations/sub').mkdir(parents=True)
    (CACHE / 'calibrations/sub/pupil.fits').write_text('pupil')
    (CACHE / 'parameter_files').mkdir()
    (CACHE / 'parameter_files/muse_ltao.ini').write_text('[telescope]')
    (lists / 'calibrations.txt').write_text('.\\calibrations\\sub\\pupil.fits\r\n\r\n.\\calibrations\\sub\\gone.fits')
    (lists / 'parameter_files.txt').write_text('./parameter_files/muse_ltao.ini\r\n')
    rm.pack_all(output_dir=out)
    names = {}
    for z in out.glob('*.zip'):
        with zipfile.ZipFile(z) as zf:
            names[z.name] = sorted(zf.namelist())
    results.append(check(names == {'calibrations.zip':    ['calibrations/sub/pupil.fits', 'resource_packs/calibrations.txt'],
                                   'parameter_files.zip': ['parameter_files/muse_ltao.ini', 'resource_packs/parameter_files.txt']},
                         'pack_all packs a list with Windows separators and skips a missing file'))
    (lists / 'weights.txt').write_text('.\\weights\\gone.pth\r\n')
    results.append(check(raises(FileNotFoundError, rm.pack_all, output_dir=out, overwrite=True) and not (out / 'weights.zip').exists(),
                         'pack_all raises for a list without any existing file and writes no archive of it'))
    (lists / 'weights.txt').unlink()

    # 3. Registry of the archives. The pack names are those of the registry shipped with the package, whose links are the fallback
    shipped = json.loads((REPO_ROOT / 'src/tiptorch/_resources/registry.json').read_text())['packs']
    packs = json.loads(rm.build_registry(out).read_text())['packs']
    results.append(check(all(packs[n]['url'] == shipped[n]['url'] and packs[n]['sha256'] == f'sha256:{rm._sha256(out / packs[n]["file"])}'
                             for n in ('calibrations', 'parameter_files')) and len(packs) == 2,
                         'build_registry: SHA-256 of the archives, links of the shipped registry when there is no previous one'))
    packs = json.loads(rm.build_registry(out, urls={'calibrations': 'NEW'}).read_text())['packs']
    packs = json.loads(rm.build_registry(out).read_text())['packs']
    results.append(check(packs['calibrations']['url'] == 'NEW' and packs['parameter_files']['url'] == shipped['parameter_files']['url'],
                         'build_registry takes the links given and keeps those of the registry it replaces'))
    results.append(check(not raises(Exception, rm.check_registry_for_upload, out / 'registry.json'),
                         'check_registry_for_upload passes for complete archives with their links'))

    shell = CACHE / 'shell'
    shell.mkdir()
    with zipfile.ZipFile(shell / 'unknown_pack.zip', 'w') as zf: # as packed on 2026-12-07: nothing but the pack-list
        zf.writestr('resource_packs/unknown_pack.txt', '.\\weights\\gone.pth')
    registry = rm.build_registry(shell)
    results.append(check(json.loads(registry.read_text())['packs']['unknown_pack']['url'] == ''
                         and raises(ValueError, rm.check_registry_for_upload, registry),
                         'no link for an unknown pack: check_registry_for_upload raises'))
    rm.build_registry(shell, urls={'unknown_pack': 'LINK'})
    results.append(check(raises(ValueError, rm.check_registry_for_upload, registry),
                         'check_registry_for_upload raises for an archive that holds only its pack-list'))
    rm.build_registry(out)
    with zipfile.ZipFile(out / 'calibrations.zip', 'a') as zf:
        zf.writestr('calibrations/extra.fits', 'changed after build_registry')
    results.append(check(raises(ValueError, rm.check_registry_for_upload, out / 'registry.json'),
                         'check_registry_for_upload raises for an archive changed after build_registry'))

    # 4. Download of a registry without links (the one published on 2026-12-07). The pack 'parameter_files' is installed from a good one.
    good   = {'version': 1, 'packs': {'parameter_files': entry()}}
    broken = {'version': 1, 'packs': {'parameter_files': entry(url=''), 'calibrations': entry(url='')}}
    served = {}
    class FakePooch: # stands for pooch in resources_manager: the 'download' writes the registry being served
        HTTPDownloader = staticmethod(lambda **kwargs: None)
        get_logger     = staticmethod(rm.pooch.get_logger)
        @staticmethod
        def retrieve(url, known_hash, fname, path, **kwargs):
            if known_hash is not None:
                raise AssertionError(f'download of an archive attempted: {url}')
            (Path(path) / fname).write_text(json.dumps(served['registry']))
            return str(Path(path) / fname)
    rm.pooch, real_pooch = FakePooch, rm.pooch
    config.REGISTRY_URL = 'registry-id'
    try:
        shutil.rmtree(config.TEMP_DIR, ignore_errors=True)
        (lists / 'calibrations.txt').unlink()
        (lists / 'registry.json').write_text(json.dumps(good))
        served['registry'] = good
        results.append(check(rm.fetch_registry(refresh=True) == good, 'fetch_registry takes a complete registry'))
        served['registry'] = broken
        results.append(check(raises(ValueError, rm.fetch_registry, refresh=True) and rm.fetch_registry() == good
                             and not (config.TEMP_DIR / 'registry.download.json').exists(),
                             'fetch_registry raises for a registry without links and keeps the previous copy'))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            rm.sync_resource_packs(force=True)
        message = ' '.join(str(w.message) for w in caught)
        results.append(check(len(caught) == 1 and 'incomplete registry entries' in message and 'Not installed' not in message
                             and json.loads((lists / 'registry.json').read_text()) == good
                             and (CACHE / 'parameter_files/muse_ltao.ini').read_text() == '[telescope]',
                             'sync_resource_packs: one warning with the reason, the installed pack and its registry untouched'))
        (lists / 'parameter_files.txt').unlink()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            rm.sync_resource_packs()
        results.append(check(len(caught) == 1 and 'Not installed: all' in str(caught[0].message),
                             'sync_resource_packs: nothing installed is reported, and checked again without force'))
    finally:
        rm.pooch = real_pooch

    n_fail = results.count(False)
    print(f'\n{len(results) - n_fail} / {len(results)} checks passed')
    sys.exit(1 if n_fail else 0)


if __name__ == '__main__':
    main()
