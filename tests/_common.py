"""
Helpers shared by the test scripts of this folder (run as `python tests/<name>.py`, which puts this folder on sys.path):
  check / finish   one [PASS] / [FAIL] line per check, then the count and the exit status;
  load_J0259       the quasar J0259-0901 with its sources A and B, as examples/MUSE_quasar_example.py sets them up.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

results = []


def check(name, ok, info=''):
    results.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f'  ({info})' if info else ''), flush=True)
    return bool(ok)


def finish():
    ''' Print the count of the passed checks and exit with 1 if any failed '''
    print(f"\n{sum(results)}/{len(results)} checks passed")
    sys.exit(0 if all(results) else 1)


def load_J0259(device, **kwargs):
    ''' MUSEObservation of J0259-0901 with the sources A and B and its PSF model built; kwargs go to MUSEObservation '''
    from tiptorch._config import project_settings
    from tools.observations import MUSEObservation
    D = Path(project_settings['MUSE_data_folder']) / 'quasars' / 'J0259'
    ob = MUSEObservation(D / 'MUSE.2024-12-05T03_15_37.598.fits.fz', D / 'J0259-0901_all.fits', D / 'J0259-0901_all.pickle', device=device, **kwargs)
    ob.verbose = False
    ob.DetectSources(nsigma=35, threshold='auto')
    ob.NameSources({0: 'A', 1: 'B'})
    ob._ensure_model()
    return ob
