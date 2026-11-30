# NFM calibrator: June vs November audit, and where the ω Cen accuracy went

This ExecPlan follows `agents/PLANS.md`. Started 2026-11-29.

This is a living document. Keep `Progress`, `Surprises & Discoveries`, `Decision Log`, and `Outcomes & Retrospective` updated as work proceeds.

## Purpose / Big Picture

In June 2026 the ω Cen test (`development/MUSE_omega_cen.py`, calibrator prediction + astrometry fit) reported a mean peak error of
2.8-3.2 % on two cubes. By November the same test showed 7-8 %, and the working assumption was that the changes to the NFM calibrator
since June (factor calibrator, wing, anisotropic jitter, new fits, new split, ...) had degraded it. This plan (1) lists every change
between 5a32ed3 (2026-06-12, the commit of the June reports) and HEAD that touches the NFM calibrator, the PSF model or the test,
(2) measures which of them move the ω Cen result, (3) decides what to keep and what to revert.

Observable outcome: `python tests/omega_cen_prediction.py --cubes all --device cuda:1` prints the peak / FWHM errors of the installed
calibrator on the ω Cen cubes without a notebook, and `development/MUSE_omega_cen.py` gives the same numbers interactively.

## Current State (the audit)

Baseline commit 5a32ed3 (2026-06-12). "Legacy trainer" = `machine_learning/train_NFM_calibrator.py` of that commit (later
`deprecated/train_NFM_calibrator.py`).

### A. PSF model (`src/tiptorch/PSF_models/TipTorch.py`, `NFM_wrapper.py`)

Only three things change the NFM LTAO PSF for identical inputs; everything else added since June is off unless requested.

| Change | Commit | Effect |
|---|---|---|
| Jitter kernel scale: `u_max` (f_Nyq² instead of 4 f_Nyq²) and `jitter_norm_fact` ((2π)² instead of 8 ln 2) | ce1660d 07-29, cb616e9 07-30, 7aa3217 09-30, ab38631 10-08 | The same J [mas] gives a 1.334x wider kernel. `J_now = 0.7496 J_June` reproduces the June kernel exactly. Interim states: x0.5 (07-29), x2.67 (09-30 to 10-08). Parameters saved before 10-08 cannot be loaded as they are |
| Pupil-frame rework: pupil generated per observation, PSD of the WFS / DM / asterism rotated instead of the whole grid, LO basis built on the reference pupil and rotated | 6ed3159 10-16 | Needed for raw (non-derotated) frames. On-axis peak unchanged; 2D halo structure and `LO_coefs` frame differ when PupilAngle ≠ 0 |
| Tomographic reconstructor `lstsq(rcond=1e-2)` -> `linalg.solve` | b4bc7c2 10-16 | Round-off level on GPU |
| `dn` normalization `Uniform(0, 5)` -> `(50, 100)` -> `(25, 50)` | bac8deb 06-19, 71d46bd 06-25 | Physics unchanged (additive WFS noise variance); only the normalized space of fits / network outputs |
| New, off by default: wing kernel (`wing_kernel`), anisotropic jitter (`anisotropic_jitter`), cone effect, extra-error / wind-shake / tilt-filter / focus PSD terms, wind drift | e9f02bb 10-20, 4031a6a 10-29, ab38631..088dbf2 10-08..10 | None unless the wrapper is built with the flags (the calibrator bundle carries them in `model_flags`) |

Check: with the June predicted parameters and `J x 0.7496`, today's model reproduces the per-wavelength FWHM errors of the June code
on cube ADP...303 within 0.4 points ([-8.2, -3.5, 5.9, 12.5, 3.8, 2.2, -0.8] vs [-7.9, -3.3, 6.0, 12.9, 3.8, 2.2, -0.7] %).
Without the rescaling the PSFs are 8-17 % too wide.

### B. Calibrator trainer (`machine_learning/calibrators/NFM_calibrator.py`, `train_NFM_calibrator.py`)

| Item | June (5a32ed3) | Now |
|---|---|---|
| Structure | one script, globals | `NFMCalibratorTrainer` + JSON config (d6a4987 06-16, 277b219 06-29) |
| Outputs | F_ctrl, J_ctrl, r0, dn, Cn2_weights, LO_coefs (22); L0 and wind speed from the config | + L0, wind_speed_single (24, since ~06-25), + J_aniso, wing_frac_ctrl (30, since 10-20/29). Key groups in the config since 8854768 10-29 |
| Not predicted | phase bump (per-sample fit in training, 0 at inference), dx / dy (per-sample fits) | same; + fitted shared J_angle, wing shape |
| PSF model regime | isotropic chromatic jitter | + anisotropic stretch + image-frame wing (config `model`) |
| Training data | derotated PSFs, PupilAngle 0 | raw frames, per-sample pupil angle (2623540 10-21) |
| Loss | `2e4 (1200 MSE + 1.6 MAE)` + LO L2 + defocus-sign penalty | balanced asinh loss 10-11..11-28, back to legacy on 11-29 (`LO_sign_penalty` false) |
| Pretraining | plain MSE on normalized fits | per-output standardized MSE (cf6023c 10-11); Cn2 clamp 1e-6 -> 1e-3 |
| Split | `train_test_split(0.2, seed 42)` | time-grouped split stored in the cache (9538ae0 10-12): 510 groups for 534 samples, 494 singletons, so nearly random as well |
| Batching | 16, λ in 2 interleaved sets | 16 per k_c group (6ed3159 10-16), all λ at once |
| Extras | - | k-fold difficulty weights, tuning, factor calibrator (b456d82 10-13), NaN-gradient batch skip, bundles with telemetry preprocessor (1effa83 10-26) |

### C. Dataset and fits (`datasets/MUSE_STD_dataset/`, `data_processing/`)

- Features: 36 on 06-12, 31 since bac8deb (06-19): `window`, `Pupil angle`, `NGS RA`, `NGS DEC`, `Relative Flux RMS` dropped; the 31 common
  ones are numerically identical for the same dataframe.
- Scaling / imputation: June trained with an extra outlier-replacement step that inference did not reproduce; since 10-12 one
  `TelemetryPreprocessor` (scaler + iterative imputer with clipping) is stored in the bundle and applied identically in training and
  inference (verified to 1e-15). Fitted on all 588 samples in both versions.
- Samples: 525 (June) -> 534; same quality filter; 39 `k_c mismatch` samples kept with a scaled DM pitch (10-16).
- PSF cubes: same binning, cropping and unit-sum normalization; June derotated the cubes by the pupil angle (interpolation softens the
  peak), now raw frames.
- Per-sample config: unchanged except PupilAngle (no longer zeroed) and the k_c pitch.
- Fits (`STD_fitter.py`): legacy MSE+MAE loss -> balanced loss + MSE term + peak term; isotropic jitter -> stretch + wing; one start ->
  two defocus starts with selection by peak error; phase bump suppressed in 413 / 534 fits (penalty), fitted in 121; even-mode sign flip;
  77 blurry stars with L0 / wind / Cn2 frozen and LO / wing pulled to priors; MAP sigmas tightened. All 534 current fits (2026-11-19) are
  in the new regime; the June fits and dataset cache no longer exist.

### D. Inference and test chain (`tools/observations.py`, `development/MUSE_omega_cen.py`)

| Change | Commit | Effect on the ω Cen test |
|---|---|---|
| First pass of the test changed to `SimulateField(disentangle_spectra=False)` | 0f78661 10-28 | **The main one.** The background is then estimated against crude core-extracted spectra and comes out 5-10 counts too low in the blue; the flux fit inflates the sources and the stacked model peak is 20-30 % too bright at 485 nm. Cube 7388: 2.6 % -> 7.4 % for the same calibrator |
| Background counted twice in the June flow (`bg_testo = background + median(data - model)`, the model field carrying no background) and data compared with / without background depending on which line was commented | 371f5e6 06-11 | The June reports were made with a doubled background (+11..15 instead of +5..7 counts on cube 7388); it lowers the reported error (June parameters: 1.6-2.0 % with it, 5.2 % with a consistent background) |
| PSF model built without the calibrator's wing / stretch flags | until 11-29 (fixed in the working tree) | A calibrator trained with wing + stretch was applied to a model without them between 10-20 and 11-29 |
| "Predicted" cell reloads `PSF_model_predicted_*.pt` when present | - | The files of 2026-06-10..12 were still there: the cell evaluated the June parameters in the new jitter convention (PSFs 12 % too wide) instead of the current calibrator |
| Log-space term in the science-fit loss, per-source weight normalization | 0345d71 07-15, 74796b9 06-18 | Small for the astrometry-only fit (cube 7388: 8.40 % vs 8.37 %) |
| Bad-voxel masking at load | f422c8a 11-18 | Small (cube 7388: 8.9 % without vs 8.4 % with) |
| Data folder re-created on 2026-06-19 (parameter files, calibrations, weights) | - | The June reports cannot be reproduced bit for bit, even with the June code |

## Target Behavior

- `development/MUSE_omega_cen.py`: first pass disentangled, the background correction taken from the residue with the current background
  removed, the data compared without background; saved models older than the jitter convention / the installed calibrator are not reloaded
  (renamed `.stale`).
- `tests/omega_cen_prediction.py`: the same evaluation headless, one line per cube, optional `--max-peak-err` pass threshold.
- `machine_learning/calibrators/configs/NFM_calibrator_legacy_config.json`: the June regime (no wing, no stretch, June outputs, June loss)
  as a config of the current trainer, for reference runs.
- `machine_learning/calibrators/configs/NFM_calibrator_config.json` (the default): wing and anisotropic jitter disabled
  (`model.wing_kernel: false`, `model.anisotropic_jitter: false`, their keys out of `predicted_keys` / `fitted_shared_keys`). The code
  of both stays; turning them back on is the config change described in the header of `train_NFM_calibrator.py`.
- Optional seed ensemble: `"ensemble": {"enabled": ..., "extra_seeds": [...]}` in a calibrator config trains the same network with
  further seeds in the same run and stores all of them in the bundle (`N_members`, `CalibratorEnsemble` in `NFM_calibrator.py`); the
  output is the mean of the networks in the normalized output space. Direct calibrator only. Bundles without `N_members` load as before.
- `trainer.lambda_step` > 1 (PSF model run on interleaved wavelength subsets, one at a time) gives the loss and the gradients of the
  full pass at about 1 / lambda_step of the GPU memory: one network pass per batch, every wavelength counted once, gradients
  accumulated over the subsets (`NFMCalibratorTrainer.backward_batch`, `set_loss`, `set_lambda_step`).
- The installed calibrator is the 3-seed ensemble of the default config; the previous one (wing + stretch, single seed) is kept in
  `weights/NFM_calibrator_wing_aniso_2026-11-29/`.

## Non-Goals

- No change to the PSF model, the trainer arithmetic, the dataset or the fits.
- No removal of the wing / anisotropic jitter code: they are disabled in the calibrator config only (see Decision Log).
  `fitting/STD_fitter.py` and the per-sample fits still use both.

## Progress

- [x] (2026-11-29) Audit of the changes since 5a32ed3 (sections A-D).
- [x] (2026-11-29) Headless ω Cen evaluation; June code snapshot run on today's data; June parameters in today's model.
- [x] (2026-11-29) Root cause of the ω Cen degradation located in the test script (background step), script fixed.
- [x] (2026-11-29) June-regime calibrator retrained in the current code (variant A) and compared.
- [x] (2026-11-29) Seeds 43-45 of the current and of the June regime, variants with L0 / wind predicted or not, all cubes; standard-star
  validation of every run.
- [x] (2026-11-30) Seed ensembles (3 and 5 seeds) of both regimes; single-ingredient variants (no wing, no stretch, sign penalty) and
  the combined one, as 3-seed ensembles, on ω Cen and on the standard stars.
- [x] (2026-11-29) `tests/omega_cen_prediction.py` run on the 8 cubes; edited cells of `development/MUSE_omega_cen.py` run headless.
- [x] (2026-11-30) Wing + anisotropic jitter disabled in the default calibrator config; optional seed ensemble in the trainer script,
  the bundle, `load_NFM_calibrator`, `compare_NFM_calibrators.py`, `validate_NFM_calibrator.py`, `tests/test_NFM_calibrator_bundle.py`.
- [x] (2026-11-30) First 3-seed ensemble of the new default trained and installed (11:49 UTC); bundle test, standard-star
  validation, headless ω Cen test, like-for-like ω Cen evaluation.
- [x] (2026-11-30) Ensemble retrained after the re-initialization fix (members 2-3 of the first one started with the trained
  LayerNorm parameters of member 1) and reinstalled at 16:30 UTC (`lambda_step: 3`, GPU 0); a replicate of the same config and
  seeds trained in parallel (`weights/NFM_calibrator_ablation/G_rep2`); bundle test (12 pass), standard-star validation, ω Cen
  like-for-like evaluation and headless test of the installed one. Two earlier attempts were lost to other jobs on the GPUs (see
  Surprises). The first installed bundle is kept in `weights/NFM_calibrator_ablation/G_first_install/`.
- [x] (2026-11-30) Wavelength subsets of the trainer made exact; `tests/test_lambda_sets_equivalence.py` (8 checks pass: loss equal
  to 5 digits, gradients to 3e-4 for 1 / 2 / 3 subsets; 11.0 / 5.8 / 4.0 GB for 4 samples). A training with 3 subsets takes 20 GB
  and ~32 s per epoch (52 GB and 23 s for the full pass) and reproduces the epoch losses of the full-pass run to 4 digits.
- [x] (2026-11-30) `validate_NFM_calibrator.py` run headless on the installed ensemble bundle: the ensemble is loaded and gives the
  validation loss of the training log (0.356281); every cell up to the ETC section runs.
- [ ] `validate_NFM_calibrator.py`, ETC section (line ~783): fails with "Cannot merge configs with different DM pitches (k_c)", the
  validation samples are chunked in order, not per k_c group. Not caused by this work (the cell does not depend on the network),
  not fixed.

## Surprises & Discoveries

All ω Cen numbers: calibrator prediction + astrometry fit, mean over the 7 sparse wavelengths of the |peak error| of the source-stacked
7x7 cut-outs, background handled consistently (first pass disentangled, one background, data compared without it) unless stated.

- **The calibrator did not regress on ω Cen; the test did.** Cube 7388e773, installed calibrator: 7.4 % with the script at HEAD, 2.55 %
  with the consistent background (FWHM 2.4 %). In the June-style flow (doubled background) the same calibrator gives 3.15 / 4.92 / 16.10 %
  on 7388 / .303 / .337, against 3.23 / 2.79 / 16.11 % in the June reports.
- **The June parameters are not better than today's.** June predicted parameters in today's model (`J x 0.7496`): 5.16 / 2.88 / 15.84 /
  17.19 % on 7388 / .303 / .337 / .345 (mean 10.3 %); today's calibrator on the same cubes 2.55 / 4.48 / 12.84 / 14.28 % (mean 8.5 %).
- **Regimes, three seeds each (43, 44, 45), retrained on today's dataset and split.** "June regime" = no wing, no stretch, June outputs
  (L0 / wind from the config), June loss with the defocus-sign penalty (`NFM_calibrator_legacy_config.json`).

  | | 7388e773 | .303 | .337 | .871 | mean (per seed) | FWHM err | STD val. peak err (per seed) | STD val. EE2 err | val. loss |
  |---|---|---|---|---|---|---|---|---|---|
  | current regime | 3.7 | 4.7 | 13.7 | 15.8 | 9.5 (9.0, 8.4, 11.1) | 7.5 | 16.4, 16.9, 17.9 | 10.3-11.4 | 0.352-0.358 |
  | June regime | 5.0 | 7.3 | 7.5 | 7.1 | 6.7 (8.0, 6.5, 5.7) | 10.2 | 18.3, 18.7, 18.1 | 12.2-13.5 | 0.371-0.377 |
  | June regime + L0 / wind predicted (1 seed) | 5.7 | 2.0 | 11.6 | 4.5 | 6.0 | 15.8 | 17.8 | 11.7 | 0.372 |
  | current regime, L0 / wind from the config (1 seed) | 5.7 | 4.1 | 13.3 | 16.8 | 10.0 | 7.6 | 17.2 | 10.7 | 0.366 |

  (STD validation: 107 standard stars of the validation split, median |peak error|, `compare_NFM_calibrators.py`; the per-sample fits
  give 2.9 % in the current regime and 19.6 % in the June regime, since the fits were made with wing + stretch.)
  With single seeds the June regime is ~3 points better in ω Cen peak error and worse on the standard stars. The first reading of
  this (a blurrier mean PSF, no better prediction) was wrong: see the ensembles below.
- **Seed ensembles (2026-11-30): the wing and the anisotropic jitter together cost ~3 points on ω Cen.** Networks of several seeds
  averaged in the normalized output space (same outputs transformer and telemetry preprocessor); ω Cen on the five cubes with a
  consistent background (7388e773, .303, .337, .345, .871), 3 seeds unless stated.

  | Ensemble | 7388e773 | .303 | .337 | .345 | .871 | mean | STD val. loss | STD peak err | STD EE2 err |
  |---|---|---|---|---|---|---|---|---|---|
  | current regime (wing + stretch) | 3.5 | 3.7 | 14.4 | 13.9 | 15.6 | 10.2 | 0.341 | 16.2 | 10.5 |
  | current regime, 5 seeds | 3.0 | 4.5 | 11.7 | 11.1 | 13.7 | 8.8 | 0.342 | 16.4 | 11.0 |
  | no wing | 3.1 | 4.6 | 10.7 | 8.8 | 13.3 | 8.1 | 0.349 | 17.9 | 11.0 |
  | no stretch | 3.2 | 3.4 | 10.8 | 10.1 | 12.7 | 8.1 | 0.346 | 17.5 | 12.0 |
  | defocus-sign penalty on | 2.9 | 5.9 | 12.0 | 9.7 | 15.6 | 9.2 | 0.347 | 16.7 | 10.4 |
  | no wing, no stretch | 3.4 | 5.1 | 6.9 | 6.2 | 10.0 | 6.3 | 0.355 | 16.1 | 11.0 |
  | no wing, no stretch, penalty | 3.5 | 4.1 | 7.9 | 6.4 | 6.3 | 5.6 | 0.358 | 17.1 | 11.3 |
  | June regime (+ L0 / wind from the config) | 5.0 | 6.6 | 7.2 | 5.6 | 3.1 | 5.5 | 0.361 | 16.5 | 12.1 |
  | June regime, 5 seeds | 4.4 | 5.9 | 8.1 | 10.5 | 6.3 | 7.0 | 0.356 | 15.5 | 11.4 |

  The four ensembles without wing and stretch give 5.5-7.0 %, the two with both 8.8-10.2 %, each removed alone 8.1 %. The penalty
  and the L0 / wind prediction do not matter. The gain is on the blurry cubes (.337, .345, .871); the two sharp ones are equal or
  1-2 points worse. Without wing and stretch the network raises `dn` for the blurry cubes (41-42 on .871 against 34-37): the
  prediction follows the conditions more, it is not a uniformly blurrier PSF (7388e773 comes out as sharp as in the current regime).
  On the standard stars the order is reversed: validation loss 0.341 with wing + stretch against 0.355-0.361 without, EE2 error 10.5
  against 11.0-12.1 %, the same peak error. Why wing + stretch hurt on the science cubes is not established.
  An ensemble of 3 against 5 seeds of the same regime differs by ~1.5 points on this mean: that is the noise of these numbers.
- **An ensemble of 3 seeds is not reproducible to better than ~2 points on ω Cen (2026-11-30).** The installed ensemble (default
  config = "no wing, no stretch" above, seeds 43-45 trained in one run) against the test ensemble of the same config and seeds
  trained as three separate runs, same evaluation:

  | Ensemble | 7388e773 | .303 | .337 | .345 | .871 | mean peak | mean FWHM | `dn` per cube |
  |---|---|---|---|---|---|---|---|---|
  | no wing, no stretch (test ensemble) | 3.4 | 5.1 | 6.9 | 6.2 | 10.0 | 6.3 | 6.9 | 32.2 33.2 36.5 35.1 41.2 |
  | no wing, no stretch (first installed, 11:49 UTC) | 3.7 | 3.3 | 12.4 | 11.2 | 10.4 | 8.2 | 7.9 | 29.9 30.4 31.4 30.7 35.4 |
  | no wing, no stretch (replicate `G_rep2`) | 3.2 | 3.3 | 10.6 | 8.5 | 10.2 | 7.2 | 7.5 | 32.1 32.2 35.1 34.4 38.6 |
  | no wing, no stretch (**installed**, 16:30 UTC) | 2.5 | 5.5 | 8.2 | 5.9 | 9.1 | 6.2 | 5.7 | 31.8 31.5 34.1 33.1 39.3 |
  | wing + stretch | 3.5 | 3.7 | 14.4 | 13.8 | 15.6 | 10.2 | 9.2 | 30.2 28.8 30.8 30.2 34.8 |
  | wing + stretch, 5 seeds | 3.0 | 4.5 | 11.7 | 11.1 | 13.7 | 8.8 | 7.4 | 29.7 28.5 30.8 30.0 34.7 |

  The first installed ensemble predicts the `dn` of the wing + stretch ensembles, the other three a higher one on the blurry cubes
  (38-41 on .871): "the network raises `dn` on the blurry cubes without wing and stretch" holds for three trainings out of four. The same seed gives
  best validation losses of 0.3621 / 0.3638 / 0.3661 in three runs (GPU non-determinism), and the difference between trainings
  propagates to 2 points on ω Cen. Four trainings of the default config give 6.2 / 6.3 / 7.2 / 8.2 % (mean 7.0 %), the two
  ensembles with wing and stretch 8.8 / 10.2 %: the gain of dropping both is ~2-3 points, every training of the first group being
  below every one of the second. Standard stars (validation split, `compare_NFM_calibrators.py`):

  | Ensemble | val. loss | members | peak err | members | EE2 err |
  |---|---|---|---|---|---|
  | first installed | 0.3553 | 0.3661, 0.3695, 0.3605 | 16.1 | 17.0, 19.7, 16.5 | 11.2 |
  | replicate | 0.3546 | 0.3785, 0.3517, 0.3748 | 17.7 | - | 12.0 |
  | **installed** | 0.3563 | 0.3715, 0.3614, 0.3748 | 16.8 | 17.5, 16.7, 21.5 | 11.4 |

  The ensemble loss is stable to 0.002 while single members move by 0.014-0.018 (seed 43: 0.3621-0.3785 over five trainings).
  Headless test (`tests/omega_cen_prediction.py`, iterated background) of the installed ensemble, peak / FWHM error %: 7388e773
  2.54 / 2.00, .303 5.51 / 4.24, .337 8.20 / 8.59, .345 5.86 / 8.18, .871 11.82 / 5.06 (mean 6.79 / 5.61; first installed
  8.73 / 7.84, previous wing + stretch calibrator 10.56 / 6.98), .821 18.08, d33feab3 7.49, fb6f4016 6.06.
- **The GPUs are shared.** A 3-seed training takes ~65 min at ~52 GB. One run was lost on GPU 0 to a job of the same account
  (~44 GB), one on GPU 1 to a job of another user (~53 GB) that started 22 minutes into the training. The ω Cen evaluation (~75 GB)
  needs a GPU to itself. Before the change, `lambda_step` > 1 summed the subset losses (gradients lambda_step times larger before
  the clipping) and drew a new dropout mask per subset; it is now equivalent to the full pass (the user's suggestion to split the
  training into wavelength batches). The CPUs are shared as well: with two other jobs on ~65 of the 64 cores, a training with the
  default thread count stalled in the pretraining (15 min for 50 epochs); `OMP_NUM_THREADS=2` brought it back to 3 min.
- **What an ensemble buys by itself**: it lands at the mean of its members on ω Cen (no lottery: single seeds 8.2-12.2 % in the current
  regime, 6.2-8.7 % in the June one) and below every member on the standard stars (loss 0.341 against 0.352-0.357; June regime 0.356-0.361
  against 0.369-0.377; peak error 15.5-16.5 against 16.3-18.7 %). It does not remove the systematic part: the blurry cubes stay at
  11-14 % in the current regime with 5 seeds.
- **Seed scatter is as large as the regime differences.** The same cube moves by up to +-5 points between seeds (June regime, .871:
  12.2 / 7.1 / 2.0 %; current regime, 7388: 2.55 / 2.51 / 5.97 %). A single run on a single cube says little; the 2-3 % of June on two
  cubes is within this scatter of today's 2.5-4.5 %.
- **Three cubes are too sharp in the model for every calibrator, June's included**: .337, .345, .871 show +20..+30 % at 485 nm and
  model FWHM 10-30 % too narrow. All calibrators predict nearly the same parameters for all cubes (r0 0.11-0.14, J 10-18 mas,
  F ~ 1): the cube-to-cube difference is not in the telemetry features, or the network does not use it.
- **L0 / wind speed prediction is neutral on ω Cen**, although the predicted values are not physical (ground wind -0.5..2.5 m/s against
  4.5-7.3 in the headers, L0 22-28 m): the same regime with both taken from the config gives the same errors (10.0 vs 9.5 +- 1.2 %).
- **The background decides the blue end.** 5-10 counts of background move the 485 nm peak error by 20-30 %. Cubes .821, d33feab3 and
  fb6f4016 keep 2-4 counts of leftover even after the iterated correction and should not be used to rank calibrators; .871 moves from
  16.2 % (one correction) to 19.0 % (iterated).
- The interactive script silently loaded `PSF_model_predicted_*.pt` files of June: for months the "predicted" cell showed June
  parameters in a model with a 1.33x wider jitter kernel.

## Decision Log

- Decision: no legacy code branch. Rationale: the June regime is a config of the current trainer
  (`configs/NFM_calibrator_legacy_config.json`). Date: 2026-11-29.
- Decision: keep the PSF model as it is (jitter convention, pupil-frame rework). Rationale: with `J x 0.7496` it reproduces the June
  code within 0.4 points. Date: 2026-11-29.
- Decision: keep raw frames, the trainer / config / bundle structure, the stored preprocessor, the time-grouped split, the legacy loss
  (already restored on 11-29). Date: 2026-11-29.
- Decision (the user's): wing + anisotropic jitter disabled in the calibrator, not removed ("perhaps, I'll later ask you to remove
  them completely, but for now just disable them"). Rationale (the user's): the goal is peak and FWHM accuracy with the minimum
  number of parameters. Evidence: ~0.5-4 points better on ω Cen as ensembles (see the reproducibility caveat in Surprises), same
  standard-star peak error, validation loss 0.355 against 0.341, fewer predicted values. The entry of 2026-11-29 ("keep", from
  single seeds) is superseded. Date: 2026-11-30.
- Decision (the user's): seed ensembles go into the calibrator bundle, as an option ("please make ensemble training optional").
  `ensemble.enabled` is true in the default direct config (that is what is installed) and false in the factor and legacy configs.
  Date: 2026-11-30.
- Decision: ensemble members are averaged in the normalized output space and stored in one bundle with one outputs transformer and
  one telemetry preprocessor; members are re-initialized completely (Linear and LayerNorm) and trained with the full schedule
  (pretraining included). Rationale: one inference path, members independent. Date: 2026-11-30.
- Decision: leave L0 / wind speed among the predicted keys for now. Rationale: no measurable effect on ω Cen, slightly lower validation
  loss (0.352-0.358 against 0.366); the unphysical values are a reason to revisit, not evidence of harm. Date: 2026-11-29.
- Decision: fix the test instead of the calibrator: first pass disentangled, background counted once, data compared without background,
  stale saved models not reloaded; headless test added. Date: 2026-11-29.
- Decision: the installed calibrator bundle is replaced by the ensemble of the new default (superseding "left untouched" of
  2026-11-29); the previous weights folder is kept as `weights/NFM_calibrator_wing_aniso_2026-11-29/`, the ablation weights stay in
  `weights/NFM_calibrator_ablation/`. Date: 2026-11-30.

## Outcomes & Retrospective

What was achieved: the ω Cen degradation is explained (test-script background step, stale saved models, model flags) and fixed in the
test; the installed calibrator gives 2.55 % peak / 2.4 % FWHM on cube 7388e773 and 4.5 % / 6.2 % on .303, i.e. the June level. Verified
2026-11-29: `python tests/omega_cen_prediction.py --cubes all --device cuda:1` (8 cubes, 3 min each): 7388e773 2.55, .303 4.48, .337
12.84, .345 14.00, .871 18.96, .821 23.22, fb6f4016 5.60, d33feab3 3.57 %; the cells of `development/MUSE_omega_cen.py` (setup,
astrometry fit, background, metric) run headless give 2.6 % / 2.4 % on 7388e773.

What remains: 2-3 % is reached on one cube, not on all. The best ensembles (no wing, no stretch) give 3.5-8 % on the five reliable
cubes; the current regime 3-4 % on the two sharp cubes and 11-15 % on the three blurry ones. The installed ensemble (no wing, no stretch) gives 2.5 % peak / 2.0 % FWHM on
7388e773, 5.5 / 4.2 % on .303 and 6-12 % on the three blurry cubes (mean 6.8 / 5.6 % in the headless test, against 10.6 / 7.0 % for
the calibrator of 2026-11-29). Open: why the predictions stay too sharp on the blurry science cubes (candidates: the wing fraction and the stretch are predicted nearly constant and take over the blur that
`J` / `dn` otherwise carry with the conditions; combined multi-exposure cubes against single short standard-star exposures).

Lesson: the ω Cen metric is as sensitive to the background as to the PSF, and to the calibrator seed as to the regime. Comparisons
need the same background treatment and more than one seed. The single-seed comparison of 2026-11-29 led to a wrong reading ("blurrier mean")
that the ensembles corrected: regimes should be compared as ensembles.
