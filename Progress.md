# Progress

## 2026-11-03 — Plan finalization

Status: DESIGN_FINAL for EXP-2026-001; no synthesis implementation or training.

| Work | Evidence / status |
|---|---|
| Active experiment design | REPRODUCTION_PLAN.md finalized; older plan preserved under ignored data/ |
| Experiment card | experiments/registry/EXP-2026-001.md created, with technical endpoints and controls |
| User scope | Pre-op T1ce + supplied mask + text -> synthetic post-op T1ce + mask; templates first |
| Prior technical inventory | 40 patients / 120 visits / 600 MRI / 120 masks; scope limits recorded in private QC artifacts |
| Pair alignment | Header audit exists; anatomical/registration execution gate remains pending |
| Review fixes | Inference-safe target-to-pre frame, train-only calibration, FOV isolation and timing uncertainty recorded |
| Metrics | Primary technical ROI-MAE effect, safety/representation gates and explicit oracle-text arm specified |
| Data governance / hardware | Actual applicable terms, approved training storage and real GPU environment not independently verified |
| Model and outcome evidence | NOT RUN: no model checkpoint load, training run, generated validation or clinical comparison |

Numerical advancement thresholds are engineering study choices, not clinical
importance cutoffs. No clinical benefit, successful experiment or data-substitution
result is claimed. The broader AGENTS.md protocol remains authoritative.

Next smallest step: execute the approved preflight and private manifest/split,
then source-foreground/geometry and mask-representation checks. No costly training,
external service or public release is launched by finalizing these documents.

Validation completed: UTF-8, revised-text whitespace, Markdown fences and local
links checked across five documents; plan/card parameter consistency passed;
archived source SHA256 verified; historical section preserved. Independent method
and metric reviews were incorporated, including per-seed representation gates,
threshold-first lesion matching, valid target support and missing-case safeguards.
Git diff whitespace check passed. No new model/registration/GPU tests were run;
baseline comparison and clinical outcomes remain NOT MEASURED.

## 2026-11-03 — Implementation, Stages 0–2 (training data only)

Status: implementation in progress. No model training, generation, validation
or test scoring. All outputs are private under ignored `data/RHUH-GBM/synthesis/`.

| Work | Evidence / status |
|---|---|
| Viewer background fix | `rhuh_qc/intensity.py`: background = border mode covering >=90% of the border AND whole-volume mode. Used by the browser viewer, the matplotlib viewer and oblique display fill. One existing test oracle updated from the old nonzero rule. |
| Code | `rhuh_synthesis/`: manifest, split, geometry, registration, data (export), controls, text, codec, representation, evaluation, model, sampling, training, provenance. Tracked config `configs/experiments/EXP-2026-001.json`; thin scripts under `scripts/`. |
| Manifest | 40 patients, 0 problems, no exact voxel duplicates; matches earlier probes (13 ID-3-positive; 39 same-grid; 9 pre-op scanner changes; calendar days 0–1/2/3 = 37/2/1; 19 exact-zero brain voxels). First build with a 0.99 border fraction rejected 7 valid volumes; it is kept under `manifest/superseded/` and was never used. |
| Split | Frozen once: 28/6/6, ID-3-positive 9/2/2, scanner-differs 5/2/2, seed 2026, 9 development cases pinned to train. Patient assignments and split SHA256 are private. |
| Registration (train) | 28/28 processed. The one different-frame pair failed in run r1 (initialization bug) and was re-run as r2. Median brain-outline Dice 0.909 -> 0.964; median far-region correlation 0.17 -> 0.69. Target resampling kept every ID-3 3D component count (<=5 voxels changed). 5/28 flagged by a DRAFT rule, including two rigid local minima and the different-frame pair (native pre-op vs atlas-scaled post-op). Patient-level details stay in the private QC files. |
| Copy controls (train) | Primary-ROI MAE for copy: median 0.159 over 25 usable pairs (0.084–0.344). Stable ROI is NA for 23/28 under the frozen full-support rule: median 0.18% (max 3.0%) of stable-ROI voxels lack target support, all in inferior slices. |
| Representation gate | Code and tests ready; NOT RUN. SD 1.5 VAE weights are not on this machine; downloading them accepts a model license (user decision). |
| Model adapter / sampler | 4->11-channel conv_in expansion and four-channel two-stream CFG sampler, CPU-tested with tiny random models, including mutation checks. No author checkpoint loaded; no GPU run. |
| Training loop | Feature cache (frozen VAE/CLIP once), `train_step` with reference text dropout and fresh posterior/noise/timestep draws, gradient accumulation, exact checkpoint/resume. CPU-tested with tiny random models, including bitwise resume equality. No real VAE, CLIP or checkpoint used. Gap: checkpoints carry no fingerprint of the feature cache. |
| Policy and runner | `rhuh_synthesis/policy.py` freezes the registration acceptance policy from training review and applies it automatically to held-out roles. `notebooks/RHUH_GBM_Reproduction.ipynb` is a thin runner: every code cell dry-ran with its safe defaults. |
| Tests | Local suite: 175 passed, 5 subtests. Tests stay Git-ignored; each data run stores a read-only tests snapshot plus SHA256. ruff not installed; lint not run. |

Decisions taken later on 2026-11-03 (see Event.md): acceptance policy frozen
(24 usable training patients, 7 with residual tumor), stable-ROI coverage rule amended
(5% cap; copy controls v2 score all 24 patients), SD 1.5 license accepted, and
RHUH-derived files allowed on Google Drive/Colab (user-attested).

Validation export under the frozen policy: 3/6 accepted, 3/6 quarantined
automatically (1 accepted patient has residual tumor). Code is on the fork's
branch `exp-2026-001-implementation`; Colab runner `notebooks/RHUH_GBM_Colab.ipynb`.

First Colab run (2026-11-03): GPU confirmed (RTX PRO 6000 Blackwell, 96 GB;
torch 2.11 cu130 supports it); Drive sources match the manifest (160/160);
local tests 177/178 on Colab (one root-permission test artifact, fixed).
Representation gate v1 (256 px, scalar codec): FAIL on every path. ID-3 Dice
0.24, lesion recall 0.34, spurious ID 3 0.105 mL, invented ID 1 3.9 mL per patient.

Representation fallbacks implemented and preregistered (512_scalar, 256_class_rgb,
512_class_rgb; first passing variant selected). Local suite: 187 passed, 5 subtests.

Fallback gates on Colab: none passed. Best was 512_class_rgb (Dice 0.859 vs 0.90;
recall, spurious ID 3 and ID 1 all pass). The crop192_512_class_rgb addendum is
implemented; local suite 191 passed, 5 subtests.

Representation gate PASSED for crop192_512_class_rgb (Dice 0.943, lesion recall
0.971, 13/14 lesions, no spurious ID 1/ID 3, 24/24 patients covered); selected.

Data/cache/sampler path switched to the selected representation; MRI map-back
rule fixed. Resampling-only floor: MAE ~0.009 in R_p and S_p. Stage 3 checks
are implemented and CPU-tested.

Stage 3 on Colab: strict checkpoint load passed (0 missing/unexpected, 946 M
parameters); real-data step, gradients, frozen encoders, checkpoint round trip
and sampler wiring passed. Adapter equivalence difference was 0.0024
(likely TF32); to confirm with TF32 off. Profile: bf16 microbatch 4 pairs, 70 GiB
and 0.48 s per microbatch.

Stage 4 prepared (user-approved), NOT RUN:
- Preregistered config block `stage4_overfit`.
- bf16 option in the training loop.
- TF32-off adapter preflight.
- `rhuh_synthesis/overfit.py`, CPU-tested.
- Colab runner `notebooks/RHUH_GBM_Colab_stage4.ipynb`.
The local dry run selected 16 training slices: 4 ID 3, 4 labelled without ID 3,
8 label-free, all with full target support. One ID-3 patient was skipped
because it could not supply two label-free slices. The notebook glue ran end to
end on CPU with tiny random models.

Stage 4 r1 on Colab (commit 6b0a271): ITERATE by the preregistered checks.
- Preflight passed: the adapter is exact with TF32 off.
- Training was stable and the fixed-noise loss fell 19x (image) and 60x (mask).
- Generations do not follow their own pre-op inputs: matched vs shifted-input
  image MAE 0.1387 vs 0.1389; label-free slices got 1,080 mm2 of labels on
  average; the added adapter weights barely moved (mean |w| 4.4e-4).
- PNG grids: masks are copies of training masks (often the wrong slice's);
  generated MRI are blurry brain shapes or flat gray fields, mostly without the
  black background. Likely cause (untested): the model reads what it needs from
  the noisy input during training, so the conditioning was never needed; that
  information is absent when sampling from pure noise. Details in Event.md.

Stage 4 r2 prepared (user-approved), NOT RUN.
- It repeats the r1 training unchanged, then runs diagnostics on the step-500
  model (config block `stage4_r2_diagnostics`):
  - an oracle start from the leftover signal at t = 981;
  - partner reliance (loss with the other stream clean);
  - guidance 1 and 3;
  - whole-slice, background, foreground, retrieval and image–mask metrics.
- Runner: `notebooks/RHUH_GBM_Colab_stage4_r2.ipynb`.
- The pure-noise generation path is bit-identical to r1's (CPU test).

Stage 4 r2 on Colab (commit de6b0d4, 2026-11-04): r1 reproduced; ITERATE.
- From its own target's leftover signal at t = 981 (oracle), the model renders
  image and mask almost exactly: whole-slice MAE 0.016 vs 0.245 from pure
  noise, own target retrieved 13/16, ID 3 found 4/4, label-free slices empty.
- From pure noise, 14/16 generations collapse toward the same two training slices.
- Neither separate per-stream timesteps nor guidance explains the failure.
- The failure is at the start of sampling: nothing slice-specific steers it.

Stage 4 r3 prepared (user-designed), NOT RUN.
- It repeats the training, then starts the image stream from the own post-op
  target (oracle), the own pre-op image, or a wrong patient's pre-op image.
- The mask stream starts from pure noise in every arm. Config block
  `stage4_r3_init_sources`.
- Runner: `notebooks/RHUH_GBM_Colab_stage4_r3.ipynb`.

Stage 4 r3 on Colab (commit 4943d15): preregistered verdict
`image_anchor_insufficient`.
- The pre-op image start nearly matched the oracle image start (whole-slice
  MAE 0.026 vs 0.023, pure noise 0.239; right patient 14/16 vs 15/16, post-hoc).
- Masks from pure noise matched their own slice on 7/16 only.
- Step-500 UNet weights are saved on Drive, so sampling-only tests need no
  retraining.

Stage 4 r4 prepared (user-approved), NOT RUN.
- Sampling only from the saved r3 weights.
- Compares starting both streams from the pre-op pair against the pre-op
  image alone, the oracle post-op pair and a wrong patient's pre-op pair.
- Config block `stage4_r4_pair_start`; runner
  `notebooks/RHUH_GBM_Colab_stage4_r4.ipynb`.

Stage 4 r4 on Colab (commit 3fde76b): `preop_pair_start_justified`.
- Starting both streams from the noised pre-op pair nearly matches the oracle:
  whole-slice MAE 0.019 vs 0.016; right patient 15/16 for images and masks;
  label-free slices empty.
- The wrong-patient control drops to 7/16.
- The pre-op-pair start is now a declared Stage 5 sampling arm next to pure
  noise.

Next smallest steps:
1. User decision: close Stage 4 by a documented deviation (every computable
   check passes post hoc with the pre-op-pair sampler), or repeat Stage 4 with
   that sampler declared from the start.
2. Draft and preregister the Stage 5 pilot for approval: 1,000 steps on all
   training slices, both samplers, validation patients only.
2. Stage 5 (1,000-step pilot) needs a Stage 4 PASS, or an approved deviation.
3. Optional: an affine registration variant (policy v2) to recover quarantined pairs.

## 2026-11-03 — Git hygiene

Added /graphify-out/ to .gitignore at the user's request. Verified the directory
is ignored, has no tracked files and no longer appears in git status. The focused
whitespace check passed. No model or dataset files were changed in this step.

## 2026-11-04 — Text control and caption check prepared

Prepared at the user's request, NOT RUN:
`notebooks/RHUH_GBM_Colab_text_control_captions.ipynb`, config block
`text_control_captions_v1`.
- Test A checks whether the class text steers the generated mask under the
  pre-op-pair start.
- Test B records what two open VLMs say about pre-op slices and whether it
  fits CLIP's 77 tokens.
About 25 minutes on Colab, no training. Next: run it and review the results
before Stage 5.

## 2026-11-05 — Text control and caption check result

Colab run of commit 9ceac13, 10 minutes, no training.
- Test A: class text does not yet control the mask (20/32 counterfactual, threshold
  24). Post hoc, only 4/32 also keep the right patient: text mostly selects a
  memorized pair. Shown only on 16 memorized slices.
- Test B: sentence captions exceed CLIP's limit on 5-6 of 16 once in the template.
  Captions contain frequent errors, and the keyword check was unreliable. Pre-op
  captions carry no information about the outcome.

Next smallest steps:
1. User decisions: how to close Stage 4; the Stage 5 plan, including a
   counterfactual text check on validation patients.

## 2026-11-05 — Stage 5 pilot implemented, not run

Stage 4 is closed as a documented deviation (user decision; see Event.md). The
Stage 5 plan is fixed in config block `stage5_pilot`.

Implemented: `rhuh_synthesis/pilot.py`, `notebooks/RHUH_GBM_Colab_stage5_train.ipynb`
and `notebooks/RHUH_GBM_Colab_stage5_eval.ipynb`.
- Local tests: 300 pass, 18 of them new. All 52 deliberate code breaks are caught, after
  one test was sharpened.
- CPU smoke runs with tiny random models and real exports: part 1 passed. Part 2 passed
  generation (stubbed), the out-of-memory fallback and resume; its scoring, grid and
  record cells were still running at this commit.
- No real training, generation or GPU run yet, so there is no model result.

Next smallest steps:
1. Run part 1 on Colab (about 75 minutes), then part 2 with the same `RUN_TAG` (about
   2 hours, resumable).
2. Review the reading and the grids. `replication_justified` still needs a go-ahead
   for Stage 6; `iterate` records the failed checks and declares one change.

Update after commit 8109c4b: part 2's CPU smoke finished and passed (scoring, grids,
record, no patient IDs in the shareable block). With a stand-in stack of 60% target and
40% pre-op image, the V3 primary MAE came out at 0.0748, against about 0.0746 expected,
which checks the mapping back to the 1 mm frame on real validation data. This run used
the reading code from before the matched-copy check was added; that check has unit
tests and was re-run on this smoke record.

## 2026-11-05 — Stage 5 r1 stopped by a Drive write; fixed for r2

r1 stopped during training when the step log could not be written to Drive (cause not
verified). No trained result exists. Both notebooks now write to local disk first and
copy to Drive, so a Drive failure does not stop a run. Unit tests and a static check
pass; the changed notebook lines have not been executed.

Next smallest step: run part 1 with `RUN_TAG = "r2"`, then part 2 with the same tag.

Update: Stage 5 outputs on Colab now go to `MyDrive/EXP-2026-001_stage5/<RUN_TAG>/` in the
Colab account's own Drive. That account reaches the data through a shortcut to a folder it
does not own. r1 lost its folder there, and the cause is still not verified. The next step
is unchanged: run part 1 and then part 2 with `RUN_TAG = "r2"`.

Update: Stage 5 outputs now go through the Drive API to
`RHUH-GBM/synthesis/EXP-2026-001/stage5_runs/<RUN_TAG>/`, by folder ID and confirmed by
server MD5 (`rhuh_synthesis/drive_api.py`). Tests use a fake Drive server. The real API
path first runs in the preflight at the start of part 1, before any GPU time. Next step
unchanged: run part 1 and then part 2 with `RUN_TAG = "r2"`.

## 2026-11-05 — Stage 5 r2 part 1 reviewed

Training and previews finished without failures; part 2 has not been run. On unseen
patients the model keeps the coarse shape (correlation +0.77) but invents the anatomy
(fine +0.06, pre-op copy +0.51), with brain MAE 0.140 against copy 0.082. Slices it trained
on often come back well, so anatomy comes from memory, not from the pre-op input. Preview
level and post hoc; see Event.md.

Next smallest steps:
1. User decisions: whether to hold part 2, and whether to run a short GPU diagnostic without
   training on the r2 weights (own against wrong pre-op channels, guidance sweep).
2. If the pre-op channels turn out to be ignored, test a higher learning rate for those
   channels only, as one declared change.

## 2026-11-17 - LUMIERE read-only inventory (Phase 2, step A1)

The researcher reported that the full LUMIERE release is on Drive at `MyDrive/LUMIERE`. Before any LUMIERE data enter
the pipeline, a read-only listing checks what is actually there against the public v202211 tables.

- Added `rhuh_synthesis/lumiere.py`, `scripts/audit_lumiere.py` and `notebooks/LUMIERE_Colab_inventory.ipynb` on
  branch `lumiere-onboarding`. The tool lists folders and file sizes only, never opens images, never writes to the
  dataset folder, and prints counts without patient or study names. It uses the public tables only when their SHA-256
  matches v202211.
- Pairing rule: per patient, the first Post-Op study and the latest Pre-Op study before it; tiers by week gap (same
  week, next week, two or more weeks).
- Found in the public tables: three rated study names (`week-000`) do not exist in the release, which names those
  studies `week-000-1` and `week-000-2`. The tool maps a missing rated name onto the patient's only unrated release
  study in that week and reports the count. With the mapping, the same-week tier has 44 patients and 44 T1ce pairs, 36
  of them with all four sequences and DeepBraTumIA outputs on both sides. The 41 T1ce pairs quoted on 2026-11-16 missed
  these three.
- Tests, local only: `python -m pytest -q tests/test_lumiere_inventory.py`, 9 passed. A fake tree built from the
  public completeness table reproduces the release counts, and the scan leaves the tree unchanged. Lint not run: ruff
  and pyflakes are not installed.
- Next: the researcher runs the notebook and sends back the printed summary. The LUMIERE data card follows from the
  real counts. The Phase 2 plan is still a draft with decisions pending.

## 2026-11-17 - LUMIERE inventory result

The researcher ran `notebooks/LUMIERE_Colab_inventory.ipynb` (commit 77824f1) on `MyDrive/LUMIERE`. The listing took
159 s. Only counts were returned; the full listing stayed on the Colab runtime.

- The public tables on Drive match v202211. 91 patient folders: 85 under `MRI_data_and_auto_segmentation/Imaging` and
  6 only under `re-mask images`, with no duplicates. 639 study folders, 24,611 files, 31.48 GiB, no zip, no empty file.
- 2,487 image files (CT1 632, T1 617, T2 626, FLAIR 612), the number the dataset paper reports. DeepBraTumIA and
  HD-GLIO-AUTO outputs are present in 599 studies, also as reported.
- Every release pair is on Drive. Same week: 44 patients, 44 T1ce pairs, 36 with all four sequences and DeepBraTumIA
  outputs on both sides. Next week: 23, 23 and 21. Two or more weeks: 24, 20 and 14.
- Open: 630 of 638 release studies match a folder by name, and 9 folders are not in the release (one with an
  unexpected name); the pair counts are unaffected. There are about 560 more files than the readme layout predicts
  (2,487 + 599 x 36 = 24,051), not yet identified. Whether any mask under `re-mask images` was edited is unknown.
- Next: a read-only follow-up cell identifies these and matches DeepBraTumIA label IDs to tissue names through
  DeepBraTumIA's own volume file.

## 2026-11-17 - LUMIERE follow-up checks and old notebooks

The researcher pointed to `notebooks/old_notes/` (the August to October download, preparation and QC notebooks) and
ran a read-only follow-up cell. Findings from the saved outputs and the cell, counts only:

- DeepBraTumIA label IDs: 1 enhancing, 2 necrotic or non-enhancing (it also covers the cavity after surgery), 3 edema.
  The old QC notebook matched them to DeepBraTumIA's own volume files in 526 of 526 fully labelled studies, and its
  image checks agree. LUMIERE's DeepBraTumIA radiomics table names labels 1 and 2 the other way round.
- The 8 release studies missing by folder name belong to one patient whose folders in the release zip are named about
  6 weeks earlier than in the completeness table; the rating table names its post-op scan a third way. The zip MD5
  matched Figshare, so the inconsistency is in the release. That patient's pair is excluded.
- The extra folder and the 560 extra files are a nested duplicate of one `re-mask images` patient (14 studies of 40
  files) inside a patient folder. Every release study also exists at its normal place.
- DeepBraTumIA's native-to-atlas transforms are linear (a composite holding one matrix-plus-offset transform) in 60 of
  60 sampled studies, so the atlas copies are not deformably warped.
- DeepBraTumIA's post-op labels are not usable as targets: after the old notebook's blood-removal rule, 14 of 79
  complete-resection studies keep more than 1 ml of enhancing label, and 9 of 36 partial-resection studies keep 0.175
  ml or less. Native scans vary in slice thickness; the atlas copies are uniform 1 mm.
- Next: the LUMIERE data card.

## 2026-11-17 - LUMIERE data card drafted; Phase 2 plan revision 2

The researcher took two decisions on LUMIERE. The next-week and later tiers are not used in this phase. No post-op
voxel label on LUMIERE becomes a training target until it passes a test against the expert ratings; this covers
DeepBraTumIA's post-op masks and our own labeller. Pre-op DeepBraTumIA masks are kept, with a cross-check against
HD-GLIO-AUTO.

- `PHASE2_PLAN.md` is now revision 2 (still a draft): same-week tier only, Package B turned into a labeller test
  against the expert ratings, run E3 supervising only the image stream on LUMIERE rows unless that test passes.
- `experiments/registry/EXP-2026-005.md` drafted as the LUMIERE data card. Status DRAFT; nothing in it has run. Its
  thresholds are proposals listed in a decision table for the researcher.
- Counts from the public tables, matching the Drive inventory: of the 44 same-week pairs, 36 have a pre-op
  DeepBraTumIA mask (27 complete and 9 partial resections by expert rating). The other 8 lack a pre-op sequence, so
  neither tool produced a mask; they are not used.
- Recounted from the RHUH QC tables for the card's reference: the frozen registration rule alone passed 23 of 28
  training pairs and 3 of 6 validation pairs; the 24th accepted training pair came from the overlay review.
- Checked in the dataset paper: it says DeepBraTumIA registers to an atlas and does not say whether that registration
  is rigid. The transform files decide; this is step 3 of the card and is not done.
- No code was written or run. Tests: none needed.
- Next: the researcher's answers to the card's decision table. Then the pair files are copied to the laptop and the
  manifest and geometry check follow.

## 2026-11-21 - LUMIERE data card: the researcher's answers; geometry and sample tool

The researcher went through the card's decision table. Approved: the cohort of 36 same-week pairs and the pre-op mask
flag rule. Questions on the rest; the card records the state of each decision.

- Where it runs, revised: the full run is on Colab against Drive. Every step is CPU work (the registration is
  SimpleITK on the CPU), so a GPU runtime is not needed. Four pairs (3 complete and 1 partial resection, seed 2026) go
  to the laptop so the code is tested on real files first; these four patients are pinned to training.
- Thick-slice rule, checked against RHUH: in RHUH's DICOM headers (one header per series) the T1ce series are 3D with
  slices of 2 mm or less in 79 of the 80 pre-op and post-op scans; one post-op scan is a 2D scan at 5 mm. T1ce was
  told from T1 by the series name in 37 of 40 patients per visit and by being the only 3D T1 series in 3. The 2-mm
  limit therefore keeps LUMIERE inside RHUH's range. Which role the one 5-mm RHUH scan has was not looked up.
- Added `rhuh_synthesis/lumiere_pairs.py` and `notebooks/LUMIERE_Colab_pairs_geometry.ipynb` (card steps 1 and 3,
  read-only): the eligible pairs, the scale of DeepBraTumIA's atlas transforms, native and atlas T1ce header geometry,
  and a tar file of the four sample pairs. The summary holds counts only. No rule is applied by the tool.
- Tests, local only: `python -m pytest -q tests/test_lumiere_pairs.py tests/test_lumiere_inventory.py`, 16 passed.
  A fake tree built from the public completeness table gives 36 eligible pairs (27 complete, 9 partial). Lint not
  run: ruff and pyflakes are not installed. The tool has not run on the real data.
- Open: the split (the researcher asked about training on all LUMIERE pairs with RHUH as the only validation), the
  fallback below the gate (unpaired use of LUMIERE post-op scans), and the post-op mask handling (not answered).
- Next: the researcher runs the notebook and sends back the geometry summary; the four-pair file goes to
  `data/LUMIERE/` on the laptop.

## 2026-11-21 - Phase 2 plan revision 3 approved; nothing is implemented yet

The researcher brought a literature survey and asked whether the current approach is suitable. Its main advice (a
procedural step sets geometry and labels, a learned model renders appearance, 2D with pretrained parts) is the design
`PHASE2_PLAN.md` already has. The plan is now revision 3 and approved; the decisions are in Event.md.

- Added to the plan as items 9 to 12: a sampler arm with the mask held fixed to the scenario; labelled pre-op scans
  as extra training rows (the researcher's choice: RHUH and LUMIERE pre-op scans, not MU); a memorization check; a
  second real test set of LUMIERE patients kept out of all training.
- Counted for item 10 on the 24 accepted RHUH training patients: 1,086 of 3,720 slices carry a pre-op enhancing label
  (24 of 24 patients, 596.5 ml) against 127 post-op (7 of 24 patients, 6.1 ml).
- Read in the code for item 9: training draws a separate timestep for the image row and the mask row, and the
  sampler uses one timestep for both, so a fixed-mask arm needs a sampler option and no retraining. How strongly the
  image follows the mask stream has not been measured.
- `EXP-2026-005.md` now records the two rules that concern LUMIERE patients: the 55 patients outside the eligible
  cohort enter no training, and pre-op scans of training-role patients may serve a later card.
- No code was written and nothing was run. The researcher asked to be asked before implementation starts.
- Blockers: the geometry notebook has not been run yet, and the four-pair sample file is not on the laptop; who
  implements packages C and D is not decided.
- Next: ask the researcher for the start of each package when its inputs are in place.

## 2026-11-21 - LUMIERE geometry result: atlas copies are rigid; 33 pairs remain

The researcher ran `notebooks/LUMIERE_Colab_pairs_geometry.ipynb` (commit 35d9ec4) on Colab and put the 4-pair sample
on the laptop. Only counts came back from Colab. Details are in `experiments/registry/EXP-2026-005.md`, step 3.

- All 72 studies of the 36 eligible pairs were read; none failed. Every DeepBraTumIA `ct1.tfm` holds one linear
  transform with all singular values equal to 1 (five decimals). By the card's route rule the atlas copies are used:
  182 x 218 x 182 at 1 mm, one grid for all 72 studies.
- Checked a second way on the 4 sample pairs (8 studies): DeepBraTumIA's mask moved to atlas space with the inverse
  of the stored transform matches its atlas mask with Dice 0.993 to 0.999, and label volumes agree within 0.03 ml
  (without the transform, 0.00 to 0.78). So the atlas copies are rigid resamplings and keep mm and ml.
- Native T1ce: 68 studies have no voxel side above 1.05 mm, 4 studies in 3 pairs have a side above 2 mm, none in
  between. The thick-slice rule excludes those 3 pairs: 33 remain. Their split by expert rating was not printed.
- Seen on the sample, not yet a rule: brain volume differs between atlas copies and released native scans by -2% to
  +10% (DeepBraTumIA's skull stripping against HD-BET's). HD-GLIO-AUTO's native masks lie on the native T1ce grid;
  DeepBraTumIA's native masks cover the same box with the axes stored in another order in 6 of 8 studies. The card's
  step 4 now compares the two tools' masks in atlas space.
- The sample file's SHA-256 matches the one printed on Colab. Size of the files of all 36 pairs: 1.63 GiB.
- Next: the researcher confirms the two outcomes (atlas copies; 33 pairs) and decides on the LUMIERE development set
  and on starting Package A steps 2 and 4 to 7.

## 2026-11-21 - LUMIERE export implemented and tested on the 4-pair sample

The researcher confirmed the geometry outcomes (atlas copies; 33 pairs after the thick-slice rule), kept the LUMIERE
development set, approved the start of the rest of the LUMIERE step, and asked Claude to take the scaffold and
sampler work (plan packages C and D) as well.

- Added `rhuh_synthesis/lumiere_export.py`, `configs/experiments/EXP-2026-005.json` and
  `notebooks/LUMIERE_Colab_export.ipynb`: manifest, mask check, split, registration control and export for the
  eligible pairs, reusing the frozen EXP-2026-001 registration, frame and acceptance rule v1 unchanged. Exports hold
  `post_label_unverified` in place of `label`. Records go to `MyDrive/LUMIERE_derived/EXP-2026-005/<run>` through the
  Drive API.
- One shared change: `data.load_visit` renumbers label IDs when a manifest label record carries `id_map`. RHUH
  manifests have none; the RHUH registration, manifest, split, policy, geometry and Drive tests all pass after it.
- Found while running the code on the real sample: HD-GLIO-AUTO's released native masks are stored flipped along two
  array axes relative to their headers in all 8 sample studies (Dice 0.00 with DeepBraTumIA as stored, 0.54 to 0.90
  flipped). The native T1ce alone confirms the flipped reading: T1ce robust z in its brightest label is 0.98 to 2.50
  flipped against -0.30 to 0.50 as stored. The mask check now chooses one reading for all studies from that image
  evidence and stops below 90% agreement. This is a change to the card's step 4, pending the researcher's
  confirmation.
- Development run on the 4 sample pairs (laptop CPU, 155 s, not a record): pre-op enhancing Dice between the tools
  0.66 to 0.87, none flagged; both shuffle controls rejected every shuffled pair; all 4 real pairs accepted by rule
  v1 (far correlation 0.18 to 0.30 before and 0.61 to 0.84 after registration, outline Dice 0.957 to 0.966).
- Chosen as announced: the foreground of a LUMIERE export is DeepBraTumIA's skull stripping, carried by the atlas
  copies. On the 4 sample pairs its brain volume changed by at most 3% from pre-op to post-op, against up to 9% for
  the released HD-BET masks.
- Tests, local only: `python -m pytest -q tests/test_lumiere_export.py tests/test_lumiere_export_drive.py`, 11
  passed. Lint not run: ruff and pyflakes are not installed.
- Next: the researcher confirms the HD-GLIO-AUTO reading and runs the notebook on Colab (CPU). Claude writes the
  card for the scaffold and sampler work and shows it before any code.

## 2026-11-21 - EXP-2026-008 drafted (scaffold, residual rule, localized sampler)

Card `experiments/registry/EXP-2026-008.md` covers plan packages C and D, now Claude's. Nothing is implemented. It
reuses the source anchoring and one-patient wiring checks of Codex's EXP-2026-004 and drops its mesh arms.

- Scaffold: the dark fill of the pre-op core measured on 2026-11-17. Recomputed from the saved results: mean paired
  gain over a copy 0.027 (95% patient bootstrap 0.019 to 0.035), lower in 23 of 24 accepted training patients. The
  CPU check C4 must reproduce it with the new code.
- Residual rule: 1 to 5 pieces of the pre-op enhancing rim, 0.2 to 1.8 ml in total, keeping pre-op intensities.
- Sampler: per-step source anchoring outside the edit regions, and the fixed-mask option of plan item 9.
- Wiring test: one RHUH training patient chosen by rule (median core among the accepted development cases), 12
  slices, 8 arms, seeds 11, 22 and 33, on the r2 weights.
- Next: the researcher's review of the card; Codex's review requested through the researcher.

## 2026-11-21 - EXP-2026-005 ready for the full run

Every decision the run needs is taken: decision 9 (HD-GLIO-AUTO reading) was confirmed today.

- Next: the researcher runs `notebooks/LUMIERE_Colab_export.ipynb` on a Colab CPU runtime with run tag r1 and sends
  the SUMMARY block.
- Stops built into the run:
  - It halts with an error, which shows vote counts only, if no HD-GLIO-AUTO reading or enhancing label ID gets 90%
    of the pre-op votes.
  - It stops on purpose, with a summary, if the shuffled mask control or the registration control fails.
- Gate A (24 accepted pairs) is reported in the summary.
- Not known before the run: the native T1ce orientations of the cohort. The geometry run counted only the atlas
  grids, and the 4 sample patients were all PIR. The vote shows whether other orientations behave like the sample.

## 2026-11-22 - EXP-2026-005 run r1 done: 27 accepted LUMIERE pairs (21 training, 6 development)

- Gate A passed (27 of 24 needed). Both controls behaved. The card's outcome rule gives PROMOTE. Run evidence is in
  the card.
- Real pairs after registration: far correlation median 0.852 and outline Dice median 0.973; 0 export failures.
- Open: up to 5 mask exclusions may be artifacts of the one-reading rule for HD-GLIO-AUTO's files.
- Next, for the researcher to choose:
  - a read-only diagnostic of the 5 exclusions;
  - approval of EXP-2026-008 (scaffold and sampler).

## 2026-11-22 - Read-only check of run r1's exclusions ready; EXP-2026-008 implementation starts

- `notebooks/LUMIERE_Colab_reading_check.ipynb` is ready for the researcher (Colab CPU, read-only, counts only).
- Local tests: `python -m pytest -q tests/test_lumiere_reading_check.py`, 6 passed. These include a synthetic patient
  whose files are stored unflipped: the check recovers it and still excludes the genuinely disagreeing one.
- On the laptop's 4-pair dev run the check reproduced that run's Dice exactly: all PIR, flips identical, Dice 0.0
  when read as stored.
- Next: the researcher runs the check and sends the DIAGNOSTIC block. Claude starts EXP-2026-008 with C1 to C4.

## 2026-11-22 - EXP-2026-008 package C done; Gate C passed on RHUH

- Code: `rhuh_synthesis/scaffold.py` (scaffold, residual pieces, regions, start mask, slice classes, C4 check) and
  `scripts/scaffold_check.py`.
- Tests: `python -m pytest -q tests/test_scaffold.py`, 10 passed (local only).
- C4 run `c4_rhuh_v1` (laptop CPU, 24 accepted RHUH training patients):
  - scaffold gain over a copy 0.0271 [0.0190, 0.0357], lower in 23 of 24;
  - no-residual patients 0.0312, lower in 17 of 17;
  - the old recipe reproduces 0.0268 exactly.
- Waiting:
  - the LUMIERE part of C4 needs settled training-role pairs (reading check pending);
  - Codex's review of the card goes through the researcher.
- Next: D1 sampler extension with CPU tests, then the D2 wiring notebook for Colab.

## 2026-11-22 - Reading check done: 3 of r1's 5 mask exclusions are reading artifacts

- The flip of HD-GLIO-AUTO's files follows the native orientation: flipped for the 30 PIR pre-op scans, unflipped
  for the 3 LPS ones.
- Read as stored, the 3 LPS pairs agree with DeepBraTumIA (Dice 0.73 to 0.89). The other 2 exclusions are genuine.
- Blocker: the researcher's decision on a revised run with a reading per orientation group (new run tag and split).
- Next: on approval, change the rule in `lumiere_export.mask_check`, test it, and hand over a rerun notebook.

## 2026-11-22 - EXP-2026-005 run r2 prepared

- Code: grouped reading in `lumiere_export.mask_check`, `choose_group_readings`, `compare_with_run`.
- Config `configs/experiments/EXP-2026-005_r2.json`; notebook `notebooks/LUMIERE_Colab_export_r2.ipynb`.
- Tests (local only): 96 passed on the LUMIERE, scaffold and shared files, and 7 on the reading check.
- Development run on the 4 sample pairs with the r2 config: same numbers as the earlier development run.
- Note: a wrong-patient control registration differed between two runs on the laptop; the real pairs repeated
  exactly. The notebook compares r2 with r1 at the end.
- Next: the researcher runs the r2 notebook on Colab (CPU, about 27 minutes) and sends SUMMARY and the comparison.

## 2026-11-22 - EXP-2026-005 run r2 done

- Run by the researcher on Colab CPU: commit 1668424, 2890 s, 100 files confirmed by MD5. Gate A passed with 29
  accepted pairs against 24; PROMOTE by the card's rule.
- Mask check as predicted: LPS read as stored (3 of 3 votes), PIR flipped (30 of 30); 2 pairs excluded; the 3 LPS
  pairs kept.
- Registration: 2 of 31 pairs quarantined, both in the development set, which now has 4 accepted pairs. One of them
  is a recovered LPS pair whose registration moved away from a reasonable start.
- Comparison with r1: the same acceptance for all 28 common pairs; the QC numbers after registration are not
  identical (at most 0.0044 in far correlation).
- Laptop check on the 4-pair sample (not a record): on 1 thread every registration repeated exactly (4 of 4). On 16
  or 2 threads none did: the real pairs moved by at most 2e-7, which does not show in the QC numbers, and the
  wrong-patient pairs by up to 17 mm.
- Next: EXP-2026-008 D1 (sampler extension, CPU tests only). Then the LUMIERE part of C4 on the 25 accepted
  training-role pairs, which needs a short Colab CPU notebook.

## 2026-11-22 - Registration threads and Colab packages

- Approved: one ITK thread for later registration runs, with the CPU and thread counts recorded. Not applied yet:
  no registration run is planned.
- Added `rhuh_synthesis/colab_packages.py`, the one list of packages for Colab notebooks (pydicom was missing from
  the LUMIERE notebooks). Local test `tests/test_colab_packages.py`: 3 passed, and it fails when pydicom is removed
  from the list.
- Next: EXP-2026-008 D1.

## 2026-11-22 - EXP-2026-008 D1 done

- `rhuh_synthesis/sampling.py`: `LocalizedEdit`, `latent_support`, `sample_pairs(edit=...)`.
  `rhuh_synthesis/scaffold.py`: `edit_weight`, `compose_edit`.
- Tests (local only, CPU, tiny random UNet): `tests/test_localized_sampling.py` 18 passed; 3 deliberate faults each
  caught; without `edit` the sampler is bit-identical to the committed one in 12 of 12 configurations. Wider suites
  on the publish tree: 352 passed (the synthesis, LUMIERE, scaffold, D1, Colab-package and rhuh_qc test files); in the main tree, the 5 test files of Codex's modules that call the sampler, 147 passed.
- Next: the D2 wiring notebook (Colab GPU, run by the researcher), after Codex's review; the LUMIERE part of C4 on
  r2's 25 accepted training-role pairs.

## 2026-11-22 - EXP-2026-008 review changes made

- The card and Package D of `PHASE2_PLAN.md` were revised, with the review's findings built in and no comment lines.
- `rhuh_synthesis/sampling.py`: fixed mask rows noised to timestep 0; localized editing with DDIM only.
  `scripts/scaffold_check.py`: positive training allowlist. On the real exports it accepts the same 24 patients as
  `c4_rhuh_v1`.
- Tests (local only): `test_localized_sampling.py` 19 passed; `test_scaffold_check.py` 5 passed; with
  `test_synthesis_model.py` and `test_scaffold.py`, 53 passed. Two new deliberate faults were each caught.
- Next: the researcher and Codex look at the revised card; then the D2 notebook. The LUMIERE part of C4 can run.

## 2026-11-22 - EXP-2026-008 second review built in

- `rhuh_synthesis/model.py` (`scheduler_mismatches`), `sampling.py` (frozen configuration, finite inputs and
  outputs), `scaffold.py` (`compose_edit` raises on a non-finite value inside E). The card is revised.
- Tests (local only): `test_localized_sampling.py` 28 passed; with the model, scaffold and scaffold-check tests, 62
  passed. Three new deliberate faults were each caught. Without `edit`, the sampler is bit-identical to the previous
  commit in 12 of 12 configurations.
- Next: the D2 module and notebook (started).

## 2026-11-22 - EXP-2026-008 D2 implemented

- `rhuh_synthesis/localized_wiring.py`, `configs/experiments/EXP-2026-008_d2.json`,
  `notebooks/RHUH_GBM_Colab_d2_wiring.ipynb`. Shared additions with unchanged defaults: `sampling.decode_images`,
  and optional columns in `overfit.save_overfit_grid`.
- Tests (local only): `test_localized_wiring.py` 11 passed. In an end-to-end CPU run Gate D passed with exact zeros,
  and the decision was ITERATE on the random tiny model. Two deliberate faults were each caught. Wide suite: 378 passed (synthesis, LUMIERE, scaffold, D1, D2, Colab-package and rhuh_qc test files); in the main tree, Codex's sampler-using tests 147 passed.
- Next: the researcher runs the D2 notebook on a Colab GPU and sends the summary. The LUMIERE part of C4 is the next
  CPU item.

## 2026-11-22 - D2 d2_r1 stopped on a device mismatch; fixed

- Cause and fix as in Event.md. Tests (local only): 59 passed on the D2, localized-sampling and model files; 54 on the
  generation-path files; 147 on Codex's sampler-using tests.
- The notebook's default run tag is now d2_r2. Next: the researcher reruns the D2 notebook.

## 2026-11-22 - D2 d2_r2 analysed; fix for the scheduler side effect

- d2_r2: REJECT (full-region check). Cause: shared-scheduler state changed by `add_noise`. Fix: `sampling._noised`,
  and a scheduler copy per D2 run. Tests (local only): 61 passed on the localized-sampling, D2 and model files (the new scheduler-watch test fails on the old code); wide suite 381 passed; Codex's sampler-using tests 147 passed.
- Notebook default run tag d2_r3. Next: the researcher reruns D2.

## 2026-11-23 - D2 d2_r3 recorded: PROMOTE

- Every Gate D check was exact. The numbers match d2_r2 to 0.0001 (W2 identical), so the fix changed nothing of
  substance. Item 9 INCONCLUSIVE. Summary saved privately in `data/RHUH-GBM/synthesis/EXP-2026-008/`.
- Next: the LUMIERE part of C4 (CPU); then the training series' card (EXP-2026-007), starting from D2's findings.

## 2026-11-23 - C4 on LUMIERE ready for Colab

- New: `rhuh_synthesis/lumiere_scaffold_check.py` and `notebooks/LUMIERE_Colab_c4_scaffold.ipynb` (CPU runtime;
  reads EXP-2026-005 r2 by ID; writes `MyDrive/LUMIERE_derived/EXP-2026-008/c4_lumiere_v1`).
- Tests (local only): 18 new, passed, and 8 of 8 mutations caught; 75 passed with the scaffold, wiring and sampling
  tests.
- Smoke run of the notebook's cells on the laptop's 3-pair sample: about 43 s per pair, no development file read.
- The D2 notebook saved at 11:02 holds d2_r3's outputs unchanged (only its execution counters were cleared): no new
  run.
- Next: the researcher runs the C4 notebook and sends the SUMMARY; then the training series' card (EXP-2026-007).

## 2026-11-23 - C4 on LUMIERE done (c4_lumiere_v1)

- Gain 0.0174 (0.0100 to 0.0256), 21 of 25 lower. CRET 0.0171 (15 of 19); PRET about 0.018 (6 of 6). Every check
  exact (no change outside E, 25 of 25 repeats identical).
- The notebook with its outputs is kept privately in `data/LUMIERE/EXP-2026-008/`.
- Next: the training series' card (EXP-2026-007). Optional before it: read the 4 losing pairs in the private record
  (download `c4_lumiere_v1.json` from Drive; no new run).

## 2026-11-23 - C4 region split: RHUH done, LUMIERE notebook ready

- `rhuh_synthesis/scaffold_regions.py`, `run_region_check`, `scripts/scaffold_region_check.py` and the notebook. Tests:
  4 + 3 new passed, 40 with the scaffold tests; 6 of 6 mutations caught.
- RHUH run `c4_rhuh_regions_v1`: 24 of 24 splits reproduce C4. The fill gains on the enhancing rim (K3).
- Next: the researcher runs the region notebook (CPU, about 5 to 10 minutes) and sends the SUMMARY and the TABLE;
  then the training series' card.

## 2026-11-24 - C4 region split on LUMIERE recorded

- 4 losses: post-op core not dark (K1 and K3 tissue-like), not the label definition, not registration.
- Outputs kept privately in `data/LUMIERE/EXP-2026-008/`.
- Next: the training series' card (EXP-2026-007), with RHUH-only and mixed arms.

## 2026-11-24 - Card E drafted

- `experiments/registry/EXP-2026-007.md`: round 1 (E0, E0s, E3m), E-eval (W4 recipe, 3 + 4 held-out patients, 3
  seeds), rules with a seed noise floor, budget about 5 GPU hours, six decisions for the researcher.
- Next: the researcher's answers to the six decisions; then implementation (CPU tests first).

## 2026-11-24 - Multi-sequence check: RHUH done, LUMIERE notebook ready

- `rhuh_synthesis/core_signal.py`, `run_signal_check`, `scripts/core_signal_check.py`,
  `notebooks/LUMIERE_Colab_c4_signals.ipynb`. Tests: 13 + 1 new passed, 54 with the scaffold tests; 7 of 7 mutations.
- RHUH: the loser's core is bright on T1 (blood-like or protein-like), not enhancing; no winner's core is bright.
- Next: the researcher runs the LUMIERE notebook (CPU, about 10 to 20 minutes) and sends the SUMMARY and the TABLE,
  and looks at the review pages on Drive.

## 2026-11-24 - Multi-sequence check on LUMIERE recorded

- 4 losses: not explained by the fixed rule. Exploratory: the losing cores are not dark on T1, are bright on FLAIR
  and do not enhance; RHUH's one loss is the same.
- Outputs kept privately in `data/LUMIERE/EXP-2026-008/`.
- Next: the researcher decides on the cavity-signal parameter (a CPU test first, or straight into card E) and answers
  card E's six decisions.

## 2026-11-24 - Items 1–3 after the literature check

- C4 follow-up 3:
  - Code: 9 + 1 new tests; 62 passed with the scaffold tests; 9 of 9 mutations caught.
  - RHUH run `c4_rhuh_wall_v1` done.
  - `notebooks/LUMIERE_Colab_c4_wall.ipynb` ready (CPU, about 10 to 20 minutes).
- `docs/CITATION_LEDGER.md` and the deep-research report committed to the fork.
- Card E revised; EXP-2026-009 drafted.
- Known issue, not fixed:
  - On Windows, `manifest.write_once_json` writes CRLF, so `sha256sum` of a local record differs from its recorded
    digest.
  - The digest is of the canonical LF text, and the `.sha256` sidecar matches `tr -d '\r' < file | sha256sum`.
- Next: the researcher runs the LUMIERE wall notebook and sends the SUMMARY and the TABLE. Then the primary
  comparison (`compare_wall`) and the decisions on card E.

## 2026-11-24 - C4 follow-up 3 on LUMIERE recorded

- More wall enhancement in LUMIERE is not shown, and voxel-level wall enhancement is rare in both datasets.
- T1-bright walls are more common in LUMIERE (8 of 19 against 2 of 17; not planned), and they go with the fill's
  losses.
- Outputs are kept privately in `data/LUMIERE/EXP-2026-008/`.
- Next: the researcher's decisions on card E (7) and EXP-2026-009 (3), and on the cavity-signal CPU test. Optional:
  the researcher looks at the review pages.

## 2026-11-24 - C4 follow-up 4 (the cavity level): RHUH done

- `rhuh_synthesis/cavity_level.py`, `run_level_check`, `scripts/cavity_level_check.py` and the notebook.
- Tests: 6 + 2 new; 72 passed; 10 of 10 mutations caught.
- RHUH: the class level is not shown to help. A pair's own level (the oracle) helps a little on average.
- Next: the researcher runs `notebooks/LUMIERE_Colab_c4_level.ipynb` (CPU, about 5 to 10 minutes, no Drive mount)
  and sends the SUMMARY and the TABLE.

## 2026-11-25 - C4 follow-up 4 on LUMIERE recorded

- At its own real level, the flat fill beats the copy in every pair of both datasets, all 5 losses included.
- A typical level for the class (dark or not dark on T1) is not shown to help in either dataset. On LUMIERE it
  fixes all 4 losses; on RHUH it does not fix the one.
- Outputs kept privately in `data/LUMIERE/EXP-2026-008/`.
- Next: the researcher's decisions on card E (7; decision 7 now proposes a level) and EXP-2026-009 (3). Proposed,
  not approved: a GPU check that the localized sampler carries a fill level other than `mu` into its output.

## 2026-11-25 - Card E approved; Codex review next

- Card E (EXP-2026-007): decisions 1–7 approved. A Codex review of the card comes before any code.
- EXP-2026-009: decisions 1 and 2 approved; decision 3 open (thick-slice T1, or a 2.5D design).
- Postponed until later results: the GPU level check, a text-control arm, Stage 5 part 2, a cavity class in the
  mask, bundling E1, Package B.
- Next: the researcher asks Codex to review card E. Claude verifies the findings and builds them into the card,
  then implements round 1 with CPU tests.

## 2026-11-25 - Card E revised after Codex's review

- 18 findings verified and built into EXP-2026-007; no marker committed.
- Open: decisions 8 and 9, and Claude's choices where the review asked for a definition (listed in the card).
- Next: the researcher answers decisions 8 and 9. Then Claude implements round 1 with CPU tests.

## 2026-11-25 - Card E fully approved; round 1 implementation started

- Decisions 8 and 9 approved; the adjacent-slice readout postponed.
- Next: training-side code (image-only rows, loss contract, cache checks), then E-eval, then the notebooks, all with
  CPU tests. The first Colab session is the smoke plus E0's E-eval.

## 2026-11-25 - EXP-2026-007 round 1 implemented

- Code, configs and two notebooks on the fork; 28 new local tests, 15 of 15 planted defects caught; dry runs of
  the notebooks' code on CPU passed.
- Next: the researcher runs the first session, `notebooks/RHUH_GBM_Colab_e_series_eval.ipynb` with `MODEL = "E0"`
  and `SMOKE_FIRST = True` (G4, about 1 to 1.5 hours), and sends the `SMOKE` and `SUMMARY` blocks. The trainings
  start only after it passes (decision 9).

## 2026-11-25 - E0s trained

- `E0s_r1` done and confirmed on Drive; numbers in EXP-2026-007's run evidence.
- Next: the first session (E-eval notebook, `MODEL = "E0"`, `SMOKE_FIRST = True`), then E3m's training, then the
  E-evals of E0s and E3m.

## 2026-11-27 - EXP-2026-007 round 1 done

- E3m: INCONCLUSIVE, not kept (pooled delta −0.0008 against a seed comparator of 0.0010). No model beats the
  scaffold on the primary MAE. The numbers are in the card's run evidence.
- Cost: 38 minutes of training per run (E3m's cache adds 12); about 2 hours of E-eval per model, peak 52 GiB.
- Next:
  - Read the three E-eval records: the smoke, E0's held-out losses, W7's precision and off-piece volume, and the
    memorization matches.
  - Then the researcher decides round 2's primary endpoint, or whether round 2 runs at all.

## 2026-11-27 - Exploratory mask Dice of the scaffold's label

- The pre-op edema kept by the scaffold matches the post-op edema with Dice median 0.45 and overstates it by 26 ml
  (median). The no-residual rule is right on 19 of 27 patients and misses residuals of 0.2 to 1.8 ml in the other 8.
- About a fifth of the real residual lies just outside the pre-op core, where the residual rule cannot place pieces.
- Next: the researcher decides the next card (the evaluation hierarchy and its primary endpoint).

## 2026-11-27 - Exploratory: the floor of the primary MAE

- Far from the tumor the pre-op and post-op scans already differ by MAE 0.095 (median), against 0.138 for the
  scaffold in the primary region: most of the paired error is the scan-to-scan floor, not the surgery.
- The edema zone is not special (1.23 times the floor). This supports moving the primary endpoint away from paired
  MAE (the researcher's decision for the next card).

## 2026-11-27 - EXP-2026-007 records read

- Smoke verified. In W4 the model draws no label at all; the labels come from the scenario.
- E3m keeps three times more of W7's requested pieces at the same precision (not attributed; image side unread).
  Its held-out image loss gain is real (3 to 9 times the seed noise), but its primary MAE is not lower.
- Next: the researcher chooses the next card. Claude's proposal: judge the learned renderer on label-image
  consistency (T1ce contrast at the scenario's pieces) and on rET segmentation, not on paired MAE.

## 2026-11-27 - EXP-2026-009 step 1 done: FAIL

- Packing (T1ce, T1, T1ce) into the frozen VAE roughly doubles T1ce's reconstruction error (median ratio 1.80).
  T1 itself is fine (1.05).
- Next: the researcher chooses between option B and option C. Claude's recommendation is C, starting with a simple
  T1ce-to-T1 translation baseline.

## 2026-11-27 - EXP-2026-009 step 2 run; page review pending

- The tissue-class map finds the expert's residual tumour (recall 0.72) without calling it blood (conflict 0.006).
- Its blood-like class looks like normal white matter (negative excess), so a stricter v2 rule is likely needed.
- Next: the researcher reviews the pages in `data/RHUH-GBM/synthesis/EXP-2026-009/tissue_classes_v1/pages/`.

## 2026-11-27 - EXP-2026-009 step 2 v2 done

- Blood-like class stopped: T1-bright material beyond normal tissue is rare in RHUH at day 0 to 3 with 5-mm T1.
- Fluid-like class: the researcher reviews `data/RHUH-GBM/synthesis/EXP-2026-009/tissue_classes_v2/pages_train/`,
  checking whether teal marks the cavity or normal CSF.

## 2026-11-28 - EXP-2026-010 ready to run

- Next:
  1. The researcher runs `notebooks/RHUH_GBM_Colab_k1_train.ipynb` on the G4 (about 1.2 hours) and sends the GATE
     block if it stops, else the SUMMARY block.
  2. Then `notebooks/RHUH_GBM_Colab_k1_test.ipynb` (about 1.5 hours).

## 2026-11-28 - Storage-precision check done

- The uint16 stacks and the fp16 memorization bank change every readout by far less than the smallest effect we
  read. No data-type change is needed.

## 2026-11-29 - EXP-2026-010: primary test passed; guardrails pending

- K1's image stream follows the cavity label: a pooled delta of 0.12 over E0, 7 of 7 patients, both sites.
- Next, for the researcher to decide:
  1. commit the patched `cavity_test.py` that ran;
  2. extend E-eval to K1, about 2 GPU hours;
  3. optional controls: the level against real fluid, and a specificity arm.

## 2026-11-29 - EXP-2026-010 review integrated

- Codex's K00-K12 are verified and built into the card.
- RHUH level readout: with the cavity label, K1 darkens the core toward the real cavity level (not past it); E0
  brightens it.
- Next: the researcher decides on item 3, the code needed before K1's E-eval.

## 2026-11-29 - K1's E-eval ready to run

- Next: the researcher runs `notebooks/RHUH_GBM_Colab_k1_eval.ipynb` on the G4 (about 2 hours) on a fresh runtime,
  and sends the SUMMARY and DECISION blocks.

## 2026-11-30 - EXP-2026-010 closed: PROMOTE (narrow); next-phase plan approved

- K1's E-eval (`eval_K1_r1`) passes the guardrails, so the frozen rule gives PROMOTE. The image follows a supplied
  cavity label, and K1 is not worse than E0.
- K1 still does not beat the scaffold on paired MAE (worse in 6 of 7 patients). In W4 its mask stream never draws
  the cavity, so the E-eval cannot test the new ability.
- The researcher approved `NEXT_PHASE_PLAN.md` v3 on 2026-11-30.
- Next: EXP-2026-011 session 0 measures K1 on residual pieces and saves its images; E4 is trained only if K1 fails.

## 2026-11-30 - EXP-2026-011 session 0 ready to run

- Card and config are written. Session 0 is implemented and tested on the CPU: 17 tests, 16 of 16 mutations, dry
  runs.
- The thresholds were calibrated on the 24 training patients before any output:
  - δ = 0.872 f units (half the median real residual contrast, 1.744);
  - real no-residual bright excess: median −0.004.
- Next: the researcher runs `notebooks/RHUH_GBM_Colab_s0_residual.ipynb` on the G4 (about 1 hour) and sends the
  SUMMARY block. The thresholds can still be changed before the run.

## 2026-11-30 - Drive inventory after lost runs

- The researcher reported that some runs were lost before a backup.
- `notebooks/RHUH_GBM_Colab_drive_inventory.ipynb` (CPU, read only) checks every run folder through the Drive API and
  searches the trash. It prints a plan: restore, re-upload a laptop backup, rerun, or nothing.
- Next: the researcher runs it with the account that ran the Colab notebooks and sends everything after `INVENTORY`.
  Session 0 waits until its inputs are confirmed: K1_r1, test_r1, LUMIERE r2 and the RHUH exports.

## 2026-11-30 - Drive inventory read; twin backup ready

- Inventory result:
  - Everything is present except `stage5_runs/r2` (E0). The laptop copy is verified against r2's record.
  - The three "mismatched" records (split, policy, manifest) are Windows CRLF files whose sidecars hash the LF text:
    a false alarm.
- The Colab runs in `RHUH-GBM/synthesis` are owned by another account than the one that owns `RHUH-GBM`.
- `notebooks/RHUH_GBM_Colab_twin_backup.ipynb` gives every such file a copy owned by the main account at the same
  path (marked twin folders, dated older than the originals).
- Next: the researcher runs it with the main account and sends the `ownership`, `PLAN`, `DONE` and `RECHECK` lines.
  r2 still needs re-uploading from the laptop.

## 2026-12-01 - EXP-2026-011 session 0 r1 BLOCKED; redesign (b), step 1 done

- `session0_r1` ran on an A100 (5,920 s, peak 24.0 GiB). All 76 output files were confirmed by MD5.
- The frozen rule reads BLOCKED: V1's VAE check failed.
  - R's ID-1 MAE was 0.279, above the 0.1 limit. R's ID-3 Dice (0.86) and A08's MAE (0.07) passed.
  - The fixed 0.8-ml scenario put 0.61 ml of pieces into V1's 1.31-ml slab core (47%).
  - What was left of the cavity lay 70% within 1.5 mm of an in-plane edge (A08: 45%), finer than the VAE's 3-mm
    latent cell.
- Descriptive, from the printed core medians:
  - arm B replays `test_r1` within 0.0001 on 18 of 18 patient-seeds;
  - B − A08 is 94–106% of `test_r1`'s B − A at value 1.
  - The primary readout (R − N at the pieces) has not been read.
- The researcher chose option (b) and set the order:
  1. the real residual range on the training patients;
  2. plan step 1A, slice consistency;
  3. a new card version with a grid of residual shares;
  4. a slice-consistency fix, chosen by 1A's result.
- Step 1 is done (`scripts/residual_size_range.py`, CPU), on the 24 accepted training patients:
  - 7 of the 24 have a post-op residual.
  - As a share of the pre-op core it is 0.17% to 8.0% (median 2.8%): 0.19 to 1.82 ml, in 1 to 5 components.
  - Training cores range from 3.7 to 113 ml.
  - V1's scenario share (50%) lies far above that range, and its core (1.60 ml) is smaller than any training core.
- Next: step 1A.

## 2026-12-01 - EXP-2026-012 (plan step 1A) implemented; waiting for a Colab CPU run

- Step 2 of the redesign. New files:
  - card `experiments/registry/EXP-2026-012.md`;
  - config `configs/experiments/EXP-2026-012.json`;
  - module `rhuh_synthesis/z_continuity.py`;
  - notebook `notebooks/RHUH_GBM_Colab_z_continuity.ipynb`, for a CPU runtime.
- What it measures, on the pre-op core, in K1's saved stacks:
  - the stacks: W4 from `eval_K1_r1` (V1–V7) and session 0's from `session0_r1` (V2–V7);
  - roughness from slice to slice against roughness within the slice;
  - the real pre-op and post-op scans on the same voxels as the reference, also after the working grid's round trip;
  - for W4, the tumour's poles against its middle;
  - for W4's masks, the label-change rate along z against in-plane.
- Revised before the run, with no generated image read:
  - added references after the grid round trip;
  - masks read by label-change rate;
  - masks read on the generated slices only;
  - LUMIERE's unverified post-op label read only as a reference;
  - figures show arms A08 and B only.
- Tests: 19 local tests pass.
  - 18 of 19 mutations are caught; the one missed is equivalent.
  - The tests found one real bug, fixed: a division by zero when the in-plane value is 0 and the floor is 0.
- Dry run on the laptop: the 3 real RHUH validation exports and stacks made locally. The wiring passes in about 3
  minutes for 4 patients. Measured on these real scans, independent of K1:
  - The z/in-plane ratio is 0.45–1.12 as scanned and 0.48–1.38 after the grid round trip, up to about 25% higher.
  - The smallest patient's poles (28 voxels) fall below the 500-voxel floor, and so does its session-0 slab (463).
- Not run: the notebook on Colab.
- Next: the researcher runs it on a CPU runtime and sends the SUMMARY. Then step 3: the new EXP-2026-011 card version
  with the grid of residual shares k.

## 2026-12-01 - EXP-2026-011 session 0 r2 drafted (step 3 of the redesign)

- Card EXP-2026-011, new section "Session 0 r2", and config `configs/experiments/EXP-2026-011_r2.json`. Written blind
  to r1's primary readout.
- The residual volume is a share k of the whole pre-op core: grid 1%, 3% and 8% (the real range's low end, median and
  top), primary 3%, 2 pieces seeded in the slab.
- A patient that cannot carry a share is NA for it, not BLOCKED for the session: fewer than 50 in-slab piece voxels,
  or a failed VAE check at that k. A reading needs 5 patients from both cohorts.
- Measured on V1–V3, pre-op only (CPU):
  - The in-slab pieces take about 2–3 × k of the slab core (k = 8%: 17–18%).
  - V1 has 13 and 40 piece voxels at 1% and 3%, so it is NA there.
- Sessions: part A (3%, plus B for all and A08 for V1, about 1.5 h on an A100); part B (1% and 8%, about 2 h).
- r1's run evidence (BLOCKED) is recorded in the card.
- Next:
  - the researcher's approval of the grid and the rules;
  - then the implementation of r2 (code, tests, notebook);
  - in parallel, the EXP-2026-012 CPU run for step 4.

## 2026-12-01 - EXP-2026-012 run r1: slice flicker confirmed; session 0 r2 approved

- The researcher ran `z_continuity_r1` on a Colab CPU runtime (646 s, commit 9beee25). All 17 files were confirmed by
  the Drive server's MD5. The held-out labels matched.
- Readings, threshold 1.25:
  - images, session 0: FLICKER, 6.19 times the real ratio (95% interval 5.08–7.45, n 6);
  - images, W4: FLICKER, 8.14 times (6.88–9.66, n 7). Every patient in both cohorts is above the threshold;
  - poles against the middle: NOT, 0.66 (0.53–0.84, n 5). The excess does not sit at the tumour's ends;
  - masks: NA. W4's masks are empty inside M, as EXP-2026-007 and EXP-2026-010 had recorded. The card missed this.
- Generated z/in-plane ratios are 4.9–13.6; real ones are 0.45–1.38.
- Not separated yet: whether the ratio rises from z roughness or from in-plane blur. In absolute terms, W4's z
  roughness at p95 is 0.55–3.37 times the pre-op scan's, against a 5–12 times larger ratio.
- The researcher's look at the figures:
  - stripes from slice to slice in the coronal and sagittal views (the flicker);
  - a smeared grey core within each slice instead of a dark cavity. That is a separate failure: the start at t = 501
    and the empty mask stream.
- The figures sit in the git-ignored `data/` folder. Claude viewed only V5's figure, a LUMIERE case.
- The researcher approved session 0 r2 as written (grid 1%, 3%, 8%, primary 3%; pieces seeded in the slab).
- Next:
  - read the z and in-plane medians from `z_record.json` on the laptop, by V label only;
  - implement session 0 r2 (code, tests, notebook);
  - draft the step-4 card: correlated noise across slices, sampling only, on K1.

## 2026-12-01 - Session 0 r2 implemented; EXP-2026-013 (correlated noise) drafted

- Session 0 r2 (EXP-2026-011, approved today):
  - code `rhuh_synthesis/residual_share.py` (new; `residual_test.py` unchanged);
  - notebooks `RHUH_GBM_Colab_s0r2a_residual.ipynb` (part A, 3%) and `RHUH_GBM_Colab_s0r2b_residual.ipynb` (part B,
    1% and 8%, then the later readings from r1's record).
- Tests: 13 new local tests pass, and r1's 19 still pass. 20 of 20 mutations are caught.
- CPU dry run with tiny models on the 3 real RHUH validation exports, used as V1–V7, passed on every path.
  - Real piece counts: V1 has 40 in-slab voxels at 3% (NA) and 13 at 1%; at 8%, 115 or more.
  - Risk, not checked: if 3 real patients are NA at 3%, part A reads BLOCKED. The LUMIERE cores are probably large
    enough, but are not on the laptop.
- EXP-2026-013 is drafted, card and config. It covers W4 with the base noise correlated along z (AR(1), ρ = 0.5,
  0.9, 1.0) against `eval_K1_r1`.
  - Primary: the z part of the roughness excess.
  - Guardrails: the E-eval's MAE, the enhancing label and drift.
- Waiting on the researcher:
  - run part A on an A100 and send the SUMMARY;
  - download `z_record.json` into `data/RHUH-GBM/synthesis/EXP-2026-012/z_continuity/z_continuity_r1/` for the
    z / in-plane split;
  - approve or change EXP-2026-013.

## 2026-12-02 - Session 0 r2 part B: later-readings cell fixed (Claude's bug)

- Part B ran on a Colab G4, but its last cell stopped with "r1's calibration values differ from the frozen ones".
  - Safe on Drive before the error: `r2b_record.json` and `r2b_readings.json`.
  - Missing: `r2_later.json`. The Drive confirm cell has not run.
- Cause: `later_readings` required r1's calibration values hash to equal the frozen hash. r1's rule is a match within
  1e-4 on δ, the medians and the counts (`residual_test.calibration_matches`), with the hash only recorded. r1 had
  printed "values hash DIFFERENT (recorded)".
- Fix in `rhuh_synthesis/residual_share.py`: use r1's rule, and record both hashes. No readout or threshold changes.
- Tests: 13 + 19 local tests pass; 21 of 21 mutations are caught.
- Next for the researcher, in the same Colab session: pull, reload `rhuh_synthesis.residual_share`, rerun the later
  cell and the confirm cell, then send part B's SUMMARY.

## 2026-12-02 - Session 0 r2 part A read FAIL at 3%

- EXP-2026-011 `session0_r2a`: A100, 4,775 s, 64 files confirmed on Drive by server MD5.
- V1 NA at 3% as expected; V2–V7 carried the share, passed the VAE check, and arm B replayed `test_r1` (gap 0.0002).
- Primary R − N at the pieces: pooled 0.081 (95% CI 0.020 to 0.139) against δ = 0.872, n = 6 from both cohorts.
  - The frozen rule reads FAIL: K1 hardly renders the ID-3 label. The shift is real but about a tenth of δ.
  - The control stayed at 0.014, so the shift is local.
- By the card, FAIL at 3% means part 1 (E4) is to be frozen and run. Part 1 is still designed, not frozen.
- Next:
  - the researcher reruns part B's last two cells after the fix, and sends part B's SUMMARY (1% and 8%, dose
    response);
  - the researcher decides on freezing part 1.

## 2026-12-02 - Session 0 r2 part B: FAIL at 1% and 8%; later readings written

- EXP-2026-011 `session0_r2b`: G4, 2,863 s of sampling, 72 files confirmed on Drive by server MD5. The later cell ran
  on the fixed code after a pull and module reload.
- R − N at the pieces against δ = 0.872:
  - 1%: 0.018 (CI −0.018 to 0.055), n = 5;
  - 3%: 0.081 (CI 0.020 to 0.139), n = 6 (part A);
  - 8%: 0.083 (CI 0.033 to 0.134), n = 6.
  - V1 has no value at any share: too few piece voxels at 1% and 3%, and a failed VAE check at 8%.
- The response does not grow from 3% to 8%, so the failure is not a size limit. Session 0 reads FAIL.
- Later readings, on 7 patients, decide nothing about E4:
  - Gate 1 PASS: K1's cavity at 0.8 is closer to the real scans than the scaffold in heterogeneity; level and
    boundary are not distinguishable.
  - False-bright PASS: −0.002 (CI −0.024 to 0.015), margin +0.05.
  - B − A08 mean 0.78, at 0.83–1.06 of `test_r1`'s response at 1.0.
- Claude recomputed every decision from the printed values; all agree. Both notebooks with outputs are backed up in
  the private session0 folder.
- Next:
  - the researcher approves freezing part 1 (E4) or changes it;
  - download `z_record.json`;
  - approve EXP-2026-013.

## 2026-12-02 - Part 1 (E4) freeze drafted; two choices open

- The researcher approved Claude's E4 proposal with the review's six comments. Claude checked each comment against the
  code and built it into the card's Part 1 section; the markers are removed.
  - 20% means 4 of 20 pairs per update; the 16 post-op pairs keep K1's sampler.
  - Session 2 is read on `a` (K1+E4's R − N against δ) and `d` (the paired gain over K1). Readings: ADVANCE, WEAK,
    INCONCLUSIVE, NO GAIN, GUARDRAIL, BLOCKED.
  - Retention floor: 80% of K1's B − A08 (point floor 0.624), with A08 and B reported per patient.
  - Verified: the plan's fallback (ID-1 channel out of the loss) cannot be built, because the latent MSE mixes the RGB
    class channels. A fallback needs its own card.
  - Counted on the laptop: 1,086 pre-op ID-3 slices in the 24 training patients (23–62 each); 127 post-op ones in 7.
- Config `configs/experiments/EXP-2026-011_part1.json` (draft).
- Open for the researcher:
  - the retention rule's form (Claude recommends a paired interval);
  - the K1 comparator's device (Claude recommends replaying K1's arms on the same GPU in the same session).
- Next: implementation, after both choices.

## 2026-12-02 - Part 1 (E4) frozen and implemented for sessions 1 and 2

- The researcher settled both open choices as Claude recommended ("được làm đi"):
  - retention (session 3) by a paired interval: lower 95% bound of the pooled per-patient
    `(B − A08)_E4 − 0.8 × (B − A08)_K1` > 0;
  - K1's needed arms replayed in the same session on the same GPU (R and N at 3% in session 2; A08 and B in
    session 3). Part A's A100 values are compared descriptively only.
- Card and config marked frozen. One clarification added at the freeze: `a` clearing δ while the interval of `d`
  reaches 0 reads INCONCLUSIVE (gain unproven); the draft left this case unnamed.
- Code: `rhuh_synthesis/e4_rows.py`.
  - E4 rows: pre-op ID-3 slices of the 24 training patients on K1's grid; ID 1 set to 0; `z_pre`, `m_pre` zero;
    "preoperative" organ phrase; mask encoded through K1's soft-cavity path with p = 0.
  - A training view joins K1's unchanged post-op cache and the E4 cache, with checks (codec, prompts, conditions,
    tags, no shared item).
  - `MixedSampler` gives `training.train` 4 post-op microbatches from K1's own sampler and 1 E4 microbatch per update;
    K1's training code is unchanged. Exact resume through checkpoints holds.
  - Session 1 checks: K1's gate, the E4 VAE check (ID-3 Dice ≥ 0.8 per patient), a smoke test on a sampler copy, the
    rebuilt post-op cache's lineage equal to K1's, the step-0 weights equal to K1's, 1,086 rows (23–62 each), and
    4,000/16,000 draws.
  - Session 2 reading (`session2_reading`) and a descriptive device check against part A.
- Notebooks: `notebooks/RHUH_GBM_Colab_part1_s1_train.ipynb` (tag K1E4_r1) and
  `notebooks/RHUH_GBM_Colab_part1_s2_rn.ipynb` (tag part1_s2_r1). Session 3 is written only after ADVANCE.
- Verification on the laptop (not GPU runs):
  - local tests: 23 for `e4_rows`, 78 with the neighbouring training and session 0 suites, all passing;
  - mutation check: 45 of 46 distinct mutants caught; the one miss is equivalent (another clause still enforces
    the row count);
  - CPU dry runs of both notebooks' data, train, sampling and save cells with tiny random models: session 1 on 2 real
    training patients (2 updates of 4 E4 + 16 post-op pairs, checkpoints, exposure, record); session 2 after a
    part A stand-in on the same tiny model, where K1's replay matched it exactly (largest gap 0) and every scenario
    matched. The numbers mean nothing; the wiring holds. The setup cells (Drive, Hugging Face) were checked
    statically only.
- Next: the researcher runs session 1 on a G4, then session 2.

## 2026-12-03 - EXP-2026-013 A+B approved and implemented; not run

- The A+B plan (slice-correlated start noise A, TV across slices B in the sampling loop, their combination AB, and
  end-only TV controls P) was drafted and reviewed earlier the same day.
- The researcher approved it as written ("làm A+B luôn đi theo kế hoạch ... đừng tự thêm thắt, có gì sai thì phải
  hỏi"). Seven open choices were settled by questionnaire and frozen verbatim in
  `configs/experiments/EXP-2026-013_ab.json`:
  - P controls per B lambda;
  - W4 without a halo;
  - the finalist rule;
  - solver caps of 1000 for B and 20000 for P;
  - B-vs-P handling;
  - the provisional winner.
- The review comments are written into the card's text (sections 6.3, 7 and 9); the copy with the markers stays
  outside git. The card's new section 16 records the approval and the implementation.
- Implemented in commit 15324e3:
  - `z_regularization` (A noise, TV prox, the B step and the P controls);
  - the global-time sampling path, whose forced-zero output equals the default path;
  - the `z_continuity` readouts;
  - the `z_consistency` orchestrator with a write-once unit store;
  - halo slabs in `cavity_test` and `residual_test`.
- One thin notebook, `notebooks/RHUH_GBM_Colab_z_consistency.ipynb`, is pinned to that commit; `RUN_PHASE` picks the
  phase.
- Tests actually run on the laptop (CPU):
  - 52 orchestrator tests, including a smoke run on a tiny random model (wiring only; its numbers mean nothing);
  - 144 tests of the related modules;
  - the full local suite: 683 pass, 28 fail and 4 collection errors. All 32 are ImportErrors of modules absent from
    this branch.
  - ruff is not installed: not run.
- Not run: GPU, real checkpoint, real data, pilot. No A or B result exists.
- Open questions to the researcher:
  - (a) The transition-band and extent-end readouts are empty in W4, and whenever E touches the slab's face.
  - (b) "Not reducing texture/rET" in the B-vs-P rule: a direct B-vs-P comparison, or B's guards against Z0 (the
    current code)?
- Next: the researcher answers (a) and (b), then runs the preflight and pilot phase on a GPU.

## 2026-12-03 - EXP-2026-014 approved and implemented; not run

- The researcher asked for EXP-2026-014 to be implemented with every confirmation asked first and nothing added
  ("hiện thực code theo kế hoạch ... không được tự thêm, tôi không muốn đến cuối cùng vẫn cần xác nhận nữa").
- Three rounds of questions settled the points the card left open:
  - the mask stream is free over U = crop coverage × generated slices;
  - the 5% clip rule applies to scale(K, q) before dilation;
  - a fixed pre-op spillover ROI, in the researcher's own words;
  - the minimal post-op reference set;
  - NIfTI + CSV + viewer for the readers, RHUH off by default;
  - S0 and S1 as the guards;
  - no test→dev helper;
  - a full-resume checkpoint at 250 and weights at 500 per arm, checksum-verified;
  - the 21 defaults, 7 of them corrected.
- All of this is in the card's new section 16. The review notes are written into the card's text; the annotated copy
  stays outside git.
- Implemented in commit b9fb6c2:
  - `scaffold_conditioning`: envelopes, SDF, edit field;
  - `scaffold_conditioning_evaluation`: readouts, guards, review, proposed decision;
  - `scaffold_conditioning_experiment`: phases D0 to D5, checkpoints verified on Drive, gates, viewer, report;
  - `ExposureSampler` and the spatial channel in `training`;
  - `ScenarioSampler` in `localized_wiring`;
  - the frozen config `configs/experiments/EXP-2026-014.json`.
- One notebook, `notebooks/RHUH_GBM_Colab_scaffold_conditioning.ipynb`, is pinned to b9fb6c2 and has no outputs.
  `RUN_PHASE` picks d0, d2, d3, d4a, d4b, review, d4c, report, d5 or d5_gen.
- Tests actually run on the laptop (CPU):
  - 38 EXP-2026-014 tests with tiny models: D0 on synthetic patients, D2 end to end, matched training with resume,
    the SDF diagnostic, generation with H11's aliases, review, gates and report. Their numbers mean nothing.
  - 148 tests of the related modules.
  - Static checks of the notebook: names and call signatures.
  - ruff is not installed: not run.
- The new tests found three bugs, all fixed before the commit:
  - the pair training passed the lineage hash where the lineage was expected;
  - the free-disk check failed when the local run folder did not exist yet;
  - `shifted_envelope` failed when the shift left the frame.
- Not run: GPU, real data, K1's real weights. No H11 or H12 result exists.
- Next: `RUN_PHASE = "d0"` on Colab (a CPU runtime is enough); D2 only after D0 reports OK.

## 2026-12-03 ? EXP-014-A1 implemented by Codex

- Implemented the approved preoperative scaffold amendment in the isolated branch codex/scaffold-preop-a1, based on 110d632. The main working tree and lumiere-onboarding worktree retain their ongoing work.
- A1 selects preoperative q=1 geometry consistently in D0, cache construction and the SDF diagnostic. Legacy settings retain their historical path. Cavity p and the joint diffusion targets/loss are inherited.
- Added full-denominator coverage, volume-matched and signed-distance audits, timing summaries, per-unit geometry/source context, retryable whole-frame NIfTI export and the new scaffold_preop Colab notebook/config. D2 exports target and overfit diagnostics for both selected training cases.
- Tests actually run on CPU: 178 relevant tests passed. Eleven focused tests passed again after final identity/crop changes. Small models verify forward/backward, overfit, resume, cache isolation, physical geometry and export. Ruff passed for the new modules, and undefined-name/syntax checks passed for modified legacy modules. Notebook cells parse and contain no saved outputs.
- Local real training audit confirms 7/7 rET-positive cases meet the 95% envelope rule across 24 accepted RHUH training patients. The final crop/latent-SDF audit is recorded separately after completion.
- Full Colab D0, real VAE gate, H11/H12 training, development generation and clinician review have not run for A1. LUMIERE dev exports are not local. Weak cavity targets and unknown verified postoperative hours remain limitations.
- Final real-data CPU audit cpu_preflight_20261203_r2 completed on 24 train cases: 7/7 positive coverage PASS, 24/24 latent negative-support PASS, zero R_train voxels outside the crop. Median new/old envelope volumes 75.3435/38.6135 mL. T16 keeps its 7 outside-foreground target voxels in the denominator. All 24 hour strata remain unknown. Report status TRAIN_ONLY, with complete development D0 still pending private LUMIERE data on Colab. Geometry source hashes matched before and after validation.
- A1 implementation committed as 24c2222ca2196dc1a6c9c61ace83c5c122d3dad3. The new Colab notebook pins this tested code SHA. It uses its dedicated branch and leaves the saved r1 notebook as the historical output record.
- Removed the A1 notebook accelerator and Colab gpuType metadata at the researcher's request. Cell sources, code pin and outputs are identical; JSON and metadata assertions passed.

## 2026-12-04 - Frozen C_ref representation diagnostic completed

- The researcher approved the soft versus binary C_ref diagnostic. Added its Python module, frozen config and card on codex/scaffold-preop-a1. A hard-after-crop control distinguishes hardening from interpolation.
- Run cref_probe_20261204_r2 completed all 24 accepted training patients, including seven rET-positive and 17 negative cases. All soft-arm reconstructions reproduced D2 within tolerance. RTX 4050 Laptop GPU, 81.81 minutes, 2.7135 GiB peak allocated VRAM.
- Cavity geometry passes were soft 14/24, binary-before-crop 22/24 and binary-after-crop 21/24. The before-crop mean Dice difference was +0.110534, paired 95% CI [0.070629, 0.153319], exact paired p=0.0078125.
- Combined passes were 14/24, 3/24 and 8/24 because binary own-input channel MAE often exceeded 0.10. Targets and support differ between arms, limiting cross-arm MAE interpretation.
- Binary-before-crop retained 114/353 cavity voxels at T08 and zero at T12. Their identity controls preserve the frozen references exactly. All seven positive rET cases passed each arm's inherited gate. Mean rET Dice was 0.929274, 0.918962 and 0.927743 respectively.
- Six focused pytest tests and Ruff passed. Completed-run reuse verified all 228 NIfTI hashes and the CSV and returned the identical report without inference. Exact source/config and supplemental provenance are archived privately.
- Representation stop retained. Weak C_ref clinical completeness remains unverified. Next is target and decoded-mask review at T08/T12 before a separate representation or supervision amendment.
- Final independent audit passed all 24 patients and 228 NIfTI, including source labels, frozen references, validity, physical geometry, six-path cavity/rET metrics, paired CIs, exact tests and CSV hash. Continuous-channel MAE remains an inference accumulator value. A private Vietnamese report and six verified figures are complete.


## 2026-12-04 - RAM 2 restoration plan

- The researcher requested a detailed plan for restoring blurred postoperative T1ce after the T08 source-quality review. Added experiments/registry/EXP-2026-014-A1-RAM2.md with status PLAN_FOR_REVIEW.
- Proposed source audit first, then six train-only reference patients split into two calibration and four evaluation cases, with T08 as a separate real-blur case. Clinical source provenance and acquisition resolution remain to be verified.
- Defined known/estimated/assumed physics, source-only selection, paired Tikhonov/copy baselines, PSNR primary, rET image-ROI and three-axis gradient guards, patient-level uncertainty, clinician review and a proposed 45-minute GPU cap.
- Fixed model-assisted derivative provenance and the relation to frozen C_ref and existing MSF gates. Numerical margins and cohort/budget are planning proposals. RAM 2 implementation and inference remain pending.
- Verified UTF-8, relative document links and plan consistency. Planning-only change.

## 2026-12-04 - RAM 2 pilot implementation verified; source QC and model access pending

- Built the approved train-only restoration pilot in four Python modules plus a pinned-config Colab launcher on codex/scaffold-preop-a1. Classical FFT Tikhonov and RAM 2 share the same discrete Gaussian physics, padding and intensity scale. No MSF training, original masks or existing experiment outputs were changed.
- Scientific scope: MRI restoration is separate from the T12 mask-only VAE failure. Frozen C_ref and the D3 stop remain in force. ESTIMATED_A is explicitly not ready; real T08 uses ASSUMED_A only after the controlled numerical gates.
- Actual source run ram2_build_r2: 24/24 source pairs pass canonical geometry; 24 source-QC grids and 2/2 native T08 DICOM exports. Native 3D +C looks more detailed, but NIfTI lineage remains SOURCE_UNRESOLVED. No six-case human QC cohort has been selected.
- Final verification: 62 tests passed in 42.77 s (46 restoration tests and 16 existing DICOM tests), with Ruff clean. Tests cover FFT/adjoint, physical metrics, source/output hashes, patient roles, exact saved-NIfTI rescoring, seeded probes, partial denominators, Drive checkpoint callbacks and resume. All neural-workflow integration tests use an explicitly identified fixture backend, not pretrained RAM 2.
- Actual CPU phase calls: source_audit OK, freeze_cohort REFERENCE_QC_REQUIRED, estimated_physics_eval ESTIMATOR_NOT_READY, report ENGINEERING_ONLY. JUnit and patient assets are Git-ignored under data/RHUH-GBM/restoration/EXP-2026-014-A1-RAM2/ram2_build_r2/.
- Config/model revisions are pinned; notebook leaves hardware assignment to the researcher, uses HF_TOKEN Secrets, clones code and has no manual script upload. Budget journals are persisted before GPU work and complete units synced separately.
- Pretrained inference and restoration-vs-baseline effect/CI: NOT RUN. Configured HF account still returns 403; researcher will open access. Two independent source-QC forms are also pending. No clinical restoration or teacher-utility claim is made.
- Next smallest step: fill/copy two source-QC forms, grant RAM 2 access to the runtime's HF account, then run profile and classical calibration before the four-patient controlled evaluation.

## 2026-12-04 - T12 brain-shift differential diagnostic completed

- Researcher requested further investigation of T12's apparent postoperative shift/collapse. Added a preregistered diagnostic card/config and four lightweight CPU Python modules on the isolated Codex branch; original sources, masks, registration, C_ref, training and held-out roles remain unchanged.
- Run brain_shift_T12_20261204_r1 verifies all eight MRI sources in the historical frame; pre/post T1ce and foreground reproduce the export exactly. Source FOV covers the full pre-core; 492/3703 pre-core voxels display zero after percentile clipping. Foreground-boundary differences remain preprocessing/anatomy proxies.
- Primary matching accepted 160/236 near and 632/768 selected far points, split into 307 fit and 325 held-out. Four planned variants completed in 67.67 s CPU matching/analysis. The surgery-side near/far-heldout residual median is 0.84/1.02 mm and p90 2.26/1.92 mm. No consistent large near-only mismatch appears across the frozen checks; submillimetre fit-derived summaries do not establish submillimetre anatomical accuracy.
- Post-hoc QC identifies a few candidate focal correspondences of 3.3-4.1 mm, mainly anterior, which remain after far affine and erosion sensitivity. Stronger abnormality exclusion removes these patches and T1 does not corroborate their vectors. They are correlated automatic matches, not expert landmarks or ground-truth brain shift.
- Verified author preprocessing code uses independent 12-DOF atlas/within-visit registration and skull stripping; exact historical native-to-distributed transforms are unavailable. Apparent outline change and cavity composition must therefore be checked separately from tissue displacement.
- 22 focused tests passed; final four orchestration tests passed again after hemisphere additions. Ruff passed. Independent verification passed 2613 accepted rows, source/artifact/code/config hashes, RAS/ZYX, patch guards, held-out split, residual and hemisphere readouts, CSV, 36 direct NCC samples (max error3.22e-7) and eight exhaustive reverse searches. Saved immutable report, nine grids, 13 same-frame NIfTI, CSV and verification certificates under ignored data/RHUH-GBM/qc/brain_shift_T12_20261204_r1/.
- Limitations: one patient, no expert material landmarks/cavity, source extraction/atlas confounds, quantized and selected matches, missing surgical-tissue correspondences; no clinical CI or native brain-shift magnitude claim. No model promotion or D3 reopening. Next smallest step is expert review of the nominated intact-tissue points and full cavity boundary before a deformation experiment.


## 2026-12-04 - Automatic T12 deformation differential completed without expert landmarks

- Researcher authorized the automatic route after clarifying that physician landmark annotation is outside the contracted work. Added a separate SHIFT-AUTO card, two frozen configs and six CPU-only Python modules in the isolated Codex worktree. No Patient-003, dev/test, source-label, historical registration, split, training or D3 change.
- Runs auto_r1 and auto_r2 retain all outputs. r2 hardens parent-config identity and a source-only focused missing-tissue stress without changing thresholds or real-data estimates. Twelve controls pass: 4305 accepted/4642 attempts; known local shear median/P90 error 0.148/0.414 mm NCC and0.180/0.438 mm descriptor. Six/five erased centres were tried and none accepted, but this is a small single-hole stress, not clinical validation.
- Six real panels give772 accepted/2304 attempts, identical across r1/r2. Same-side near/far median residuals differ by accepted subset: NCC7 1.08/1.49 mm; descriptor7 3.06/1.57 mm. Only seven same-side near anchors are shared (median1.32/1.36 mm); a few common focal candidates are3-4 mm. Both T1 cross-checks are insufficient. No broad collapse or population distribution established.
- Native audit fully decodes two3D contrast candidates from15archives. Exact native-to-distributed lineage remains unresolved. New whole-head rigid improves a support proxy but both starts reach iteration limits. Separate one-based M142/M144/M145 probe reproduces large-window NCC vectors, with weak smaller-window/cross-method/sequence confirmation.
- Independent verification passed all control truth/errors/counts, real physical geometry/readouts/footprints and r1/r2 equality.50 focused+parent tests pass; Ruff clean. Initial system-Temp fixture permission errors are retained and resolved by a fresh workspace temp path. Matching r2 took150.91s CPU; no GPU.
- Detailed Vietnamese report, figures, native/reference NIfTI, coordinates, exact code snapshots and certificates remain Git-ignored under data/RHUH-GBM/qc/brain_shift_T12_20261204_auto_r2 and its r1 source unit. Outcome INCONCLUSIVE for physical cause, with local correspondence candidates. Do not treat automatic fields as true brain shift or use them to infer a collapse range.


## 2026-12-04 - RHUH training-cohort pre/post correspondence diagnostic completed

- Researcher requested testing the T12 observation across other RHUH cases. Run brain_shift_cohort_20261204_r2 attempted all24 accepted frozen TRAIN cases:23 new patients and T12 reference; no dev/test/Patient-003 access or changes to sources, masks, registration, splits, models or D3.
- Primary NCC7:11/23 eligible,12/23 NA; median patient near-minus-far-heldout residual0.434116mm, patient-bootstrap95%CI[-0.020845,0.703267]mm,7/11 positive. Frozen >=1mm/lowerCI>0 screen NOT MET. Descriptor secondary:10/23, median0.261123mm,CI[-0.297288,0.859061]mm. T1 cross-checks remain insufficient. CI is conditional on eligible cases and excludes within-case matching/physics uncertainty.
- All24 source/figure units completed, with three-plane and axial context, coverage, seven same-frame NIfTI/case,144-row CSV and all-case gallery. Matching2925.44s CPU; summed case walltime3951.77s. No GPU. Independent verifier passed13,127 real rows/55,296 attempts,2,811 controls,22,672 T1ce footprints,all24case geometry/calibration/gates and all final patient-bootstrap/secondary/stratum/CSV values.
- 85 focused+parent tests passed in22.41s; Ruff passed. A Windows normalized-JSON vs raw-byte manifest bug was reproduced and corrected for future producers. Frozen outputs remain unchanged; a narrowly scoped saved-output reporter verifies the legacy scheme plus sidecars and all other raw hashes. Replay returns an identical aggregate without matching. Original executed sources/tests and certificates remain private under ignored QC storage.
- Interpretation: visible operative-region changes recur, but local excess mismatch is not cavity displacement or total brain shift. Limited/selected correspondences, moving far tissue, atlas/skull-strip and MRI/native-lineage confounds prevent a physical-cause conclusion or collapse-range estimation. NA never means no shift or exclusion from training. Keep automatic vectors diagnostic only; no deformation teacher or generator promotion follows.
- Detailed Vietnamese report and all-case image links are in the local run folder. Next smallest step is a separately specified native-source/alignment differential on representative concordant, discordant and low-coverage cases; no doctor landmark annotation is assumed.

- Final presentation QA adds a separately manifested readable gallery without changing32 original report/gallery artifacts. Final related suite93passed in23.83s; Ruff and unchanged saved-output replay pass. The Vietnamese v2 report clarifies residual-available vs raw accepted-point counts and preserves the original report.

## 2026-12-04 - Geometry/signal CPU diagnostic implemented and executed

- Researcher authorized execution of the reviewed GEOMETRY-SIGNAL card. Work is isolated on codex/geometry-signal in data/_worktrees/geometry-signal, based on f2c32da. Authoritative code is in Python modules, with separate private run records.
- Run geometry_signal_20261204_r2 completed 24/24 TRAIN cases and exported four 3D NIfTI controls plus three-plane figures per case. T12 is descriptive and excluded from amplitude fitting/primary aggregation. U1 amplitudes were selected outside each patient; 23/24 selected zero and T22 selected 1 mm.
- Historical C4 independently reproduced: median copy/fill MAE 0.157643/0.133224, mean paired gain 0.027099, bootstrap95%CI [0.019040,0.035667], 23/24 improved. New U1 point-error gain on 11/23 qualified cases was -0.050134 mm, CI [-0.150403,0]. This does not support promoting uniform radial contraction.
- All 192 saved NIfTI ROI-score rows independently recompute, with geometry/units/hash and zero-amplitude parity checks. Strict new support leaves only 3/23 primary-image cases and 0/23 near-tissue cases. Coverage audit attributes primary losses to postoperative foreground proxy (64.9%) and source-pull/erosion (35.1%), with zero primary FOV loss. A separately labelled FOV-only processed-pixel diagnostic preserves the 5% cap and original strict scores.
- Separate calibration r3 increased source sampling caps to64 near/256 far after null controls lacked fit points, without changing accuracy/fit thresholds. All33 controls across T03/T08/T12 passed. Independently verified7762accepted rows/10560attempts and94files. Floors1.020449/1.000000/1.023621mm are engineering source-control results.
- Exported same-postoperative-visit standardized T1/T1ce subtraction for T03/T08/T12 under postoperative_signal_review_20261204_r1, with raw-source provenance, valid support, three-plane figures and limitations for thin-rim partial volume and unverified inter-sequence alignment.
-27focused tests passed, Ruff passed. Early preparation schema-read and snapshot relative-path errors were corrected with records retained; final saved-result replay and NIfTI recomputation pass. Source/config/test snapshots and package versions remain private under the QC run.
- U2 anatomical anchors, trustworthy cavity/rim ROI, exact postoperative hours, native-to-distributed lineage and a trained text/spatial interface remain unresolved. No new model-training outcome is claimed. Detailed report is data/RHUH-GBM/qc/geometry_signal_20261204_r2/REPORT_vi_review.md.
- Completed post-hoc FOV/crop-footprint pixel diagnostic on the same saved24 image controls, cap5%unchanged.15/23 nonreference cases with residual global fit contribute: appearance-only mean MAE gain0.031430,CI[0.020573,0.043035]; warp-only0.000205,CI[0,0.000616]. OnlyT22 contributes a nonzero geometry gain. Exact executed follow-up source is archived; this processed-pixel table does not resolve anatomical-normal-tissue or biological-deformation validity.

## 2026-12-04 - Five-case native-source pilot completed; alignment review retained

- Authorized CPU run native_pilot_20261204_r1 completed all five frozen TRAIN aliases: T02, T03, T04, T08, T12. No dev/test, reference-doctor masks or generator training. Implementation is isolated on codex/geometry-signal in data/_worktrees/geometry-signal.
- Decoded 40 native DICOM sources; saved 40 original NIfTI, 135 common-grid MRI/FOV/label/proxy NIfTI and 20 full-volume subtraction/validity NIfTI. Final images sample original sources once through explicit RAS matrix composition. Summed case walltime: 901.64 s CPU.
- Independent verification passed source redecoding, 60 rigid transforms, 725,103,698 FOV voxels, 131,836,956 nonboundary label voxels and 115,234 numerically compared MRI points (maximum error 0). The 253 MRI boundary samples and 80 label tie/boundary voxels are declared exclusions. Numerical replay does not certify anatomical alignment.
- All 55 image-ROI coverage checks pass the 5% cap (maximum 1.0101% excluded); no positive class disappeared. All 24 focused tests passed in 4.73 s; Ruff passed. Saved source/environment/test package has 38 entries and exact hashes.
- Native post-T1ce preserves more visible coronal/sagittal detail in T02/T08. Historical series lineage remains unverified; do not attribute all blur to our resampling. T1 has 5 mm acquired thickness and approximately 6 mm slice-centre spacing. FOV validity is not tissue validity; extracranial/background subtraction colours are not enhancement evidence.
- T12 native/distributed pre-op alignment remains visibly questionable despite correct replay. A prospectively recorded PRE-only brain-masked rigid/affine sensitivity is running separately; frozen r1 outputs are preserved.
- All transferred labels remain ESTIMATED_TRANSFER_REVIEW_REQUIRED. No cavity ground truth, physical brain-shift range, clinician approval or model PROMOTE. Report: data/RHUH-GBM/qc/native_pilot_20261204_r1/REVIEW_vi.md. Next scientific step must separate intervention R, fluid lumen C and surviving-tissue displacement u.

### Native pilot follow-up — T12 sensitivity completed, 2026-12-04

- Separate PRE-only run native_alignment_T12_20261204_r1 completed. Brain-masked multistart rigid improves heldout negative MI from -0.08478 to -0.51290 and visibly improves lesion/far-anatomy alignment at frozen planes. Affine reaches -0.52603 with determinant 1.02308; the simpler rigid remains the candidate.
- Independent replay passes all three arms, full FOV and nonboundary labels, and 6,298 MRI sample points (maximum error 0). Three focused geometry tests and Ruff pass. Source, tests, figures and verification are saved separately from the original pilot.
- Median 10.85 mm difference between the two PRE-source transforms is registration correction, not physiological displacement. Original r1 mappings/labels remain untouched. Next: a versioned general alignment policy with all dependent label/exclusion transforms checked across the pilot before measuring native pre/post tissue correspondence. Reports retain all clinical/timing/lineage uncertainties.

### 2026-12-04 - T02 label-transfer review and T12 scope correction

- Researcher identified POST ID3/native bright-region mismatch in T02. Separate read-only review native_label_transfer_review_20261204_r2 compares original distributed POST MRI+original label and the SAME transferred label on common native/distributed MRI. Original 223-voxel ID3 lies on a bright focus at all three chosen original-source planes; common distributed overlay fits that focus better than native, especially sagittal. This prioritizes the native/distributed bridge or series lineage for review, without proving the source annotation clinically correct or the exact A_post failure mechanism.
- Official RHUH methods create patient-specific DeepMedic labels on preprocessed SRI24-space images with expert review/correction; author preprocessing uses 12-DOF affine. These are not tumor labels propagated from an atlas. A new rigid bridge cannot be assumed to reverse the original preprocessing exactly. No new fits, source/label changes or training; source hash and MRI-label geometry checks saved with two figures and executed presentation code. No new unit tests for presentation-only review.
- Corrected scope: PRE-only T12 native/distributed sensitivity does not address the researcher's main preoperative-tumor versus postoperative-cavity/residual geometry concern. Cyan in the pilot is PRE pathology on both rows, not a POST cavity label. Keep the cross-visit geometry question open; do not force pre/post masks to match or use questionable native labels as deformation teachers.

## 2026-12-04 - Compression L1/L2 continuation implemented; cohort audit running

- Researcher authorized continuation of the approved GEOMETRY-SIGNAL framework, retaining native-bridge and pre/post geometry findings. Added a frozen COMPRESSION config and prospective card amendments before feature-to-POST fitting. Primary anatomy uses original distributed PRE MRI and original PRE labels; native bridges and POST data do not enter extraction.
- Added fixed DIPY 1.12 PyTorch SynthSeg wrappers plus PRE anatomical/mirror feature modules, smooth U2/Uminus controls, calibration and LOO point-evaluation modules. Automatic anatomy remains review-required, not clinical truth or pressure. Direction is initially LR only; AP/IS unresolved. Reference-plane uncertainty propagates with factor two; repeated PRE disagreement or missing anchors gives NA, never zero.
- Public model SHA256 3023c046e3996796b1e87badeb337cc7edd2da4c79794a0214afc76b63c701fe. CPU profile 112.65 s, 5.36 GiB; isolated CUDA-output-transfer adapter has exact T03 PRE parity (all-label agreement1, LV Dice1, centroid difference0). CUDA profile38.49s, allocated4.24GiB/reserved7.09GiB on6GiB RTX4050; serial inference only. Original CPU implementation/probe preserved. No training or new neural weights.
- Three PRE feasibility cases completed and independently verified: T03/T08 lack three eligible far reference pairs and fail cross-sequence anatomy agreement; T12 has PRE mirror offset -2.833mm and repeat offset difference0.267mm with agreement pass. This is asymmetry, not postoperative movement. Proceeded to the frozen 24-case proxy audit, currently running at data/RHUH-GBM/qc/compression_20261204_r1.
- Initial combined main-runtime tests had43pass/1environment failure becauseTorch was absent; preserved record. Correct PyTorch environment gave57passed/13.11s; after CUDA-import cache regression addition, orchestration4passed/1.94s. Additional calibration5tests/evaluation11tests/verifier3tests pass separately; final full suite and saved-output verification remain to run after integration. No U2 patient fitting has run yet.
- Calibration will keep original T03/T08/T12 and may add up to3 ascending PRE-only eligible aliases via a pinned selection manifest, without POST-guided selection. Full-pipeline known controls, final cohort attrition, point effects and clinical limitations remain pending. Do not describe this running audit as all phases completed or unlock generator-training gates.


## 2026-12-05 - PRE-anatomy continuation executed; directional gate remains unresolved

- Completed24/24 accepted TRAIN PRE audits,29 automatic anatomy volumes and72-file independent source/geometry/feature replay. Source/config/model identities remain fixed; no dev/test or clinician reference masks entered.
- Repeated PRE anatomy agrees only forT12/T17. Required reference audit leaves19 NO_REPEAT+5 REFERENCE_UNAVAILABLE,0 stable references; full-reference sensitivity changes primary offsets by1.934/4.385mm. Do not interpret these proxies as physical displacement.
- Completed and independently verified12/12 source controls onT03/T08/T12/T17. Mirror response median/P900.020156/0.040981mm,n6; engineering floor1.0mm. Verified40960 warp samples, minimumJacobian0.784002,28 feature calculations and all missing rows.
- Actual U2 evaluation is fail-closed:0/23 primary patients,24x5=120 NA rows, no fitted arms or CI. Final calibration provenance and mandatory reference audit are checked before POST targets. Independent evaluator audit18checks/136hashesPASS; original records retained.
- Additional PRE support review:14/24 cores have>50% outside anatomy>0; T01/T03 omit core+adjacent tissue, not repaired by3D hole filling. Raw geometry matches; pial-surface distance from this support is unreliable and is not an approved condition. Original r1 features are untouched.
- Final96focused tests passed in25.44s; Ruff passed. Older failed environment/sidecar-verifier logs retained. No neural training or clinical promotion. Exact source/config/test/environment package and REPORT_vi.md/gallery.html are in data/RHUH-GBM/qc/compression_20261204_r1; implementation remains isolated in data/_worktrees/geometry-signal.
- Next: repair PRE measurement support/reference under a new run; native/distributed anatomy sensitivity is a proposed discriminator. Real-patient field efficacy/safety, trustworthy cavity/rim realism and trained text/spatial output checks remain pending. Do not call all plan phases complete or reopen D3.

- Final reviewed narrative: data/RHUH-GBM/qc/compression_20261204_r1/REPORT_vi_final.md. Delivery archive132source/evidence members,22saved-artifact hashes; CRC/member hashes and frozen producer hashes verified. No images or weights in source archive.


## 2026-12-05 - Reference-only review of revised doctor RC annotation

- Researcher confirmed week-000-2. Viewed revised Patient-003 RC on matched atlas T1ce/T1/T2/FLAIR in three planes; full RC includes substantial dark-gray contents plus black foci, while Necrotic_NonEnhancing remains separate. Correct the prior black-only cavity interpretation; C_ref completeness and collapse claims remain unverified.
- NRRD4D layers preserved; SimpleITK array parity and physical geometry pass. Annotation is inprogress and reference-only: no train/eval, threshold/split/source/mask/model/run-score changes. Separate local review and hashed figures saved in data/annotation_reference_review/Patient003_20261205_r1; dated plan comments added.


## 2026-12-05 - Existing brain-support source check

- Read-only hash/geometry-checked PRE T01/T03/T12 source foreground covers100% of original core in allthree. Existing source support should be reused/QCd instead of interpreting SynthSeg>0 as full brain. LUMIERE explicit brain masks confirmed; RHUH local NIfTI package has no separately named brain mask. No model, label, source, split or historical output changed. Detailed caveats and native/atlas/subtraction distinctions appended to the GEOMETRY-SIGNAL card.


## 2026-12-05 - Support/ROI pilot handed to researcher Colab

- Researcher requests that all new real-MRI work execute in Colab. Implemented source preflight, existing-support/envelope/pathology-excluded ROI, optional same-visit native candidates and immutable report phases in new brain_support Python modules, isolated in codex/geometry-signal. No real patient arrays, registrations, anatomy inference or training for this new pilot ran locally.
- Thin notebook clones an exact code commit, isolates pinned CPU packages and calls Python CLI functions. No fixed GPU metadata, manual code upload, Torch or model auth. Existing DriveRun handles local-runtime output sync/recursive restore with server MD5; INPUT mount remains read-only to this workflow.
- Final94 synthetic/mock/physical-transform tests passed6.31s; Ruff passed; six notebook code cells parse with empty outputs and no accelerator metadata. Corrected original-mode provenance, optional-source coupling, notebook-context startup, independent pair pull/coverage readback and budget-stop reporting before handoff.
- Real pilot remains NOT_RUN:planned6 TRAIN patients/12 source volumes, optional3 patients/6 native volumes. No patient baseline effect/CI, no healthy-tissue or full-cavity validation, no U2/D3 promotion. Next:researcher runs preflight then support on Colab; native optional when the bound prior QC folder is available.

- Delivery verified on GitHub:branch codex/geometry-signal, notebook commit b346cbf50b3627f83fde0c57390d9e30460ed853, pinned code b9ac2c5a1ff74bfa8c78c6fa330c3062a913b2d9. Remote branch SHA confirmed. New thin notebook copied into main notebooks directory; Claude checkout/branch untouched. All new real-patient execution remains user-Colab NOT_RUN.


## 2026-12-05 - Correct support notebook Run-all workflow

- Inspected the researcher-saved notebook:preflight completed6/6 source patients with exit0, but support/native never ran and0 PNGs was expected. This is orchestration/wording confusion, not measured patient exclusion or support failure.
- Replayed actual notebook phase cells against a mocked runner:before correction2failed/2passed. Split preflight, support, optional native(defaultFalse) and report into explicit cells; Run-all now processes source support. Display selects the most advanced report snapshot instead of presenting historical preflight zero-completion as the outcome.
- Final9focused notebook/Drive-mock tests passed0.35s; Ruff passed; all9code cells parse and UTF-8/empty-output/no-GPU-metadata checks pass. Scientific backend stays pinned tob9ac2c5a1ff74bfa8c78c6fa330c3062a913b2d9; roles, geometry, thresholds and existing run identities unchanged. The executed user notebook remains byte-identical with a private evidence copy. No patient-volume processing ran locally.
- Existing runtime:launch support using current run_drive and RUN_TAG, then report; native only when bound inputs were configured at run creation. No new run is needed merely to advance from preflight to support.


## 2026-12-05 - POST support exclusion and PRE envelope review

- Reviewed saved Colab brain_support_roi_r2 notebook outputs:6/6 source cases,12 PNG,167 artifacts MD5-confirmed; native skipped. Extracted only existing notebook PNGs for review; no MRI-volume jobs ran locally.
- T01POST green ROI uses its own POST IDs1/2/3+10mm. Without trusted fullRC coverage it remains a support/known-pathology-exclusion proxy, not a validated healthy/stable tissue mask. Surgical-region contamination and PRE-envelope coverage are separate unresolved issues; no threshold was changed or mask expanded.
- PRE/POST panels currently select centres independently; T01 centres differ. Matching physical planes and3D independent positiveRC/rET coverage are needed before quantifying outside-PRE-envelope loss or displacement. Proposed checks recorded beside the affected plan passage with dated commentfromcodex markers; not implemented, no new numeric cavity/motion finding or generator promotion.


## 2026-12-05 - Display slice correspondence audit

- Reviewed renderer, export producer and loader:within each PNG the MRI/label/ROI share canonical orientation and exactslice indices. Four focused phantom/display checks passed1.86s under flips, axis permutations and anisotropic grids. No new patient-volume jobs ran.
- PRE and POST choose separate centres; T01POST has no IDs1/3 core and uses whole-support centre. DisplayedPRE/POST planes therefore differ. Row3 untinted exclusion includes3D10mm dilation, not original cavity segmentation; neighbouring-slice labels can affect that exclusion.
- Visual comparisons require matching physical planes and separate original-label/exclusion contours before attributing apparent mismatch to missing cavity or tissue shift. Original label anatomical correctness remains unverified by this code audit. Dated plan comment records this qualification; production code/labels/thresholds/run records unchanged.


## 2026-12-05 - Matched physical-plane support review implementation

- Researcher approved the display check after clarifying equal planes do not prove tissue correspondence. Added a separate derived-run CLI/config and thin Colab notebook, reading saved source-support MRI/labels/exclusions/FOV only. Explicit orthogonal RAS-mm planes use one PRE centre/extent and fixed -10/0/+10mm levels; each source affine and accepted pull is used once. Export mode rejects reapplying a POST transform.
- Clean MRI and per-ID original-label views distinguish dashed10mm exclusion from full cavity truth. Missing source FOV is gray, reported per plane and masked during contour generation to prevent artificial pathology boundaries. No landmark extraction, registration fitting, mask editing, displacement estimate or generator promotion.
- Focused geometry/display/immutable-resume/mocked-Drive suite:49passed4.85s; Ruff passed. Independent fixtures cover anisotropic/oblique/flipped/different grids, planted pulls, same-world label sampling, missing FOV, valid zero tissue, empty core, geometry mismatch and source tampering. Integration testing found a gallery ordering issue on resume; fixed deterministic MRI-before-label ordering. Source records and derived outputs remain byte-identical on resume. Clinical alignment and labels are unverified.
- Existing support source brain_support_roi_r2 and researcher-executed notebook are preserved. New patient-volume work remains NOT_RUN locally and on Colab until researcher execution; planned6TRAIN cases/12source volumes, no patient primary comparison/CI. New notebook defaults output support_matched_planes_r1 and calls tested Python modules; no fixed GPU or manual code upload. Next:Run all in Colab and inspect matched MRI before label/exclusion views; only then assess whether original-label or anatomical alignment problems persist.

- Final matched-plane handoff:scientific backend pinned to ccee3a40e9d66d9667c1cabe9df0cb745ad2d41b; new notebook has6parsed clean-output cells and no accelerator metadata. Final49focused tests passed4.81s; Ruff passed; synthetic figure layout visually checked after adaptive title/legend margins. New notebook copied to main without changing the researcher-executed support notebook. Source run brain_support_roi_r2 remains read-only; derived output defaults support_matched_planes_r1.


## 2026-12-05 - Authorized local support run and portable image delivery

- Researcher explicitly superseded the earlier Colab-only preference and requested local execution. Ran support on6frozenTRAIN cases/12volumes in brain_support_roi_local_20261205_r1, then matched physical-plane review in support_matched_planes_local_20261205_r1. Both completed6/6; source report snapshot2572e2d67af359fe has6/6 independent saved-NIfTI audits PASS. No native fitting, training, raw-image/label edit, dev/test or doctor-reference access.
- Independent metadata review:all12 PRE/POST readout rows exactly match the prior Colab support notebook, including coreNA/coverage/support/remaining10/pair status. Source manifest/split/policy, accepted24 alias derivation and6TRAIN source bindings pass. This is numeric support parity, not PNG byte parity or clinical validation; local optional saved-anatomy overlays may differ. T01/T08/T12 matched PNGs visually inspected.
- Delivery bug identified from saved notebook:all24 Drive artifacts were MD5-confirmed, but /content FileLinks and standalone relative-image HTML are unusable in some Colab/Drive views. Preserved completed scientific runs and executed notebooks. Added exact Drive folder-ID links plus separate stdlib download notebook/exporter:embedded-image HTML and deterministic PNG/report ZIP, with no NIfTI/private identity.19focused delivery/local-context/mock tests passed5.03s; Ruff passed.
- Local private package support_matched_planes_local_20261205_r1_delivery_r1:12/12 PNG archive hashes and12/12 embeddedHTML payload hashes pass; ZIP CRC/output hashes pass. Source runs unchanged by packaging; no local result was uploaded to Git or externally. New download notebook packages existing Drive r1 without rerendering or scientific dependencies.
- Provenance qualification:historical config retains researcher_colab_only, overridden by this explicit dated local authorization; actual identity.execution is LOCAL_CPU. An unused notebook-orchestration helper changed during source execution; preserved all20 exact beginning-of-run code/config hashes in data/_runtime/local_support_code_snapshot_20261205_r1, recovering its bound Git bytes without rewriting the immutable identity. No claim of exact reproduction from a later current tree.
- These results confirm technical completion/display and source readback only. No anatomical landmarks, material correspondence, fullRC truth, biological displacement, generator benefit or clinicalPROMOTE; primary clinical endpoint/CI not measured. Next:review direct PNGs, then select corresponding surviving-tissue features if anatomical alignment still needs verification.


## 2026-12-05 - T01 official POST ID2 source and modality check

- Researcher asked whether the orange contour is displaced on the original official MRI, with RAM2 proposed as a conditional noise fallback. Read the hash-bound original T01POST T1ce/segmentation and same-visit, same-grid FLAIR/T2. New private review:qc/T01_original_post_label_review_20261205_r1; original source files remain unchanged.
- Replayed the accepted saved PRE-to-originalPOST pull using existing target_in_frame and recorded normalization:0label-voxel disagreements and normalizedMRI MAE/max0.0/0.0 against archived export. This rules out a new export displacement in this tested T01 path, not original anatomical annotation error. Display samples the exact screenshot physical planes for all modalities, with no new registration fitting.
- Visual engineering observation:orangeID2 overlaps FLAIR-bright regions in the inspected axial/coronal/sagittal planes. ID2 means peritumoral signal alteration (edema/non-enhancing tumor), not cavity; viewing only T1ce encouraged the wrong contour expectation. No clinical boundary certification, new RC truth or brain-shift estimate; no reason to relabel official masks from this image alone.
- RAM2 saved results reviewed read-only:source_audit only,24/24source pairs geometry-valid,2/2T08native candidates,41artifacts MD5-confirmed. No actual pretrainedRAM2 restoration, B0/B1 comparison, PSNR/SSIM benefit orCI is recorded. It remains a separate intensity-restoration pilot; it cannot establish MRI-mask spatial correspondence. No restoration inference was launched in this diagnostic.
- Next:use original FLAIR/T2 to inspect ID2 and source T1ce to inspect ID3; treat fullRC exclusion/remaining-tissue correspondence separately. Do not infer every visual difference is label displacement or that technical replay proves all labels clinically correct.


## 2026-12-05 - Point-anchored cavity geometry and bounded image pilot

- Researcher authorized a displacement/C_ref coverage test and conditional image pilot for the next-day report. Added a preregistered two-case TRAIN-only card/config and isolated Python geometry, scoring, frozen-model inference and reporting modules. POST centre and six separate check points per case are unreviewed engineer approximations (oracle), not expert RC or a PRE-only predictor. No surrounding-tissue collapse/force model or tissue-correspondence claim.
- Primary geometry run centroid_pilot_20261205_r2 completed2/2; r1 preserved and superseded after full-template clipping-accounting correction. T03 displacement26.311mm,61.15%template outsidePREsupport,actual3/6points=>NO_GENERATION. T12 displacement13.158mm,6/6points;12mmmargin required to retain100%realID3. ZERO also passes at12mm,so DIRECTION_BENEFIT_UNIDENTIFIED. Narrow5mm PLUS6/6vsZERO1/6points costs rETcoverage16.89%; no clean mechanism win. Sparse points do not certify entire cavity coverage.
- Actual centroid_generation_20261205_r1/T12_smoke:Stage5r2 fallback (notK1/H12),ZERO/PLUS,seed11,3slices82-84,75.0s,peakUNet2.065GiB. Remaining volume copiesPRE. PRE condition/prompt/noise/crop/commonF matched; initialization differs. Free mask discarded, no cavity-label success. No-rET prompt is hypothetical despite nonempty observedID3; not actual-outcome reconstruction. Nested model.inference is stale preparation metadata; outer record and saved outputs show actual completion.
- Visual finding:diffusion retains substantial original PRE tumour appearance; convincing postoperative cavity not demonstrated. Does not falsify a model actually trained for cavity spatial conditioning. No reason to expand inference before testing the intended current cavity checkpoint. HistoricalA1STOP/D3/D4 gates remain.
- Verification:41focused testsPASS;735independent geometry/mask/hash/gate checksPASS;35saved MRI/report/ZIP/embedded-PNG checksPASS;RuffPASS. MRI finite;outsideF and ungenerated slices exactPRE. Private delivery qc/centroid_report_20261205_r1 contains Vietnamese report,3PNG,embeddedHTML andZIP. No dev/test,raw-image/curated-mask/split/weight changes,newtraining or private Git export. Code remains on isolated codex/geometry-signal; main/Claude model files untouched.
- Next smallest step:review report with researcher; repeat the matched initialization diagnostic against the intended existing cavity pipeline/checkpoint in Colab, with T03 support limitation separately resolved. PRE-only displacement prior and surrounding-tissue collapse remain unimplemented; no population effect/CI or clinicalPROMOTE claimed.


## 2026-12-05 - Text-to-3D displacement pilot plan

- Researcher requested a detailed plan, with literature-informed displacement scenarios and the latest cavity morphology preserved. New card EXP-2026-014-A1-TEXT3D-PILOT defines deterministic text-to-schema-to-vector-to-3D-SDF preprocessing; no separate quantitative neural network or graph encoder is proposed for the first pilot. CLIP retains MRI/rET semantics.
- Read primary brain-shift literature and exact A1/code/config contracts. Proposed numerical sweep0/3/6/10mm, stress15/20/25mm, optional30mm geometry extrapolation. These are engineering commands, not a pooled confidence interval or a validated RHUH cavity-centre prior. Preserve free MRI-mask generation, q1 for the position test,5mm margin, fixed original-K fill and commonF/crop/noise; broader RC may contain gray contents.
- Plan separates compiler/geometry validation, target/model preflight, matched H11/H12 training and held-out control evaluation. Random literature displacements cannot label unchanged realPOST targets. Historical A1 representation STOP remains; no new training is implicitly authorized by this plan. Independent review requires full family z extent for3D centre metrics, common input-defined denominators with failed outputs counted, and distinguishes opposite counterfactual commands from wrong conditions in paired-loss diagnostics.
- Changed documentation only. No model code, config, notebook, data, labels, split or completed run changed; no new tests, patient processing, fitting, training or generation ran. Existing centroid smoke is not validation of this proposal. Next:review/freeze the new card, then implementP0/P1; resolveP2 dependency before GPU training.


## 2026-12-05 - Verified external comments on the TEXT3D pilot plan

- Researcher requested verification and selective plan corrections, not model implementation. Independently
  recomputed template clipping on 24 TRAIN + 3 RHUH DEV PRE masks/support: 486 direction rows, 1,458 direct-helper
  versus sparse-voxel assertions PASS in 72.01 s; all 27 NPZ hashes match sidecars. No MRI intensity decoding,
  GPU, training, generation, test access, raw-image/curated-label/split/checkpoint or completed-run edits.
- At +/-10 mm, 15/24 TRAIN fail at least one axis; S-only fails 10/24. At 6/3 mm any-axis failures are 7/24 and
  1/24, but S-only failures are 4/24 and 0/24. D2 selection is positive T16 then negative T15. Symmetric S10
  retains only 1/3 RHUH DEV, so the prior >=6/7 design could not pass even with all four LUMIERE cases eligible.
  These are input-support feasibility measurements, not a clinical cavity/brain-shift metric or model benefit CI.
- Plan correction chooses symmetric pairs when feasible, otherwise zero plus the sole feasible sign, entirely
  before outputs and common to H11/H12. Keep the 5% support gate and >=3 mm response floor; report pair types
  separately. PRE intensity foreground is not a verified pial surface. Three RHUH DEV now pass S10 template
  clipping in at least one direction; complete crop/latent/LUMIERE eligibility remains unverified.
- Confirmed p is truncated to PRE core+2 mm and A1 target compatibility can conflict with translated R. Require
  the full 24-TRAIN anchor/ID3/p audit and parent target/representation amendment before P3; this audit is not
  completed by the clipping check. Union envelopes do not create positive supervision; no target/loss was changed.
- Corrected t501 interpretation: EXP010 recorded zero decoded cavity share in the core in 20/21 runs, not proof
  of empty whole-volume masks or a causal inevitability for H12. Added a bounded full-sampler TRAIN preflight
  and separately frozen joint981 fallback; no existing mask981/image501 API is claimed. H11 remains the expected
  no-response control. POST-only shift augmentation is not adopted as a valid real-pair transformation.
- Added explicit equal-patient estimator, patient-level exact sign check, seed11-only primary inference, MRI
  repeat/lobe/initialization diagnostics and their limits, and cross-platform canonical UTF-8 LF hashes. Appended
  four verified primary brain-shift references to the citation ledger and named the isolated implementation branch.
- Files changed publicly: the TEXT3D plan, citation ledger and this dated Progress/Event entry only. All findings
  are dated commentfromcodex plan revisions, not approval of model efficacy or reopening historical parent gates.
  Private verification is under data/qc/text3d_comment_review_20261205_r1. No production code/config/notebook change.
- Next smallest step: freeze the corrected proposal, implement geometry/compiler fixtures and complete the TRAIN
  target audit; keep long GPU training blocked until parent supervision/representation and sampler preflight pass.


## 2026-12-05 - TEXT3D CPU implementation and Colab handoff

- Researcher authorized implementation. Added deterministic restricted text/schema compiler, PRE-only physical
  q1 translation/SDF family, support-feasible pairs, immutable P0/P1 TRAIN runner, target dependency audit,
  NIfTI/CSV/PNG/embeddedHTML/ZIP delivery, frozen config, thin CLI and CPU Colab notebook. All code lives on the
  isolated codex/geometry-signal branch; root receives the clean notebook and dated documentation only.
- Quantitative text is compiled into the requested SDF condition; canonical CLIP prompts retain A1 semantics.
  Common source fill/crop/F/U remain matched across commands. No mesh/graph encoder, force/collapse model,
  target relabelling, codec/loss change or model training added. Exactly5% clipping is inclusive; dilation is
  computed before frame clipping. No automatic legacy point import or PRE-only prediction claim.
- Missing TRAIN anchors retain original-region reference statistics and explicit reasons; generated anchor
  templates contain null coordinates until measured. Target/representation remains blocked, and P2-P5 are
  explicitly not implemented in this first runnable notebook. No user Boolean or positive geometry row unlocks it.
- Tests actually run:164 focused synthetic tests passed6.71s, including34existing centroid regressions;
  Ruff passed after import-order fixes. Phantom integration verifies MRI/mask NIfTI world geometry and mm,
  source/split tamper checks, subset denominators, requested text condition export, HTML embedded images,
  ZIP CRC/file hashes, immutable rerun refusal and mock Drive destination/server-confirmation failures.
  Synthetic figure visually inspected. Tests remain ignored per researcher instruction.
- No real patient cohort job, live Colab/Drive execution, GPU/weights/VAE/UNet, training, generation, DEV/test
  or clinical efficacy check ran. Clinical/image-generation primary endpoint/CI:NOT_MEASURED. Existing private
  source data, curated masks, frozen splits/checkpoints/completed records and Claude's changes preserved.
- Next:researcher runs the pinned CPU notebook on Colab with all24TRAIN; inspect geometry and target tables,
  complete standardized TRAIN anchors and resolve the parent target/representation amendment before P2/P3.

- Colab handoff pinned backend `810890c17eff66a10dfc6ef91dca924306770aaa`; notebook has7clean cells, explicit command_text wiring, no GPU metadata, and invalidates cached project modules before import. Live Colab/Drive remains NOT_RUN.


## 2026-12-05 - TEXT3D P1 completed TRAIN audit

- Researcher requested completion of P1. Added saved-run target audit and thin Python CLI on isolated
  codex/geometry-signal; reused Colab geometry and frozen weak p, no geometry sweep/model training.
- Run text3d_p1_20261205_r1 at code54fb9684485160bd389b4f2dddbbe1df33bf707f audited24/24 acceptedTRAIN
  in203.01s CPU. Exact source NPZ/split/policy and historical r2/CREF p bindings checked. New source-bound
  engineer anchor protocol frozen before scoring;19provisional points visually confirmed in exact3planes,
 18retainedusable,5UNCERTAIN,1repeat-disagreementNA(T16:8.246mm>6mm). No point averaging/coverage tuning.
- P1 audit_complete=True; data_ready5/24, training_enabled=False. Compatible cases T05/T11/T18/T20/T22
  are all rET-negative.13/18 measured shifted conditions do not contain100%oldC_ref; T12 misses3/220voxels
  while preserving296/296rET. T13 has0/763rETcoverage and1881Rvoxels outside savedF. All18measured clips<=5%.
  These are current engineering compatibility criteria, not evidence19images are poor or labels wrong.
- Baseline R retains>=95%rET7/7positive and100%C_ref24/24. Six unresolved-point cases remain in24patient
  denominator. C_ref is PRE-restricted weaksupervision, not fullRCtruth; point displacement is not measured
  tissue motion, a calibrated CI or a fitted PRE-only prior. Repeat coordinates were hidden from primary
  placement, but inherited project context prevents a formal clinical blinding claim; deviation recorded.
- Tests actually run:174focused/regression tests PASS20.94s; RuffPASS. Independent verifier using direct
  voxel shifts and physical-ball dilation(no productionimports) PASS4058checks22.93s, zero mismatch;
  private HTML/CSV/manifest/embedded24PNG readback PASS137checks. Test archive/JUnit/hashes remain private.
- Private immutable report: data/RHUH-GBM/qc/text3d_p1_20261205_r1; readable report/images in sibling
  text3d_p1_20261205_r1_delivery. No raw/sourcep/curatedmask/frozenroles/checkpoints/completedruns or executed
  usernotebook changed. No GPU, neural generation, DEV/test or external data upload. Clinical endpoint/CI:NOT_RUN.
- Next: resolve approved parent target/representation amendment and T16anchor before fixed T16/T15 P2
  preflight; do not change thresholds or substitute five negativecases automatically. Plan§16 records findings.


## 2026-12-05 - Correct P1 old-reference interpretation after researcher challenge

- Researcher correctly noted that the PRE-bounded old C_ref is itself part of the problem being repaired.
  Corrected plan interpretation:100%old-reference containment under translated R is a diagnostic of the
  old supervision contract, not scaffold validity, full-cavity coverage, or permission to force points back.
- Withdraw the blanket 'only5/24ready' interpretation. The frozen run actually shows5/24matching its old
  compatibility checks(5/18usablepoints); allfiveareID3negative.13/18haveoneormoreold-referencevoxels outside
  shiftedR. These counts do not establish which geometry/reference is correct or disprove the new approach.
- Historical p is explicitly rule-derived, restricted to PREcore+2mm and other support/label filters;
  its thresholded subset is not validated fullRCtruth. Baseline100%containment is largely construction.
- Existing measured records/points/thresholds remain unchanged. New presentation adds visible oldC_ref,
  original/shiftedR and missedvoxels on exact common-world POST planes. No model, supervision or data-role change.
- Next:repair the cavity supervision contract rather than steer geometry toward the oldp. Any new training
  target/recipe needs an amendment; removing the oldcheck alone does not validate a new target. Plan§17recordscorrection.

- Added private overlay evidence for all24TRAIN:38embeddedPNG in gallery_with_detail_standalone.html,
  including actual missed-voxel planes and nearest-pixel T12detail; C_ref remains oldp>=0.5, with distinct
  R0/Rdelta/missed/ID3layers. Renderer checked150full3Dcounts and163hashes;14T12/T13NIfTI exports preserve
  exact arrays/affine/mm. Root directly viewed6namedPNG, including zero-miss and NAcontrols. These checks
  establish display/source integrity only; they do not validate C_ref as fullcavitytruth or scaffold correctness.


## 2026-12-05 - Clarify command control versus patient-specific displacement prior

- Researcher correctly separated supplied-command control from a learned PRE-only patient displacement prior.
  P1 validates deterministic text/schema-to-RAS-to-R/SDF geometry only; neural MSF response and a PRE-only
  displacement prior have not run/been implemented. A missing prior does not prevent a commanded-control pilot.
- Withdraw patient-wide ineligibility interpretations from these checks. Frozen CPU report retains all24 accepted
  TRAIN with geometry_completed=geometry_ready_patients=24 and errors0; no split/policy/cohort exclusion changed.
  Clipping/support limitations apply to a particular command/readout; six uncertain anchors are NA for that
  retrospective analysis. Hypothetical scenarios need not reproduce the actual historical POST outcome.
- Real supervised TRAIN pairs still require a coherent condition/target definition; this is distinct from
  hypothetical inference and does not authorize fitting patient geometry to old p. Plan18 records this distinction.
- Added private INTERPRETATION_vi_r2.md, explicitly superseding the interpretation of the earlier prose while
  preserving original reports/metrics/points. No source, model, threshold, role or training change; no GPU required.


## 2026-12-05 - P2 text policy and realism objective

- Researcher directs the next step to neural generation and plausible-realistic counterfactual images, not
  reproduction of the same patient's observed surgical outcome. Clarified P1 geometry impact vs untested MSF response.
- TRAIN-pair conditions use that TRAIN patient's observed geometry/semantic supervision with provenance and
  uncertainty; generated scenarios use declared commands and the existing common0/3/6/10mm engineering ladder,
  PRE-specific scaffold/support, no query POST-guided choice. The ladder is not a clinical displacement prior/CI.
- Canonical A1 CLIP text carries cavity/rET semantics; numeric direction/mm goes through existing compiler to
  RAS/SDF. Hold rET/q/source/F/crop/full-z/noise fixed within a displacement comparison. No VLM/graph/prior detour.
- P2 remains a bounded matched H11/H12 fit+full sampler preflight on Colab; unchanged zero-init H12 is parity only.
  Existing run_d2 is not a matched translation runner. Record supervision recipe explicitly, no forced oldC_ref fit.
- Added plan19 and a private concrete command bundle using the tested compiler. No neural run, model edit,
  new target/loss/codec or clinical realism finding. User retains Colab accelerator choice.


## 2026-12-05 - Main TEXT3D GPU notebook prepared

- Researcher requests direct main GPU train/generate, no separate100-updateoverfit; confirms user runs Colab.
  Implemented data/cache, matched500-step H11/H12 runner, model/Drive launcher and clean7cell GPU notebook.
- All24TRAIN retained;19frozenprimarypoints including explicitlyprovisionalT16 condition TRAIN,5zero-channel
  missing sentinels. RealPOST supervises appearance; unchanged legacyweakp maskteacher remains a baseline
  limitation, not fullRCtruth or a containment gate. No newmodelblock/loss/prior or patient exclusions.
- Actual COMMAND_TEXTS compile to requestedSDF before neural execution; canonicalCLIP semantics retaincavity/rET.
  Default generation zero/+10S on T16/T15, fullZ, seed11, rho.9. Samefamily/source/noise; source loader readsPREonly.
- Progress prints every10updates, checkpoints250/500; compactweights and outputs published viaDriveMD5,
  fulloptimizer state/cache local-only. Fresh run tags preserve oldrecords. No fixedGPUmetadata, no codeupload.
- Validation actually run:42focusedCPUtests PASS13.69s, RuffPASS, notebookAST/nooutput/nofixedGPU checksPASS.
  Includes full24dummy512grid cache, source/ZIP checks, exact500updates and10000identicaldraws perarm,
  emptyDrive-preflight integration, TF32-offparity, realcommand wiring, fakegeneration/NIfTI geometry andmocklauncher.
  Private4.13MiB bundle285checksPASS and actual loader smokePASS; allsources/points/oldruns unchanged.
- Tests used CUDA_VISIBLE_DEVICES=-1; no localGPU, modeldownload, realVAE/modeltraining or liveColab execution.
  GPUquality/runtime/VRAM and clinicalendpoint/CI:NOT_RUN. Useropens pinnednotebook, selectsGPU andRunall.


## 2026-12-05 - Repair historical K1 hash-convention compatibility

- User's Colab stopped before model loading: K1 source/split/policy verification rejected the unchanged cohort.
  Reproduced the same ValueError with the original e_series.make_lineage producer. K1 hashes parsed canonical
  JSON; the private bundle pins original file bytes. The initial launcher fixture incorrectly used one digest
  for both conventions and missed this compatibility error.
- Bind original split/policy bytes to the private bundle and frozen config, then compare canonical JSON digests
  to K1. Enforce exact patient-to-export hash mapping and sorted TRAIN membership, no LUMIERE; retain lineage,
  initialization-step and binary weight checks. No checkpoint, private ZIP, data, split, target or budget changed.
- Actually run: 52 focused CPU tests PASS (21.61 s), including original-producer integration, swapped export
  hashes, changed split/policy/members and unexpected LUMIERE; Ruff PASS. Schema replay with the actual frozen
  documents and all24 source identities PASS. This was not a download/replay of the actual saved K1 record.
- No GPU training/model download was run here. New backend/notebook pins supersede the broken launcher;
  user reruns setup and main on Colab, preserving prior run records and using a fresh tag if files exist.


## 2026-12-05 - Repair vendored UNet checkpoint API compatibility

- User's next Colab failure occurred when modern Diffusers passed enable= to the vendored legacy
  _set_gradient_checkpointing(module,value=False) hook, before the first training update. Earlier mock-model
  tests on Diffusers0.27 did not exercise this actual-model API mismatch.
- Minimal runner adapter selects the legacy hook by signature and applies it to every nested block. Native
  models retain the native API; unrelated TypeError is not swallowed and incomplete flag activation raises.
  Startup records the compatibility path and number of enabled modules. No model/loss/target/budget change.
- Installed a separate ignored exact dependency stack (Diffusers0.40.0, Transformers5.17.0), without changing
  original environments. CUDA and model/network access disabled during tests. Actual small random-weight
  vendored H11/H12 UNets reproduce the original TypeError; the adapter enables all9 checkpoint flags.
  Each exercises4 JCA processors and240 finite gradient tensors; on/off loss and max gradient differences0.
- Actually run: combined59CPUtests PASS13.64s on the exact notebook Diffusers/Transformers stack, including
  the real UNets and all previous TEXT3D controls. RuffPASS. Tiny random-weight CPU tests do not verify the
  full SD-sized checkpoint, ColabPython3.13, GPU VRAM/throughput or the500-update train/generation result.
- Preserve failed records; updated pinned notebook uses a new run tag. No localGPU or clinical-quality claim.


## 2026-12-05 - Reduce Drive I/O and remove capacity/probe checks

- Researcher explicitly requests grouped, fewer Drive calls and no capacity checks. TEXT3D skips the
  old create/update/download/delete preflight probe. Legacy preflight also no longer calls about/storageQuota;
  its free_gib compatibility value is None. No model/dependency version changed.
- DriveInventory is shared between output and K1 within one API/account session. Complete paginated directory
  listings are reused; create/upload responses update metadata, including modifiedTime and verified MD5.
  sync(paths) publishes only changed groups plus pending failures, never paths outside output; sync() remains
  available to old callers. Generation publishes one patient/arm group. A failure publishes partial logs once.
- Final confirmation refreshes each relevant directory once per round and retains authoritative MD5 checks.
  Existing-run protection uses fresh metadata; uncertain folder creation/upload failures reconcile on retry
  rather than create duplicates or stop training. Local originals remain available when Drive fails.
- Actually run:85focusedCPUtests PASS20.73s, RuffPASS, on Diffusers0.40.0/Transformers5.17.0 unchanged.
  Includes18 counting-Drive tests, launcher no-probe/selective-publish/failure-log integration and real small
  UNet forward/backward regressions. No live Drive traffic or GPU training was run.
- Matched fakeAPI8groups x5files: metadata listings52->10(-80.77%), total counted requests100->58(-42%);
  media uploads40->40 and foldercreates8->8, final40-file content identical by MD5. Final-source r2 report
  preserves r1. This does not claim a real network speedup or guarantee against all server rate limits.
- Notebook pin/run tag updated; sources, splits, targets, checkpoints and completed records remain unchanged.


## 2026-12-06 - Read completed TEXT3D r3 and add one-cell posthoc comparison

- Executed notebook actually contains gpu_main_r3/backend6e68c9a: H11/H12 each500updates,8/8COMPLETEoutputs,
  Drive149MD5confirmed and0failed, summary7777.95s. This is real returned GPU evidence; the later low-I/O patch
  was not the code used for this run. Final gallery contains16PNGs(source/raw/composed), no realPOST reference.
- Missing MAE/SSIM/Dice was an implementation omission. Added CPU-only saved-output reader, comparison renderer
  and one-cell Colab wrapper. RealPRE/registeredPOST, filledsource andfour H11/H12 outputs share PRE-selected
  physical planes; raw has a separatepanel. OfficialPOST overlaysID3only; generatedID1cavity/ID2peritumoral
  signalalteration/ID3rET named explicitly. No cavityGT or cavity-truthDice invented.
- Metrics reuse common-core500voxel/5%coverage conventions: normalizedMAE, axial-windowSSIM, officialrETDice
  onlywhen supported/appropriate and FPmL/components for negativeGT; PREcopy/sourcebaselines andraw/composed
  outsideFchanges remain separate. Requested-to-POST comparisons labelledcounterfactual-reference only.
- Localfirst, fallbackfetches only requiredrunrecords/arrays via sharedDriveinventory, noweights/softfiles/quota.
  Cases render through callback on the same loadedarrays, not rereading all volumes. New timestamped analysis
  folder withCSV/report/PNG/embeddedHTML, one groupedoptionalDrivepublish; originalrun andnotebook unchanged.
- Actually run16focusedCPUtests PASS15.97s; RuffPASS. Pureimportproof loads noTorch/Diffusers/Transformers.
  Includes savedfloatNIfTI/uint16rawquantization, hashes/affine/U, NA/emptyGT, inclusive5%coverage, phantom
  renderer andone-cell/fallbackfixtures. Actualr3fullvolumes are notlocal, so no numericpatientquality result
  was computed here; userpastescellto scorealready-savedvolumes, with no train/regeneration/GPU execution.
- Private annotated notebookgallery extracted underqc/text3d_r3_review_20261206_r1. ExecutednotebookSHA remains
  c837fb1d7c3f6860045f2896caa3b5a5bb8cf0886ab2590d923809ca0f7eef17. Root viewed3actualgeneratedcleanPNGs;
  fixedslicepreviews alone do not establish volumetricquality, clinicalacceptance or generalization.


## 2026-12-06 - Image-only I12 diagnostic ablation prepared

- Researcher authorized training only the image branch to test the recurring gray/noisy edited region.
  New EXP-2026-014-A1-IMAGE-ONLY card/config and thin RHUH_GBM_Colab_image_only.ipynb; user runs Colab GPU.
  Same24TRAIN, K1 warmstart, PRE/SDF/text,500steps,exposure,sources andr3sampler. No held-out data accessed.
- I12 removes mask target/latent/rows/loss and all JCA parameterized contributions. PRE label fractions remain
  conditions. Merely clearing dual_attention was unsafe: vendored forward reuses attn_output outside its if.
  Verified zero-residual replacements retain the historical branch location; original model file untouched.
- Objective0.5*imageepsilonMSE preserves the former image coefficient; rawMSE separatelylogged. MRIposterior
  cache only; legacyweakp used onlyfor exposurecounts. No syntheticmask or fakezeroDice exported. All inference
  inputsPRE-only; realPOST read afterward for descriptiveMAE/SSIM and visual comparison. No new z-TV/fill change.
- Newraw/composedNIfTI+validity,3plane PRE/POST/fill/I12 comparisons, optionalr3H11/H12,CSV/embeddedHTML.
  Source/family/hash/affine checks; invalidROI/missingbaselineNA; preservedzero-weightregion measured separately.
  GroupedDrivewrites/sharedinventory/noquota; reuse existinglocalr3 beforedownload.250/500compactweightsDrive;
  fulloptimizer/cachelocalsibling. UserchoosesGPU; nohardwaretypemetadatapinned.
- Actuallyrun48focusedCPUtests PASS29.50s, RuffPASS onDiffusers0.40/Transformers5.17. ActualtinyvendoredUNet
  B1/B3 forward/backward, strictreload, checkpointcompatibility, singleoptimizerstep, losscoefficient, finitegrad,
  exactsamplernoise,DDIMsuffix/anchoring, actualexportproducer->CPUreview,geometry/NA,launcher/immutability.
  Mocked500updates prove10000drawbookkeeping only; not500actualGPUsteps. Phantomfigure visuallychecked.
- Independentreviewcaught family.json extraexports mismatch, fixed+tested. No furthermodelAPIblockerfound.
  K1imageweightshavejoint-traininghistory; trainingRNGconsumption differs; VAEbatchdiff means no claimof
  bitidenticalGPUconditions. TwoTRAINcases/oneinference seed only, noCI/clinicalPROMOTE/generalizationclaim.
- NewGPUtraining/fullcheckpoint/actualColabPython3.13run NOTRUN. Next: runimage_only_r1 and inspectraw
  editedMRI againstfill/H12 before attributing failure to maskcoupling or changingarchitectureagain.

## 2026-12-06 - Saved I12 checkpoint: z-TV OFF/ON comparison

- Researcher approved adding z-TV to the image-only notebook. Added a separate generation-only comparison;
  original I12 training settings and OFF path stay unchanged. RUN_TRAINING=False reuses a completed step500
  checkpoint locally or from Drive; parent weights/config/source hashes are checked, old runs remain immutable.
- Eight fresh outputs: T16/T15 x zero/requested x OFF/ON, same checkpoint, PRE/SDF/text and seed11/rho0.9.
  Existing TVStep corrects predicted-clean image latents after full-Z CFG and before every DDIM step.
  Lambda0.025, existing1000-iteration/gap1e-4 solver; PRE-only equal-patient scale from all24 frozen TRAIN.
  Support follows eroded scenario R_valid inside PRE support/coverage and weight1, never legacy C_ref or POST.
- MRI-only raw/composed NIfTI, support/solver records, source/input hashes, embedded three-plane OFF/ON gallery,
  descriptive MAE/SSIM and inherited roughness/detail readouts. No mask/Dice fabrication, noedges give effectNA,
  solver failure persists its logs and cannot silently become OFF. POST read only after generation for review.
- Shared Drive inventory, local-parent reuse, grouped outputs; no quota/probe, no optimizer or POST feature cache.
  New output path EXP-2026-014/image_only_ztv/<TV_RUN_TAG>; no fixed GPU model metadata.
- Verification:88 CPU tests PASS (80 regression/model/runner/launcher in63.35s;8 reviewer in53.27s), RuffPASS.
  Actual TV solves and historical OFF arithmetic parity;8-output export->review phantom with mocked neural/scale
  execution, geometry/source/solver bindings, noedgeNA, failure persistence, no-retrain and parentimmutability.
  Phantom gallery visually checked. Private tests archived in data/_runtime/image_only_tv_tests_20261206_r1.tar.gz;
  root80test JUnit image_only_tv_regression_20261206.xml; review8test evidence is toolstdout, not a JUnit file.
  Actual GPU synthesis/quality improvement remains NOT RUN; two TRAIN patients/one seed cannot establish realism.

## 2026-12-06 - Generator diagnostics D0-D4 for the saved I12 checkpoint: implemented, GPU not run

- Researcher asked to implement the adjusted EXP-2026-014-A1-GENERATOR-DIAGNOSTICS plan ("kế hoạch đã được điều
  chỉnh, giúp tôi hiện thực code đi"). One Colab notebook calls tested modules; no training, optimizer or weight
  update. Parent image_only_r2 (step500), image_only_tv_r2 and K1 are read-only; new output tag
  generator_diagnostics_r1 under EXP-2026-014/generator_diagnostics.
- Modules generator_diagnostics_{launch,gpu,regions,exposure,parent,report}.py and tracked config
  EXP-2026-014-A1-GENERATOR-DIAGNOSTICS.json (cases T16/T15, near/far 10 mm, D2 t 101/301/501 x seeds 11/22/33 x
  CFG 1/7.5, D3 seed11/rho0.9/t501/50 steps, z-TV OFF, fp32).
- Shared sampler sample_image_only gained two optional arguments: init_source replaces the start latent once,
  inside the edit region only, before noising (anchor outside the region stays the noised PRE-family source), and
  step_callback receives copies of latents/epsilon/pred_original from the same scheduler.step. Defaults are
  bit-identical to a5e895b on a fixture (CFG 7.5 batch 2/1, CFG 3.0, tiny real UNet forward).
- D0/D0a (CPU): fill rebuild check, fixed regions core / fill ramp / G = F&U&support&fill weight 0 with G near/far at
  10 mm 3-D, POST validity with FOV/foreground/non-finite counted apart and zeros valid, TRAIN_OBSERVED SDF kept
  apart from DEPLOYED_ZERO, partial-oracle cell mask with separate F/core denominators, K1/I12 exposure replay
  (UNKNOWN never becomes zero). D1 codec roundtrips, D2 36 known-noise predictions + controls, D3 8 matched
  trajectories + 2 parent replays with Q0 no-op decode and x0 snapshots, D4 summary and gallery.
- Outputs: NIfTI with validity maps, write-once CSV/JSON, grouped Drive uploads by folder ID with server MD5,
  local-first reuse, no quota calls.
- CPU check of the D0 inputs on the real T16/T15 exports (aliases only, no images viewed): recipe equals parent;
  24 sources equal bundle roster and hashes; fill rebuild exact (max abs 0); partition exact; source equals PRE in G
  (max abs 0); G 231.3/223.9 mL = 0.789/0.809 of F inside; TRAIN_OBSERVED R inside F for both; oracle PARTIAL
  (0.102/0.140 of edit cells missing, all in-FOV non-foreground); K1 exposure VERIFIED 24/24, 20000 draws
  replayed; I12 exposure UNKNOWN because the I12 training record is Drive-only.
- That check found a bug, fixed before commit: sdf_difference received slab regions and sliced them again (shape
  error whenever the slab starts after slice 0). to_grid now refuses non-frame masks; regression test added.
- Verification: 46 new CPU tests PASS (fake UNet/VAE, phantom, fake Drive; end-to-end prepare -> D1 -> D2 -> D3 ->
  summary -> rerun -> finish) and 150 copied regression tests PASS (196 in 174 s); Ruff 0.17.6 PASS on the six
  modules and the sampler file. test_colab_packages fails with the same five names here and at a5e895b
  (pre-existing); the notebook import chain loads neither of its two uninstalled research packages.
- NOT RUN: GPU D1-D3 with the real I12 checkpoint (researcher runs Colab). Not checked locally (Drive-only): parent
  I12 units for D0a on real data, the I12 training record, the TV run.

## 2026-12-07 - Generator diagnosis R2 (P0-P6) for the saved I12 checkpoint: implemented, GPU not run

- Researcher asked to finish the implementation of the revised EXP-2026-014-A1-GENERATOR-DIAGNOSIS-R2 card and its
  notebook ("được cứ thế mà tiếp tục dựng xong notebook cho tôi chạy"). The card keeps its review markers and stays
  outside git. One Colab notebook calls tested modules. Parent image_only_r2 (step 500), image_only_tv_r2,
  generator_diagnostics_r1 and K1 are read-only; new output tag generator_diagnosis_r2_r1 under
  EXP-2026-014/generator_diagnosis_r2.
- Modules generator_diagnosis_r2_{plan,decision,regions,metrics,sampler,gpu,learning,p4,report,launch}.py and
  tracked config EXP-2026-014-A1-GENERATOR-DIAGNOSIS-R2.json: pilots T16/T15; 6 confirmation cases locked before P1
  (PLACED non-pilots, 3 rET+ / 3 rET- by salted hash); screening effects -10 % MAE and +0.03 SSIM3D, both beyond a
  5x numeric floor; caps P1 174 forward conditions, P2+P3 46 trajectories at seed 11 + 4 floor replays, P4 3200
  updates + 24 endpoints, P5 16 seed-check + 4 bridge + 72 replication, full-volume total 170. No existing module
  changed; the default sampler path is untouched.
- Phases: P0 input binding, cohort lock and model checks; P1 one-step factorial / iid / sample / interventions, at most
  two interventions locked for P3; P2 six init x anchor arms per pilot + floor replays; P3 bounded controls; P4 A and B
  always, C/D by the card's gates or a recorded researcher override, every arm restarting from I12 step 500 with a
  keyed draw plan on the 18 adaptation cases; P5 one pair frozen by rule from seed 11 before seeds 22/33 and the
  confirmation cases, PRE-only bridge, patient-level replication; P6 draft cause ledger and decision rows, budget,
  full CSV tables and report. PRE_ONLY_TRACK only without any post-operative input; every other row is labelled
  TRAIN_DIAGNOSTIC_ORACLE:<inputs>.
- Fixed before commit: decision_draft matched "retire" when P4-B had not run and without a passed P0 (now card §13);
  the run identity held the error text of optional z-TV/r1 reads, so a transient Drive failure could refuse a resume
  (identity keeps stable fields; the refusal names the differing keys); the fake end-to-end run found unit_rows /
  snapshot_rows receiving `case` twice (positional-only now) and the P5 report missing a unit table with track
  labels (added).
- Defaults recorded, not chosen from results: z-TV support = the locked recipe's PRE-only zero-scenario support
  (R_TRAIN_ORACLE is an allowed, oracle-labelled config value; no decision recorded); seeds 22/33 sealed until the
  freeze; endpoint weights uploaded to Drive so a resume and P5 can reload them (about 3.4 GB per arm, an fp32
  estimate, not measured).
- Verification: 72 R2 CPU tests PASS (fake UNet/VAE, phantoms, fake Drive): plan, decision, learning, launch, P4 and
  report contracts plus an end-to-end prepare -> P1 -> P2 -> refused and accepted resume -> P3 -> P4 (T0/U1 override)
  -> P5 (forced freeze) -> summary -> publish with every file confirmed by MD5. With the 196 earlier tests: 268 PASS
  in 603 s. The notebook audit test runs on the pinned notebook before its own commit. Ruff 0.17.6 (reinstalled
  after the disk incident) PASS on the ten R2 modules. test_colab_packages: R2 adds only IPython (Colab kernel,
  guarded import); the other four names are pre-existing.
- NOT RUN: every GPU phase with the real I12 checkpoint (researcher runs Colab). Not checked locally: P0 on the real
  exports and parent files (Drive-only, and part of the laptop data was lost in the 2026-12-07 disk incident). No
  image was viewed; the only generated outputs are phantom test files.

## 2026-12-07 - Generator diagnosis R2: run generator_diagnosis_r2_r1 stopped in P0 on a Drive request quota; Drive layer now paces and waits

- Researcher ran the R2 notebook on Colab (code 2334ee4, RUN_TAG generator_diagnosis_r2_r1). P0 bound the parent,
  uploaded config, identity, parent reference and session (4 files), locked the cohort (6 confirmation, 18
  adaptation, BALANCED; 2 files) and built T16. While it built T15, a Drive folder listing got HTTP 403
  rateLimitExceeded: "Quota exceeded for quota metric 'Queries' and limit 'Previous quota: Requests per minute' of
  service 'drive.googleapis.com'" for the Google project behind the Colab sign-in (the notebook sets no project of
  its own). The Google client retried 3 times within about 3.5 s and the cell stopped. No model was loaded and no
  GPU output exists. The r1 folder on Drive keeps its P0 files and is not reused.
- Researcher asked to call the Drive API slowly and less often. drive_api.py, shared by every Colab launcher, now
  follows a sixth rule:
  - requests start at least 0.5 s apart (at most 120 a minute);
  - a quota-refused request (403 rateLimitExceeded / userRateLimitExceeded, or 429) is sent again after 4, 8, 16, 32,
    64, 64 ... s, at most 600 s in all, without the client's quick retries;
  - a server error or a dropped connection is repeated 3 times only where a repeat is safe, never for a folder create
    or a one-request file create (sync reconciles those by listing);
  - files up to 5 MiB go up in one request instead of two, and large uploads and all downloads move in 256 MiB
    pieces instead of 64 MiB (4x fewer requests);
  - while Drive keeps refusing, sync defers the rest of its group (pending, retried by the next sync), and fetch stops
    its outer retries;
  - the waits use their own random generator, so Drive timing never touches the seeded global random state.
- Notebook: COMMIT points at the fixed code, RUN_TAG generator_diagnosis_r2_r2 (changed code changes the run
  identity, so r1 cannot resume), and the intro explains the quota waits.
- Verification (CPU only, laptop Python 3.10): 11 new local Drive tests (quota waits and their 600 s bound, safe
  repeats, folder create, one-request small files, resumable pieces, a download piece sent again, sync deferral,
  fetch stop, spacing, global random state untouched); tests/test_drive_low_io.py 30/30 pass; full local suite 281
  passed in 540 s; Ruff 0.17.6 clean on drive_api.py and the 10 R2 modules. Fake end-to-end R2 run: its 870 uploads
  now take 870 requests instead of 1,740 (every file of the fake run is at most 5 MiB); 253 listings and 187 folder
  creates are unchanged. The Google client is not installed on the laptop; its retry, resumable-upload and download
  code was read in its public source (googleapiclient/http.py, errors.py), not executed.
- NOT RUN: the fix on Colab against the real Drive. Unknown: the quota values of the Colab sign-in's project and
  P0's own request rate (not logged). Google's usage-limits page lists 12,000 queries per 60 s per user (newer pages
  count quota units), so the limit may be shared with other users of that project; this is not verified.

## 2026-12-08 - Generator diagnosis R2: run r1 reached P5 but all six P4 arms failed on a CPU/CUDA mix; fixed, next run r3

- Researcher resumed run generator_diagnosis_r2_r1 on its own code 2334ee4 (RESUME = True, sessions 2 and 3), not
  the 5098f10 notebook with RUN_TAG r2. The code did not change, so the r1 identity held. State at the end of
  session 3 (saved notebook, sha256 23de4ac9...):
  - P0 pass; P1, P2 (16 trajectories) and P3 (34) COMPLETE;
  - P4-A AUDIT_COMPLETE; P4-B FIT_SIGNAL (fit x0-MSE 0.0729 -> 0.000158 in 200 updates);
  - T0, T1, T2, T3, U0 and U1 each FAILED right after update 250 of 500 (3.07-3.15 s/update), all with
    "RuntimeError: Expected all tensors to be on the same device, but found at least two devices, cuda:0 and cpu!".
    No arm reached its 250 or 500 evaluation, weights or endpoint trajectories;
  - P5 froze B-OP_vs_B-FP (ORACLE_MECHANISM, MECHANISM_ONLY) with no T/U comparison available, then ran seeds 22/33
    and the replication (36/36 outputs, 6 patients, REPLICATED_TRAIN_SIGNAL);
  - Drive check: 861 files confirmed by server MD5.
- Cause: diffusers 0.40.0 DDPMScheduler.add_noise reassigns the scheduler's own alphas_cumprod to the samples'
  device. P4-B's fit ran add_noise on cuda and left alphas_cumprod there. Each arm then took that tensor for its
  readouts, and the first fixed-tuple evaluation (after update 250) multiplied a cuda 0-dim scale by the CPU tuple.
  P4-A and P4-B had taken their alphas before any add_noise call, so theirs were on the CPU. The tracebacks
  failures/P4_<arm>_s3.txt on Drive were not read; the message and the update count come from the saved notebook.
- Fix (minimal): P4 takes a CPU copy of the DDPM alphas for every readout: run_a, run_b, run_arm, including the arm
  reload check at t = 501. LE.evaluate and LE.gradient_audit also convert their alphas to CPU. Training (add_noise on
  the GPU) is unchanged, and the copy holds the same float32 values.
- Verification (CPU only, laptop Python 3.10, diffusers 0.40.0 as pinned for Colab; no CUDA on the laptop):
  - The local tests gained a stand-in for a tensor left on the training device, and a scheduler whose add_noise
    leaves its alphas there, as diffusers does on cuda. Mixing the stand-in with a CPU non-scalar raises the same
    error; .cpu() and .to(device=...) return a plain tensor.
  - Before the fix, the new readout test failed, and the fake end-to-end run reproduced r1: P4-A and P4-B
    COMPLETE; T0 and U1 FAILED with "... cuda:0 and cpu!".
  - After the fix, both pass: T0 and U1 COMPLETE with their reload checks passing, and P5 runs after them.
  - Full local suite: 283 passed in 416 s.
  - Ruff 0.17.6 clean on the two changed modules.
- r1 cannot take the arm results. The code change changes the identity. Also, r1's P5 freeze is already locked and
  its seed-22/33 and confirmation outputs are open, so a freeze redone inside r1 would come after those outputs.
- Next run: RUN_TAG generator_diagnosis_r2_r3, every phase, same config. Tag r2 (code 5098f10) was not started
  from the saved notebook, but its Drive folder was not checked, so it is left unused. The notebook is pinned to
  the fix commit.
- Disclosure for r3's P5: the locked freeze rule runs again, now with every P4 comparison. r1's seed-22/33 and
  confirmation outputs have already been seen, so r3's P5 is not the first opening of those seeds and cases.
- Estimated r3 GPU time, from r1's measurements:
  - P2 1.0 h and P3 1.7 h;
  - arms 6 x 500 updates x 3.1 s = 2.6 h, plus 24 endpoint trajectories at about 180 s = 1.2 h;
  - P5 2.2 h.
  This totals about 9 h plus P0, P1, the evaluations and Drive time. It is an estimate, not a measurement.
- NOT RUN: the fix on a GPU.

## 2026-12-09 - EXP-2026-015 one-pass PRE-fill translation (P0-P7): implemented, GPU not run

- Researcher updated the EXP-2026-015 card after Claude's review and asked to implement it ("đã cập nhật kế hoạch
  ... hãy bắt đầu hiện thực"). The card keeps its review markers and stays outside git. Branch
  exp-2026-015-prefill-translation (from ea77db2) carries config, modules, CLI and notebook; tests stay local.
- Code 82110d0: config EXP-2026-015.json (validated against the card; geometry equal to the parent image_only
  config), modules prefill_translation_{data,model,run,report}.py and the CLI scripts/run_prefill_translation.py
  (--check prints the plan; --summarize reads a run folder copied from Drive). Notebook 4d5df7b pinned to 82110d0,
  RUN_TAG EXP-2026-015_prefill_translation_r1; copied to the main tree as a new file (sha256 29a8e10e...).
- Design: I12 at t = 501, x = a S + b eps, Y_hat = (x - b h) / a, masked x0 loss on O. Arms A-D start from one common
  init (edit-mask column zeroed before hashing), 500 updates each, matched keyed draws, monitors at 250/500.
  96 learned units + 4 mask controls from PRE-only inputs (geometry-only scenario commands, no flag or prompt).
  Scores come from the saved NIfTI against V0 = decode(Y). Student-t df 5 bounds: 98.333 % for the contrasts,
  95 % for the FV0 utility screen; the B utility gate comes first; labels are drafts.
- Choices recorded where the card left room:
  - P1 latents are cached on Drive and hash-checked, so a resumed session trains and generates on the same tensors
    (a rebuild on another GPU could differ).
  - Q_DROP with a failed B gate and D_STILL_ADAPTING: INCONCLUSIVE_FOR_USEFUL_RECIPE with the flag in the reason
    (two card rules overlap here).
  - No automatic REJECT: REJECT_THIS_RECIPE_WITHIN_BUDGET is left to the researcher's memo; the draft reports
    worse_beyond_bound as descriptive.
  - Q_INPUT is ITERATE only when the 98.333 % bounds meet the effect but the direction count or a guard fails.
  - Worst-case galleries: per arm, the scored learned unit with the largest C MAE (ties: case, then seed), shown
    under its masked code. Axial stacks: every slab slice at seed 11 in a fixed window around F (box + 8 voxels).
  - An SD that is zero up to float rounding (sd <= 1e-12 max(1, |mean|)) is DEGENERATE_VARIANCE/CI_NA.
- Fixed during testing: metric statuses dropped the NA reason ("NA" instead of "NA: measured_under_500"); the
  adaptation readout hard-coded stages 250/500 and averaged an empty list under the scaled test config (stages now
  come from the validated monitor_updates; an empty readout raises).
- Verification: 26 EXP-015 CPU tests PASS (fake UNet/VAE, phantoms, fake Drive; RuntimeWarning as error): config
  refusals, coefficients, layout, edit column, PRE-only inputs equal to the parent family, flag invariance, edit
  fields, mask controls, geometry refusals, analytic objective, masked loss, matched draws, OOM retry, CPU next
  update, decoder/frame/NIfTI, statistics, guards, decision draft, unit metrics, CLI and the notebook audit; an
  end-to-end P0-P7 run with the dataset files hidden during P4; a resumed session from the P1 cache with nothing
  recomputed; a tampered endpoint refused; a changed config refused; an interrupted arm ending INCOMPLETE with the
  run stopped. Ruff 0.17.6 PASS on the modules, CLI and test. CLI --check: 100 planned units, 20 scenario names,
  a and b equal to the config within 1e-6.
- NOT RUN: every GPU phase with the real I12 checkpoint; P0/P1 on the real exports (Drive-only); GPU cost, VRAM and
  determinism benchmarks (skipped at the researcher's request). Drive size: endpoints about 3.4 GB each from the
  parent's compact checkpoint (about 13.8 GB for four arms); P1 cache and NIfTI sizes not measured. No image viewed.
- Next: researcher runs the notebook on Colab; the arm-masked rubric comes before opening arm_codes_SEALED.json,
  then the decision memo.

## 2026-12-09 - EXP-2026-015 check 0 (inference only): implemented, GPU not run; 1-week scope written into the docs

- Request: "Kiểm 0 trước đi" and "Sửa lại các file md cho tiện", after the scope decisions recorded in Event.md
  the same day.
- Branch exp-2026-015-inference-check (from 6a767cf), pushed to the fork only. Code 77266e3: config
  configs/experiments/EXP-2026-015-INFERENCE-CHECK.json, module rhuh_synthesis/prefill_inference_check.py, CLI
  scripts/run_prefill_inference_check.py (--check prints the plan; --summarize reads a run folder copied from
  Drive), card experiments/registry/EXP-2026-015-INFERENCE-CHECK.md (APPROVED). Notebook ed86d72:
  notebooks/RHUH_GBM_Colab_prefill_inference_check.ipynb, pinned to 77266e3, RUN_TAG
  EXP-2026-015_inference_check_r1; copied to the main tree as a new file. Tests stay local.
- Plan from the config (CLI --check): 120 units, 96 generated and 24 read from r1; 1008 UNet forwards per slice over
  the generated units; DDIM timesteps 501, 476, ..., 26. Estimates, not measured: 1-1.5 GPU hours on an A100, about
  0.5 GB on Drive.
- Verification run locally (CPU; fake UNet/VAE, phantoms, fake Drive):
  - tests/test_prefill_inference_check.py, 9 tests PASS: config equal to the card, 22 changes refused; DDIM schedule;
    CLI plan; one-step DDIM bitwise equal to translate, and a spy sees the 4-step schedule; exact-noise head and NaN
    refusal; texture phantoms (blur, noise, z stripes, NA under 500 voxels); decision table and flags; notebook thin
    and pinned; end to end on a fake r1 (parity bitwise, 10/10 units, noise and B-latent hashes equal to r1's, r1's
    Drive subtree and local folder unchanged, a resume recomputes nothing, a changed config is refused, a tampered
    r1 latent makes the run BLOCKED, a changed EXP-015 config is refused before any output).
  - Whole local suite: 317 passed, 1 deselected (the notebook test, run on its own once the notebook existed: PASS),
    634.8 s. Ruff 0.17.6 PASS on the module, CLI and test.
- NOT RUN: the GPU run; the real r1 files (Drive only) and the real I12/VAE, so whether r1 on Drive passes every
  parity check is not known yet; GPU time and Drive size. No image viewed.
- Docs: AGENTS.md §1/§3 (1-week scope and strata), Event.md, NEXT_PHASE_PLAN.md §5 with a status pointer,
  PHASE2_PLAN.md dated note, card Run evidence (commits).
- Next: the researcher runs the notebook on a Colab GPU; the draft label then decides card EXP-2026-016. Open
  question to the researcher: the 4 rET cases (Event.md, same day).

## 2026-12-09 - EXP-2026-016 K1 skeleton test: Codex review built in, card approved, implemented; GPU not run

- Request: "bạn kiểm thử #commentfromcoex xem, nếu hợp lý thì bỏ vào, nếu không thì thôi. Rồi bắt đầu dựng theo kế
  hoạch".
- Codex review C16-01 to C16-16: each comment checked against the code and records (50-step schedule, the suffix from
  t = 501 has 26 steps; test_r1's brain - mu is 0.142-0.237 raw; test_r1's record notes uncommitted workspace
  changes; decode_images clamps; module hashes differ between the trees; the frame is 155 x 256 x 256 at 1 mm; Kang
  section 2.2 does not state the start). All 16 accepted and built into the card; C16-14 adjusted (uint16 fractions
  of [0, 1] instead of float16, error < 1e-5). No marker committed; the annotated card stays private in
  data/RHUH-GBM/qc/exp016_plan_review_20261209_r1/. Card APPROVED (decisions 1-8).
- Branch exp-2026-016-k1-skeleton (from 38ac83b), pushed to the fork only. Code b69af71: the card, config
  configs/experiments/EXP-2026-016.json, rhuh_synthesis/skeleton_geometry.py (skeletons, U, regions, NA, dark-fill
  baseline; PRE only, CPU), rhuh_synthesis/skeleton_test.py (config, arms, f-scaled metrics, R parity, decision
  rules, summary), rhuh_synthesis/skeleton_test_run.py (Colab run: models, Drive, identity, completed.jsonl, resume,
  figures, publishing), CLI scripts/run_skeleton_test.py (--check prints the plan; --summarize reads a run folder
  copied from Drive). sampling.py, localized_wiring.py and cavity_test.py unchanged. Notebook 29f42c3:
  notebooks/RHUH_GBM_Colab_k1_skeleton_test.ipynb, pinned to b69af71, RUN_TAG EXP-2026-016_k1_skeleton_r1. Card and
  notebook copied to the main tree (the annotated main-tree card was backed up first, hash checked). Tests stay
  local.
- Plan from the config (CLI --check): at most 105 units, 21 R (26 DDIM steps from t = 501) and 84 noise-arm units
  (50 steps from t = 981), seeds 11/22/33, phases G -> R -> CORE -> SE. Estimates, not measured: about 2 h on a G4 at
  batch 6; about 8-10 h on an L4 at batch 3. The notebook prints each unit's time and peak memory and, after the
  first unit of each kind, a projection of the time left.
- Verification run locally (CPU):
  - tests/test_skeleton_test.py (local only; SHA-256 a66ac6f27e5266d7f11a4d606b699efc8b87f054f4fe172cd97c15fe01244c34):
    38 passed in 36.45 s with `python -m pytest -q tests/test_skeleton_test.py -p no:cacheprovider` (Python 3.10,
    torch 2.13 CPU, diffusers 0.40). Covered: a tiny real UNet over a partial region with t_start None and a fixed
    mask (Gaussian inside and q(PRE, 981) outside at the first step, mask q(S, 0) at timestep 0, row order and CFG,
    outside equal to the source latent at the end, inputs untouched); batch 6 -> 3 on OOM keeps the noise with a
    fresh scheduler; geometry (valid, NA, deterministic); decision rules incl. Codex's counterexamples, no
    overlapping labels; normalization and empty denominators; rescoring from saved arrays; end to end over three
    sessions with a fake Drive (parity pass, INCOMPLETE before SE, a failed SE blocks only the shape reading and is
    retried on resume, no file rewritten, append-only index, geometry from the lock on resume, no item name in any
    output, reference figures saved and not shown, a tampered record caught, --summarize writes nothing, an identity
    mismatch refused, a failed parity stays blocked, an input mismatch fails G with no lock); the notebook is pinned
    and thin.
  - Ruff 0.17.6 (--line-length 120) clean on the three modules, the CLI, the test and the notebook.
  - Phase G as committed, on the 3 RHUH validation cases (PRE only, nothing written): inputs equal test_r1's (V2's
    level differs by 1.5e-8 raw, under the 1e-6 tolerance); N0/SK/SS/SE all valid, no NA; K in slab 1.31 / 6.73 /
    11.80 ml, U 5.18 / 17.13 / 27.35 ml; about 33 s per case.
- Bugs found and fixed before the commit: a run's config.json is key-sorted, so the arm-order check refused it in
  --summarize (now a set check, tested); a resume on the same VM after a failed G would have hit exclusive-create on
  the geometry files (now written only after every case matches test_r1; an equal existing file is kept); a second
  publish_pending in one session would have clashed on the manifest name (now suffixed).
- NOT RUN: the GPU run; phase G on the 4 LUMIERE development cases (exports not on this laptop; phase G checks them
  on Colab before any GPU unit); the Drive preflight; loading the real K1, VAE and CLIP. No image viewed for this
  experiment.
- Next: the researcher runs the notebook on a Colab GPU (on an L4 it can stop after CORE and resume for SE); then the
  draft labels and the generated figures are reviewed. Still waiting on the researcher: recording check 0 r1's
  results in its card, Progress and Event; the 4 rET cases.

## 2026-12-10 - EXP-2026-017 skeleton fixes: Codex round two built in, card approved, implemented; GPU not run

- Request: "bạn duyệt nốt các comment đi, được thì cho vào, khopgn6t hì thôi rồi bắt đầu triền khai" (review the
  remaining comments, build in the valid ones, then implement).
- Codex round two (C17-R2-01 to C17-R2-08) was checked against the code and data; all 8 were valid and are built into
  card rev 3 (round one, C17-01 to C17-13, went into rev 2 the same day). No marker committed. Card APPROVED rev 3:
  arms C, Z, B, E, T, J, one change each against the control C.
- Branch exp-2026-017-skeleton-fixes (from 36120bc), pushed to the fork only. Code b38375b: the card, config
  configs/experiments/EXP-2026-017.json, sampling.py (optional LocalizedEdit.mask_release_t; None keeps the old
  fixed-mask path), localized_wiring.py (mask_stream "released" on the chunk and whole-slab paths),
  rhuh_synthesis/skeleton_fixes.py (CPU core: regions, oedema rule, pieces, readouts, VAE check, denominators,
  decisions), rhuh_synthesis/skeleton_fixes_run.py (Colab run: K1, test_r1 and r1 bound read only by SHA-256, phases
  G, V, CTJE, Z, B with resume, figures, report, axis 1 on a downloaded folder), rhuh_synthesis/cavity_morphology.py
  (axis 1), CLI scripts/run_skeleton_fixes.py (--check, --calibrate-oedema, --summarize, --axis1). Notebook c7e6e8c:
  notebooks/RHUH_GBM_Colab_k1_skeleton_fixes.ipynb, pinned to b38375b, RUN_TAG EXP-2026-017_k1_skeleton_fixes_r1.
  Card and notebook copied to the main tree. Tests stay local.
- Plan from the config (CLI --check): 126 units of 50 DDIM steps (CTJE 84, Z 21, B 21), seeds 11/22/33, phases
  G -> V -> CTJE -> Z -> B. Estimates, not measured: about 4.7 h on an A100 (r1's 126 s per unit); about 11-13 h on an
  L4 at batch 3 (L4 not measured).
- Oedema rule calibration (CPU, pre-op labels of the 24 accepted RHUH training cases): A locked at 15 mm (Q 1.17 /
  1.04 / 0.56 / 0.25 / 0.34 for A = 0 / 5 / 10 / 15 / 20 mm). At 15 mm: median c 0.635 against 0.450 (the generated
  shell covers more of the core surface than real oedema), median d 7.80 against 7.84 mm, 21/24 cases inside both
  P5-P95 ranges. Record data/EXP-2026-017/oedema_calibration_20261210.json (local), its SHA-256 in the config.
- Verification run locally (CPU; Python 3.10.11, torch 2.13 CPU, diffusers 0.40):
  - The four card test files (local only; hashes in the card) passed: 23 + 20 + 18 + 14 = 75 tests. The whole tests/
    folder: 430 passed, 1 deselected in 688 s; the deselected notebook-pin test passed on its own after pinning.
  - Ruff 0.17.6 clean on the new files. sampling.py and localized_wiring.py keep 6 findings that exist at 36120bc.
  - Phase G as committed, on the 3 RHUH validation cases against the downloaded r1 folder and test_r1's record:
    r1 binds; the geometry code equals r1's; C's mask equals r1 SK's, the valid voxels and Kc equal r1's, slab, level
    and prompts equal; no problem. V2's random oedema is 0.128 ml, so O_U has fewer than 30 voxels and E is NA for V2
    by the input-locked rule.
  - Axis 1 reproduces the exploratory script (largest relative difference 2.2e-16 on 27 real scans and 60 r1 seed
    means) and the bright-count reference on the 24 accepted cases (median 25.5, P95 56.1, max 66).
- NOT RUN: the GPU run (phases V, CTJE, Z, B); phase G on the 4 LUMIERE cases (exports not on this laptop; phase G
  checks them on Colab before any GPU unit); the Drive preflight; the real K1, VAE and CLIP; the masks through the
  real VAE. No image viewed for this experiment.
- Next: the researcher runs the notebook on a Colab GPU (on an L4 it can stop after CTJE and resume for Z and B);
  then --summarize and --axis1 locally and the image review. Still waiting on the researcher: recording EXP-2026-016
  r1's label and check 0 r1's results; the 4 rET cases.

## 2026-12-10 - EXP-2026-017 r1 stopped at phase V; card rev 4 (phase V ID 1 rule per scenario mask); r2 notebook

- r1 (EXP-2026-017_k1_skeleton_fixes_r1; code b38375b, notebook c7e6e8c) ran on Colab: RTX PRO 6000 Blackwell
  (95 GiB), torch 2.14.1+cu130, batch 6. Phase G passed on all 7 cases (143 s). Phase V: ID 1 Dice of mask C 0.965
  to 0.998; ID 2 0.955 to 0.995 (V2's footprint NA); ID 3 fails in V1 (0.723) and V5 (0.235), 0.814 to 0.949
  elsewhere; noise equals r1 in 7/7 cases; PRE round trip P99 at most 0.0008 f against r1; PIECE_LOST_IN_VAE in V1
  and V5. The lock failed on V1 ("ID 1 did not pass the VAE round trip in ['V1']"): the rev 3 rule needed ID 1 to
  pass in masks C, E and T of every case, and the notebook printed only mask C's value. 0/126 units; 58 files on
  Drive, confirmed by server MD5. The researcher disconnected the runtime. r1 stays as it is.
- Which mask failed is not verified: the E and T values are in vae/V1_session1.json on Drive (not read). A CPU check
  of the requested masks (code b38375b, the 3 RHUH cases, no VAE): mask E's ID 1 equals mask C's voxel for voxel; in
  V1, mask T keeps 0.515 of C's 1.314 ml of ID 1 (4 pieces of 0.799 ml sit on K), in 2 components, with 73% of its
  voxels within 1.5 mm of its edge in-plane (C: 45%); V2 and V3 keep 90%. Most likely mask T in V1. The piece rule
  (1-5 pieces, 0.2-1.8 ml over the frame) does not scale with K; unchanged in r2.
- Researcher: "ok sửa luật pha V nếu nó không làm contraint lỏng đi và tạo notebook r2 đi". Card rev 4: ID 1 of mask C
  failing in any case still blocks the run; ID 1 of mask E or T failing in one case removes that case from the arms
  using the mask (E; T and J); failing in two or more cases blocks those arms. Threshold 0.8, the masks, the arms and
  every other rule unchanged; decided before any sampling. The card's deviation record gives the reasons and names
  the one softer point (a single E or T failure no longer stops the arms that do not use that mask).
- Code 9e4729b: skeleton_fixes.py (version k1-skeleton-fixes-v2; vae_check returns id1_ok_by_mask; eligibility by the
  arm's own mask and C; id1_lock; arm_status takes the blocked arms; the config check), skeleton_fixes_run.py (phase V
  prints ID 1 of C/E/T and a lock line, locks with id1_lock and fails only on mask C; the summary applies the blocked
  arms, checks the lock against the case files and shows the exclusions on a failed lock), config (version v2,
  vae.id1_run_gate "C", vae.id1_failed_cases_max 1). Notebook 13ae919:
  notebooks/RHUH_GBM_Colab_k1_skeleton_fixes_r2.ipynb, pinned to 9e4729b, RUN_TAG EXP-2026-017_k1_skeleton_fixes_r2;
  r1's notebook unchanged. The card and the r2 notebook are copied to the main tree; the executed r1 notebook there is
  not touched.
- Verification run locally (CPU): the four card test files (local only; hashes in the card) passed: 26 + 20 + 20 + 14 tests, 5 of them new for rev 4 (ID 1 judged on each arm's own mask and C; the 0.8 threshold on both sides; C blocks the run, one E or T case is NA, two cases block those arms; the config keeps the rule; one and two failing T cases through phase V, the summary and the report; a tampered lock is reported). The whole tests/ folder: 435 passed, 1 deselected in 847 s; the notebook-pin test passed on its own after pinning 9e4729b. Ruff 0.17.6 clean on the changed files, the tests and the r2 notebook.
- NOT RUN: r2 on the GPU; the masks through the real VAE (tests use a codec that returns or drops the requested
  labels); phase G on the 4 LUMIERE cases (checked on Colab before any GPU unit). No image viewed.
- Next: the researcher runs the r2 notebook on a Colab GPU; then --summarize and --axis1 locally and the image review.
  Still waiting on the researcher: recording EXP-2026-016 r1's label and check 0 r1's results; the 4 rET cases.

## 2026-12-12 - EXP-2026-018 pilot card restored; Codex's review built into EXP-2026-019 and EXP-2026-020

- Claude's plan card (rev 1, number 018) was copied with a plain `cp` over the pilot card Codex had created three
  minutes earlier for `EXP-2026-018_joint_voxel_local_r1`. Codex's 12:44 edits never landed and the setup snapshot
  captured Claude's plan. The pilot's text was recovered from Codex's session log (S1 as on disk, S2 with the 12:44
  edits; private copies under data/RHUH-GBM/qc/exp018_plan_review_20261212_r1/) and EXP-2026-018 is the pilot's card
  again, with its run record and the researcher's review verbatim. No run file was changed.
- Researcher: "bạn coi lại review từ phía codex xem hợp lý thì giữ, không thì thôi và đưa lý do rồi triển khai sau".
  All of C18-01 to C18-20 were checked; all kept in substance. Changed: separate cards instead of child protocols
  (EXP-2026-019 = Claude's A-C plan rev 2; EXP-2026-020 = Codex's Track D, locked); Codex's links not copied
  (unverified); Track D uses the pilot's 100-step schedule (Codex's text said 1,000).
- Checked locally before accepting: accepted roster 24 cases, 7 rET, 14 components (26-connectivity); the frozen
  train split has 9 rET patients, 1 excluded by the policy, 1 not exported (C18-05). At every T piece voxel of r2,
  mask C carries ID 1 (C18-08), so D1 now contrasts T with T minus ID 3 (M_no3).
- The six open choices were taken as proposed (D4 if E4 weights exist; D0 3 seeds; w 4 and 12; lambda 10; session 1
  first; notebooks run on A100 or G4).
- Next: implement EXP-2026-020 D-G and D-capacity first (researcher's priority), then EXP-2026-019 session 1.
  NOT RUN: anything on a GPU.

## 2026-12-12 - Codex round-2 review built into EXP-2026-019 rev 3 and EXP-2026-020 rev 2

- Researcher: "codex đã sửa lần cuối đọc rồi bắt đầu triển khai đi bạn". Codex's round-2 comments (C19-R2-00..04,
  C20-R2-00..05; annotated copies backed up under data/RHUH-GBM/qc/exp018_plan_review_20261212_r1/*_1424.md) were
  checked and all kept; markers removed, text built into the cards.
- EXP-2026-020: Codex's CPU audit showed the 8 mm majority scaffold gives P1 no edit region in its patch (K_oracle 0,
  F 0; all 135 ID3 voxels outside F). Rev 2: any-pooled scaffold; refiner support S = 8 mm cells of W, POST ID2, ID3
  dilated 3 mm, decoupled from K1's U (oracle coarse location, TRAIN only); trajectory locked outside F in training
  and sampling; base cavity validity defined and scored at D-G; four mutually exclusive D-read readouts.
- EXP-2026-019: PARITY_DRIFT regenerates T_w1 and C for all seeds before D0/D1; D3 no longer blocked by a missing
  soft-cavity bundle; D2 separates signal retention from label response and picks the main t from retention; NA is
  never a negative (NA-sensitivity rule); Track B counts benefit and safety on the same case.
- The implementer agents were sent the changes. NOT RUN: anything on a GPU.

## 2026-12-12 - EXP-2026-019 session 1 and EXP-2026-020 implemented (not run)

- EXP-2026-019 session 1: code 55c7ce8, notebooks pinned 37ccccd (Track A D0-D4 on K1; Track C mask
  representation through the VAE). Review fixes: R0 heads Track C's selection order (label <decision>_R0 = no
  change needed); audit set is 2 rET cases with 2 pieces (both excluded by the acceptance policy; one export in
  export_v1/train_r2). Tests run locally: Track C 64 passed; Track A plus sampler 79 passed; worktree regression set
  172 passed; ruff clean. Known before running: TINY_COMPONENT_PRESERVATION is INCONCLUSIVE by count (2 pieces
  < 3 mm in the selection set).
- EXP-2026-020 (priority): code caf280f, notebook pinned 392b7e3. The pilot's modules, script and config (Codex)
  added unchanged. Tests run locally: 48 (card 020) + 45 (pilot) passed; ruff clean. CPU phase G on real exports:
  inputs READY; P1 has 2 eligible components (41 and 3 voxels), all 135 ID3 voxels in the alpha = 1 core; F covers
  about 88% of P1's patch (S includes ID2 cells).
- Pushed to the fork branch exp-2026-017-skeleton-fixes; pinned notebooks copied into the main tree's notebooks/.
- NOT RUN: anything on a GPU or Colab. Next: run EXP-2026-020 capacity r1 (about 35-45 min A100, estimate), then
  EXP-2026-019 session 1 (Track A about 4-4.5 h, Track C about 20-40 min A100, estimates). Session 2 (Track B) not
  implemented.

## 2026-12-13 - EXP-2026-021 implemented (not run on a GPU)

- Claude's independent review of the K1 handoff and cards EXP-2026-021..024 is in the cards (43e1c89), proposals
  kept apart from approved text. Open before the 021 GPU run: C21-02 and H-07 (the drift rule), C21-03 (run on the
  same GPU type as 020).
- EXP-2026-021: code f79c41c, notebook pinned 2be225c (notebooks/RHUH_GBM_Colab_k1_021_r1.ipynb). Five variants R0,
  J0, R1, J1, J2 on the 020 refiner; 020's eight K1 bases are reused when every file verifies by SHA-256, else all
  eight are regenerated. EXP-2026-022..024 not implemented.
- Tests run (CPU, local only): tests/test_k1_021.py 64 passed with warnings as errors, including R0/J0 equal to 020's
  training bit for bit and a tiny end-to-end CAPACITY smoke run followed by an equal CPU rescore; the 020, joint-pixel
  and Drive suites 123 passed; ruff clean; a clean detached checkout of 2be225c: 112 passed, preflight ok. Two defects
  were caught before any GPU run and fixed: the contrast loss would have crashed J2's first update, and phase G
  passed the lock status twice.
- Local phase G on the private exports (no Drive, 121 s): inputs READY; the card's A0 table matched exactly,
  including K 3712, F outside U 21241 and the shells 145/132 inside the valid core (C21-05 holds). N1 has 189 F
  voxels outside U (a number the card does not give). The comparison with the 020 run could not run here (no 020
  run folder on this machine); phase G runs it on Colab.
- NOT RUN: phases BASE and CAPACITY on a GPU, the 020 comparison, the rescore of a real run. Next: the researcher
  decides C21-02/H-07 and the GPU type, then runs the notebook (estimate, not measured: 10-15 min with 020's base
  cache, 22-30 min if the bases are regenerated).

## 2026-12-13 - EXP-2026-021 r2 implemented; EXP-2026-022 B1 and EXP-2026-023 C1 CPU parts (no GPU run, not pushed)

- EXP-2026-021 r2 (card A5): J3 is J2 with the rET shell mean detached in Lcontrast; one revision table
  (k1_021_revisions.py) drives the loss, the runner and the evaluator. Code 1ac563a; notebook
  notebooks/RHUH_GBM_Colab_k1_021_r2.ipynb pinned to 1ac563a (eca7899); card sections 038b970. Plan counts from
  the key lists: r1 74 keys, 50 outputs, 30 primary, 58 score rows, 5 variants (unchanged); r2 85, 60, 36, 68, 6.
- Tests run (CPU, local only, warnings as errors): test_k1_021 64 and test_k1_021_r2 67 passed. The r2 suite covers the
  gradient fixture (0.09; piece -0.15 in J2 and J3; shell +0.075 in J2, 0 in J3), the training path, the decision and
  recovery tables, the kappa boundary, an interrupted save followed by resume, rescore and tamper checks on a toy
  run, and the notebook pin. Also passed: 020 48, joint-pixel 45, Drive 30; ruff clean. The real r1 run folder
  rescored with the r2 code: equal, NO_VARIANT_PASSED, 0 differences. Toy smoke runs are software checks, not
  results.
- EXP-2026-022 B1 CPU parts (094a41f): PRE-only geometry, lock, TRAIN coverage evaluator, 3D tiles and the tiled
  sampler; 52 tests passed. TRAIN preflight (CPU, 186.6 s): 24/24 READY, all 15 card numbers matched, B1.6 PASS (ID3 in
  F 6101/6108), one thin piece and it is measurable, C22-04 containment holds on 24 TRAIN. z bands are 71-132 slices,
  above the review's 56-96 estimate: about 21.5 GPU hours for the 144 TRAIN bases at 5.5 s per slice (estimate).
- EXP-2026-023 C1 CPU parts (3830310): subtraction QC, the leak-proof donor bank mechanics and the TRAIN inventory; 35
  tests passed. Inventory (CPU, 423.3 s): R_ce screen 13/24, R_sub screen 1/24 and 0 with native parameters; final
  bank 0 (overlay QC by a human reader, W recomputation and R_sub native provenance pending). 44/47 native T1 series
  are 2D 5-6 mm; the T1/T1ce NCC screen passes 3/42 visits with a 2D T1 and 3/3 with a 3D T1 (descriptive).
- Not pushed (the fork branch is still at da2b742); the r2 notebook is not in the main tree yet. NOT RUN: any GPU,
  Colab, training, base generation, DEV or TEST. EXP-2026-024 untouched.
- Next: the researcher approves the push of these commits, chooses the GPU (RTX PRO 6000 Blackwell, as r1) and runs
  the r2 notebook (estimate, not measured: 16-22 min with the cached bases). Open: C21-02/H-07, C22-01/02/03/05/07,
  C23-01/02/03/05 and how to read the NCC screen.

## 2026-12-13 - EXP-2026-021 r2 fixes after Codex's review (not pushed, not run on a GPU)

- Codex reviewed the six unpushed commits (341 CPU tests passed on a clean checkout) and found bugs the tests did not
  reach. The researcher approved fixing them before any push, kept J3, A2 and r1's drift rule (C21-02/H-07 closed,
  no BORDERLINE_DRIFT) and allowed the J2 r1/r2 difference only as a description of reproduction noise.
- Fixed in 6aaab72 (k1_021_run.py, k1_021_revisions.py, drive_api.py): publish_pending takes the owed files from the
  journal, fetches and hash-checks them, hashes an immutable journal snapshot (never the live journal), confirms by
  server MD5, writes a separate receipt and reports success only when that last upload went through; the run's journal
  goes to Drive after every other file of a sync; read_index refuses a second commit of a unit with other files
  (020's journal is read by its own rules); phase G checks every committed file and the copy of 020's scores in every
  session; prepare checks r1's scores and a CUDA GPU before the run folder; a failed J2 table never blocks the
  publication; image_loss texts are locked per revision; new names (outputs, bases, checkpoints, records, tracebacks)
  skip names Drive already holds; CAPACITY does not score again after its decision.
- Same commit: EXP-2026-022 lock_sha256 also hashes U_K0 and U_K1s (lock version k1-022-pre-geometry-v2);
  EXP-2026-023 Donor.qc defaults to pending, MIN_DONORS 6 and TOP_K 3 are locked, check_controls runs before a plan
  is returned. NCC thresholds unchanged; R_sub inventory only; no prior learning.
- Tests (CPU, local only, warnings as errors): 021 r1 64, r2 67 and the new regression file 30; 020 48; joint-pixel 45; Drive 30; 022 54; 023 40 (378 passed), Ruff clean; the same tests passed on a clean checkout of 062635a, where --check and --preflight of r1 and r2 also passed. The new regression file simulates a lost runtime with Drive
  holding part of a J3 output (redo under _2, orphans untouched, publication confirmed, every manifest clean, rescore
  equal) and a committed file missing from Drive (phase G BLOCKED before any GPU work). Each of 13 fixed bugs was put
  back one at a time and caught by a test. The real r1 run folder with the new code (read only): 281/281 manifest
  entries, strict journal read, rescore equal, NO_VARIANT_PASSED.
- r2 notebook re-pinned to 6aaab72 (062635a); cards updated with Codex's findings built in (94e7808).
  Proposals recorded, not implemented: 022 recompute the PRE hash in pre_scenario_inputs (gap verified on a fixture)
  and put pair_na in the lock; 023 lock control_seed. The B1 preflight record still holds v1 locks (not rerun).
- NOT RUN: GPU, Colab, real Drive, DEV, TEST; EXP-2026-024 untouched. Next: the researcher approves the push to the
  fork branch; then the notebook goes to the main tree and r2 runs on the same GPU type as r1.

## 2026-12-14 - EXP-2026-021 r3 (J4) and EXP-2026-025 (S2/X2) implemented on the CPU (not pushed, not run on a GPU)

- Implemented per docs/CLAUDE_EXP021_025_PARALLEL.md and the two cards as two independent Colab runs: r3 in 3d2b5e6
  (J4 = half of the direct gradient through the shell mean; card A6.5 diagnostics from the locked arrays; the J4
  reading of A6.4 item 5 beside A2 and J3's recovery reading; r2's history read only, never blocking), EXP-2026-025
  in c81a077 (two-stream refiner on the 020 trunk, one 3x3x3 sliding-window attention block after dec1, S2 per stream
  and X2 in MSF's JCA order, W_out at 0, +1,840 parameters; runner adapter with per-family start hashes and strict
  checkpoint metadata; the section 5.3 two-way noise check in its own folder). Both notebooks pinned to c81a077 in
  c86f885; each has its own work folder, local root, tag, journal and Drive folder.
- Shared runner bug found while implementing 025 and fixed in 3d2b5e6: new_state wrote the SHA-256 sidecars of
  config, identity and plan but did not send them, and publish_pending owes them, so a runtime lost before the first
  full sync left a run that could never be confirmed. r2 was not affected (confirmed 333/333). The regression test
  fails on the old code and passes on the new one for r1, r2, r3 and 025.
- Tests on a clean checkout of c86f885 (CPU, local only): 765 tests (021 392 incl. r3 228, 025 156, 020 and Drive 78,
  joint-pixel 45, 022 54, 023 40); 764 passed at once, the last read the notebook file that Git's Windows checkout
  turns into CRLF while the stored blob is LF, and passes after the test reads the stored line endings. Ruff clean on
  every changed file. CLI --check and --preflight ok for r1 74/50/30/58/5, r2 85/60/36/68/6, r3 and 025
  96/70/42/78/7. Real r1 and r2 rescored read only with the committed code: 0 differences, digests identical to the
  baseline, no file changed in either run folder.
- Checked read only: the final weights of R0, J0, R1, J1 and J2 are bit-identical between r1 and r2 (same GPU, torch
  2.14.1+cu130), so the old arms of r3 and 025 will likely reproduce r2; the start hash depends on the torch version
  (r2 01ff93f3, CPU torch 2.13.0 4514d0d3) and is compared only within a run. The A6.5c keep-noise pair
  (11,11)/(11,44) is dominated by the base difference B11-B44: J3's raw expected signs come from the base, its
  refiner part has the opposite signs.
- Open points recorded in both cards as proposals for the researcher: the refiner part for A6.5c; a descriptive
  final-weight hash check against r2; the J4 reading when only one control failure recurs; the reading of "J3 lacks
  contrast"; the section 5.3 anchor tolerance (A7's 1e-4 proposal, same GPU type as CAPACITY); 5.3 when CAPACITY is
  BLOCKED; the S2 control re-checked by hand on the CPU if it fails on the GPU.
- NOT RUN: GPU, Colab, real Drive, DEV, TEST; EXP-2026-022 to 024 untouched; Codex's test_k1_021_a7*.py not run.
  Next: the researcher's decisions on the open points, then the push approval; then each notebook on its own GPU,
  preferably the RTX PRO 6000 Blackwell that ran r2.

## 2026-12-14 - Codex's 14/12 review built into EXP-2026-021 r3 and EXP-2026-025 (CPU only; push approved)

- Researcher approved on 14/12/2026: implement Codex's 14/12 proposals (A6.5c, BLOCKED handling, the locked anchor
  tolerance, saved noise tensors for a rescore on another machine), keep the J4 reading, add final-weight hashes if
  convenient; no change of architecture, cohort, arms or A2 thresholds, and no LUMIERE in either experiment.
- Code 4708903; both notebooks re-pinned to its full SHA in 9941781.
  - A6.5c: each U/V pair's raw difference is split into the base part (bases verified by file and patch SHA-256)
    and the refiner part, which must equal alpha_a*r_a - alpha_b*r_b in F (technical tolerance 1e-5). READ_HERE only
    on the pair that keeps the base (base part exactly 0), DESCRIBE_ONLY otherwise; R0/R1 must have a zero refiner
    part. On real r2 (read only) J3's keep-noise pair gives Codex's numbers: raw +0.010474/-0.036388, base
    +0.044703/-0.151296, refiner -0.034229/+0.114908.
  - EXP-2026-025 CAPACITY gate (READY / CAPACITY_BLOCKED / NOT_READABLE / DATA_NOT_INTACT) before the 5.3 package
    opens or creates its Drive folder, in the notebook, prepare_local, new_state (also on resume), every session's
    lock, score and rescore. BLOCKED or not readable on intact data runs only as a diagnostic package
    (DIAGNOSTIC_ONLY, never an architecture choice); damaged data always stops.
  - Saved noise: seeds 11 and 44 drawn once after the lock, each equal by SHA-256 to CAPACITY's anchor noise, kept as
    units noise|s11 and noise|s44 (45 keys, still 40 runs); runs, resumes and CPU rescores combine only these.
  - Anchor tolerance locked: labels identical and max |delta| <= 1e-4 (inclusive) on image, residual and mask_probs;
    S2's control keeps its own repeat error.
  - Final weights: r3 and 025 record each trained arm's final SHA-256 beside r2's (descriptive only).
- Tests: clean checkout of 9941781 (CPU, local only): 804/804 passed (021 400 incl. r3 236, 025 187, 020 48, Drive 30, joint-pixel 45, 022 54, 023 40); ruff clean; --check and --preflight ok for r1, r2, r3 and 025 (5.3 package 45 keys, 40 runs); real r1 and r2 rescored read only: 0 differences, digests identical, no file changed in either run folder; 8/8 reintroduced faults caught by the tests; test suite manifest test_suite_sha256_9941781.txt (56 files, SHA-256 24f5238db6fced80) in the review qc folder.
- NOT RUN: GPU, Colab, real Drive, DEV, TEST; timing and VRAM of the attention block; EXP-2026-022 to 024 untouched.
  Next: push, copy both notebooks to the main tree, then each notebook on its own GPU (RTX PRO 6000 Blackwell).

## 2026-12-14 - EXP-2026-025 r2 implemented (card section 9; not pushed, not run on a GPU)

- Independent review before coding: card section 9.6 (proposals, not approved). Codex's two 14/12 notes folded into
  dated prose in the card; section 9.7 records the implementation.
- Code 6f7b212: k1_025_r2_model.py (the 020 trunk plus LocalJointAttention blocks after enc2, middle and dec1, S or
  J per arm; 530,181 parameters = 492,213 + 7,264 + 28,864 + 1,840, counted on the integrated model); k1_025_r2.py and
  configs/experiments/EXP-2026-025-r2.json (revision EXP-2026-025-r2, arms R0, J0, R1, J1, J2, SSS, SSJ, JJJ; 107 keys,
  80 outputs, 88 scored rows; section 9.4 A2 rows and the Q14 pairing part); k1_021_run.py (adapters per experiment
  and version; the early drift check after R0/J0: A0.5 against 020's scores, BLOCKED decision published with cause,
  flips and key counts, re-run on resume and at the final scoring); k1_025_crosscheck.py (r2 package 55 keys / 50
  runs, gate on the section 9.4 A2 rows, strict R1 10/10 and SSS 12/12 controls, never NOT_APPLICABLE, descriptive
  localisation per region); scripts/run_k1_025.py --revision r1|r2 (default r1).
- Notebook notebooks/RHUH_GBM_Colab_k1_025_r2.ipynb pinned to 6f7b212 (e096ba9); r1's notebook, config, tag
  and checkpoints unchanged.
- Tests (CPU, local only): clean checkout of e096ba9: 938/938 passed (021 400 incl. r3 236; 025 r1 187; 025 r2 134 = model 25, run 53, smoke 10, notebook and CLI 7, cross-check 39; 020 48; Drive 30; joint-pixel 45; 022 54; 023 40); ruff clean; --check and --preflight ok for 021 r1/r2/r3 and 025 r1/r2; the real 021 r1 and r2 folders rescored read only with the new code: equal, 0 differences, no file written.
- NOT RUN: GPU, Colab, real Drive, DEV, TEST; time and VRAM of the three blocks; image quality. Next: the researcher
  reviews, then the push to the fork branch and the run on RTX PRO 6000 Blackwell.

## 2026-12-14 — EXP029 implemented, CPU-tested, not run on GPU

- Implemented the full MSF 3D pipeline of [EXP029](experiments/registry/EXP-2026-029.md) in rhuh_synthesis/msf3d/: shared inflated VAE, one UNet3D for image and label rows with 16 global JCA sites, SELF16 control, PRE-only conditions, named CPU noise streams, runner phases G to E with resume, rescore and the budget gate. Colab notebook notebooks/RHUH_GBM_Colab_msf3d_029_r1.ipynb accepts G4 or A100 and may switch between them on resume. A GPU change only sets CROSS_DEVICE with a warning (researcher, 2026-12-14).
- CPU tests: 210 msf3d tests pass on tiny models and synthetic data, including an end-to-end G to E run, a bitwise-equal resume after a simulated runtime loss on another device, and an equal rescore. Ruff clean. No GPU, Colab, real checkpoint, codec on real scans, timing or VRAM measured.
- Read-only CPU preflight on the 24 TRAIN pairs: under the card's rule 20/24 pairs, including P1, lack POST support inside the PRE domain, so phase G stops with COHORT_REVIEW. All 129,510 missing voxels (0.36% of A) lie outside F, K0, ID2, ID3 and W. A PRE fill outside F is implemented as a config switch, default off. With it, 24/24 pairs are ready. Awaiting the researcher's decision. Summaries in data/RHUH-GBM/qc/exp029_claude_impl_20261214/.

## 2026-12-14 — EXP029 fill policy C and review fixes, CPU-tested

- Researcher approved missing-support policy C (`pre_outside_F`) for [EXP029](experiments/registry/EXP-2026-029.md) and asked for all review fixes in §9.2. Code 68078e9, notebook pinned in def73a8. Not run on GPU.
- Overlaps of the unsupported region M with F, K0, U(K0), the alpha core, non-zero labels and W are now counted on the original data before any write; any overlap blocks the pair. Only the POST image target copy takes the PRE image; labels are never rewritten. ID3 counts are split into raw, in-unknown and scored; gates use the scored count with unchanged thresholds. Transient weight-download errors stop the session before the weights lock; snapshots no longer copy the whole model to CPU; final checkpoints carry no optimizer; OOM while loading stops the session and keeps the checkpoint. New read-only `--export` writes NIfTI, sidecars and montages of committed samples.
- CPU tests: 227 msf3d tests pass on a clean checkout of def73a8, ruff clean, `--check` reports no problems. Other suites were not rerun because no other module imports msf3d. Read-only preflight rerun in both modes on the 24 TRAIN pairs: block gives 4/24 ready (20 blocked, as before); C gives 24/24 ready, 7 positive cases, 14 pieces, 20 pairs filled with 129,510 voxels, zero overlap before the fill, every other field equal to the earlier summaries. Summaries in data/RHUH-GBM/qc/exp029_claude_impl_20261214/preflight_fix_*/.

## 2026-12-15 — EXP030 implemented and CPU-tested; not run on GPU

- Code `0c2796f` (vae_variants, vae_diag, vae_fit, vae030_backend, vae030_run, CLI `scripts/run_msf3d_030.py`, config `EXP-2026-030.json`, additive `Pipeline.use_vae`), notebook `notebooks/RHUH_GBM_Colab_msf3d_030_r1.ipynb` pinned to it (`066efc9`). One Run-all launch, AUTO_PRETRAIN by default, follows the EXP030 §6.2 decision table without a mid-session approval; GPU differences are CROSS_DEVICE and a warning only.
- Tests (local only): 338/338 pass on a clean checkout of `066efc9` (EXP030 111, EXP029 227); ruff clean; `--check` clean. Read-only CPU checks on real data: phase G gives FIT22 22 (6/16, 9 pieces) and CHECK2 2 (1/1, 5 pieces) as in the card; the FIT22 rows keep POST domains inside A and out of the filled region, 513 ID2 and 7 ID3 voxels outside valid, 9/9 pieces present; the loader refuses CHECK2. Phase W on the real pinned SD1.5 VAE: both file hashes match, C1/C2 structure matches the rule, four distinct state hashes. Traces in `data/RHUH-GBM/qc/exp030_claude_impl_20261214/g_check/`.
- Not run: GPU, Colab, real Drive, memory, time, any VAE quality number. Card EXP030 §8 lists the choices made and the unapproved proposals (timing and piece-size tables, memory, total time, B3D vs r1 state hash).
- Next: the researcher's review, then push and copy the notebook to the main tree on approval.

## 2026-12-15 — EXP030 r1 out of GPU memory on an 80-GB A100; slab fix, CPU-tested

- The researcher ran EXP030 r1 on an A100 80 GB. Diagnostics finished (B3D baseline on 24 cases saved) and A0 opened, then the session stopped `RESOURCE_INSUFFICIENT_ON_THIS_GPU` in the A0 profile, before any update: 49.17 GiB allocated, 24.98 GiB reserved but unallocated, 9.00 GiB requested. An allocation ledger on meta tensors gives 49.45 GiB at the same point for one row at 192x256x192, so it is the need of one step (peak about 66 GiB), not memory left by earlier phases. The earlier advice that 80 GB is borderline was an unmeasured guess and wrong.
- Code `dedb42a`, notebook pinned in `63b79cf`: GroupNorm (full-volume statistics), SiLU and conv, and the upsampling conv run in Z slabs with their halo, forward and backward (`vae_slab_grad.py`); `expandable_segments` in the notebook; the GPU is released when `orchestrate` ends, stops or fails; the memory hint depends on the GPU in use. Config, plan, network, volume, updates, loss and thresholds unchanged (config and plan hashes identical before and after).
- CPU checks: 383/383 tests on a clean checkout of `63b79cf` (EXP030 126, EXP029 227, Drive 30); ruff clean. Slab and dense gradients agree to about 1e-13 in float64, with a bf16 error against float64 of the same size. Computed peak 36.3 GiB (was 65.7). A stopped run made by the old code with the fake backend is resumed by the new code to the report, all its diagnostic units unchanged.
- Not measured: the real GPU peak, speed, cuDNN workspace, whether 40 GB is enough. The r1 diagnostic numbers have not been read here.
- Next: push on approval, copy the notebook to the main tree, then the researcher resumes r1 (`RESUME = True` is preset).
