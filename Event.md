# Event log

## 2026-11-03 — EXP-2026-001 design finalized

User instruction: finalize the plan after review and discussion of MSF metrics.
Scope is documentation finalization, not model implementation or costly training.

- Retained the confirmed first milestone: patient pre-op T1ce and supplied mask
  plus desired-postoperative text -> postoperative MRI/mask; 2D JCA adaptation.
- Fixed the spatial contract: pre-op-derived output frame; postoperative targets
  align to pre-op offline. Post-informed input registration is excluded from the
  deployable condition and must be labeled oracle if separately studied.
- Split precedes fitted/tuned preprocessing policies. Registration/crop/codec
  decisions use development data only, with no held-out threshold selection.
- Corrected background, small-component stride accounting and calendar-day
  interpretation; retained uncertain measurements as reviewer-reported until
  reproducible probe artifacts exist.
- Separated target-informed reconstruction text from independently supplied
  scenarios. Neither asserts a unique predicted surgical outcome.
- Defined the primary technical endpoint, engineering margins, component/empty
  conventions, patient bootstrap and independent-run reporting in EXP-2026-001.
- Kept MSF FID/IS exploratory here; downstream real-test DSC/IoU is a later
  utility study, not direct generated-mask fidelity to an unrelated real mask.
- Deferred VLM, external LUMIERE tokens, extra losses, alternative generators and
  3D synthesis. Copy/deterministic sanity controls precede the user-selected MSF
  pilot; no unrun broad-ladder comparison is claimed.
- Local tests stay Git-ignored; retain a local immutable snapshot plus hash.
  No raw data, private patient list, image, transform or weight is added to Git.
- Archived the pre-finalization planning document byte-for-byte under ignored
  data/RHUH-GBM/qc/cohort/plan_history/ before revising the active plan.

Execution remains gated by actual rights/storage checks, frozen private splits,
geometry/representation evidence, checkpoint/environment validation and the
applicable training instruction. Clinical reviewer/acceptance is not established.

## 2026-11-03 — Finalization verification

- Independent method and metric reviews incorporated. Representation thresholds
  apply to every mean/sampled posterior path; lesion matching filters candidate
  edges before maximum-cardinality assignment; invalid target coverage cannot
  become scored fill values or survivor-only success.
- Full-volume generation and a fixed patient/slice training sampler were specified;
  validation/test have no positive-slice oversampling or best-seed selection.
- Documentation consistency, local links, UTF-8 and whitespace checks passed.
  The prior plan's archived SHA256 and unchanged historical section were verified.
- Data, local tests and local plan/handoff exclusions remain in effect. No code,
  dataset, model output, test file, Git commit or remote state was changed.
- No training, registration benchmark, clinical comparison or benefit result was
  produced. Status remains DESIGN_FINAL with execution gates pending.

## 2026-11-03 — Implementation started (Stages 0–2, training data only)

User instruction: start implementing the final plan. Scope kept to pre-training
gates; no diffusion training, generation, validation or test scoring.

- Local environment: installed pydicom 3.0.2 and ipywidgets 8.1.9 (declared in
  `requirements-qc.txt`) to restore the baseline suite (46 passed). Nothing else installed.
- Background rule: border mode covering >=90% of the border and equal to the
  whole-volume mode. A first manifest built with 0.99 was superseded (kept, unused).
- Split frozen once with `stratified-largest-remainder-v1`: primary ID-3 presence,
  secondary pre-op scanner change; timing reported only. Cases used earlier for
  registration/visual development are pinned to training, with reasons recorded privately.
- Registration follows the final plan (post-op target -> pre-op frame). Same-grid
  pairs start from identity; different-frame pairs start from binary-mask moments.
  The different-frame pair failed in run r1 because intensity moments were used on
  z-scored data; fixed and re-run as r2. The r1 failure record is retained.
- The registration acceptance policy exists only as a DRAFT calibrated on
  training. The export script refuses validation/test until a frozen policy is given.
- Evaluation conventions from the metrics implementation were accepted: SSIM is
  NA ("incomplete_support") when the ROI exceeds valid support, empty ROI has its
  own reason, and bootstrap NaNs raise unless explicitly allowed.
- Finding requiring a decision: the frozen full-support rule makes the stable-ROI
  guardrail NA for 23/28 training patients, because fractions of a percent of voxels
  in inferior slices lose registered target support. Not changed; an amendment
  must be recorded before any model scoring.
- Governance note: the TCIA manifest lists accession phs004225 and the archives'
  LICENSE names the TCIA Restricted License. No data left this machine; no external
  service, tracker, commit or push was used.
- Added the training-loop module (cache, step, exact resume) and a write-once
  acceptance-policy helper. For validation and test, flagged registrations are
  quarantined automatically, never rescued one by one. Training checkpoints contain
  patient IDs (sampler counts) and must stay under the ignored data/ tree.
- Added the thin runner notebook; outputs must be cleared before any commit.

## 2026-11-03 — User decisions on the four execution gates

- Registration acceptance policy FROZEN (v1). The user approved Claude's proposed
  decisions from the training overlays: 1 flagged case accepted, 2 quarantined and
  2 marked affine_pending (excluded until an affine variant is calibrated on
  training and frozen as a new version). 24 training patients remain usable,
  7 with residual enhancing tumor. Patient-level decisions stay in the private
  policy file. Flagged validation/test cases are quarantined automatically.
- Stable-anatomy coverage rule amended before any model scoring (Option A, 5% cap).
  Under it, copy controls on the 24 accepted training patients score every
  primary and stable endpoint; the stable excluded fraction is median 0.10%, max 2.96%.
- The user accepted the CreativeML OpenRAIL-M license for the SD 1.5 components.
  The VAE was downloaded into the local Hugging Face cache. A CPU benchmark gave
  2.9 s per slice, so the gate (~3,700 slices x 4 paths, ~12 h here) is planned on the GPU.
- The user stated that RHUH-derived files may be stored on Google Drive and
  processed in Colab (user-attested; the license text was not independently
  reviewed here). Training GPU: user-reported RTX PRO 6000 Blackwell, 96 GB,
  to be confirmed on the Colab runtime.
- Validation targets registered/exported under frozen policy v1: 6 processed,
  3 accepted and 3 quarantined automatically (far-region correlation below 0.5);
  1 of the 3 accepted has residual enhancing tumor. Test remains sealed.
- Rigid registration is now the main bottleneck: 5/28 training and 3/6
  validation pairs flagged. An affine variant would be calibrated on training
  only and frozen as policy v2, then re-applied unchanged to every role.
- Code pushed only to the user's fork (branch exp-2026-001-implementation);
  nothing was pushed to the original repository. README.md and the QC notebook
  (which has saved outputs listing patient IDs) were left uncommitted.

## 2026-11-03 — First Colab run (user-run, results in the Colab notebook)

- Host: NVIDIA RTX PRO 6000 Blackwell Server Edition, 97,887 MiB, driver 580.82.07.
  Colab's torch 2.11.0+cu130 includes sm_120, so no reinstall was needed (Python 3.13).
- Drive sources verified: 160/160 files match the manifest SHA256, so the laptop
  exports and decisions are valid on Colab.
- Local tests on Colab: 177/178 passed. The failure was a test artifact: root may
  write read-only files, so the snapshot read-only check now tests permission bits.
- Representation gate (scalar codec, 256 px, 24 accepted training patients): FAIL on
  every path (posterior mean and seeds 11/22/33 gave nearly identical results):
  macro ID-3 Dice 0.243 (needs >=0.90); macro lesion recall 0.343, pooled 6/14 lesions
  (needs >=0.95); spurious ID-3 0.105 mL per negative patient (needs <=0.01);
  unsupported ID-1 3.91 mL per patient (needs <=0.01).
- Local check on one slice: the small ID-3 lesion decoded mostly as ID 2, and 81% of
  the invented ID 1 lay on ID-2 borders. This is consistent with VAE smoothing of the
  ordinal gray codec plus lesions near the 8 mm latent stride; it is not a geometry
  bug (ID 2 largely preserved). Representation decision: fallback required (plan section 8).

## 2026-11-03 — Representation fallbacks preregistered (user-approved)

- Before any fallback was run, the config fixed three named variants and their
  order: 512_scalar (512 px, same field of view, gray-level codec), then
  256_class_rgb (one class per RGB channel), then 512_class_rgb (both). The
  first variant passing on every path is selected; if none passes, it is a
  representation failure. Crop + 512 px (plan fallback 3) is not yet gated.
- Fixed rules: in-plane 2x nearest-neighbour upsampling. Mapping back to the 1 mm
  grid uses the 2x2-block mode, with ties going to the top-left pixel. Class-RGB
  decoding takes the strongest channel above 0.5, else background; exact ties go
  to the higher ID.
- Local smoke test after preregistration (one training slice, posterior mean
  only, not the gate): residual-tumor voxels kept 0/29, 1/29, 11/29 and 24/29;
  fake ID 1: 78, 51, 0 and 0 voxels, for 256 scalar, 512 scalar, 256 class-RGB
  and 512 class-RGB respectively. The gate on 24 patients decides.
- New Colab runner `notebooks/RHUH_GBM_Colab_fallback_gates.ipynb`. Each variant
  writes its own write-once report; the v1 report is untouched.

## 2026-11-03 — Fallback gate results and crop addendum (user-approved)

- Colab results (24 accepted training patients; every path agreed). No variant
  passed, so none was selected:

  | Variant | ID-3 Dice | Lesion recall (pooled) | Spurious ID 3 | Unsupported ID 1 |
  |---|---|---|---|---|
  | 512_scalar | 0.344 | 0.429 (9/14) | 0.020 mL | 2.41 mL |
  | 256_class_rgb | 0.626 | 0.943 (12/14) | 0.0001 mL | 0.0003 mL |
  | 512_class_rgb | 0.859 | 0.971 (13/14) | 0.0002 mL | 0.0000 mL |

  512_class_rgb failed only the Dice threshold (0.90). Thresholds were not changed.
- Addendum, user-approved and fixed in the config before it ran: crop192_512_class_rgb
  is appended to the order. It uses a 192 mm in-plane crop centred on each patient's
  pre-op brain (size from training pre-op brain extents, max 182 x 147 mm), resampled
  to 512 px (0.375 mm/px, 3 mm VAE cell), with the class-RGB codec. Mapping back
  to 1 mm uses the voxel-wise most frequent ID, with ties going to the nearest
  pixel. Uncovered brain or label voxels are flagged and reported.
- Local smoke test after the addendum (same hard training slice, posterior mean
  only, not the gate): residual-tumor voxels kept 28/29, no fake ID 3 or ID 1.
- New Colab runner `notebooks/RHUH_GBM_Colab_crop_gate.ipynb`; its test step is
  optional and uses any snapshot already on Drive.

## 2026-11-03 — Representation selected: crop192_512_class_rgb

- Colab gate (24 accepted training patients, report sha256 7b2ed78f): PASS on every
  path. Mean and the three sampled paths gave identical results: ID-3 Dice
  0.943 (>=0.90), macro lesion recall 0.971 (>=0.95), pooled 13/14 lesions,
  spurious ID 3 0.0002 mL, unsupported ID 1 0.0000 mL. Crop coverage: 24/24 fully
  covered. The one missed lesion is listed in the private report.
- By the preregistered order, crop192_512_class_rgb is selected (the earlier
  variants failed). The gate authorizes technical iteration, not clinical acceptance.
- Consequences to implement before training:
  - Use the per-patient pre-op crop for the image and mask streams.
  - Encode targets with the class-separated RGB codec.
  - Compute pre-op mask fractions on the crop grid (3 mm cells).
  - Run the UNet at a 64x64 latent grid; profile JCA memory first.
  - Fix the rule for mapping generated MRI back to the 1 mm grid before any scoring.
  - Note that the released checkpoint learned 256 px gray-level masks.
- Colab ran the older tests snapshot (187 tests); the laptop suite including
  the crop tests passed (191).

## 2026-11-03 — Data path switched to the selected representation; Stage 3 prepared

- MRI rules for the selected representation were fixed in the config before
  any model output was scored. Forward: bilinear at crop-pixel centres. Back to
  1 mm: box average per voxel, with uncovered voxels NaN (missing, not
  background). Gray: mean of the three decoded channels.
- Measured resampling-only floor (no VAE, no model) on the 24 accepted training
  patients, post-op target taken crop -> 1 mm: MAE median 0.0087 (max 0.0126) in
  R_p and 0.0098 (max 0.0120) in S_p; no uncovered ROI voxel. The copy baseline
  is scored at 1 mm without this step, so the model comparison is conservative
  by about this amount. Reported separately from VAE and generation losses.
- Feature cache takes the target-mask codec as a parameter. Added
  `working_grid.py` and `sampling.decode_pair`.
- Added `stage3.py` (strict checkpoint load, adapter equivalence, memory/speed
  profile, real-data step, checkpoint round trip, sampler check), CPU-tested.
  Colab runner `notebooks/RHUH_GBM_Colab_stage3.ipynb`. Not training.
  Local suite: 201 passed, 5 subtests.

## 2026-11-03 — Stage 3 results (Colab, RTX PRO 6000 Blackwell; commit afae5da)

- Checkpoint `JohnWeck/StableDiffusion/checkpoint-300.pth`, sha256 5d47436f...,
  repository license field apache-2.0 (the SD 1.5 base terms still apply).
  Strict load into the vendored 4-channel UNet: 814 tensors, 0 missing,
  0 unexpected, 128 JCA tensors, 946,266,244 parameters.
- Adapter equivalence at 64x64 latents: max |difference| 0.0024 against outputs
  up to 4.45 (relative ~5e-4). This is likely GPU TF32 convolution rounding
  with 4 vs 11 input channels; to confirm with TF32 disabled before training.
- Profile, one optimizer step with full UNet and AdamW, random inputs:
  - bf16 autocast: microbatch 1/2/4 pairs at 34.1/46.1/70.2 GiB and
    0.19/0.28/0.48 s; 6 pairs OOM.
  - fp32: 1/2/4/6 pairs at 32.8/41.6/62.8/84.0 GiB and 0.26/0.41/0.71/1.04 s;
    8 pairs OOM.
  - bf16 is about 1.5x faster but uses more memory: autocast weight copies,
    plus the JCA processor builds and keeps full attention maps.
- Real-data step (2 training patients, bf16): loss 0.0122, finite. The added
  conv_in columns and all 128 JCA tensors received gradients; frozen VAE/CLIP
  had none.
- Checkpoint round trip: parameters identical; file 11.36 GB with optimizer state.
- Sampler check: [1, 512, 512], finite, range [0, 1], decoded IDs 0-3. Before
  fine-tuning the mask stream still produces the checkpoint's gray-level masks,
  so the class-RGB decoder yields arbitrary IDs including ID 1. This is a wiring
  check only.
- Stage 3 status: passed, except that adapter equivalence must be confirmed
  with TF32 off.

## 2026-11-03 — Ignore graphify output

User requested exclusion of the graphify folder from Git. Added the existing
root directory /graphify-out/ to .gitignore. git check-ignore confirmed the rule;
git ls-files found no tracked files under that directory. No files were deleted.

## 2026-11-03 — Stage 4 preregistered and prepared (not run)

- Approved by the user. Settings and pass rules were fixed in the config block
  `stage4_overfit` before any Stage 4 model run.
- Training loop: optional bf16 autocast (`train(..., precision="bf16")`) around
  each microbatch's forward pass and loss. Backward and AdamW act on the fp32
  weights, with no scaler.
- Preflight: `adapter_equivalence(..., tf32=False)` disables TF32 for matmuls
  and cuDNN during the check. It also checks the expanded conv_in exactly:
  copied weights and bias identical, added weights zero. Limit: relative
  difference <= 1e-5.
- Overfit set: 16 training slices from 4 accepted training patients.
  - Two ID-3-positive patients ranked by ID-3 volume give 2 ID-3 slices each.
  - Two ID-3-negative patients ranked by ID-1 + ID-2 volume give 2 labelled
    slices each.
  - Every patient also gives 2 label-free slices: no target or pre-op label,
    at least half of the largest brain slice.
- Selection rule amended once, during a local dry run of the selection and
  before any model run. The rank-2 ID-3 patient has only one large label-free
  slice. Patients that cannot supply all four slices are now skipped in rank
  order, and the skip is recorded.
- Dry-run result: positive ranks 1 and 3, negative ranks 1 and 2.
  - ID-3 slices carry 84-190 mm2 of ID 3.
  - No selected slice has ID 1.
  - All 16 slices have full target support.
  - Copy-control MAE is 0.05-0.13 per slice.
- Schedule: 500 steps, 4 pairs x 5 accumulation, lr 1e-5, seed 2026.
  Evaluations at steps 0/250/500 in fp32:
  - fixed-noise loss per stream at t = 100-900;
  - DDIM 50 steps, guidance 7.5, seed 11, one generation per slice;
  - a shifted-condition control at step 500: pre-op inputs from another
    patient, own text kept.
- PASS needs every check: finite training losses; both eval losses below step
  0; final image MAE below step 0, below the copy control and below the shifted
  control; mean ID-2 Dice >= 0.5; ID 3 overlapped on >= 3 of 4 slices; mean
  label area on label-free slices <= 10 mm2; mean invented ID 1 <= 10 mm2.
  Otherwise ITERATE under a new run tag, with one change declared before the
  rerun.
- The reference JCA processors keep their last attention maps. Evaluation now
  releases them so they don't hold GPU memory into training.
- Local smoke run of the notebook glue (CPU, tiny random models, 4 steps) found
  one bug before Colab: eval-loss keys mixed integers and strings, which broke
  the sorted-key JSON record. Fixed.

## 2026-11-03 — Stage 4 r1 result (Colab; commit 6b0a271): ITERATE

- Preflight PASS. With TF32 off, the 11-channel adapter matched the released
  model exactly (max difference 0.0). With TF32 on, the difference was 0.0024
  (relative 5.4e-4), as in Stage 3. The Stage 3 difference was TF32 rounding.
- Selection as in the dry run; the rank-2 positive patient was skipped.
- Training: 500 steps, every loss finite, 1,108 s, peak 70.2 GiB. Training
  loss fell from 0.082 to 0.003; the mean of the last 50 steps was 0.005.
- Fixed-noise eval loss, steps 0 / 250 / 500:
  - image 0.104 / 0.013 / 0.0055;
  - mask 0.055 / 0.0020 / 0.0009.
  It fell at every timestep, including t = 900 (image 0.0067 to 0.0012).
- Generations at step 500, scored against their own targets:
  - image MAE 0.139 (step 0: 0.278; copy control 0.0965); below the copy
    control on only 4 of 16 slices, all from one patient;
  - ID-2 Dice 0.37; ID-3 Dice 0.24; ID 3 overlapped on 1 of 4 slices;
  - label-free slices: 1,080 mm2 of labels on average, 7 of 8 above 600 mm2;
  - invented ID 1: 0.05 mm2.
- Shifted-condition control (pre-op inputs from another patient):
  - image MAE 0.1389 against 0.1387 matched; matched inputs gave the lower
    error on only 5 of 16 slices (mean per-slice gap 0.009);
  - ID-2 Dice 0.39 and ID-3 Dice 0.36, both higher than with the matched inputs;
  - two slices were reproduced almost exactly (Dice 0.94-0.97) under both.
- Added adapter weights: mean |w| 4.4e-4. That is 9% of the most Adam can move
  a weight in 500 steps at lr 1e-5 (5e-3).
- Preregistered decision: ITERATE.
  - Failed: image MAE below copy; ID-2 Dice; ID-3 overlap; label-free labels.
  - The "below shifted" check passed by 0.0002 only. It had no margin and is
    not evidence that the pre-op inputs are used.
- Interpretation, NOT yet tested:
  - The model memorized the 16 pairs through the noisy latent itself. It then
    generates one of them, chosen by the starting noise; neither the pre-op
    inputs nor the text decide the output.
  - In a 16,384-value latent, 16 targets can be told apart from the noisy
    latent at every timestep. The loss therefore gives almost no pressure to
    use the conditioning.
  - So this 16-slice test cannot show whether the adapter learns to use the
    pre-op inputs. More steps at the same setting are unlikely to change that:
    the scores barely moved between steps 250 and 500.
- PNG grids: on Drive only, not yet reviewed.

## 2026-11-03 — Stage 4 r1 visual review of the PNG grids (refines the reading above)

- Step 0: generated MRI are streaky high-contrast textures with no brain.
  Masks are large ID-1 blobs: the released model's gray-level masks, read by
  the class-RGB decoder.
- Step 250: generated MRI look brain-like (gray brain shapes, some with
  ventricles), but often at the wrong anatomical level. Skull-base targets get
  supratentorial-looking slices. Masks are now green/red shapes like the
  training masks.
- Step 500: several generated MRI are flatter, nearly uniform gray fields.
  Most lack the black background and fill most of the crop. Image MAE still
  improved slightly (0.145 to 0.139): MAE rewards blur, so it needs a visual
  check.
- Masks: copies of training-mask shapes, often from the wrong slice (one
  patient's ID-3 slice receives another patient's mask). Label-free slices get
  edema-like green blobs. Red ID 3 appears almost only where the prompt names
  enhancing tumor, so the text steers which classes appear. It does not keep
  label-free slices empty.
- Generated images and masks often do not correspond to each other.
- The shifted-input grid looks nearly identical to the matched grid: the
  pre-op inputs are not used.
- Refined reading:
  - The mask stream memorized the training masks.
  - The image stream did NOT memorize the training images. It lowered its loss
    without learning to generate MRI from pure noise.
  - This fits a denoiser that reads what it needs (which slice, where the brain
    edge is) from the noisy input during training. The SD schedule leaves about
    7% of the signal even at the last step, while sampling starts from pure
    noise, which contains none.
  - The pre-op inputs would supply that information, but they are not used yet.
  - Untested.

## 2026-11-03 — Stage 4 r2 preregistered (diagnostics; not run)

- Approved by the user after an outside review of r1. Points accepted, each
  checked against the code or schedule:
  - Small adapter weights alone don't prove a shortcut. The behavioural
    evidence is the shifted-input control.
  - Low noise-prediction loss doesn't guarantee good generation. At t = 981 a
    noise error becomes a 13x larger error in the predicted clean latent (8x at
    t = 900, 0.3x at t = 100).
  - Sampling starts at t = 981, where training inputs keep 7.6% of the target
    (coefficient 0.0760), but from pure noise. The r1 loss check stopped at
    t = 900.
  - Training draws separate timesteps for the image and mask rows
    (`tutorial_train.py:298`, copied at `rhuh_synthesis/model.py:288`), while
    sampling uses one shared timestep.
  - The r1 image MAE is computed only inside the pre-op brain, so a gray
    background costs nothing.
- Correction: the r1 loss fell at t <= 900. That drop says nothing about the
  leftover-signal hypothesis, contrary to what was said earlier in this session.
- r2 design (block `stage4_r2_diagnostics`). The r1 training, standard
  evaluations and checks repeat unchanged, to test reproducibility. Then
  diagnostics run on the step-500 model:
  - oracle starts at t = 981 from the own target and from the shifted slice's
    target;
  - fixed-noise loss at t = 900/961/981/999 with both streams equal, mask clean,
    or image clean;
  - guidance 1 and 3;
  - new metrics: whole-slice and background MAE, foreground Dice, own-target
    retrieval among the 16, nearest training mask, labels inside the
    generated foreground.
- Reading thresholds (engineering choices, fixed now): own-start whole-slice
  MAE <= 0.75 x pure noise with retrieval >= 12/16; other-start follows its
  source >= 12/16; partner loss ratio <= 0.5 at t = 961/981/999; a lower
  guidance with whole-slice MAE <= 0.8 x standard and better foreground Dice.
  No PASS: the readings pick the one training change for r3.
- Code changes:
  - `sampling.sample_pairs(initial_latents=...)`;
  - in `overfit`: `start_latents`, `generate(start_from=...)`,
    `fixed_eval_loss(image_timestep/mask_timestep)`, the new metrics in
    `score_slices`/`summarize`, `follows_source`, `diagnostic_readings`;
  - runner `notebooks/RHUH_GBM_Colab_stage4_r2.ipynb`.
- Tests: 20 overfit tests. The pure-noise path of `generate` is bit-identical
  to the r1 code path, and 7/7 planted mutations were caught.

## 2026-11-04 — Stage 4 r2 result (Colab; commit de6b0d4): ITERATE; start of sampling located

- Reproducibility: step 0 identical to r1. At step 500 the brain-only MAE was
  0.137 (r1: 0.139) and the shifted control 0.137 (r1: 0.139). Eval losses
  were equal. The checks failed the same way: image MAE not below copy, ID-2
  Dice 0.40, ID 3 on 2/4 slices, 1,076 mm2 of labels on label-free slices.
- New metrics at step 500 (pure noise):
  - whole-slice MAE 0.245; background MAE 0.301; foreground Dice 0.63;
  - own target retrieved on 1/16; 14/16 generations nearest to the same two
    training slices (one patient's ID-3 slices);
  - step 250 scored better on these (0.189 / 0.210 / 0.71) even though its
    brain-only MAE was worse.
- Leftover signal (oracle start at t = 981 from the own target):
  - whole-slice MAE 0.016 (0.065 x pure noise), background 0.004, foreground
    Dice 0.98;
  - own target retrieved on 13/16; the 3 misses are near-identical neighbour
    slices;
  - ID-2 Dice 0.91, ID-3 Dice 0.85 (4/4), 0 mm2 of labels on label-free slices.
  - Reading: generation depends on the leftover signal, TRUE.
- Another slice's leftover: the output was nearest to that source on 7/16, so
  the reading is FALSE (threshold 12). Post-hoc breakdown, not preregistered:
  - In the 12 cases whose source has the same prompt, the output was the source
    or its near-identical neighbour 10 times.
  - In the 4 cases with a different prompt, the output was the slice's own
    target every time.
  - All outputs were crisp MRI with black backgrounds. Some pairs mixed one
    slice's image with another's mask.
- Partner reliance: image loss with a clean mask 0.95x the equal-noise loss;
  mask loss with a clean image 0.89x. Readings FALSE.
- Guidance: lower guidance was worse. Whole-slice MAE 0.254 / 0.262 / 0.245 and
  label-free labels 4,756 / 1,945 / 1,076 mm2 at guidance 1 / 3 / 7.5; ID 3 on
  0 / 1 / 2 of 4. Reading FALSE.
- Interpretation:
  - The model renders the 16 memorized pairs almost exactly once the start says
    which slice it is.
  - From pure noise nothing slice-specific steers it: the pre-op inputs barely
    do, and the text only names the class group.
  - It therefore collapses onto one memorized mode, half-formed, with a gray
    background.
  - The separate-timestep and guidance explanations are not supported.
- Cost: training 1,105 s, peak 70.2 GiB, whole run 31 min.

## 2026-11-04 — Stage 4 r3 preregistered (image-stream start sources; not run)

- Design proposed by the user: separate the initialization sources before
  changing training. Config block `stage4_r3_init_sources`, fixed before r3.
- Training, standard evaluations and checks: identical to r1/r2 (third repeat).
- On the step-500 model, the image stream starts at t = 981 from one of:
  - own post-op target latent (oracle diagnostic, never a result);
  - own pre-op latent (cached `z_pre`, available at inference);
  - pre-op latent of the shifted-condition slice of another patient (negative
    control).
- Kept fixed in every arm: mask stream from pure noise, the same seeded noise,
  the start timestep, own text and own concatenated pre-op conditions.
- Readings (engineering thresholds, fixed now):
  - the pre-op anchor works if own-pre-op retrieval >= 12/16 and it closes at
    least half of the whole-slice MAE gap between pure noise and the oracle
    start;
  - it is patient-specific if its retrieval exceeds the wrong-patient arm's by
    >= 8.
- Verdicts:
  - `preop_anchor_justified`: a pre-op-initialized editing baseline becomes
    justified, declared as a new arm before use;
  - `only_future_target_rescues`: stronger evidence that training must change;
  - `image_anchor_insufficient`: the image start alone does not rescue
    generation.
- Code: `overfit.image_start_latents`, `mix_image_start`,
  `generate(start_image=...)`, `init_source_readings`. Runner:
  `notebooks/RHUH_GBM_Colab_stage4_r3.ipynb`. Optional `SAVE_UNET_TO_DRIVE`
  (about 3.8 GB) is off by default.
- Tests: 23 overfit tests; 5/5 planted mutations caught.

## 2026-11-04 — Stage 4 r3 result (Colab; commit 4943d15): verdict image_anchor_insufficient

- Training repeated a third time. Standard step-500 scores reproduced (brain
  MAE 0.136; whole-slice MAE 0.239). ITERATE, with the same failed checks.
  The step-500 UNet weights are saved in the r3 run folder on Drive (3.5 GiB).
- Image-stream starts at t = 981, mask stream from pure noise in every arm:

  | Arm | whole-slice MAE | background MAE | own slice top-1 | own mask top-1 | label-free slices with labels |
  |---|---|---|---|---|---|
  | pure noise | 0.239 | 0.292 | 1/16 | 4/16 | 1,078 mm2 mean |
  | own post-op (oracle) | 0.023 | 0.008 | 10/16 | 7/16 | 5/8 |
  | own pre-op | 0.026 | 0.008 | 8/16 | 7/16 | 6/8 |
  | wrong-patient pre-op | 0.056 | 0.031 | 6/16 | 6/16 | 6/8 |

- Preregistered readings:
  - oracle top-1 10 < 12, so the oracle image anchor does not "rescue";
  - pre-op top-1 8 < 12 although it closes 98.5% of the MAE gap, so it does
    not "work";
  - specificity 8 - 6 = 2 < 8;
  - verdict: `image_anchor_insufficient`.
- Post-hoc breakdown (NOT preregistered):
  - Most top-1 misses are the same patient's neighbouring slice. At patient
    level the generated image matched the right patient on 15/16 (oracle),
    14/16 (own pre-op) and 9/16 (wrong-patient pre-op); the wrong-patient
    start pulled 5/16 to that patient.
  - The grid shows correct anatomy and black backgrounds with the pre-op
    start. For the resection patient, the pre-op tumor image led to the
    post-op cavity.
  - With the mask stream from pure noise, masks matched their own slice on
    7/16 even with the oracle image, and image-mask pairs often disagree. In
    r2, starting both streams from the target gave near-perfect masks.
- Reading: the image anchor works from either source; the mask stream does
  not follow its image. All on 16 memorized training slices, so nothing about
  new patients is shown.

## 2026-11-04 — Stage 4 r4 preregistered (pre-op pair start; sampling only; not run)

- Approved by the user, who chose r4 before any longer training. Answer given:
  more steps on 16 slices would not help. In r2 and r3, generation from pure
  noise got worse between steps 250 and 500 while the loss kept falling, and
  the oracle start already renders the slices almost exactly. Longer training
  belongs in the Stage 5 pilot on all training slices.
- Design (config block `stage4_r4_pair_start`): no training. The r3 step-500
  weights are loaded strictly from the r3 run folder, with their SHA256
  recorded. Same 16 slices. Starting arms at t = 981:
  - pure noise and pre-op image only, both reproducing r3;
  - pre-op image + pre-op mask, available at inference;
  - post-op image + mask (oracle);
  - a wrong patient's pre-op pair (control).
  Noise, text and concatenated pre-op conditions are fixed in every arm.
- New metrics, fixed now: `patient_top1` / `mask_patient_top1`, generations
  whose nearest target or nearest training mask belongs to the slice's own
  patient. They replace exact-slice retrieval as the deciding metric, because
  r3 showed most exact misses were near-identical neighbouring slices. This
  applies from r4 on; r3 keeps its own preregistered verdict.
- Verdict `preop_pair_start_justified` needs, in order:
  - the weights reproduce r3 (both reference arms within 0.005 whole-slice
    MAE of r3);
  - masks follow (`mask_patient_top1` >= 14 and label-free labels <= 100 mm2
    mean);
  - the image anchor is kept (`patient_top1` >= 14 and whole-slice MAE
    <= 1.25 x the image-only arm);
  - the start is patient-specific (`patient_top1` at least 6 above the
    wrong-patient arm).
- Code: `overfit.mask_latents`, `mix_start`, `generate(start_mask=...)`,
  `summarize(groups=...)`, `load_trained_unet`, `pair_start_readings`. Runner:
  `notebooks/RHUH_GBM_Colab_stage4_r4.ipynb`, about 12 minutes.
- Tests: 29 overfit tests; 7/7 planted mutations caught. The CPU smoke run of
  the notebook passed end to end, with the saved weights reloading identically.

## 2026-11-04 — Stage 4 r4 result (Colab; commit 3fde76b): preop_pair_start_justified

- Sampling only from the r3 weights (SHA256 a9871feb8eb4..., 814 tensors,
  strict load). Took 9 minutes; peak 32 GiB.
- The weights reproduce r3 exactly: whole-slice MAE 0.2393 (pure noise) and
  0.0264 (pre-op image only).

  | Arm | whole-slice MAE | right patient (image / mask) | own slice (image / mask) | ID-2 Dice | ID-3 Dice, found | label-free labels | brain MAE (copy 0.096) |
  |---|---|---|---|---|---|---|---|
  | pure noise | 0.239 | 4 / 4 | 1 / 4 | 0.40 | 0.41, 2/4 | 1,078 mm2 | 0.136 |
  | pre-op image only | 0.026 | 14 / 9 | 8 / 7 | 0.68 | 0.61, 3/4 | 692 mm2 | 0.061 |
  | pre-op pair | 0.019 | 15 / 15 | 10 / 12 | 0.74 | 0.52, 3/4 | 0 | 0.045 |
  | post-op pair (oracle) | 0.016 | 15 / 16 | 13 / 14 | 0.91 | 0.85, 4/4 | 0 | 0.037 |
  | wrong-patient pre-op pair | 0.058 | 7 / 12 | 6 / 9 | 0.48 | 0.38, 2/4 | 0 | 0.111 |

- Preregistered checks: weights reproduce, masks follow, image kept,
  patient-specific (15 vs 7). Verdict `preop_pair_start_justified`. As
  preregistered, the pre-op-pair start at t = 981 becomes a declared Stage 5
  sampling arm next to pure noise.
- Caveats:
  - The wrong-patient mask figure (12/16) is inflated: label-free slices take
    empty pre-op masks from label-free slices, which count as own matches by
    the tie rule.
  - On 16 memorized training slices, the start only has to point at a
    memorized answer, so this does not show generalization.
  - The text is target-informed (oracle) in all Stage 4 runs.
- Grid: images correct on nearly every row; label-free slices empty; one
  patient's ID-3 slice got another patient's small tumour mask. In the control,
  outputs follow the wrong patient except where the text disagrees.
- Stage 4 status: r1-r3 were ITERATE under pure-noise sampling. Scored post
  hoc with the pre-op-pair sampler, every Stage 4 check that can be computed
  from r4 passes: ID-2 0.74, ID 3 3/4, 0 mm2 label-free, 0.03 mm2 invented
  ID 1, brain MAE 0.045 below copy 0.096 and below the control 0.111. The
  step-0 comparison was not measured. Moving to Stage 5 needs the user's
  decision.

## 2026-11-04 — Larger captioned grids; optional r4b presentation rerun

- At the user's request, grid rows now show their image and mask prompts, and
  each panel shows the 512 px slice at native size (4 in at 128 dpi).
  `save_overfit_pages` writes one page per patient (4 rows).
- `notebooks/RHUH_GBM_Colab_stage4_r4b.ipynb` repeats r4 exactly (same
  weights, slices, seeds and arms) only to redraw it in this format. It also
  saves the generated arrays, so later grids need no rerun, and it compares
  its numbers with the r4 record. It is not a new experiment.

## 2026-11-04 — Text control (Test A) and VLM caption check (Test B) prepared (not run)

- Requested by the user: both checks in one notebook, before Stage 5. Config
  block `text_control_captions_v1` (EXP-2026-001), fixed before the run. No
  training: the r3 step-500 weights and the 16 training slices.
- Test A, text control, under the declared pre-op-pair start:
  - each slice is generated with its own prompt, which must reproduce r4
    (whole-slice MAE 0.0193 within 0.005);
  - and with three scenario prompts: no annotated compartment, ID 2, and
    ID 2 + ID 3.
  - A generation adheres when its class set equals the request. Classes count
    as present from 10 / 10 / 5 mm2 for IDs 1 / 2 / 3.
  - 32 generations are counterfactual (request differs from the slice's own
    classes). Reading: `text_controls_classes` when at least 24/32 adhere.
- Test B, caption check: Qwen2.5-VL-7B-Instruct and MedGemma-4B caption the 16
  pre-op slices as terms and as sentences (greedy decoding).
  - MedGemma is gated and skipped without accepted terms and an HF token.
  - Records CLIP token counts, alone and inside the image template (limit 77),
    and a keyword flag against the pre-op labels.
  - Descriptive only; local models only; no post-op slice is captioned.
- Separate from EXP-2026-002 (supplied-scenario VLM prompting by another agent),
  which ran in parallel in the same working tree. Its `text_probe.py` replaced
  this effort's file of the same name, so this effort's code moved to
  `rhuh_synthesis/caption_check.py` and
  `notebooks/RHUH_GBM_Colab_text_control_captions.ipynb`. No EXP-2026-002 file
  was changed.
- Code:
  - in `overfit`: `add_prompt_embeddings`, `generate(prompts=...)`,
    `prompt_caption(pair=...)`, `class_set`, `text_control_readings`;
  - `caption_check`: `slice_to_rgb`, `vlm_caption`, `caption_flags`,
    `token_count`, `agreement`.
- Tests: 8 new; 7/7 planted mutations caught. Full local suite: 282 passed,
  including EXP-2026-002's tests. The CPU smoke run of the notebook passed end
  to end with tiny models and stub VLMs.

## 2026-11-05 — Text control (Test A) and VLM caption check (Test B) result (Colab; commit 9ceac13)

- Run: 10 minutes, peak 32 GiB. r3 weights SHA256 a9871feb8eb4..., strict load.
  The own-prompt arm reproduced r4 exactly (whole-slice MAE 0.019277; 16/16
  adherence). Slices whose request equals their own classes barely changed
  (image change < 0.01), so the prompt override works as wired.
- Test A, preregistered reading: 20/32 counterfactual generations adhere (none
  5/8, ID 2 5/12, ID 2 + ID 3 10/12), below the threshold of 24. Verdict:
  `text_controls_classes` is FALSE. 8/32 kept their own classes.
- Test A, post-hoc (NOT preregistered):
  - Right-patient image: own prompt 15/16; counterfactual 11/32 (none 4/8,
    ID 2 6/12, ID 2 + ID 3 1/12). Adhered and right patient: 4/32. On the grid,
    at least one of those 4 still jumped to another brain level.
  - ID 2 + ID 3 requests: 10/12 counterfactual masks are nearest to one
    patient's small tumour mask (median Dice 0.87 with the nearest training
    mask), drawn at the same position whatever the input anatomy.
  - Image and mask nearest to the same patient: own prompt 7/8; ID 2 6/12;
    ID 2 + ID 3 8/16.
  - Grid (4 of 16 pages read): "none" on one patient's labelled slices kept the
    brain outline, removed the lesion and emptied the mask. On another patient
    the image lost its lesion and cavity but the ID-2 mask stayed, so the pair
    contradicts itself. ID 2 + ID 3 often replaced the input with another
    patient's slice.
  - Reading: in this model, trained on 16 slices and 3 prompt types, text mostly
    selects a memorized pair rather than editing the input. The prompt types were
    confounded with slice identity in training, so this does not predict
    behaviour after training on all slices.
- Test B, descriptive: both VLMs ran locally. One reader's post-hoc reading by
  Claude (not a radiologist) of the 16 pre-op slices (4 patients, not independent):

  | Model, style | Lesion named, 8 labelled | False finding, 8 label-free | CLIP tokens mean / max | Over 77 in template |
  |---|---|---|---|---|
  | Qwen2.5-VL-7B terms | 2/8 | 0/8 | 8.7 / 18 | 0/16 |
  | Qwen2.5-VL-7B sentences | 8/8 | 5/8 | 65.9 / 98 | 6/16 |
  | MedGemma-4B terms | 7/8 | 2/8 | 13.9 / 20 | 0/16 |
  | MedGemma-4B sentences | 8/8 | 2/8 (one hedged) | 60.9 / 76 | 5/16 |

- Test B problems in this probe's own design:
  - The preregistered keyword flag is unreliable: it counts "contrast enhancement"
    echoed from the prompt and misses some negations, reporting 8/8, 4/8 and 7/8
    label-free mentions where the reading above gives 5/8, 2/8 and 2/8.
  - The terms prompt offered "no visible abnormality" as an answer. Qwen gave it
    on 14/16 slices, so its 2/8 may reflect the prompt.
  - "acquired before surgery" may have prompted MedGemma's "surgical site" on two
    pre-op slices.
- Other caption errors: Qwen placed a "parietal" lesion on 5 skull-base slices
  and named diagnoses a single slice cannot establish; MedGemma twice reversed
  gray/white brightness for T1. Left/right is unverifiable: the image has no side
  marker.
- Proposed, not decided: keep deterministic class terms as generator text; do not
  use pre-op VLM captions as generator text, since they describe the tumor about
  to be removed and repeat what the pre-op pair already supplies; add counterfactual
  text control to Stage 5 on validation patients, counting adherence only when the
  anatomy stays with the patient.

## 2026-11-05 — Stage 4 closed by documented deviation; Stage 5 pilot preregistered

- User decision: "now move to stage 5 to reproduce MSF first". Stage 4 closes as a
  documented deviation, not a PASS.
  - Under pure noise, r1-r3 stayed ITERATE.
  - Under the pre-op-pair start declared by r4, every Stage 4 check that r4 can
    compute passes post hoc on the 16 memorized slices: image MAE 0.045 against
    copy 0.097 and wrong patient 0.111; ID-2 Dice 0.74; ID-3 overlap on 3/4 slices;
    label-free labels 0 mm2; invented ID 1 0.03 mm2.
  - The step-0 comparison was not measured. Stage 5 previews now include step 0.
- Stage 5 preregistered in block `stage5_pilot` before any Stage 5 run.
  - Training: the 24 accepted training patients, class-term text, 1,000 steps, train
    seed 2026, otherwise the frozen recipe.
  - Primary sampler `pair_preop`, seeds 11/22/33. Comparison sampler `pure_noise`,
    seed 11, the original MSF start.
  - Scored on full volumes of the accepted validation patients (3 of 6; the other
    3 stay NA and counted). Target-informed class text, labelled as an oracle.
  - Reading: replication with seeds 2027/2028 is justified only with complete
    technical validity, no missing endpoint, a mean primary effect of at least 0.01
    with every patient improving, a positive mean gain over the intensity-matched
    copy, a mean added stable MAE of at most 0.005 and a mean copying fraction of at
    most 0.5. Otherwise ITERATE.
  - With n = 3 the reading cannot PROMOTE. The mean, not the upper CI, is used for
    the stable check at this stage, because a 3-patient bootstrap is too coarse. The
    upper CI <= 0.005 rule still applies to any later PROMOTE claim.
  - Test set not accessed.
- Added to the plan's Stage 5, none of it changing the frozen endpoints: step-0
  previews, a validation fixed-noise loss, a wrong-patient preview control, the
  pre-op image as the reference for the copying measure, and through-plane and 3D
  component diagnostics.
- Also added: an intensity-matched copy, an oracle control. It is the pre-op image
  after the best global linear intensity map to the real target, fitted on the stable
  ROI. The primary MAE compares two different scans, so a model could beat the plain
  copy by shifting overall intensity without any surgical edit.
  - Measured on the 3 validation patients before any model output (primary MAE, plain
    copy then matched copy): 0.173 and 0.154; 0.173 and 0.161; 0.186 and 0.156. The
    gains of 0.012 to 0.031 exceed the 0.01 meaningful delta.
  - So the Stage 5 replication rule also requires a positive mean gain over this
    control. The frozen primary endpoint and PROMOTE rule do not change.
- Two user ideas recorded for later, not tested now:
  - CE-only outcome groups, since these masks have no non-enhancing class. Among the
    24 accepted training patients: no CE 17, up to 1 cm3 4, 1-5 cm3 3, above 5 cm3 0.
    It would be a later arm with its own training, and only 7 patients carry residual
    CE to learn from.
  - 2.5D or 3D generation. Full 3D would have 24 training volumes instead of about
    3,700 slices and would lose the released MSF weights, so it would no longer be an
    MSF reproduction. Cheaper variants in order: shared starting noise across a
    patient's slices, neighbouring pre-op slices as extra adapter channels,
    generation from the previous slice, and zero-initialized through-plane attention.
    Stage 5's through-plane and 3D component numbers give the first evidence of
    whether this is needed.

## 2026-11-05 — Stage 5 r1 stopped; run outputs now go to local disk first

- Part 1 run r1 stopped during training with FileNotFoundError on `train_log.jsonl`.
  Step 0 previews had already saved through the same path. The failing step and the
  cause are not verified; a dropped Drive connection is the most likely explanation.
- Design error: the training loop wrote to Drive at every step, against the plan's
  rule that local disk serves the training loop.
- Change, with no effect on frozen settings or scoring: both notebooks copy the exports
  to local disk, write all outputs there, and copy them to Drive after each preview or
  stack and at the end. A Drive failure no longer stops a run.
- r1 stays as a failed attempt. The next run tag is r2.
- r1 step 0 (MSF checkpoint, zero adapter, pre-op-pair start): image MAE 0.31 against
  copy 0.097 on the training previews, and 0.30 against 0.082 on the validation previews.
  So the start alone does not beat the copy. r2 measures this again.
- User decision: no CPU simulation of GPU runs. The changed notebook lines have unit
  tests and a static check, but were not executed before hand-over.

Update on r1, 2026-11-05: a check in the r1 session showed the working folder and the
link correct and Drive connected, but `stage5/r1` absent. So a dropped connection is not
shown, and the earlier explanation is withdrawn.
- No code path in the Stage 5 run deletes a folder. The folder was either moved or
  deleted outside the notebook, or lost by Drive. The cause is still not verified.
- Further changes, with no effect on frozen settings or scoring: `mirror` no longer
  renames files on Drive, since that rename was the one Drive operation new in r1
  compared with the Stage 4 runs; each notebook checks free Drive space at the start;
  and a final cell flushes the upload, remounts Drive and confirms every file.
- The Colab account is not the folder's owner: it has edit permission on the shared
  folder and reaches it through a shortcut in MyDrive. Whether that caused the loss is not
  verified. Stage 5 outputs now go to that account's own `MyDrive/EXP-2026-001_stage5/`, so
  writes no longer pass through the shortcut. Inputs are still read through it, then copied
  to local disk.

Update on r1, 2026-11-05: a second check in the r1 session listed `stage5`, `stage5 (1)`,
`stage5 (2)`, `stage5 (3)` and `stage5 (4)` in the private folder, with 223.8 GiB free on
Drive and an empty lost-and-found folder.
- So the folder was not deleted, and a full Drive or a dropped connection is not the
  explanation. Drive holds several folders with the same name and shows the extras with a
  number, so `stage5/r1` no longer resolved to r1's folder.
- Inferred, not proven: the notebook's repeated create-if-missing calls made a new `stage5`
  whenever the view through the shortcut briefly missed it. How many of the five came from
  separate attempts is not known.
- The changes in commit a3b6c14 cover this case: nothing in a run depends on the Drive path
  until the copy, and the last cell re-copies whatever is missing from the run folder.

## 2026-11-05 — Stage 5 outputs go through the Drive API (user decision)

- The user supplied the Drive write block from their other project and asked to use the
  same method. Its notes record the same failure on the same kind of setup: `makedirs`
  through the mount left same-named folders, which then caused FileNotFoundError. This
  supports the r1 explanation, but it does not prove it for r1.
- New module `rhuh_synthesis/drive_api.py` follows those rules, adapted for this repository:
  - local files are the originals;
  - uploads go to a folder addressed by ID, and the server's MD5 must match;
  - files are looked up by ID, and folders are created once through the API, never through
    the mount;
  - a failed upload never stops a run, and the end of a run needs a full pass that finds
    every MD5 on the server;
  - a preflight does a real write, update, read and removal before any GPU time.
- Outputs go to `RHUH-GBM/synthesis/EXP-2026-001/stage5_runs/<RUN_TAG>/`, so the old
  `stage5` folders cannot interfere. This replaces the mount-based copy and the
  account's-own-MyDrive location from the earlier r1 fixes. Frozen settings and scoring
  are unchanged.
- A run on commit ff3e060 may have started before this change. It would write to
  `MyDrive/EXP-2026-001_stage5/r2`, and the user was asked to stop it.

## 2026-11-05 — Stage 5 r2 part 1 result (training and previews)

Colab run of commit 969f67c: 1,000 steps with finite loss. All 62 files were confirmed
on Drive by server MD5, and the downloaded weights match the recorded hash ffdcb9cda754.
Training took 38 minutes, the run 63 minutes, with a 64.9 GiB peak.

Part 2 has not been run, so no preregistered reading exists. Everything below comes from
preview slices (16 training, 12 validation, seed 11). The scale, exposure and brightness
numbers are post hoc and descriptive. No clinical claim follows.

- Fixed-noise image loss at steps 0/500/1000: training previews 0.0868/0.0505/0.0461,
  validation previews 0.0896/0.0578/0.0580. After step 500, validation improved only at
  t >= 900. The training previews include oversampled CE slices, so this gap is not a
  general train-validation measure.
- Validation, step 1000, `pair_preop`: brain MAE 0.140 against plain copy 0.082 and
  intensity-matched copy 0.064; SSIM 0.36 against 0.61. Step 0 was 0.300, so training
  helped.
- Correlation with the real scan inside the brain:

  | Scale | Generated | Pre-op copy | Wrong patient | Pure noise |
  |---|---|---|---|---|
  | Coarse, above 8 mm | +0.77 | +0.81 | +0.65 | +0.50 |
  | Medium, 2-8 mm | +0.23 | +0.67 | +0.08 | +0.07 |
  | Fine, below 2 mm | +0.06 | +0.51 | +0.01 | +0.01 |

  Generated fine-scale energy is 1.17 times the target's, so detail is invented, not
  blurred.
- Memorization: patient B's CE slices, trained about 21 times each, reach medium +0.88 and
  +0.91 and MAE 0.05 (copy 0.12). Its label-free slices, trained about 3 times each, reach
  +0.15 and +0.09 and MAE 0.18 (copy 0.10). Across the 16 slices, Spearman with training
  exposure is +0.69 at medium and +0.75 at fine scale (slices are not independent).
- Brightness: generated brain is darker by 0.065 on validation. A per-slice oracle linear
  fit lowers MAE from 0.140 to 0.087.
- Pre-op channels: the pre-op image channels of `conv_in` have 1.1% of the norm of the
  noisy-latent channels and the pre-op mask channels 1.5%. The largest pre-op image weight
  is 0.0071, against an Adam limit of about 0.01 at lr 1e-5 for 1,000 steps.
- A check that failed: a no-weights rule copying the pre-op latent did not beat the model
  at any noise level (latent error at t = 981: model 0.157, copy 0.203). MSE rewards a
  blurry average, so this neither shows nor excludes use of the pre-op channels. A direct
  test needs fixed-noise loss with own against wrong pre-op channels.
- Masks:
  - Label-free slices are empty in training and validation previews.
  - On training CE slices, ID 3 overlaps on 4/4 but is too small (5-105 mm2 against
    84-191 mm2), with Dice 0.05-0.44, below copying the pre-op ID 3 on 3 of 4.
  - On validation, labels follow the pre-op mask (Dice 0.60-0.75) more than the target
    (0.15-0.48), and are no better than the copy (0.26-0.55) on the four slices where the
    target has labels.
  - The validation previews hold no post-op ID 3, so CE on unseen patients is untested.
- Design gap: post-op masks have no cavity class, and the prompts cannot mention one. A
  slice with a large cavity gets "no annotated compartment".
- Proposed, not decided: hold part 2, since the weights stay on Drive and postponing it
  loses nothing. This departs from the notebook's note to run it whatever the previews show.
  Run a short GPU diagnostic without training first: own against wrong pre-op channels by
  fixed-noise loss, and a guidance sweep for brightness and contrast.

## 2026-11-21 - Phase 2 plan approved; LUMIERE decisions; implementation waits for the researcher

Decisions taken by the researcher:

- 2026-11-17: of LUMIERE, only the same-week tier is used. The next-week and later tiers stay out of training.
- 2026-11-17: no post-op voxel label on LUMIERE is a training target until it passes a test against the expert
  ratings. This covers DeepBraTumIA's post-op masks and our own labeller. Pre-op DeepBraTumIA masks are kept, with a
  cross-check against HD-GLIO-AUTO.
- 2026-11-21: the cohort of EXP-2026-005 is the 36 same-week pairs with a pre-op mask, and a pair is excluded when
  the two tools' pre-op enhancing labels overlap with Dice below 0.5.
- 2026-11-21: `PHASE2_PLAN.md` revision 3 is approved as the direction for phase 2, with its items 9 to 12: a
  sampler arm with the mask held fixed to the scenario; labelled pre-op scans of RHUH and LUMIERE training patients
  as extra training rows, only if the wiring test shows the failure they address, and not MU scans; a memorization
  check in every training run; the 55 LUMIERE patients outside the eligible cohort kept out of all training as a
  second real test for phase 3.
- 2026-11-21: no implementation starts until the researcher has been asked and has agreed.

How the approval is read (Claude's interpretation, to be corrected by the researcher if wrong): it covers the
direction and items 9 to 12. It does not settle who implements packages C and D, whether Stage 5 part 2 runs now,
whether LUMIERE keeps a development set, the still-open decisions of EXP-2026-005 (where it runs, the route rule, the
thick-slice rule, the fallback below the gate, the post-op mask handling) or any gate threshold. Each is confirmed
when its package's start is requested.

Basis and limits:

- The plan rests on the exploratory results in its section 2: accepted RHUH training patients only, CPU, no
  clinician. Scripts and outputs are under `data/RHUH-GBM/synthesis/analysis_exp004_review_2026-11-10/`
  (git-ignored).
- Revision 3 follows a literature survey the researcher obtained on 2026-11-21 (not in the repo). Its claims are not
  re-verified, except that the MICCAI page of Kang et al. 2025 was read: 2D, pre-op image and mask in, post-op image
  out, no labels, no segmentation test. Two papers close to this project's gap were read by neither the survey nor
  us, so "no direct prior work" is plausible and not confirmed.
- The survey assumed 36 patients with real cavity masks. The 36 LUMIERE pairs have only unverified automated
  post-op masks; RHUH has expert residual-tumor labels and no cavity label; expert cavity labels exist in MU.
- Nothing was run for these decisions except one count: on the 24 accepted RHUH training patients, 1,086 of 3,720
  slices carry a pre-op enhancing label against 127 post-op. No clinical claim is made.

## 2026-11-21 - LUMIERE step decisions; HD-GLIO-AUTO files read flipped; scaffold and sampler move to Claude

Decisions taken by the researcher on 2026-11-21:

- EXP-2026-005 outcomes confirmed: the atlas copies are used, and the thick-slice rule leaves 33 of the 36 pairs.
- A LUMIERE development set of about 20% of the eligible patients is kept, by patient and stratified by expert
  rating.
- The rest of the LUMIERE step (manifest, mask check, split, registration, export) may be implemented.
- Claude takes plan packages C and D (scaffold v3, rule-based residual, localized sampler with the fixed-mask arm),
  with Codex as reviewer. They get a new card, shown to the researcher before any code. The mesh, ellipsoid, donor
  and contraction arms of EXP-2026-004 are outside the approved phase 2 scope.

Found during implementation, with a change to EXP-2026-005 step 4 that awaits the researcher's confirmation:

- In all 8 studies of the 4-pair sample, HD-GLIO-AUTO's released native masks lie off the tumor as stored. Flipping
  their voxel array along index axes 0 and 2, with the header unchanged, puts them on the tumor. Checked two ways:
  - Against DeepBraTumIA: whole-lesion Dice 0.54 to 0.90 flipped, 0.00 as stored.
  - Against the native T1ce alone: robust z of T1ce in the brightest HD-GLIO-AUTO label is 0.98 to 2.50 flipped,
    against -0.30 to 0.50 as stored.
- Mirroring through the world origin does not fit. Why the files are stored this way is not known, and it is not
  known whether every study in the release behaves the same.
- The mask check therefore chooses one reading for all studies, by native T1ce evidence alone, and stops unless one
  reading gets at least 90% of the pre-op votes. This keeps the approved cross-check usable without per-case repair.

Other choices recorded with the implementation:

- Foreground of a LUMIERE export: DeepBraTumIA's skull stripping, as carried by the atlas copies. On the 4 sample
  pairs it changed by at most 3% from pre-op to post-op, against up to 9% for the released HD-BET masks.
- `data.load_visit` renumbers label IDs when a manifest label record carries `id_map`. RHUH manifests carry none, so
  RHUH loads are unchanged.

All numbers come from 4 patients on the laptop and are exploratory. The full run on Colab gives the cohort numbers.

## 2026-11-21 - EXP-2026-005 decision 9 confirmed: the HD-GLIO-AUTO cross-check stays

The researcher chose to keep the cross-check of DeepBraTumIA's pre-op masks against HD-GLIO-AUTO, with the rule of
step 4: one reading of HD-GLIO-AUTO's files for all studies, chosen by native T1ce evidence, and a stop when no
reading gets 90% of the pre-op votes.

- Alternatives laid out and not used:
  - An image-only check of DeepBraTumIA's enhancing label. It misses a label placed on another bright structure or
    on part of the tumor.
  - No check.
- HD-GLIO-AUTO stays a referee only: none of its labels enters an export.
- Next: the full run of the export notebook on Colab (run tag r1).

## 2026-11-22 - EXP-2026-005 full run r1: Gate A passed with 27 pairs; HD-GLIO-AUTO files not stored uniformly

The researcher ran `notebooks/LUMIERE_Colab_export.ipynb` on commit 5261a97 (Colab CPU, 1608 s). All 91 record files
are on Drive with server MD5. Counts only:

- 36 pairs listed; 33 after the thick-slice rule; 28 after the mask check; 27 accepted by rule v1.
- The 28 split into 22 training and 6 development pairs. Accepted: 21 training and 6 development.
- Both controls behaved:
  - shuffled masks: 0 of 33 would pass;
  - wrong-patient registration: 0 of 22 accepted.
- By the card's outcome rule the result is PROMOTE. The 21 accepted training-role pairs may be used by later cards.

Found:

- HD-GLIO-AUTO's files are not stored the same way in every study. The flipped reading won 30 of 33 votes, just
  above the 90% threshold.
  - The two flip candidates differ in at least one study. There the chosen one leaves 93% of the mask outside the
    brain.
  - 3 studies voted for the files as stored.
- 5 pairs were excluded for tool disagreement, all complete resections. Some of these exclusions may come from the
  one-reading rule rather than from a doubtful DeepBraTumIA mask; this is not checked.
- A wrongly read HD-GLIO-AUTO mask can only exclude a pair, never accept one, so the 27 accepted pairs stand.

Proposed to the researcher, not started: a read-only count of what the 5 exclusions are, by reading and by native
orientation. After it, either keep r1 or make a new run with a revised reading rule, recorded as a deviation found
after r1.

## 2026-11-22 - Read-only check of the r1 exclusions approved; EXP-2026-008 approved

The researcher answered "okay" to the two proposals put after run r1:

- A read-only check of what the 5 mask exclusions of run r1 are.
  - `rhuh_synthesis/lumiere_reading_check.py` and `notebooks/LUMIERE_Colab_reading_check.ipynb`.
  - It measures the pre-op enhancing Dice of the two tools under each HD-GLIO-AUTO reading, and native orientations.
  - It previews a per-study reading chosen by T1ce evidence only. It changes nothing in r1.
  - A new run with a revised reading rule would need the researcher's approval after this check. It would be
    recorded as a deviation found after r1.
- EXP-2026-008 (scaffold, residual rule, localized sampler) approved for implementation.

## 2026-11-22 - EXP-2026-008 package C implemented; Gate C passed on RHUH

- `rhuh_synthesis/scaffold.py` and `scripts/scaffold_check.py`.
- Correction to the card, found at implementation: the card's scaffold matches the 2026-11-17 recipe inside the
  pre-op core only. In the 2-mm band outside the core, the old script also mixed in nearby edema-like tissue. C4
  scored both recipes with the same code; they differ by a median of -0.0001.
- C4 on the 24 accepted RHUH training patients, scored with the frozen image scores:
  - scaffold gain over a copy: 0.0271 (95% patient bootstrap 0.0190 to 0.0357), lower in 23 of 24;
  - without residual tumor: 0.0312, lower in 17 of 17;
  - the old recipe reproduces the 2026-11-17 numbers exactly (0.0268, 0.0189 to 0.0353).
- Nothing changes outside the edit region, and repeats are identical.
- Gate C passes on RHUH. It is a reproduction on the patients the idea came from, not new evidence.

## 2026-11-22 - Reading check of run r1: the HD-GLIO-AUTO flip follows scan orientation

The researcher ran `notebooks/LUMIERE_Colab_reading_check.ipynb` (commit 755ef7d, 142 s). Counts only:

- Pre-op native orientation: 30 PIR, 3 LPS. All PIR scans vote for the flipped files; all LPS scans vote for the
  files as stored.
- 3 of r1's 5 mask exclusions are the 3 LPS scans. Read as stored, the two tools agree (Dice 0.73, 0.86, 0.89).
  They were excluded by the one-reading rule, not by a doubtful DeepBraTumIA mask.
- The other 2 exclusions hold under every reading:
  - neither tool finds an enhancing tumor in one;
  - the tools disagree on extent in the other (Dice 0.47).
- None of the 28 pairs r1 kept would change.
- Post-op scans cannot vote reliably: after a complete resection no label is bright.

Consequence: r1's 27 accepted pairs stand, but r1 dropped every LPS scan. Proposed to the researcher, not started: a
new run with a reading chosen per orientation group. The 0.5 threshold stays as approved.

## 2026-11-22 - EXP-2026-005 run r2 approved: one HD-GLIO-AUTO reading per orientation group

The researcher approved a new run with a revised reading rule ("follow the new rule r2"). It is a deviation found
after run r1.

- Rule: pre-op studies vote within their native-orientation group; each group needs 90% agreement or the run stops.
  A post-op study is read as its group and does not vote.
- Unchanged: the 0.5 flag rule, both controls, the split rule and seed, the pinned patients, the registration and
  acceptance rule v1.
- r2 replaces r1's mask check, split and exports before anything has used them. r1's records stay on Drive.
- Config `configs/experiments/EXP-2026-005_r2.json`; r1's config file is not edited.

## 2026-11-22 - EXP-2026-005 run r2 done: Gate A passed with 29 accepted pairs; r2 replaces r1

- Result, counts only: 33 pairs checked; 2 excluded for tool disagreement (the two genuine cases of the reading
  check); the 3 LPS pairs kept. 31 exported, 29 accepted: 25 of 25 training-role pairs, 4 of 6 development pairs.
  Controls: shuffled masks 0 of 33 would pass; wrong-patient registrations 0 of 25 accepted.
- Decision by the card's outcome rule: PROMOTE. Later cards use r2's split and exports. The 25 accepted
  training-role pairs may be used by C4 and E3; the 4 accepted development pairs stay held out. r1's records stay on
  Drive, superseded, and r1's split is not used.
- Both quarantined pairs fell into the development set. The split precedes registration and is kept as drawn.
  Held-out patients for development scoring: 4 LUMIERE plus 3 RHUH validation.
- The 28 pairs common to r1 and r2 kept their acceptance. Their registration numbers differ slightly between the two
  Colab runs. A laptop check showed that ITK's multi-threaded registration does not repeat exactly when it runs on
  more than one thread, and repeats exactly on one thread. No change is made to r2; pinning the thread count for
  future registration runs is proposed to the researcher.

## 2026-11-22 - Later registration runs use one ITK thread; Colab notebooks install from one package list

- Approved by the researcher ("okay I approve"): later registration runs pin the ITK thread count to 1 and record
  the CPU count and the thread count in the run record. Reason: on more than one thread the rigid registration does
  not repeat exactly; on one thread it did, in all 4 laptop cases (EXP-2026-005, run r2 evidence). Runs already
  recorded (RHUH, LUMIERE r1 and r2) are not rerun. It will be applied, with its tests, when the next registration
  run is prepared.
- The researcher asked that notebooks install every package the code needs that Colab lacks. They had to add pydicom
  by hand to the r1 and r2 export notebooks: `manifest` imports it through `rhuh_qc.dicom`. New notebooks install
  from `rhuh_synthesis/colab_packages.py` (`DATA`, plus `MODEL` for GPU work). A local test checks that every
  third-party import of the code is installed by those lists or provided by Colab. Notebooks of completed runs are
  not edited.

## 2026-11-22 - EXP-2026-008 D1: localized sampling implemented

- `sample_pairs` takes an optional `LocalizedEdit`. The run starts at `t_start` from the noised source; outside the
  latent support of the edit regions the latents are reset to the noised source before every model call, and to the
  clean source after the last step. An optional fixed mask holds the mask rows at the clean scenario latent with
  timestep 0. Without `edit` the sampler is unchanged: bit-identical in 12 of 12 test configurations.
- Final composition: `scaffold.compose_edit` with the weight `edit_weight`, which is 1 on the residual pieces, unlike
  the scaffold's weight.
- The choices made at implementation are listed in the card. Next: the D2 notebook, with Codex's review of the card
  and of D1 before its GPU run.

## 2026-11-22 - EXP-2026-008 revised after Codex's review; the researcher approved all changes

- Codex reviewed the card and D1 (findings C01 to C11). Claude checked each finding against the code and the
  records, and all hold. The researcher approved every change ("I approve all changes"). The researcher also asked
  that the findings be built into the plan, not committed as comments. The card and `PHASE2_PLAN.md` now carry them as
  plan text, and the card ends with a summary of the findings and responses; the comment lines are not kept.
- Design: D2 gains three arms. W1r is the residual scaffold without a model. W4g edits the whole slice from W4's
  start. W6e is W6 with an empty fixed mask. Item 9 is read on W6 against W6e, which differ only in the mask.
- Interpretation: Gate D is a wiring gate, and PROMOTE means readiness for the E runs. The readouts are frozen:
  volumes in 1-mm voxels, seed range, raw or composed image, repeat tolerance, a start rule against the VAE
  round-trip error, and drift and edge-jump rules.
- Code: the fixed mask rows are noised to timestep 0 as in training; localized editing runs with DDIM only; the C4
  entrypoint requires the frozen training allowlist. The C4 record is unchanged.
- Budget: 8 neural arms instead of 6.

## 2026-11-22 - EXP-2026-008 second review (C12 to C16): all verified and built into the plan

- Codex's second review reproduced the D1 tests independently: 65 and 14 passed (audit
  `codex_d1_cpu_20261122_96b752a2`). Its negative probes found two gaps: a DDIM scheduler set to velocity prediction
  was accepted, and NaN inputs spread silently to both streams. Its other findings concerned the readout contract
  (support, empty regions, ratio denominators), the VAE round trip (a reference, not a lower bound) and which arms
  can veto readiness.
- The researcher asked Claude to verify each finding, correct the plan where it is true and erase it where it is
  false, and then implement D2 without asking again. All five held, and none was erased. The card carries them as
  plan text; the comment lines are removed.
- Code: localized editing requires the frozen DDIM configuration and finite inputs; non-finite outputs raise; the
  composition raises on a non-finite value inside E.
- Plan: rules for support, empty regions and denominators; the start rule compares the output with the round trip;
  only the recipe W4 and W7 can veto PROMOTE; enhancing volume outside K is reported.

## 2026-11-22 - EXP-2026-008 D2 implemented; ready for the researcher's GPU run

- Module `rhuh_synthesis/localized_wiring.py`, config `configs/experiments/EXP-2026-008_d2.json` and notebook
  `notebooks/RHUH_GBM_Colab_d2_wiring.ipynb` implement the card as revised after the two reviews. Arms W0 to W7 with
  W1r, W4g and W6e; seeds 11, 22 and 33; the empty-region, full-region and repeat checks; the frozen readouts and the
  decision rule.
- The patient is chosen by the frozen rule. On the laptop the rule gives the case the card names: 7 accepted
  development cases, the median with a 36.6-ml core.
- Nothing has run on the GPU. The CPU tests check the wiring with tiny random models and say nothing about the r2
  model.

## 2026-11-22 - EXP-2026-008 D2 attempt d2_r1 stopped before sampling: device mismatch, fixed

- On the researcher's Colab G4 the run stopped while building the slab inputs. The scaffold's VAE round trip fed CPU
  latents to the CUDA VAE: `sampling.decode_images` cast the dtype but not the device. The CPU tests could not see it.
- Fixed: decoding moves latents to the VAE's device; the D2 sampler takes the VAE's own device for the mask latents. A
  meta-device test now covers this bug class. No output was written; the next attempt is d2_r2.

## 2026-11-22 - EXP-2026-008 D2 run d2_r2: REJECT through the full-region check; cause found and fixed

- The run completed on the researcher's Colab G4 (1197 s, 40 files confirmed by MD5). By the frozen rule it is
  REJECT. The localized sampler with whole-slice regions differed from W2 by 0.0886 at most in the raw image, against
  a tolerance of 1e-4. The other Gate D checks were exact, the repeat included.
- Cause: diffusers' DDIM `add_noise` moves the scheduler's `alphas_cumprod` to the GPU in place, and D1 called it on
  the scheduler all arms shared. W2, run first, stepped with CPU values; every later run stepped with GPU values. Fixed:
  D1 computes the noised latents without changing the scheduler, and every D2 run gets its own scheduler copy.
- Descriptive, not decisions, because Gate D failed:
  - W4 put no enhancing label in the removed core.
  - The fixed mask did not brighten the pieces (item 9 INCONCLUSIVE, the wrong sign in all 3 seeds); the start image
    dominated there.
  - Anchoring kept raw drift outside E near the VAE's own error (1.04 times, against 3.7 times without anchoring).
  - No arm beat the scaffold on the primary MAE.
- Next: rerun as d2_r3.

## 2026-11-23 - EXP-2026-008 D2 run d2_r3: PROMOTE by the frozen rule; item 9 INCONCLUSIVE

- The researcher ran the D2 notebook on Colab G4 (commit 764c93a, 1197 s, 40 files confirmed by MD5). Gate D passed
  exactly, the full-region check included, which confirms the cause found in d2_r2. W4 put no enhancing label in the
  removed core in any seed, and neither W4 nor W7 was flagged.
- PROMOTE means the localized recipe at start 501 (W4, W7) is ready for the training series. It establishes neither
  H1 nor H2: one patient, 3 seeds.
- Findings for the training series' card:
  - The fixed mask does not brighten the scenario's pieces (W6 minus W6e -0.004 to -0.014, within the seed range).
  - The free mask keeps 17 to 40% of the pieces.
  - Anchoring keeps raw drift outside E at 1.04 times the VAE's own error, against 3.7 without anchoring.
  - No arm beats the scaffold on the primary MAE against the real scan (0.121; W4 0.125 to 0.131).

## 2026-11-23 - EXP-2026-008 C4 on LUMIERE implemented; residual status from the expert rating

- The researcher asked for the LUMIERE C4 notebook. `rhuh_synthesis/lumiere_scaffold_check.py` and
  `notebooks/LUMIERE_Colab_c4_scaffold.ipynb` run RHUH's per-pair check and summary on run r2's 25 accepted
  training-role pairs.
- Decided at implementation, before any LUMIERE pair was scored, and written into the card:
  - Whether the real post-op scan holds residual tumor, which only splits the summary, comes from the expert rating
    (CRET none, PRET some). No post-op voxel label is read.
  - Gate C stays frozen on RHUH. On LUMIERE the same rule is reported and decides nothing.
- The C4 summary moved into `scaffold.c4_summary`. From the patient rows saved in `c4_rhuh_v1` it gives the saved
  summary exactly.

## 2026-11-23 - EXP-2026-008 C4 on LUMIERE (c4_lumiere_v1): the scaffold beats a copy outside RHUH, by less

- The researcher ran the C4 notebook on Colab (CPU, commit df304e6, 1,272 s). The record is confirmed by MD5 on Drive.
- On r2's 25 accepted training-role pairs (19 CRET, 6 PRET), the scaffold's mean primary-MAE gain over a copy is 0.0174
  (95% patient bootstrap 0.0100 to 0.0256), lower in 21 of 25. The same rule as Gate C holds; it decides nothing.
- The gain is about two-thirds of RHUH's 0.0271. The difference between the datasets is not established (p about 0.1,
  not planned). All 4 losses are CRET pairs, and their cause is not checked.
- For the training series' card: the scaffold transfers as a start on average, with more failures than on RHUH.

## 2026-11-23 - EXP-2026-008 C4 follow-up: the region split; RHUH's gain comes from the enhancing rim

- The researcher asked to check the 4 LUMIERE pairs where the scaffold loses before the training series' card.
- The scaffold equals the copy outside E, so each patient's score difference splits exactly into the pre-op core's
  ID 1 (K1), its ID 3 (K3) and the band. The reading was fixed in the card before any number was computed.
- RHUH (24 training patients, laptop): the gain comes from K3 (median -0.021 without residual). K1 adds almost
  nothing, because RHUH's necrosis is already as dark as the fill before surgery.
- The LUMIERE notebook is ready (`notebooks/LUMIERE_Colab_c4_regions.ipynb`).

## 2026-11-24 - EXP-2026-008 C4 region split on LUMIERE: the losses sit in post-op cores that are not dark

- Run `c4_lumiere_regions_v1` (Colab CPU, commit 42b23d4): all 25 splits reproduce C4; record confirmed by MD5.
- By the reading fixed before the run, "collapse, filling or misplaced masks" fits the 4 losing CRET pairs. Their
  post-op values are tissue-like or brighter in both K1 and K3, and the loss is shared (K3 0.55, K1 0.27, band 0.24).
- The label-definition lead fits 1 pair of 4. Registration does not fit: the losing pairs are not the worst registered.
- Not planned: LUMIERE's post-op cores are less dark than RHUH's (median post-op K3 0.080 above the fill against
  0.027), which explains most of the smaller gain. Timing is a candidate cause, not checked.
- For the training series' card: LUMIERE's pre-op masks need no harmonization for the scaffold; mixing adds post-op
  cores that are not dark (11 of 25 pairs against 7 of 24).

## 2026-11-24 - EXP-2026-007 (training series E) drafted for approval

- After the C4 checks, the researcher asked for card E. The draft proposes round 1 = E0 (r2), E0s (r2's recipe, seed
  2027, the training-noise floor) and E3m (r2's recipe plus LUMIERE's 25 training-role pairs as image-only rows).
- Two proposed changes to PHASE2_PLAN.md Package E, awaiting the researcher: one change per run against E0 in place of
  the ladder, and mixing first. E1, E2 and E4 move to round 2.
- LUMIERE rows (proposal): mask partner pure noise at timestep 999 with no mask loss (the UNet couples the streams),
  empty prompts, uniform slices. No code until approval.

## 2026-11-24 - EXP-2026-008 C4 follow-up 2: the post-op core across sequences; RHUH done, LUMIERE notebook ready

- The researcher asked for the multi-sequence check first. Each training pair's post-op T1, T1ce, T2 and FLAIR are moved
  into the pre-op frame with the stored matrix; the moved T1ce must reproduce the export (it did, exactly, 24 of 24
  on RHUH and 3 of 3 on the laptop's LUMIERE sample).
- The reading rule was fixed in the card before any number. Testing found a flaw (dark fluid could be called
  enhancing), fixed before any number.
- RHUH (`c4_rhuh_signals_v1`): the one patient where the fill loses has a core that is bright on T1, T2 and FLAIR, not
  enhancing. The six patterns do not separate the winners (5 of 23 called dark): a limitation, recorded.
- A secondary reading (T1ce brightness led by T1 or by enhancement) was added after RHUH and before LUMIERE.

## 2026-11-24 - EXP-2026-008 C4 follow-up 2 on LUMIERE: the fixed rule leaves the losses unexplained

- Run `c4_lumiere_signals_v1` (Colab CPU, commit 69ce7a8): the moved T1ce reproduces the export in 25 of 25 pairs;
  the record and six review pages are confirmed by MD5.
- By the fixed rule, neither blood or enhancement (0 of 4 losing cores) nor collapse or a misplaced mask (1 of 4)
  explains the losses, and the six patterns do not separate the winners (6 of 21 dark), as on RHUH.
- Exploratory, not planned (5 losing pairs across both datasets): every losing core is not dark on T1, 4 of 5 are
  very bright on FLAIR, and none enhances. The fill's difference tracks K3's T1 and FLAIR signal (pooled Spearman
  +0.54 and +0.53), not enhancement (+0.08).
- Proposal awaiting the researcher: a cavity-signal parameter (the core's fill level on T1ce) in the supplied
  scenario, tested first on CPU with the level matched to each pair's real outcome.

## 2026-11-24 - Do pre-op features tell which cores are not dark? No consistent hint (exploratory)

- The researcher asked whether the pre-op image hints at a dark or not-dark core, or whether it depends on the
  surgery, and whether it could go into the text stream.
- Checked on the features already in the C4 records: core volume, necrosis share, pre-op brightness. LUMIERE's larger
  cores are less dark (Spearman +0.40, p 0.05); RHUH shows no relation (+0.12). Nothing relates in both datasets.
- Location, pre-op blood and ADC are not tested. The text stream today carries class names only; the text encoder is
  frozen. A cavity phrase in the prompt is proposed as an arm for the training series, after the CPU test.

## 2026-11-24 - After the literature check: C4 follow-up 3, citation ledger, card E revised, EXP-2026-009 drafted

- The researcher approved doing items 1–3 in order ("được cứ làm tuần từ 1-3").
- C4 follow-up 3 (EXP-2026-008), design and reading fixed in the card before any number:
  - a shell from 2 mm inside to 3 mm outside the pre-op core;
  - "enhancing" and "T1-bright" calls by the fixed rule, as an excess over far tissue;
  - primary comparison: LUMIERE complete resections against RHUH patients without residual tumour, with a patient
    bootstrap.
- RHUH run `c4_rhuh_wall_v1`:
  - wall enhancement above background is clear in 1 of 17 patients without residual tumour (median excess -0.004);
  - the patient where the fill loses has an enhancing shell outside its residual label (+0.200).
  - The LUMIERE notebook is ready.
- `docs/CITATION_LEDGER.md`: verified sources for early post-op findings, with corrections to the deep-research
  report, which is committed with it.
- EXP-2026-007 revised: the timing threat, the literature inputs, and decision 7. EXP-2026-009 (T1 with T1ce)
  drafted. No code for either.

## 2026-11-24 - EXP-2026-008 C4 follow-up 3 on LUMIERE: more wall enhancement is not shown; T1-bright walls are more common

- Run `c4_lumiere_wall_v1` (Colab CPU, commit bd162a7): 25 of 25 pairs scored; record and four review pages
  confirmed by MD5.
- Primary, by the fixed rule: the difference in the median "enhancing" excess (LUMIERE complete resections minus
  RHUH patients without residual tumour) is -0.009, interval -0.027 to +0.020. More wall enhancement in LUMIERE is
  not shown. Voxel-level wall enhancement is rare in both datasets (1 of 19 and 1 of 17 above +0.05).
- Secondary: the "T1-bright" excess difference is +0.021, interval -0.018 to +0.194, which includes 0. Not planned: a
  T1-bright shell above +0.05 in 8 of 19 against 2 of 17 (Fisher p 0.065). All 4 LUMIERE losses have a T1-bright
  shell and no enhancement.
- Lead for the training series: model a T1-bright (blood-like) cavity before a benign rim. EXP-2026-007 updated;
  EXP-2026-009 is supported.

## 2026-11-24 - EXP-2026-008 C4 follow-up 4 (the cavity level): RHUH done, LUMIERE notebook ready

- The researcher approved the CPU test of the cavity class ("được, làm phép thử CPU kiểu khoang trước đi"). The
  design and reading were fixed in the card before any number.
- Five fills of the pre-op core: copy; dark (the scaffold); oracle (the pair's own real level); class (the typical
  level of the other pairs of the same class, dark or not dark on T1); pooled (no class).
- RHUH (`c4_rhuh_level_v1`):
  - The class is not shown to help: class minus dark +0.0003, interval -0.0008 to +0.0018.
  - The oracle helps on average (-0.0052, interval -0.0096 to -0.0021) and fixes the one RHUH loss. The class
    level does not fix it.
  - The 3 not-dark RHUH cores have very different T1ce levels, so a class-typical level misses each one.

## 2026-11-25 - EXP-2026-008 C4 follow-up 4 on LUMIERE: the right level fixes every loss; the class level is not shown to help

- Run `c4_lumiere_level_v1` (Colab CPU, commit 315eaf8): 25 of 25 pairs scored; record confirmed by MD5. The copy
  and dark scores equal the region record's, and each pair's loss and K3 z(T1) equal follow-up 2's table.
- Q1, over both datasets: at each pair's own real level (the oracle), the flat fill beats the copy in 5 of the 5
  losses and in every pair (24 of 24 and 25 of 25). A flat level is enough for these losses, as far as the primary
  MAE can tell; the MAE cannot show whether texture matters.
- Q2, class minus dark: LUMIERE -0.0029, interval -0.0066 to +0.0004; RHUH +0.0003. Not shown in either dataset
  (INCONCLUSIVE).
- Q3, class minus pooled: the interval includes 0 in both datasets.
- Description: on LUMIERE the class level helps the 7 not-dark pairs (-0.0159 against dark) and turns all 4 losses
  into gains; on RHUH it does not fix the one loss. The classes' levels overlap in both datasets.
- Proposal for EXP-2026-007 (decision 7 updated): the cavity content as a level in the scenario, drawn from the
  training-role pairs' own levels, not as a class. Whether the sampler carries the level is not tested.

## 2026-11-25 - Decisions: card E approved with a Codex review first; EXP-2026-009 decisions 1 and 2 approved

- The researcher answered a numbered list of 17 open decisions: "duyệt từ 1-10, 11 tôi còn phân vẫn T1 và T1ce,
  hoặc là làm thành 2.5D luôn các đề xuất còn lại hoãn chờ kết quả sau".
- Approved:
  - EXP-2026-007 (card E), decisions 1–7: one change per run against E0; round 1 = E0, E0s and E3m; E0s as the
    noise floor; LUMIERE rows as image-only rows; E-eval frozen; E1, E2 and E4 in round 2; the literature-derived
    elements after their CPU checks.
  - A Codex review of card E before any code.
  - EXP-2026-009, decisions 1 and 2: T1 with T1ce after E round 1, starting with the VAE round trip; option A first.
- Open: EXP-2026-009 decision 3 (thick-slice T1 as the target). The researcher raised making the model 2.5D.
- Postponed until later results: the GPU check that the sampler carries a fill level; a text-control arm in E-eval;
  Stage 5 part 2; a cavity class in the mask; bundling E1's two edits; Package B.

## 2026-11-25 - Codex's review of card E (E00 to E17) verified and built in; decisions 8 and 9 added

- Codex reviewed EXP-2026-007 at the researcher's request, before any code. 18 findings, marked
  `#commentfromcodex:` in the main-tree copy; the annotated copy is kept privately.
- Claude checked each finding against the code and records. Each holds where it can be checked: `training_loss`
  draws and noises every row; the joint attention takes the image half's queries from the mask half; the training
  cache's prompts are target-derived; `build_feature_cache` has no role or hash check; `image_scores` drops
  non-finite predictions; EXP-2026-001's promotion rule needs a lower CI above 0.01. Codex's numbers were recomputed.
- Built into the card: a narrower claim, the starting weights and checkpoint rule, the mask-row and loss contract,
  cache checks on load, scenario-only generation with an invariance test, the scoring and interval contract, the
  W7 share, the memorization alert, the seed comparator, the timing stratum.
- Added for the researcher: decision 8 (value over the scaffold needs a lower bound above 0.01) and decision 9 (a
  smoke and E0's E-eval before the two trainings).

## 2026-11-25 - EXP-2026-007 decisions 8 and 9 approved; implementation of round 1 starts

- The researcher: "duyệt 8 và 9, chỉ số lát kề thì hoãn".
- Decision 8: value over the scaffold needs a pooled gain whose 95% lower bound exceeds 0.01.
- Decision 9: a mixed-batch smoke and E0's E-eval run in a first Colab session, before the two trainings.
- Postponed: the readout of differences between adjacent generated slices (for EXP-2026-009's 2.5D question).

## 2026-11-25 - EXP-2026-007 round 1 implemented (CPU tests); first Colab session ready

- Code: the noise-partner loss contract in `model.training_loss`, image-only caches and per-cohort statistics in
  `training`, `working_grid.to_image_only_grid`, `e_series` (membership, lineage, guards) and `e_eval` (E-eval and
  the frozen decision rules), `configs/experiments/EXP-2026-007.json`.
- Notebooks: `RHUH_GBM_Colab_e_series_eval.ipynb` (first session: `MODEL = "E0"`, `SMOKE_FIRST = True`) and
  `RHUH_GBM_Colab_e_series_train.ipynb` (E0s, E3m).
- Tests (local only): 28 new, all passed; 196 passed with the related suites; 15 of 15 planted defects caught.
  Static checks and CPU dry runs of the notebooks' own code passed. Not run on Colab yet.
- Card detail added: E3m's logged total loss is about 0.745 times r2's for the same row errors, so only per-cohort
  row losses are compared. The step-0 check is the author checkpoint's SHA-256 against r2's record, plus a recorded
  state hash shared by E0s and E3m (r2 recorded none).

## 2026-11-25 - EXP-2026-007 E0s trained (before the first session: a deviation from decision 9)

- Run `E0s_r1` (Colab G4, commit e3ac7ee): 1,000 steps, finite losses, 4 files confirmed by MD5. Same author
  checkpoint as r2, 24 RHUH members, 3,720 slices, 20,000 draws; training loss close to r2's (last 50 steps 0.0275
  against 0.0265), 2,259 s, peak 64.9 GiB.
- The researcher ran it before the smoke and E0's E-eval. E0s uses only the reference path, so the run is kept;
  the smoke still precedes E3m's training.
- Also: the E-eval notebook now says which of MODEL, TRAIN_TAG and SMOKE_FIRST to change when they disagree
  (ab57dbb), after the researcher hit that check.

## 2026-11-27 - EXP-2026-007 round 1 complete: E3m INCONCLUSIVE; no model beats the scaffold

- Runs on the Colab G4: the first session (smoke and E0's E-eval, `eval_E0_r1`), training `E3m_r1`, and the E-evals
  `eval_E0s_r1` and `eval_E3m_r1` (commit 6ffbe27). All records confirmed by MD5; the E-eval metrics recompute
  identically from the saved stacks.
- E3m's training contract held: step-0 state equal to E0s's, 25 LUMIERE members, empty prompts and the noise
  partner on 100% of LUMIERE draws.
- Decision (frozen rules, rechecked by Claude): INCONCLUSIVE. The pooled delta, −0.00084 (interval −0.00152 to
  −0.00007), is smaller than the pooled seed comparator, 0.00101; every other PROMOTE condition holds. E3m is not
  kept; round 2, if run, goes against E0.
- Decision 8: no model adds value over the scaffold. Pooled gains: −0.0017, −0.0015 and −0.0008 for E0, E0s
  and E3m; each is worse than the scaffold on 6 of 7 patients. The scaffold beats the copy by 0.0251 on 7 of 7.
- Secondary readouts, E3m against E0s:
  - held-out image loss lower (RHUH −2.7%, LUMIERE −9.5%), oracle mask loss higher (+13%);
  - W7 kept share 0.359 against E0's 0.114 (comparator 0.112), not interpreted yet;
  - 4 more memorization alerts, against LUMIERE training slices, in E3m's own bank.
- Defects found on Colab and fixed during the session:
  - d6448f8: the package import overwrote `MODEL`;
  - a719273: LUMIERE's folder sits behind a shortcut;
  - 6ffbe27: the empty-prompt check compared bit for bit.
- Two failed E3m starts came from a stale laptop copy of the training notebook. The copy now matches the fork.
- Not verified: the smoke's result, which is stored in E0's record.

## 2026-11-27 - Exploratory: Dice of rule-based post-op labels against real RHUH labels

- Asked by the researcher. Read-only, on the CPU, over 27 accepted RHUH patients (24 training, 3 validation); the test
  set was not touched. Code in commit 78080e2; per-patient rows stay private.
- Edema kept from the pre-op label: Dice median 0.45 (IQR 0.27 to 0.52) against the post-op edema label. The pre-op
  edema is larger by a median of 26 ml.
- Enhancing tumor:
  - the no-residual rule is right on the 19 patients without residual (0 ml false positive) and misses the residual
    of the other 8 (median 0.54 ml);
  - the pre-op enhancing label used as a copy overlaps the residual with Dice median 0.02, and adds a median 14 ml
    of false positive where there is no residual.
- Where the real residual lies (8 patients): a median 78% inside the pre-op core, where the residual rule places
  its pieces; a median 22% within 5 mm outside the core (almost all of it in one patient); nearly none farther.
- Descriptive and post hoc; it changes no frozen rule.

## 2026-11-27 - Exploratory: where the scaffold's primary-region error lies

- Same 27 accepted RHUH patients, raw per-voxel error (not the frozen scorer); script and per-patient rows private
  in `data/RHUH-GBM/synthesis/analysis_mask_scaffold_2026-11-27/`.
- Scaffold primary-region MAE median 0.138. The same difference far from the tumor (stable region, beyond 30 mm),
  where surgery changes nothing, is 0.095: about two thirds of the primary error is the floor between two scans.
- Shares of the primary region and of its error: margin within 10 mm outside the labels 61% and 61%, pre-op edema
  zone 22% and 18%, core 11% and 13%, ramp 6% and 7%. Edema-zone MAE is 1.23 times the floor (margin 1.18).
- So a perfect edema rendering could lower the primary MAE by roughly 0.005 at most. Descriptive and post hoc.

## 2026-11-27 - EXP-2026-007 records read: smoke passed; W4 draws no label; W7 and loss details

- The researcher ran the readout cell (commit 93d0483). Aggregates are in card E; values stay private.
- The smoke passed (finite losses and gradients, partner rows at t = 999, weights unchanged), so decision 9's order
  held for E3m.
- W4: for E0, E0s and E3m, on all 3 RHUH patients and all seeds, the generated label is empty. The mask stream keeps
  its empty start and draws no edema, so the no-enhancing guardrail cannot fail in W4.
- W7, mean of 3: E3m keeps 0.36 of the pieces (E0 0.11, E0s 0.10), at the same precision (0.82), with Dice 0.50
  against 0.19. A weaker mask prior could explain it (mask loss +11%), so it is not attributed.
- E3m's held-out image loss against E0: -3.0% on RHUH and -8.8% on LUMIERE, while E0s stays within 1.2%.
- On the 7 held-out patients, the stable-region floor (median 0.059) is about half of the scaffold's primary MAE (0.114).
- Memorization alerts recur at the same edge slices across models and seeds, and on the copy too.

## 2026-11-27 - EXP-2026-009 step 1: packing T1 with T1ce in the VAE fails (frozen rule)

- Run by the researcher on the Colab GPU (commit baef64b), 24 RHUH training patients, W4 slabs.
- T1 survives packing (median MAE ratio 1.05). T1ce does not: the median ratio is 1.80, and 22 of 24 patients are
  above 1.5. Decision: FAIL.
- So option A is not taken; per decision 2, B (a separate T1 stream) or C (two stages) is next.
- Post hoc probe on 6 slices: the failure is not a channel-luminance effect, and no channel order rescues T1ce.

## 2026-11-27 - EXP-2026-009 step 2: tissue-class map v1 on 24 RHUH training patients

- Run on the laptop CPU (code 7646176). The region is the pre-op core + 5 mm, and the classes come from the frozen
  C4 rule applied voxel by voxel.
- The automatic gate passes: median recall of expert ID 3 is 0.72 (gate 0.5), and median conflict is 0.006
  (gate 0.2).
- But the blood-like class is not specific: its share in the region is below its share in far normal tissue (median
  excess -0.066). Likely reading: normal white matter reaches z(T1) >= 1.
- The enhancing code sits at its far-tissue background (median excess 0.000).
- Pending: the researcher's review of the private pages for the 16 patients with at least 0.5 ml of the blood-like
  class. That review decides between GO and ITERATE.

## 2026-11-27 - EXP-2026-009 step 2 v2: blood-like class stopped by the frozen rule

- v2 keeps the expert labels and adds blood-like and fluid-like classes on unlabelled voxels only.
- On 24 RHUH training patients the conflict passes (0.000), but the median blood excess fails (-0.005). So the
  blood-like class is STOPPED as a training target. Only 5 of 24 patients hold 0.5 ml of it or more.
- The fluid-like class (median 13.5 ml, 56% inside the pre-op core) waits for the researcher's page review.
- Validation (3 patients, reported only): conflict 0; blood-like 0, 1.3 and 0.35 ml.

## 2026-11-28 - EXP-2026-010 approved and implemented: a soft cavity class in the mask stream

- The researcher approved decisions 1-8 ("duyệt"). The soft target proposal was the researcher's: the fluid rule has
  no expert check, so the target carries its confidence. p = 0.8 x step(T1 dark) x step(T2 bright), inside the
  pre-op core + 2 mm, never on expert labels; it is written in the unused ID-1 channel.
- Commit 070e78e:
  - code: codec, training cache option, `cavity_targets`, `cavity_test`, and config EXP-2026-010.json;
  - two notebooks: K1 training with the VAE gate before training; the primary test against E0.
- Tests: 131 passed locally. Static checks and CPU dry runs of both notebooks passed; the gate correctly stopped
  a random VAE.
- Proposed change to decision 6: K1's E-eval runs only if the primary test is not REJECT.

## 2026-11-28 - Exploratory: storage precision does not change the readouts

- Asked by the researcher, after seeing large fp32 <-> fp16 errors elsewhere. Run on the laptop CPU over 27 RHUH
  training and validation exports; script and values are private in
  `data/RHUH-GBM/synthesis/analysis_precision_2026-11-28/`.
- Generation runs in fp32 and training in bf16 mixed precision. Storage is quantized in two places: the saved
  stacks are uint16 fractions, and the memorization bank is fp16.
- Scores (copy, scaffold and textured scaffold, stored in the frame):
  - uint16 changes primary MAE by at most 1.3e-6, SSIM by 1.7e-6 and the core median by 7.5e-6;
  - fp16 storage, which we do not use, would change the core median by up to 2.2e-4.
  - The smallest effect interpreted so far is 8e-4.
- Memorization: the fp16 bank changes the maximum correlation by at most 1.6e-4 (r up to 0.979). Over 179 queries,
  no best match and no alert at 0.95 changed.
- No change is needed.

## 2026-11-29 - EXP-2026-010: K1 trained (gate passed); the image follows a labelled cavity

- K1 training (A100 80 GB, 19a9134): the VAE gate passed (MAE 0.028, r 0.990). The step-0 state equals E0s's, and
  all losses are finite.
- Primary test (G4; 85d5d45 plus the patched `cavity_test.py`, which releases the attention maps; peak 24 GiB):
  - the cavity label darkens a non-dark core by 0.151 in K1, against 0.031 in E0. The interval of the difference is
    0.089 to 0.145, K1 is higher in 7 of 7 patients, and its seed spread is 0.009;
  - the response is as strong on the 4 LUMIERE patients that K1 never saw;
  - with an empty mask, K1 and E0 behave alike.
- Decision: PROMOTE_PENDING_GUARDRAILS. K1's E-eval (guardrails, free-mask readout) is next. Not shown yet: the
  right fluid level, and specificity to the cavity class.
- The patched `cavity_test.py` that ran is not on the fork yet.

## 2026-11-29 - Codex's review of EXP-2026-010 (K00-K12) verified and built in; level readout on RHUH

- Codex reviewed the card on 2026-11-28, before the GPU runs.
- Claude's `cp` of the worktree card on 2026-11-29 erased the annotated main-tree copy. The 13 comments were
  recovered verbatim from Codex's session log and are kept privately with the reviewed card.
- The researcher approved items 1 and 2 ("duyệt 1,2").
- All 13 findings hold. They are built into the card as plain text, with a reviewer section; no marker is committed.
  Corrections to Claude's text:
  - the target is a smooth score over the whole eligible region, not v2's fluid voxels (K02);
  - a soft score is not a loss weight (K09);
  - the dry run's gate override is now stated (K12).
- Level readout (K01), on the 3 RHUH validation patients, laptop CPU, in each patient's (brain - mu) units with the
  start at 0.5:
  - arm A: K1 mean 0.19, E0 0.84; the real slab-core level is -0.03;
  - mean distance to the real level: K1 0.24, E0 0.87, dark fill 0.16;
  - K1 moves the core toward the real level without over-darkening.
- Pending, for the researcher: the code needed for K1's E-eval (K05, K06), saved A/B images (K11), lineage hashes
  (K03), gate strata (K08), and the optional within-range arm (K10) and seed replicate (K04).

## 2026-11-29 - EXP-2026-010: code for K1's E-eval (item 3, mandatory part)

- The researcher approved item 3 and asked for the mandatory part first ("duyệt mục 3, làm phần bắt buộc trước").
- The `cavity_test.py` that ran the primary test is committed as 9851ba3. Its SHA-256 starts 3fc624f1, the uploaded
  file's.
- 1926f43:
  - E-eval can save and read W4's decoded ID-1 channel; it is off by default, and W4 scores are unchanged with it on;
  - record-pairing checks, and the seed checks in the primary decision (Codex K05, K06);
  - K1's guardrails and the final decision;
  - `notebooks/RHUH_GBM_Colab_k1_eval.ipynb`, built from the E-series eval notebook.
- 71 local tests passed, along with the static notebook check. A CPU dry run with tiny models ran cells 5 to 8; the
  guardrail correctly rejected the random model, which drew enhancing label in the core.
- Not run on Colab yet. The optional items (K03, K08, K10, K11, K04) wait.

## 2026-11-30 - EXP-2026-010 final decision PROMOTE; NEXT_PHASE_PLAN.md v3 approved

- K1's E-eval ran on 2026-11-29 (Colab G4, 3,650 s, peak 52.2 GiB, commit e7cc851). The primary test's code hash
  matched, the records paired, and the primary decision recomputed identically.
- Decision by the frozen rule: PROMOTE.
  - Primary: PROMOTE_PENDING_GUARDRAILS.
  - Guardrails PASS: K1 is not worse than E0 beyond the E0s comparator (pooled +0.0002, interval −0.0018 to +0.0019),
    draws 0 ml of enhancing label in the core, and W7 holds (0.155 against 0.114, comparator 0.112).
- What the decision does not show:
  - K1 does not beat the scaffold: gain −0.0019 (interval −0.0062 to +0.0031), worse in 6 of 7 patients.
  - The four models' primary MAEs span 0.0011.
  - W4's mask stream never draws the cavity: the decoded share is 0 in 20 of 21 runs and 0.0001 in one. So the E-eval
    does not exercise the cavity class.
  - Memorization alerts: 6 of 906 generated slices (E0 2), not yet located.
- Claude's reading: paired MAE against one real outcome cannot credit a model over a flat fill (Blau and Michaeli,
  CVPR 2018; added to the citation ledger). More variants judged on W4 MAE are not worth GPU time.
- The researcher approved `NEXT_PHASE_PLAN.md` v3 on 2026-11-30 ("Kế hoạch duyệt rồi đó, sẵn sàng cho hiện thực đi").
  It builds in Codex's N01 to N13 and Claude's second review. D1 to D4 are approved; D5, a real-only RQ3 baseline
  in parallel, is open.
  - Session 0 measures K1's response to residual pieces (arms R and N) and saves A/B images at the training-range
    cavity value 0.8 with the start f = 0.5. About 1 G4 hour.
  - E4 (labelled pre-op rows) is trained only if session 0 shows that K1 fails.
  - Step 1B is a CPU 2 × 2 diagnostic of registration (rigid or affine) and normalization (p1–p99 or split-half `S_p`)
    on the training patients.

## 2026-11-30 - EXP-2026-011 session 0 frozen and implemented

- Card EXP-2026-011 was written within plan v3. Session 0 is frozen:
  - arms A08, B, R and N on K1;
  - the VAE check, and the replay of `test_r1`'s arm B;
  - the R/N rule, with δ calibrated on training patients;
  - Gate 1 and the false-bright check.
- Part 1 (E4) is designed. It is frozen only if session 0 does not PASS.
- Engineering choices by Claude, which the researcher can change before the run: Dice 0.8, 5%, 0.1, replay 0.005,
  δ = 0.5 × the median real contrast, z ≥ 2, margin 0.05.
- Calibration on the 24 training patients (laptop CPU):
  - δ 0.872 (median real contrast 1.744 over 7; all 7 above δ);
  - bright reference median −0.004 over 17.
- Code: `rhuh_synthesis/residual_test.py`, `scripts/residual_calibration.py`, and the notebook
  `notebooks/RHUH_GBM_Colab_s0_residual.ipynb`.
- Checks: 17 local tests, 16 of 16 mutations caught, dry runs on both paths. Not run on Colab.

## 2026-11-30 - Lost runs: a read-only Drive inventory

- The researcher reported that some runs were lost before they were backed up, and asked which are missing and which
  must be rerun.
- Laptop backups (checked 2026-11-30):
  - present: the processed RHUH release (720 NIfTI), the split, the policy, the manifest, export_v1 (train, train_r2,
    val), r2's record and weights (E0), the stage 4 and text-control records, and the C4 RHUH records;
  - also present: the notebooks with outputs of most runs, including K1's test with every per-seed arm value;
  - absent: K1_r1's weights and record, test_r1's record, the E0s and E3m weights, the E-eval records, LUMIERE r2's
    exports and the LUMIERE C4 records.
- `rhuh_synthesis/drive_inventory.py` and its notebook check each expected folder:
  - whether it exists, and same-named duplicates on its path;
  - file counts, and how many files the account owns;
  - the write-once records against their `.sha256` files and the digests in the cards;
  - optionally, the weights against their records' SHA-256;
  - the export counts against the frozen split, without names.
  - Nothing on Drive is written.
- Local checks: 9 tests, 9 of 9 mutations caught, and a dry run of the notebook's run cell on a fake Drive.
- The static check flags that the notebook installs `DATA` only. That follows `colab_packages`' own rule for CPU
  notebooks; the code it runs imports nothing from `MODEL`.

## 2026-11-30 - Inventory read; in-place twin backup to the main account

- The inventory ran on commit 13742be. Every input of session 0 is present and verified (K1_r1's weights, test_r1,
  LUMIERE r2, the RHUH release); the E-evals, E0s and the history runs are present too.
- Lost: `stage5_runs/r2` (E0). The laptop copy's weights match the record's SHA-256, and its record matches its
  sidecar.
- False alarm: split, policy and the manifest were written on Windows (CRLF), while their sidecars hold the hash of
  the LF text. The laptop copies behave the same way. The exports were therefore not counted.
- Every file of the Colab runs in `RHUH-GBM/synthesis` is owned by an account other than the one that ran the
  inventory and owns the base data.
- The researcher asked for a backup to the main account, like the twin backup of their other project.
  `rhuh_synthesis/drive_twin_backup.py` adapts it:
  - roots are found by path and must be owned by the running account; no account name or ID is in the code;
  - files are copied server side with an MD5 check, keeping the original time;
  - twin folders carry a description marker, and only marked twins are dated one second before the original;
  - nothing is moved or changed, and patient IDs are masked in printed paths;
  - there is a plan pass, a space check and a recheck.
- Local checks: 7 tests, including a simulated loss of the other account after which `DriveRun` reads the twins; 9 of
  9 mutations caught; a dry run of the notebook.

## 2026-12-01 - Session 0 r1 BLOCKED; the residual scenario will scale with the core

- Measured: session 0 r1 is BLOCKED by V1's VAE check (R's ID-1 MAE 0.279 > 0.1).
  - On the CPU (V1–V3, the RHUH exports), the 12-slice slab holds 82%, 44% and 37% of the pre-op core.
  - The pieces take 47%, 12% and 6% of the slab core.
  - The share of the carved cavity lying within 1.5 mm of an in-plane edge is 70%, 28% and 19%.
  - The fixed 0.8-ml scenario ignored the core's size.
- Decision (researcher, 2026-12-01): option (b).
  - The residual volume becomes a share k of the patient's whole pre-op core.
  - k is tested on a grid frozen before the run, not fixed ("k không nên set cứng mà cần thử qua nhiều lần chạy").
  - Option (a), excluding V1 and reading r1 on six patients, was not chosen. r1's primary readout stays unread.
- The researcher raised the z consistency of slice-wise generation. They proposed a point-wise convolution over the
  pre-op neighbour slices, which might also carry brain shift. Claude's review, reasoning only:
  - The UNet already receives the pre-op slice and its class fractions on the latent grid; only the neighbours are
    missing.
  - Neighbour context can correct systematic errors at the tumour's poles. It cannot correct flicker between slices
    that are sampled with independent noise.
  - A 1×1 convolution cannot represent displacement. Brain shift belongs to the backlog's masked-deformable item,
    after step 1B.
  - Order agreed: measure in step 1A first. If 1A shows flicker, try correlated noise first; if it shows errors at
    the poles, add neighbour channels.
- Step 1 result:
  - The real residual share of the pre-op core over 7 of 24 training patients is 0.17% to 8.0% (median 2.8%), 0.19 to
    1.82 ml, in 1 to 5 components.
  - Private record: `EXP-2026-011/calibration/residual_size_v1.json`, SHA-256 d93d1f0c93ac.

## 2026-12-01 - EXP-2026-012 frozen: slice consistency, revised before the run

- Card EXP-2026-012 (plan step 1A, step 2 of the redesign) is frozen with threshold T = 1.25. It maps each result to
  step 4 before the run:
  - any FLICKER: correlated noise first;
  - POLES: pre-op neighbour channels, on a card of their own;
  - NONE and NOT everywhere: no fix;
  - otherwise the researcher decides with the figures.
- Revisions before the run, from the design check and the laptop dry run, with no generated image read:
  - References after the working grid's round trip were added. On 3 real scans the round trip alone raised the
    z/in-plane ratio by up to about 25%, near T.
  - The mask readout changed from the share of voxels isolated along z to the label-change rate. On real labels the
    in-plane isolated share was near 0, so the old ratio was NA or erratic.
  - Masks are read on the generated slices only.
  - LUMIERE's automated post-op label is read only as a reference, never as a target.
  - Session 0's figures show A08 and B. A figure of R or N would show the pieces, that is, the primary readout.
- Session 0's record stays unopened: the notebook can read only `stacks/*.npz` from the source runs.

## 2026-12-01 - Session 0 r2 drafted: residual share grid 1%, 3%, 8%, primary 3%

- Following decision (b), the residual scenario is sized as a share k of the whole pre-op core, on a grid from the
  real training range (0.17%–8.0%, median 2.8%).
- Primary k = 3%; 1% and 8% read the dose response and decide nothing.
- Changed from r1: a patient that cannot carry a share (fewer than 50 in-slab piece voxels, or a failed VAE check at
  that k) is NA for that share instead of blocking the session. V1 is expected NA at 1% and 3%.
- Claude's engineering choices, open to the researcher's change before the run: the grid, the primary share, 2 pieces
  and the minimum of 5 patients per reading.
- r1's primary readout stays unread until part B's readings are written.

## 2026-12-01 - Step 1A read FLICKER: step 4 is correlated noise; session 0 r2 approved

- EXP-2026-012 r1, by the frozen map:
  - images FLICKER in both sources, 6.2 and 8.1 times the real slice-to-slice ratio;
  - poles NOT.
  - So step 4 tries correlated noise across slices first, sampling only, on K1, with its own card. Pre-op neighbour
    channels are not indicated.
- The mask readout was NA because W4's masks are empty; that was knowable before the run.
- The step-4 card will read z and in-plane roughness separately. It will state that correlated noise targets the
  stripes, not the grey fill within a slice.
- The researcher approved session 0 r2 as written, both points: the grid with its rules, and the pieces seeded in the
  slab. r2 is frozen.

## 2026-12-01 - Session 0 r2 ready to run; correlated-noise card drafted

- Session 0 r2 is implemented as approved, in a new module, so r1's hashed code is untouched.
- Part B opens r1's record only after writing its own readings, as the card requires.
- Step 4 is drafted as EXP-2026-013:
  - the primary readout is the z part of the roughness excess, not the whole ratio, because the ratio also carries
    in-plane blur;
  - ρ = 0 is the saved K1 E-eval, not resampled.
- Both await their next action: the researcher's run of part A, and approval of EXP-2026-013.

## 2026-12-02 - Part B's later readings use r1's calibration rule

- The researcher approved the fix. `later_readings` had demanded an equal values hash, which is stricter than r1's
  rule and could never pass on r1's Colab-recomputed calibration.
- It now applies r1's own check (match within 1e-4) and records whether the hashes are equal.
- The sampled outputs are unaffected; only the later cell and the confirm cell are rerun.

## 2026-12-02 - Session 0's primary reading: FAIL, the residual baseline failure is measured

- At a realistic residual size (3% of the core), labelling the pieces as enhancing tumour moves the image there by
  0.081 (CI 0.020 to 0.139), far below the frozen δ = 0.872.
- By the card's frozen decision, part 1 (E4: pre-op enhancing rows added to training) is the next step. Its recipe
  still has to be frozen and approved before any training.

## 2026-12-02 - Session 0 closed as FAIL at all three residual sizes

- K1's residual response is far below δ at 1%, 3% and 8% of the core, and does not grow from 3% to 8%. The residual
  failure is the model's, not a matter of piece size.
- So part 1 (E4) is the card's next step. It still has to be frozen and approved before any training.
- The descriptive readings favour keeping K1's cavity rendering as the reference for part 1's retention check:
  - Gate 1 and the false-bright check pass;
  - the cavity response at 0.8 is 0.83–1.06 of that at 1.0.

## 2026-12-02 - E4 approved with corrections; the session-2 rule reads two quantities

- The researcher approved part 1 with exactly 20% E4 pairs (4 of 20 per update), equal loss weights and an 80% cavity
  retention floor.
- Session 2 separates two questions. Does K1+E4 render ID 3 at a realistic contrast (`a` against δ)? Does it beat K1
  (`d` > 0)? Only both together, with the contrast and locality checks, open session 3. A gain below δ stops E4; E1
  is a separate decision.
- The plan's retention fallback was found unbuildable as written. It is recorded as not designed, rather than kept as
  a promise.
- W1r stays a prespecified RQ3 comparator whatever E4 shows.

## 2026-12-02 - Part 1 (E4) frozen: paired retention interval, same-GPU K1 comparator

- The researcher approved both remaining choices as recommended. Retention is read as a noninferiority question with a
  paired interval. K1's comparator arms are replayed on the same GPU in the same session, so `d` and retention never
  compare models across devices.
- Clarified at the freeze: when `a` clears δ but the gain over K1 is unproven, the reading is INCONCLUSIVE.
- E4 is added without changing K1's training code: a sampler serves the fifth microbatch from E4 rows, and the
  post-op cache must hash to K1's lineage before training starts.

## 2026-12-03 - EXP-2026-013 A+B approved with seven decisions; implemented, not run

- The researcher approved the A+B plan as written and settled its seven open choices.
  - Each B is judged against the P controls of its own lambda.
  - W4 keeps its E-eval slices without a halo.
  - At most two UNet finalists, frozen before the safety sessions.
  - Solver caps: B 1000, P 20000.
  - IN_LOOP_NOT_JUSTIFIED removes B from AB and from the finalists, while its P controls still get full safety.
  - The provisional winner is ranked by reading, then G, then the tie rule.
- Implementation choices the card left open, recorded in its section 16 for review:
  - one GPU type per run, enforced by a lock file;
  - W4 and the cavity VAE check are reported only;
  - a technical failure in Z0 stops the gate for review;
  - P's runtime includes the VAE decode;
  - promotion needs Z_ACCEPTABLE_DEV and, for a B-containing sampler, a settled B-vs-P comparison.
- No GPU run yet; nothing here is a measured result.

## 2026-12-03 - EXP-2026-014 approved (three rounds of answers, 21 defaults with 7 corrections); implemented, not run

- The mask stream is free over U = crop coverage × generated slices, in both arms.
- The 5% clip rule applies to scale(K, q) before dilation; what the dilation loses is reported only.
- Spillover uses a fixed pre-op ROI: inside F, outside R_union, at least 5 mm from R_union, weight > 0. It reports the
  raw S1 − S0 MAE with its p95 and voxel count. Below 500 voxels it is NA; above 0.05 f it gives a warning.
- Reference set: minimal.
- Review deliverable: NIfTI + CSV + viewer, with `include_rhuh` off by default.
- S0 and S1 are the guards.
- No test→dev helper: D0 reports N, and below 6 the run is INCONCLUSIVE.
- Checkpoints: a full-resume checkpoint at 250 and weights at 500 per arm. Each is verified (local SHA-256,
  readability, server MD5) before its manifest is written.
- Corrections to the defaults:
  - aliases only for the same field;
  - a rise in the component count is a warning only;
  - the representation gate keeps the per-patient Dice and retention, and its MAE counts decoded cavity outside the
    target;
  - the two-case overfit diagnostic stays and is reset before D3; ORACLE_ENVELOPE is dropped;
  - guard CIs give PASS, FAIL or INCONCLUSIVE;
  - the wrong SDF is shifted 10 mm along world x, with a numerical floor on the response;
  - crop errors are fixed before any GPU work.
- Implementation readings of the card are listed in its section 16.4, among them:
  - the D2 fallback recipe goes to both arms;
  - open gates are fixed once;
  - the D4c gate has two modes;
  - an SDF response means at least one case, stream and t responds;
  - only the seed-2026 models get a reader review.
- Nothing measured yet.

## 2026-12-03 ? Researcher approved A1 coding

- The researcher requested implementation by Codex after reviewing the six decisions. The executable A1 keeps the 5 mm preoperative envelope, full target denominators and explicit outside-support warnings. This records the protocol amendment separately from r1.
- Code is on a dedicated branch/worktree. The Colab entry point is notebooks/RHUH_GBM_Colab_scaffold_preop.ipynb with a fresh run namespace and resolved Git/config lock. Model sampling and NIfTI export have separate completion records, enabling export retries without sampling again.
- Clinical-review rights and the original held-out patient roles are retained. The implementation does not establish image quality or independent early-postoperative clinical validity.
- Researcher requested manual Colab hardware assignment. A1 notebook now leaves accelerator type unspecified in its metadata.

## 2026-12-04 - Frozen C_ref representation diagnostic completed

- The approved diagnostic uses the original 24 training roles and frozen p/C_ref. Code and aggregate evidence are kept apart from ignored patient arrays, NIfTI, weights and private run records.
- Added binary-after-crop and identity controls. Batch-one T16 calibration is archived as r1. The full r2 uses batch two, exact-input caching, float32 posterior means, TF32 disabled and VAE tiling disabled.
- Hardening before crop improves cavity geometry fidelity while retaining T08/T12 failures and frequent own-input channel MAE failures. All readouts remain reported. Their differing targets/support constrain MAE interpretation.
- Agreement with rule-derived C_ref is measured. Its anatomical completeness remains unverified. The existing representation stop and patient roles remain in force. A follow-up change needs its own specified experiment.
- Published the diagnostic code as 50f322b on codex/scaffold-preop-a1. The committed module/config blobs match the exact executed hashes. Independent final verification passed 24 patients and 228 NIfTI. The detailed report and patient assets remain in ignored local run storage.


## 2026-12-04 - RAM 2 restoration plan

- The researcher requested a detailed plan for restoring blurred postoperative T1ce after the T08 source-quality review. Added experiments/registry/EXP-2026-014-A1-RAM2.md with status PLAN_FOR_REVIEW.
- Proposed source audit first, then six train-only reference patients split into two calibration and four evaluation cases, with T08 as a separate real-blur case. Clinical source provenance and acquisition resolution remain to be verified.
- Defined known/estimated/assumed physics, source-only selection, paired Tikhonov/copy baselines, PSNR primary, rET image-ROI and three-axis gradient guards, patient-level uncertainty, clinician review and a proposed 45-minute GPU cap.
- Fixed model-assisted derivative provenance and the relation to frozen C_ref and existing MSF gates. Numerical margins and cohort/budget are planning proposals. RAM 2 implementation and inference remain pending.
- Verified UTF-8, relative document links and plan consistency. Planning-only change.

## 2026-12-04 - RAM 2 implementation authorized and bounded pilot built

- Researcher requested building the restoration experiment despite judging MRI blur an unlikely explanation for T12's mask roundtrip failure, and said they would open RAM 2 access on Hugging Face. Token stays in the runtime/Colab Secrets.
- Implemented in the isolated codex/scaffold-preop-a1 worktree without changing Claude's files. The original mask representation gate and dataset roles remain unchanged.
- Implementation specifies an exact FFT solution to the planned Tikhonov objective, common reflect padding/circular physics, float32 RAM 2 with seeded upstream random probes, numerical profile, known/estimated/assumed physics separation, two-reader source selection and immutable NIfTI units. Completed/failing GPU attempts count toward a persistent budget; runtime loss cannot silently reset it when used with the notebook's checkpoint callback.
- The first source audit ram2_build_r1 retained its native-export directory error. Corrected ram2_build_r2 completed 24 source pairs and two native exports, preserving unresolved source lineage and leaving human QC unfrozen.
- Verification: 62 tests passed, Ruff clean, notebook AST/API/metadata checked. Actual pretrained RAM 2 has not run; HF access check is 403 and source QC is pending. D3 and teacher approval remain closed.

## 2026-12-04 - Authorized T12 brain-shift investigation

- Researcher asked Codex to investigate possible brain shift as an explanation for postoperative geometry mismatch. Frozen the analysis before correspondence execution: raw-in-frame T1ce patches, bidirectional/ambiguity guards, distinct far fitting/held-out blocks, residual rigid/affine, source clipping/support audit and two sensitivities plus T1.
- Before patient matching, corrected the redundant erosion-5 sensitivity to erosion-9: fully valid 15-voxel patches already force an 8 mm foreground margin on this grid. Independent reviewer agreed; card records this logical amendment.
- Diagnostic completed on one accepted training patient without modifying originals or model inputs. Primary summaries do not substantiate broad large displacement; a retrospective small cluster of anterior 3-4 mm image correspondences remains a candidate for expert review. This is not validated brain-shift ground truth or an approved deformation-module change.
- Source preprocessing and cavity-signal heterogeneity remain relevant confounds. Report and patient assets stay Git-ignored; only reusable code/config, protocol and deidentified aggregate findings belong to the code branch. Existing mask-VAE gate and data roles remain intact.


## 2026-12-04 - Automatic brain-shift investigation authorized and completed

- Researcher excludes doctor landmark annotation from the work scope and authorizes an automatic instrument/source/robustness check. Keep patient roles and immutable source/model records.
- SHIFT-AUTO uses known-motion and zero-motion stress controls before interpreting fixed-method image correspondences. Independent review adds full descriptor footprint, explicit rejected denominators, parent-config binding and focused missing-tissue exposure in a fresh r2. Original r1 and executed-code archive retained.
- Technical tests and reproducibility checks pass; case-level findings remain heterogeneous and selected. T1 lacks enough correspondence, native lineage and MRI distortion are unresolved, and original focal NCC matches lack consistent cross-method support. No expert ground truth, collapse distribution, deformation-model approval, generator training or D3 reopening follows.
- Plot-only revisions use explicit foreground because raw source background is negative nonzero; no image/matching metrics changed. Patient assets and coordinate-level records remain local and ignored.


## 2026-12-04 - Cohort extension completed; physical cause remains inconclusive

- Authorized train-only extension of the T12 automatic diagnostic uses23 new cases plus a separate T12 reference. Freeze source controls, shared anchors, far fit/heldout split, affected-side proxy, NA rules and patient-bootstrap before new cases. No held-out roles, clinician reference mask or costly model training are used.
- Primary median local excess0.434116mm,95%CI[-0.020845,0.703267]mm on11/23 eligible does not pass the frozen engineering screen. This does not reject brain shift: surgically missing/strongly changing tissue is not matched and distant tissue may also move. Images and NA cases remain visible; no collapse prior or teacher labels approved.
- Independent numerical/artifact/statistical verification and saved-result replay pass. Preserve the original Windows manifest logical-digest contract in immutable records; use a separately identified compatibility reporter and raw-hash producer fix for future runs. No thresholds, matching results, completed case records, registration policies or model gates are changed.

## 2026-12-04 - Authorized geometry/signal CPU execution and calibration amendment

- Proceed with train-only CPU diagnostics in a child worktree. Keep T12 out of every amplitude fit and primary group. Use common target-informed residual rigid only for retrospective image controls, with original pre-op mu0 and one pre-fitted intensity window shared across A/B/C/D.
- Freeze radial technical amplitude grid0/0.5/1/2mm before scoring. Preserve all attempts and NA, and retain historical C4 separately from the new normalization/support definition. Source-only calibration uses subvoxel shifts, rotations and blur through the full fitting pipeline.
- Known-control shortfalls justify a separately recorded r3 sampling amendment, near64/far256 and180s percase, keeping fit/error thresholds unchanged.33/33 controls pass independent verification. This establishes an engineering floor on three source cases, not postoperative biological motion.
- Support auditing identifies added foreground/erosion rules as major causes of NA. Preserve strict results and report a post-hoc FOV pixel diagnostic with the same5%cap, explicitly limited to processed/skull-stripped images. No anatomy or clinical-quality promotion follows from it.
- Subtraction views are descriptive same-visit z(T1ce)-z(T1), carry geometry/provenance and remain subject to partial-volume/registration review. U2/clinical cavity labels/text-model dependencies retain separate pending states.

## 2026-12-04 - Native pilot source findings and bounded T12 sensitivity

- Continue the authorized source/geometry pilot with a versioned native-pre RAS 1 mm frame and direct original sampling, preserving raw data, labels, splits and previous runs. All five TRAIN cases completed; all remain REVIEW_REQUIRED. T02/T08 native post-T1ce retains detail absent in distributed post-op at inspected planes. This supports another native-route comparison, without clinical promotion or confirmed historical series lineage.
- Freeze a separate T12 PRE-only sensitivity after visible same-visit mismatch: original rigid versus brain-masked rigid (seven fixed starts, 90 s total) versus affine (90 s, singular values 0.85-1.15, positive determinant). Use fixed masks/checkerboard fit and heldout regions; select on fit MI only. Store native_alignment_T12_20261204_r1 separately. Card amendment precedes execution; better MI alone does not approve labels.
- Subtraction validity means geometric FOV, not intracranial tissue or viable tumor. Keep acquired T1 thickness/spacing, partial volume, unverified bolus time/postoperative hours and unknown historical lineage explicit. Use common-grid images for Slicer overlays; native_original retains each acquisition frame.
- Native-pilot numerical verification and 24 focused tests/Ruff pass. Do not treat the entire dark-gray intervention region R as cavity C, or coverage expansion as displacement u. Native correspondence uncertainty and cavity-compartment evidence are separate next tests.

### T12 sensitivity decision — 2026-12-04

- Keep the refit rigid as a technical source-alignment candidate, without automatically replacing r1 or choosing affine for its small additional MI gain. New masks and seven starts changed together, so do not attribute the result to masking alone. Require consistent propagation and whole-brain checks in a new run before using the mapping.
- This PRE-only correction does not measure brain shift and does not explain all pre/post differences in the original distributed cohort. No cavity labels, deformation teachers or generator-training gates are approved by this diagnostic.

### 2026-12-04 - Native transferred-label interpretation

- Original distributed MRI+original mask must be checked before attributing a native overlay mismatch to RHUH annotation quality. T02 controlled figure comparison supports reviewing the source bridge/series correspondence. Do not promote native labels from exact sampling replay or preserved voxel counts alone.
- Keep T12 same-visit source alignment and cross-visit surgical geometry as distinct questions. The former does not resolve the latter. Record the researcher's correction in the pilot card and separate review report. No new registration or model change was performed during this visual review.

## 2026-12-04 - Frozen PRE compression-proxy implementation

- Use fixed pretrained anatomy, original PRE frame and PRE-only availability gates; no per-patient POST-fitted motion condition for deployment. Preserve T12's cross-visit geometry question, native label-transfer failures and R/C/u distinction. Field direction is a conditional engineering hypothesis; amplitude grid is not a measured biological collapse distribution.
- Freeze repeated-anatomy gates, reference-plane uncertainty/sign checks and PRE-only secondary-inference skip rule before POST fitting. Keep all24 denominators and original failed cases. Fixed SynthSeg model is not a clinically validated glioma landmark producer.
- Permit isolated CUDA transfer adapter only after CPU parity; passed exactly on T03 before cohort execution. Run serially within measured VRAM/RAM limits; no GPU training. Calibrations use separate immutable outputs and a preselected/PRE-only extension manifest; no threshold loosening to make U2 available.


## 2026-12-05 - Diagnostic decision after PRE proxy and calibration audits

- Preserve all24 TRAIN records and every missing value. CalibrationPASS(12controls,floor1.0mm) cannot substitute for anatomical-reference validity:0 stable references means no U2 fitting or promotion. Actual24x5 score table is NA; no improvement/CI is claimed.
- Require final complete calibration provenance and the reference-review sidecar in the evaluator API; omitted/partial/tampered records fail before POST target access. Keep test roles, raw data, original masks and historical registration unchanged.
- Treat anatomy>0 as automatic normal-anatomy support, not validated whole-brain/pial support. The measured14/24 high-core-omission cases and T01/T03 overlays disallow interpreting the stored brain-surface proxy; retain immutable r1 values with an explicit QC warning.
- Keep the biological question open: neither unavailable proxies nor successful known-motion controls establish absence/presence or patient-specific magnitude of brain shift. No force/stiffness estimate, deformation teacher, generator retraining or D3 approval results.
- Authoritative evidence and96-test verification are saved privately. Next diagnostic proposal is independent PRE reference/brain-support validation plus a bounded native/distributed source differential; it is not an already measured result.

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

## 2026-12-06 - Approved z-TV inference extension of image-only I12

- User approved adding z-TV after asking whether the image-only notebook included it. Preserve the original
  mask/JCA-removal training ablation; test smoothing separately from one saved I12 step500 checkpoint, no retraining.
- Freeze weaker previous lambda0.025, same EXP013 solver, TRAIN-PRE-only scale, eroded scenario-envelope support.
  Fresh OFF/ON share commands, PRE, SDF, weights, noise and seed. Old completed runs are never modified.
- No-edge and solver-failure outputs cannot count as smoothing improvement. Keep raw/composed separate and
  inspect in-plane detail alongside Z roughness. Descriptive MAE/SSIM only; no output mask, no Dice or clinical claim.
- Notebook can skip training and load the parent run from Drive. No local GPU work authorized or performed.
- 88 focused CPU tests PASS and Ruff PASS; the export-to-review phantom was visually checked. Independent review
  found READY/SOLVED/no-edge status distinctions, corrected before delivery. No patient-quality or PROMOTE claim.

## 2026-12-06 - Generator diagnostics implementation decisions

- Researcher approved implementing the adjusted generator-diagnostics plan. The card keeps the review markers and
  stays outside git; this branch carries the code, config and notebook only.
- Shared sampler change is opt-in: the default path stays bit-identical to a5e895b; an oracle initializer acts once
  inside the edit region at the start timestep and never re-anchors POST later; CFG 1 uses the conditional epsilon
  exactly.
- D1 target uses a named posterior stream (one fixed sample per case), so D2 targets are reproducible.
- Inference in fp32 with deterministic algorithms. The I12 config trains with auto_bf16_else_fp32; the precision
  actually used is in the Drive-only training record, so a bf16/fp32 mismatch is a stated limitation.
- D3 saves pred_original snapshots (step 1, ceil(N/2), N) plus final latents; raw edits are saved in frame space with
  a validity NIfTI; error panels use a fixed window [0, 0.3].
- TV run is an optional reference only, not part of the causal pairs. Parent cavity_ref tally is not recomputed.
- Missing I12 exposure record gives UNKNOWN, never zero exposure. Partial oracle coverage is reported, not fatal.
- No GPU, real checkpoint or neural output was run locally; no PROMOTE or quality claim.

## 2026-12-07 - Generator diagnosis R2 implementation decisions

- Researcher asked to finish the R2 implementation and notebook after the card was revised with Claude's six review
  points. The card keeps its review markers and stays outside git; branch exp-2026-014-a1-generator-diagnosis-r2
  carries code, config and notebook only; tests stay local.
- z-TV support default SCENARIO_ZERO_PRE_ONLY (locked recipe); R_TRAIN_ORACLE is allowed by the config check and its
  rows carry the oracle label. Changing it needs a new config and RUN_TAG.
- decision_draft follows card §13: "retire" needs a passed P0, a run P4-B labelled BOUNDED_FIT_FAILURE and freeze
  status NONE; an unrun P4-B never counts as no fit.
- Resume only with the same identity (config, code, parent, sources); optional reference runs enter the identity by
  stable fields only, so a transient Drive read failure does not block a resume.
- The notebook never chooses a candidate or a conclusion. P4 arms beyond the card's gates only through P4_ARMS,
  recorded as RESEARCHER_OVERRIDE. Thresholds and caps live in the tracked config.
- No GPU, real checkpoint or neural output was run locally; no PROMOTE or quality claim.

## 2026-12-07 - Drive request pacing and quota waits for every Colab launcher

- Run generator_diagnosis_r2_r1 stopped in P0 on a Drive 403 rateLimitExceeded after the Google client's 3 quick
  retries (about 3.5 s). Researcher: call the API slowly and not too often.
- drive_api.py rule 6:
  - requests at least 0.5 s apart;
  - quota refusals sent again after 4-64 s waits, at most 10 minutes per request, then raised (sync keeps the file
    pending and defers the rest of its group; a read raises);
  - server errors and dropped connections repeated 3 times only for requests that are safe to repeat;
  - one request per file of at most 5 MiB, and 256 MiB pieces for large transfers.
  Values chosen by Claude, not tuned on a run; Google's usage-limits page asks for exponential backoff on 403/429
  quota errors.
- generator_diagnosis_r2_r1 is not resumed, because the new code changes the identity. The next run uses RUN_TAG
  generator_diagnosis_r2_r2. The r1 folder stays on Drive unchanged.
- drive_inventory.py and drive_twin_backup.py are separate tools and stay unchanged.

## 2026-12-08 - P4 readouts take a CPU copy of the DDPM alphas; run r3 replaces r1

- Run r1 (code 2334ee4) was resumed by the researcher in sessions 2 and 3. The 2026-12-07 entry planned no
  resume, but resuming was valid because the code was the same.
- All six P4 arms failed after update 250: diffusers 0.40.0 add_noise leaves the scheduler's alphas_cumprod on cuda,
  and the arms read their CPU evaluations with it.
- P4 now passes a CPU copy of the alphas to every readout, and evaluate and gradient_audit convert to CPU
  themselves. Training is unchanged.
- Researcher asked for a complete rerun. r1 stays on Drive unchanged, as the record of a run whose arms failed and
  whose P5 froze without T/U candidates; its results are not merged into the new run.
- The new run is r3, all phases with the same config. r2 is skipped because its Drive folder was not checked. r1's
  seed-22/33 and confirmation outputs have been seen, and this is disclosed with r3's P5.

## 2026-12-09 - EXP-2026-015 implementation decisions

- Researcher updated the EXP-2026-015 card and asked to implement it; GPU cost, VRAM and determinism benchmarking are
  skipped at the researcher's request. Branch exp-2026-015-prefill-translation carries config, modules, CLI and
  notebook; tests and the card stay outside git.
- P1 caches (P, S, labels, Y, E, edit, V, O) go to Drive with the P1 group and are hash-checked on resume, so every
  session of one RUN_TAG uses the same tensors.
- An arm interrupted mid-training is INCOMPLETE and stops the run; no automatic restart (card §12). A changed config or
  commit needs a new RUN_TAG.
- Code assigns draft labels only and never REJECT. With a failed B utility gate all three questions are
  INCONCLUSIVE_FOR_USEFUL_RECIPE; Q_DROP keeps D_STILL_ADAPTING in its reason (reading of two overlapping card rules,
  to be confirmed by the researcher).
- Generation inputs carry geometry-only scenario commands (no placeholder flag or canonical prompts).
- No GPU, real checkpoint or neural output was run locally; no PROMOTE or quality claim.

## 2026-12-09 - Temporary 1-week post-op scope; LUMIERE same-week scans as extra images; check 0 before a bridge

- Researcher decisions, 2026-12-09: "khỏi cần thời điểm nữa, giờ tạm thời sinh ảnh hậu phẫu trong 1 tuần sau phẫu
  thuật. Dùng LUMIERE như thêm nguồn ảnh."; "nhãn tiền phẫu của LUMIERE dùng được"; "6 ca cắt 1 phần đó chờ giai
  đoạn sau"; "Kiểm 0 trước đi"; "Sửa lại các file md cho tiện".
- Scope (temporary): the generator's target is a post-op scan within 1 week (<=7 days) of surgery, and timing is not
  a model input. AGENTS.md §1 and §3 amended (previously <=72 h). Each scan keeps its cohort and timing stratum
  (<=48 h, >48-72 h, >72 h-7 d, same-week day unknown) in the manifest, and results are reported by stratum. The
  wider window does not make later scans equivalent for rET assessment.
- Eligible images now: RHUH-GBM (day 0-3 after surgery) and LUMIERE same-week pairs (0-6 days after the pre-op scan,
  so at most 6 days after surgery; <72 h by the centre's protocol; day not released). LUMIERE next-week studies stay
  out: they cannot be shown to be within 1 week of surgery. Export r2 holds 25 accepted training-role LUMIERE pairs
  (19 CRET, 6 PRET) and 4 development pairs.
- LUMIERE pre-op DeepBraTumIA labels, renumbered to RHUH IDs, are usable as pre-op inputs (provenance public
  automated). LUMIERE post-op voxel labels remain unproven.
- Labelling of the 6 LUMIERE PRET training-role cases is deferred to a later phase.
- Researcher's intention, not applied (question put back to the researcher on 2026-12-09): when the radiologist
  finishes the 14-case set, use its 4 rET (PRET) cases at once and backfill the evaluation set with new labels later.
  2 of the 4 are r2 development pairs with pre-op inputs: using them for training takes them out of development until
  backfilled. 2 are sealed same-week cases that lack a pre-op sequence and so have no pre-op mask: they cannot be
  generator pairs in the current recipe, and opening their labels breaks the seal of NEXT_PHASE_PLAN v3
  (step 3, item 3). Nothing moves until the researcher answers.
- Check 0 (EXP-2026-015-INFERENCE-CHECK) runs before any bridge card. With no training, it reads r1's common init,
  inputs and noise out five ways: one pass at t = 501 (r1's readout), DDIM 20 steps from S, the same DDIM from Y
  (oracle control), one pass at t = 201, and r1's arm-B latents. Its draft label decides what card EXP-2026-016
  (bridge or multi-step sampler) tests.
- Implementation decisions (code 77266e3, notebook ed86d72):
  - r1 is read only: files are fetched by ID with an MD5 check, and nothing is uploaded into r1. r1 and the parent
    are bound before any output exists, so a mismatch there writes nothing. A common-init hash that differs from
    r1's lock, or a model-load error, makes P0 FAILED and the run BLOCKED, on record.
  - One-step DDIM must equal r1's translate on the first unit (max |diff| <= 1e-5). A failed parity lock found on
    resume raises again instead of being accepted.
  - Y of the fit cases comes from r1's P1 cache (hash checked). Y of the dev cases is encoded at check time with the
    frozen VAE mean, after the PRE-only readouts of that case are done.
  - The reference galleries (real PRE, FV0, V0, real POST) are separate PNGs that the notebook only lists. The
    notebook shows the generated galleries and the ratio chart.
  - Phase status files are published to Drive with completed.jsonl as each phase ends, so a resumed session finds
    them.

## 2026-12-09 - EXP-2026-016: Codex review built in, card approved, implementation decisions

- Researcher: "bạn kiểm thử #commentfromcoex xem, nếu hợp lý thì bỏ vào, nếu không thì thôi. Rồi bắt đầu dựng theo
  kế hoạch".
- Codex's C16-01 to C16-16 were each checked against the code and records; all 16 accepted, none rejected. One
  adjusted: C16-14 offered float16 with a rounding check, or fp32; the card saves uint16 fractions of [0, 1], since
  the decoded images already lie in [0, 1] (error < 1e-5, float16's size). Markers are not committed.
- Card EXP-2026-016 APPROVED with decisions 1-8: all five arms, in phases R -> CORE -> SE (R always runs; on an L4 the
  run can stop after CORE); delta 0.3 f, k = n - 1, cavity level <= 0.5 f, conditions on the same case, a label table
  with precedence; S_S 10 mm over 8 RAS directions; S_E 2:1:1 ellipsoid, roughness 0.15, sigma 8 mm (uncalibrated);
  U = valid skeletons dilated 3 mm within the foreground, locked in G; R's parity in f (block > 0.10, flag > 0.03; it
  was 0.05 / 0.01 raw, and 0.05 raw is 0.21-0.35 f); uint16 frame slabs; fp32.
- Implementation decisions (code b69af71, notebook 29f42c3):
  - Phase G computes every case, writes the geometry only after all inputs match test_r1, and locks it
    (geometry.json, SHA-256 per case) before any GPU unit. A resumed session rebuilds and checks test_r1's inputs and
    takes the geometry from the lock.
  - R runs first and its parity with test_r1 is locked. A failed parity blocks CORE and SE and stays failed on
    resume.
  - Each unit is saved, read back, scored from the file and published at once. In completed.jsonl the last entry of
    a key wins; files carry the session number and are never overwritten.
  - prepare makes a real Drive write, update, read and removal before loading the models. The batch is 6 on GPUs
    with at least 40 GiB and 3 below; an OOM halves it with the same noise.
  - The notebook shows generated figures only; the PRE round-trip references are saved to Drive and not shown.
  - The summary checks a run's arms as a set, because the saved config.json has sorted keys.

## 2026-12-10 - EXP-2026-017: Codex round two built in, card approved, implementation decisions

- Researcher: "bạn duyệt nốt các comment đi, được thì cho vào, khopgn6t hì thôi rồi bắt đầu triền khai".
- C17-R2-01 to C17-R2-08 were each checked against the code and data; all 8 accepted, none rejected (card review
  record). The researcher's choices stay: arm J, no arm P, random oedema.
- Implementation decisions (code b38375b, notebook c7e6e8c):
  - J: LocalizedEdit.mask_release_t, an optional last field. Steps 981 to 521 run as T; at t = 501 the mask rows are
    reset once to q(scenario, 501) with the stored mask noise, then denoised with the image. None keeps the fixed
    path unchanged.
  - Oedema A = 15 mm, locked from the calibration record; the record's SHA-256 is in the config.
  - r1 is bound by its manifest's SHA-256, then every r1 file against the manifest. Code hashes are compared with raw
    or LF line ends, because this laptop checks out CRLF and Colab LF.
  - Phase G must rebuild r1's inputs exactly; a failed ID 1 in phase V blocks the run for good.
  - A failed unit of any arm but C is recorded and the phase goes on; a failed C unit blocks the run; J waits for T of
    the same seed; a resumed session retries failed units; no file is rewritten.
  - The worst case shown at every seed is chosen per arm by its primary quantity and signed margin; NA counts as the
    worst.
  - Units of cases outside an arm's denominator still run (descriptive) and never count toward a label.
  - Axis 1 runs locally only (--axis1) and writes a JSON once. Its reference is the real post-op scans of the 24
    accepted training cases, each with its own level.

## 2026-12-10 - EXP-2026-017 rev 4: phase V's ID 1 rule per scenario mask after r1 stopped at phase V

- r1 stopped at phase V: in V1 a scenario mask (most likely T) lost ID 1 in the VAE round trip while mask C passed
  (0.965); the rev 3 rule blocked every arm, so no unit ran.
- Researcher: "ok sửa luật pha V nếu nó không làm contraint lỏng đi và tạo notebook r2 đi".
- Decision (card rev 4, config version k1-skeleton-fixes-v2, code 9e4729b):
  - ID 1 of mask C failing in any case blocks the run, as before; C is every arm's comparator.
  - ID 1 of mask E or T failing in one case: that case leaves the arms using the mask (E; T and J), before sampling.
  - Failing in two or more cases: those arms are BLOCKED; the other arms run.
  - Unchanged: the 0.8 threshold, the three masks checked, n >= 5, k = n - 1, the masks, the arms.
- Why this loosens nothing that a label relies on: no arm is scored in a case where its own mask (or C's) failed;
  each mask may fail in at most one case, the same tolerance as k = n - 1; ID 1 stays stricter than ID 2 and ID 3.
  The softer point is that a single E or T failure no longer stops the arms that do not use that mask.
- r1 stays as its record; r2 is a new run tag with its own notebook (13ae919).

## 2026-12-12 - Card numbers after the EXP-2026-018 overwrite; Codex review verdicts

- EXP-2026-018 returns to Codex's native-grid pilot (created first; its run, config and setup records carry 018).
  Claude's diagnosis plan becomes EXP-2026-019; Codex's Track D (EXP018-K1-JOINT-v1) becomes EXP-2026-020, each with
  its own config and run prefix. Reason: one experiment per card with its own status and run record.
- Review verdicts (details in the cards' review tables): C18-01 kept in substance, separate cards instead of child
  protocols; C18-02 to C18-18 kept (C18-07 without the fourth cell; C18-13 without Codex's unverified links);
  C18-19 and C18-20 kept, with Claude's locks in EXP-2026-020 (100-step schedule, three K1 bases plus a held-out base
  44, 8 mm majority scaffold, U = scaffold + 3 mm, alpha 0-3 mm, negative case <= 10 voxels, CAPACITY_FAIL added).
- Correction to an earlier answer: the requirement is that the final label is generated by the model together with
  the image; the VAE is one representation, not the only one (C18-02).
- Priority: EXP-2026-020 before EXP-2026-019 (researcher's direction).

## 2026-12-12 - Round-2 review verdicts (EXP-2026-019 rev 3, EXP-2026-020 rev 2)

- All nine round-2 comments kept. Design change in EXP-2026-020: the refiner's edit region now covers every class it
  must generate (8 mm cells of W, POST ID2, ID3, dilated 3 mm) instead of K1's edit region; the scaffold uses any
  pooling. Not changed: cases, patch, thresholds, seeds. The coarse POST location in S is an oracle hint allowed only
  for the TRAIN capacity test; D-SCENARIO must build S from PRE only.

## 2026-12-12 - Implementation decisions (EXP-2026-019 session 1, EXP-2026-020)

- Track C: R0 counts as R-thr's 0.5 member and heads the selection order, so a passing current representation is
  labelled as needing no change. Recorded in the card before any run.
- EXP-2026-020: labels and image evidence are checked at every eligible component (P1 has two), stricter than the
  card's single tiny piece; F ∩ patch empty is INCONCLUSIVE_CAPACITY_INPUT.
- The EXP-2026-018 pilot's code and config are committed unchanged on the feature branch so that EXP-2026-020 can
  reuse its data loader and trunk.

## 2026-12-13 - EXP-2026-021 implementation decisions

- Built from card r1 and the review's "Khi triển khai" readings only. The review's proposals (BORDERLINE_DRIFT, an
  image readout not used in training, recall with a 1-voxel tolerance) are not in the code.
- Numerical flags: 021 sets 020's flags before training (deterministic algorithms in warn-only mode, no cuDNN
  benchmark, CUBLAS_WORKSPACE_CONFIG :4096:8), also when K1 is not loaded, and records them with the GPU name; a GPU
  other than 020's is flagged CROSS_DEVICE. The review's C21-09 statement that 020 ran on PyTorch defaults was wrong
  (load_k1 set these flags); the card records the correction.
- The notebook confirms the Drive copy by server MD5 after the first base unit, before the long loop (handoff 4.2).

## 2026-12-13 - EXP-2026-021 r2, EXP-2026-022 B1 and EXP-2026-023 C1 implementation decisions

- r2 follows card A5 without changing A2, A5 or any threshold. Claude's review items C21-R2-02 and C21-R2-03 are
  proposals and are not in the decision code; the J2 r1/r2 table is a separate descriptive record keyed to the
  SHA-256 of r1's score file.
- The recovery reading is NOT_EVALUATED when the run is BLOCKED, with the rule's result kept as "classification".
  Diagnostics are still computed for a blocked run, and every decision line then reads BLOCKED.
- An output interrupted while saving is regenerated under a new name; the orphan npz stays unreferenced.
- The r2 notebook is pinned to 1ac563a. It stops on any other checkout, on a commit without the r2 config, or on a
  version other than k1-021-component-loss-v2. It is not copied to the main tree until the pin is pushed. The r1
  notebook is unchanged.
- B1 literal readings are recorded in k1_pre_scenario.py and k1_tiled_sampling.py: unknown ontology means a label ID
  outside 0-3; thin-piece measurability uses 020's eligibility rule; W means p >= 0.5; the generated box is the K1
  crop's covered columns; the Hann window is symmetric.
- C1 records the card's screening numbers as proposals and changes no threshold; overlay QC is written pending. The
  first inventory folder (ZIP header defect) is superseded and kept with a README.

## 2026-12-13 - EXP-2026-021 r2: Codex's review fixed before the push

- Researcher decisions: fix the review's findings before any push (no push in this turn); keep J3, A2 and r1's drift
  rule, so BORDERLINE_DRIFT is not added (C21-02/H-07 closed); the J2 r1/r2 difference only describes reproduction
  noise and the model selection criteria do not change; EXP-2026-022 hashes U_K0 and U_K1s; EXP-2026-023 defaults
  donor QC to pending, locks min_donors 6 and top_k 3, keeps the NCC threshold, inventories R_sub only and learns no
  prior; no GPU, DEV, TEST or EXP-2026-024.
- Implementation choices (6aaab72): the run's journal is the last file of every Drive sync; a resumed runtime
  trusts the journal on Drive only after phase G finds every committed file; a missing committed file blocks the run
  (r2 registers one run tag, so another run is the researcher's decision); r1's run folder is not changed and its
  manifest is read with a line-prefix rule for the journal entry.

## 2026-12-14 - EXP-2026-021 r3 and EXP-2026-025: implementation choices

- Shared runner: new_state sends the SHA-256 sidecars of config, identity and plan with their files (a bug fix, no
  design change); figure titles name the run's experiment; EXP-2026-025's own sidecar workaround removed.
- r3: a missing or wrong r2 history never blocks r3 (card A6.6); the J4 reading gives CONTROL_FAILURE_NOT_REPRODUCED
  whenever either old control failure does not recur and REJECTED_ON_THIS_PILOT only when both recur and J4 fails
  (card A6.4 item 5 does not cover one failure; pending the researcher); "J3 lacks contrast" is a signed D_gen/D_real
  below 0.5 with D_real > 0.
- 025: the block's separate RNG is a forked RNG plus its own generator (seed 2026); the "source hash" is the SHA-256
  of the parent hashes; the section 5.3 package has its own folder and version; its 1 mm border uses A6.5's
  tolerance; the anchor tolerance stays a config proposal (A7's rule) until the researcher decides; the S2 control
  passes when a change is within the repeat error and also checks the residual.

## 2026-12-14 - Codex's 14/12 review of EXP-2026-021 r3 and EXP-2026-025: decisions

- Researcher approved Codex's 14/12 proposals; the J4 reading stays as in c81a077; final-weight hashes are a
  descriptive field that never blocks a run (r1 and r2 do not have it, so their rescores are unchanged).
- The 5.3 anchor tolerance is locked, no longer a proposal: labels identical, max |delta| <= 1e-4 on image, residual
  and mask_probs; never S2's threshold.
- A CAPACITY that is BLOCKED or not readable on intact data allows only a diagnostic 5.3 package (explicit flag,
  recorded in the identity, DIAGNOSTIC_ONLY); damaged CAPACITY data always stops the package.
- The 5.3 noise is drawn once, checked against CAPACITY's, saved and never redrawn, so a rescore on another machine
  reads the same tensors.
- Codex's markers were folded into dated prose in both cards; the cards stay uncommitted (Codex's files).

## 2026-12-14 - EXP-2026-025 r2 implementation choices

- The early drift check is an unplanned check unit per session (outside the 107 keys); on failure the BLOCKED
  decision is the run's decision, so the r2 tag is used up, also for a technical cause (a missing 020 scores copy).
- An early-stopped CAPACITY has no R1, J2, SSS, SSJ or JJJ checkpoint: the cross-check gate is DATA_NOT_INTACT and
  stops even as a diagnostic package.
- The 1 mm border of the localisation is r1's (valid voxels within 1 mm of the reference ID 3); the r2 config text was
  corrected to say so. Pieces 41 and 3 are found by exact voxel count among complete components, else NA.
- The notebook prints GPU, torch and CUDA beside the reference (RTX PRO 6000 Blackwell; torch 2.14.1+cu130 and CUDA
  13.0 from the downloaded EXP-2026-021 r1/r2 records) and only warns; the rules are unchanged.

## 2026-12-14 — EXP029 device policy and missing POST support

- Researcher decision: EXP029 runs on G4 or A100 and may switch between them during a run or on resume. GPU differences and GPU numerical drift only set CROSS_DEVICE with a warning and never block. Their evaluation is deferred. Data, checkpoint and anti-leakage integrity checks stay hard stops.
- Open decision: the card blocks pairs whose PRE domain lacks POST support, which blocks 20/24 TRAIN pairs including P1. Proposed, not approved: fill missing voxels outside F from PRE with label 0, excluded from the valid set and flagged. The default stays the card's block rule.

## 2026-12-14 — EXP029 missing-support policy C approved

- Researcher decision: EXP029 uses `pre_outside_F`. Voxels of the PRE domain without POST support take the same patient's PRE image in the POST image target only when they touch none of F, K0, U(K0), the alpha core, any non-zero label or W; otherwise the pair is blocked. Labels are never rewritten. These voxels stay unknown in every evaluation and are counted apart; the training loss is unchanged and still covers them. Architecture, thresholds and the CROSS_DEVICE warn-only policy are unchanged.

## 2026-12-15 — EXP030 implementation choices

- Implemented EXP030 as written (card §8); thresholds, the parent V code and the decision table are unchanged. Implementation choices: the profile repeats on another GPU type; no resume checkpoint after the last epoch (the final weights are the only scored checkpoint); every VAE's V uses the EXP029 named posterior streams, so paired differences share the same noise; B3D is compared with the pinned r1 decision rows within 1e-4·max(1,|b|) as a warning only; the B3D baseline on 24 cases is at μ only.
- Added `publish_all` and `orchestrate(states_out=...)` so the notebook's last cell can resend what Drive refused without a second launch, also after a hard stop.
- Open proposals, not approved: report tables by timing stratum and by piece size; the B3D state hash against r1's `W/vae.json` on Drive.

## 2026-12-15 — EXP030 memory fix approved; r1 resumes

- The researcher approved fixing the training memory in code and notebook after the 80-GB A100 stop. The card's §4.3 already allows slabs with halo and full-volume GroupNorm, so this is the same experiment: r1 keeps its run tags, config and plan and resumes with the flag `CODE_CHANGED`. No architecture, volume, budget, loss or threshold change.
