# EXP-2026-014-A1-SHIFT — T12 local geometric mismatch diagnostic

## Identifiers and authorization

- Date: 2026-12-04. Owner: researcher; implementer: Codex; independent method/source/visual reviewers: agent team.
- Status: EXECUTED_EXPLORATORY. The researcher requested further investigation of possible brain shift at T12. This authorizes local analysis of existing training data, not changing training, labels, registration policy, source files or completed records.
- Parent: EXP-2026-014-A1; related CREF and RAM2 cards. Baseline: frozen export_v1 target-to-pre rigid registration. Code parent: ed90201 on codex/scaffold-preop-a1.
- RQ1 anatomy/scaffold failure analysis. No generator training, test-set access or clinical deployment.

## Hypothesis, null and inference limits

- Hypothesis: intact tissue near T12's surgery has nonrigid mismatch after the frozen global alignment, larger than residual mismatch in distant tissue. This could motivate a deformation-aware scaffold after confirmation.
- Null/confounds: remaining rigid error, global scale/shear from preprocessing, intensity clipping, skull stripping/support differences, low-texture/ambiguous matching, scanner distortion, missing tissue and surgery-related signal changes.
- Identical image grids do not establish material correspondence. A cavity or tumor centroid is not a tissue-displacement landmark. The existing rigid-transform displacement statistic is global registration motion, not brain shift.
- Outputs are exploratory image correspondences, never expert landmarks or ground-truth deformation. A single patient cannot support a patient-level confidence interval or clinical generalization. No model promotion or D3 reopening follows this diagnostic.
- Sources: Yu et al., 2022, https://pmc.ncbi.nlm.nih.gov/articles/PMC9389918/ (patient-specific resection deformation; rigid alignment does not recover local change); Fan et al., 2018, https://pubmed.ncbi.nlm.nih.gov/28658934/ (paired intraoperative features and inward cortical displacement; intraoperative results are not early-postoperative validation); BraTS-Reg, https://arxiv.org/abs/2112.06979 (expert correspondence/registration evaluation on pre/follow-up MRI, not proof of early brain shift).

## Frozen sources and geometry

- T12 only, one accepted global-training patient. Resolve the alias from the frozen split/policy. All visits remain training. No dev/test is opened.
- Verify export NPZ and sidecar hashes, source MRI/label hashes, stored rigid direction and source/frame affines. Reconstruct distributed pre/post T1ce without percentile clipping in exactly the historical pre-derived RAS frame; reproduce the exported normalized images as an IO control.
- Use all eight available T1/T1ce/T2/FLAIR volumes for fixed-plane visual audit. Numeric within-visit grid equality is checked; it is not a claim of anatomical within-visit registration accuracy.
- Foreground is source-background support, not an expert brain contour. Post FOV support and foreground are separate. Native DICOM-to-distributed-NIfTI transforms are unavailable: never apply the distributed-grid rigid matrix directly to native DICOM.

## Frozen measurements and controls before execution

1. Support/clipping audit: pre-core and foreground outside post FOV/foreground; source versus exported intensity; exact display-zero counts. Preserve original masks.
2. Surface proxy: signed depth of pre-foreground boundary inside the post-foreground, in mm, grouped by distance to the pre-core and hemisphere. Positive means the pre boundary lies inside post support; negative is outside. This mixes anatomy, masks and alignment and is not called cortical collapse.
3. Primary matching: full 3D T1ce raw intensities, per-volume robust location/scale without clipping; masked NCC, 15-voxel windows, grid stride 8 voxels, search radius 10 voxels on the verified 1 mm frame. Only fully valid textured patches outside abnormality exclusion are eligible. Use deterministic capped source anchors, at most 256 near and 768 far. Fixed labels/brain masks do not become correspondence evidence.
4. Exclude the union of pre/post abnormal labels, with center guard 5 mm plus patch half-width. Erode foreground by 3 mm for center validity, require complete source/target patch validity; reject low-variance, ambiguous, search-boundary and nonmutual matches. Near band: 5–30 mm from pre-core; far: >30 mm. Label-derived exclusions are conservative proxies, incomplete for actual cavity/ischemia; inspect accepted patches visually.
5. Freeze NCC minimum 0.70, alternative-peak gap 0.03 outside radius 2 voxels, robust-scaled patch SD minimum 0.05, forward/back mismatch <=1.5 mm. Failure counts and attempted/accepted denominator are reported. These are engineering filters, not clinical cutoffs.
6. Fit a residual rigid correction to accepted FAR correspondences in checkerboard spatial training blocks; evaluate distinct FAR blocks. Blocks are 32 mm, anchored at the frame grid origin; even summed block indices fit, odd evaluate. RANSAC seed 20261204, 256 trials, inlier radius 2 mm, then inlier least squares. Report rotation/translation. Do not resample or replace historical targets; subtract the fitted predicted global component from point vectors for readouts. Spatial blocks do not make patches independent patients.
7. Fit FAR affine as a sensitivity using the same fitting blocks, robust inliers, and evaluate the same held-out blocks. Report singular values, determinant, scale/shear and whether it explains distant/local mismatch. Affine fitting is analysis only.
8. Report source→target R/A/S vectors, median/p90 norm before/after residual rigid and affine, and median component directions; counts by near/far and hemisphere. Correlated patches are not independent subjects. At least 12 accepted near, 12 held-out far and 24 far fitting correspondences are required for a comparative descriptive readout. Otherwise INSUFFICIENT_CORRESPONDENCE.
9. Sensitivity: report exclusion 10 mm and foreground erosion 9 mm; same NCC settings and no post-hoc threshold tuning. Keep all runs, including failed ones. A primary T1 cross-check may be added with the same frozen matching recipe, explicitly secondary; do not select a better channel after looking at results.

   > #commentfromcodex: 2026-12-04 — Pre-execution logical correction, independently reviewed. The initial 5 mm erosion sensitivity is redundant under fully valid 15-cubed patches: the centre is at least 8 voxel-centre mm from invalid support. Freeze 9 mm instead before any patient correspondence execution. This checks support proximity, not anatomical validity.
10. Numerical controls: identical image (zero); known rigid translation/rotation (recover/remove global component); gain/offset and asymmetric support changes (no invented biological shift); smooth known local deformation retained after rigid subtraction. Fixtures check RAS/ZYX direction, physical units, fitting/held-out separation and empty/ambiguous matching. Controls use synthetic images, not held-out patients.

## Decision and guardrails

- No quantitative clinical brain-shift threshold is proposed. Describe evidence of local nonrigid mismatch only if correspondences survive checks, distant held-out residual is small relative to near residual, and the spatial pattern persists in the frozen sensitivity analysis. Otherwise report mixed/confounded/insufficient evidence.
- No claim that a dark region is necrosis or cavity from this experiment. Expert cavity contours and material landmarks are absent. Ask the existing clinical team to inspect the saved blinded-to-method fixed-plane/matched-patch grids before interpreting biological displacement.
- No learned model, dense deformation field, source replacement, generated teacher or training loss is introduced. CPU-only diagnostic; budget at most 20 minutes for primary+sensitivities, excluding source IO and fixture tests. Save partial failures; use a new run ID for changes.
- Originals, source labels, frozen C_ref, splits and prior run records stay immutable. Private images, correspondence coordinates and patient mapping remain in ignored data. Only code/config, aggregate findings and this card may be published.

## Run evidence

- Pending at card creation. Record code/config hashes, actual execution, failed controls, denominator and limitations here and in Progress/Event after verification.

### Initial execution: brain_shift_T12_20261204_r1

- One global-training patient, T12. All source/export hashes verified. Raw MRI reconstructed in the frozen frame reproduces exported normalized T1ce and foreground exactly for both visits. No new image registration was used to construct targets.
- 22 focused tests passed (matching/source/figures/orchestration); final four orchestration tests passed again after adding hemisphere readouts. Ruff passed. Tests use synthetic controls including known motion, contrast/support changes and local deformation.
- Primary T1ce: 160/236 near and 632/768 selected far correspondences pass filters (307 far fitting, 325 far held-out). Computation completed all four preregistered runs in 67.67 s of matching/analysis, CPU; IO/rendering reported separately.
- All-near versus far-heldout residual after the auxiliary far rigid fit: median 0.215/0.283 mm, p90 1.721/1.470 mm. Because peaks are quantized to 1 mm, submillimetre residual statistics are fit-derived arithmetic, not demonstrated submillimetre tissue-measurement accuracy.
- The matching near band spans both hemispheres. On the surgery-side proxy (left), n=76 near and n=113 distant held-out, median residual 0.840/1.024 mm and p90 2.262/1.916 mm. This is not convincing evidence of a large generalized perilesional displacement. It does not rule out focal displacement in excluded/resected or unsuccessfully matched tissue.
- Exclusion-10 and erosion-9 readouts remain small for accepted T1ce tissue. T1 secondary has fewer accepted points (49 near, 230 far), about 1.09 mm residual global S offset at the core before its auxiliary correction, and larger uncertainties. It is not a cleaner confirmatory signal.
- The source-background surface proxy has near median signed depth -1 mm and far +1 mm. It combines anatomy, extraction boundaries and alignment; it cannot be reported as measured cortical collapse. All pre-core voxels remain within valid post foreground/FOV; 492/3703 core voxels display zero after percentile clipping.
- New external preprocessing evidence: the dataset paper describes atlas registration and SynthStrip before distribution (https://pmc.ncbi.nlm.nih.gov/articles/PMC10551826/). The published shell pipeline uses independent 12-DOF FLIRT atlas/within-visit transforms, while the updated Python pipeline chains translation/rigid/affine (https://github.com/smcch/RHUH-GBM-dataset-MRI-preprocessing). The exact per-volume historical transform files are not present locally. Do not interpret the shared distributed grid as native anatomy or assume the atlas conversion was rigid-only.
- Post-hoc worst-case review (not the primary endpoint): source anchors M142/M144/M145 have automatic residual correspondence magnitudes 4.08/3.36/3.37 mm, mainly anterior (+A approximately 3–4 mm). FAR affine leaves approximately 3.92/3.26/3.28 mm, so that fit does not explain these individual vectors. Erosion-9 retains the same peaks. Exclusion-10 removes their patches because portions approach abnormal labels within 10 mm; this is absence of eligibility, not contradictory motion. T1 does not corroborate the same vectors. The adjacent M144/M145 windows overlap and are correlated. Saved dedicated three-plane patch QC under verification/worst_near_v2_*.png. This supports reviewing a candidate focal signal, not claiming measured biological shift or broad deformation.
- Independent verification: all 2613 accepted correspondences across four variants, all source/export/artifact hashes, coordinates, masks, source/held-out block tags, rigid/affine and hemisphere summaries and CSV residuals pass. Independent Pearson NCC on 36 samples agrees within 3.22e-7; eight exhaustive reverse searches agree. Certificates are private under the run's verification/ folder. Whole-run replay returns an identical report with stored outputs verified, without new matching.

> #commentfromcodex: 2026-12-04 — Measured finding and interpretation, not a new approved model change. T12 has local postoperative appearance/shape differences, but accepted intact-tissue correspondences do not yet substantiate brain shift as the main cause of scaffold/cavity failure. Filtering preferentially retains recognizable tissue and can exclude the strongest changes. Obtain clinician-verified cavity boundaries and surviving-tissue landmarks before learning a displacement range or adding a deformation module. Keep the C_ref VAE failure separate.

> #commentfromcodex: 2026-12-04 — This is an authorized diagnostic, not a deformation-method approval. Residual correspondence is an image-registration estimate; an attractive warp or improved NCC does not independently prove biological brain shift.
