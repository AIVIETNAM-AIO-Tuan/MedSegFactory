# EXP-2026-014-A1-SUPPORT-ROI - Reuse existing brain support and same-visit MRI references

## Identifiers and authorization

- Date:2026-12-05; owner:Codex; independent reviewer:compression_skeptic; status:researcher authorized the bounded CPU implementation/pilot in this conversation.
- RQ1 diagnostic prerequisite; parent:EXP-2026-014-A1-GEOMETRY-SIGNAL and NATIVE-PILOT. Base checkout:codex/geometry-signal,f2c32da; exact new code/config hashes recorded before execution.
- Frozen config:configs/experiments/EXP-2026-014-A1-SUPPORT-ROI.json. No new neural model, training, deformation simulation or generator promotion.

## Scientific claim and falsifier

- Hypothesis:existing skull-stripped-source support preserves pathology-bearing brain substantially better than the mistaken union of normal-anatomy labels; separating support, outer envelope and pathology-excluded ROI removes the internal-boundary measurement error.
- Null/alternative:source skull stripping/background may also omit tissue, pathology labels may be incomplete, or apparent improvement may merely enlarge support into invalid space. Core containment is a technical check, not an anatomical-boundary Dice.
- Simplest matched baseline:original source foreground, compared descriptively with saved compression_r1 anatomy>0; no SynthSeg rerun. Outer-envelope/no-lesion nulls and planted physical-transform fixtures test the implementation.
- The second, independent question is SAME-VISIT native MRI -> distributed MRI carrying the original patient labels. Compare frozen original mapping, source-support-aware rigid and bounded affine. Native-bridge failure cannot suppress the first branch.
- Source evidence:official RHUH preprocessing creates skull-stripping masks, normalizes images and segments each patient's MRI after atlas registration. Atlas-space labels are not tumor labels copied from an atlas. Local LUMIERE supplied masks motivate a generic supplied-mask interface, but no LUMIERE/doctor-reference case enters this pilot.

## Cohort, sources and inference availability

- Source-support cases:T01,T02,T03,T04,T08,T12, both PRE and POST; all are accepted frozen TRAIN patients. T12 is descriptive. Native cases:T02,T08,T12, both visits, existing decoded candidate T1ce sources only.
- Bind source identity/roles to qc/compression_20261204_r1 and qc/geometry_signal_20261204_r2; verify actual frozen split/policy hashes. Native sources and initial mappings bind qc/native_pilot_20261204_r1. Preserve all prior producer bytes and completed records.
- Use original distributed MRI+original same-visit pathology labels. Known pathology IDs1/2/3 retain their recorded meaning. RHUH has no trusted explicit RC label; excluded-pathology ROI can still contain unlabelled cavity/abnormality. Missing RC is recorded, never silently treated as an absent cavity.
- PRE support/own-pathology ROI is inference-safe. Any paired ROI using POST support/labels or the frozen POST-to-PRE transform is explicitly retrospective POST-informed QC/supervision, never an input required by PRE-only inference.
- No dev/test, Patient-003 reference, LUMIERE role changes, exact postoperative-hour claims or cross-patient fits. Current distributed-grid distances/volumes are not recovered native biological measurements.

## Frozen support and ROI definitions

1. Prefer an explicitly supplied binary same-grid brain mask. Otherwise use the existing verified-background rule:image != recorded finite background, with detected border mode agreeing with the whole-volume mode. Never use image>0/image!=0 or all-true fallback on an ambiguous background. Native whole-head foreground is not called brain support.
2. Keep raw support immutable. Build an optional outer-envelope proxy by filling only enclosed3D holes, with26-connected background. Do not remove components, close/dilate the brain, union in tumor labels or claim recovered tissue. Filled voxels remain distinguished from raw observed support.
3. Candidate remaining ROI = raw support AND valid source coverage AND NOT known pathology dilated by a physical margin. Export exact0mm subtraction and10mm far candidate. Missing RC/uncertain pathology limits interpretation. Empty lesions are a no-op; empty ROI gives NA.
4. Compute the physical outer-envelope distance BEFORE subtracting pathology. Name it distance-to-source-envelope, not pial distance. Supplied/source supports can still be anatomically wrong. Orthogonal oblique/anisotropic grids are supported; shear or geometry mismatch is rejected for EDT distances.
5. Optional retrospective pair ROI is formed in PRE frame using the existing accepted original pair transform, with PRE/POST known exclusions and commonFOV. Store its POST-informed provenance. Do not refit or select pair transforms in this pilot.

> #commentfromcodex: 2026-12-05 - Review suggestion before execution:freeze the intended PRE remaining-ROI denominator before intersecting warped POST support/commonFOV. Report the fraction removed by POST support/FOV separately from the fraction intentionally excluded by POST pathology; an empty or poorly covered intersection is NA/coverageFAIL, not evidence of stable tissue. Even a well-covered pair ROI remains POST-informed and incompletely pathology-excluded.

## Native alignment candidate policy

- Fixed:original distributed same-visit T1ce MRI and its support/pathology. Moving:original decoded native T1ce. Store direct fixed/distributed-RAS -> moving/native-RAS pull matrix. Original native->distributed pull from the old native-fixed pilot is inverted explicitly.
- Final outputs sample original native intensities once, linear; integer/binary labels nearest. Original labels remain fixed and unchanged on their own grid. Header/unit/crop/FOV/matrix directions are explicit; no manual per-patient correction or lesion-overlap selection.
- Fit2mm MRI with reference-brain support eroded3mm, exclude known pathology by10mm; fixed32mm physical checkerboard fit/heldout blocks, each>=1000 voxels. A moving whole-head mask is allowed only as validity/metric support, explicitly labelled head. No projected brain-mask overlap is a primary accuracy endpoint.
- Same initial/metric/masks for all arms. Rigid starts:original plus +/-3degree rotations around each fixed-frame axis,90s total optimization budget. One affine candidate initialized from selected rigid,60s budget. Seed20261205, oneCPUthread; MattesMI32bins,10%deterministic samples, existing multiscale optimizer.
- Rigid selection uses fitMI only, keeping original if best. Affine requires finite inverse, positive determinant and all singular values0.85-1.15. Keep all arms; affine is exploratory, not automatically adopted for a small MI gain. Heldout MI/overlays are reporting only, not selection.

> #commentfromcodex: 2026-12-05 - Review limitation:the stated singular-value bounds allow a determinant of approximately0.614-1.521. Record actual determinant/volume scale and do not interpret this exploratory same-visit scanner/reference alignment as a biological tissue deformation or automatically adopt it because MI improves.
- Historical series/transform lineage remains unverified. Matching common grid or a better MI does not establish correct label transfer, true tissue correspondence or biological brain shift.

## Evaluation and gates frozen before execution

- Primary support readout per patient:PRE core fraction outside raw support, paired with saved anatomy>0 readout. Technical target>=99% core coverage; report all6 cases, no cohort CI with<8. This is not proof of complete brain-boundary validity.
- Exact ROI invariants:subset raw support and coverage; zero overlap with declared exclusion; outer-distance invariance to changing pathology; integer IDs preserved. Synthetic fixtures cover signed backgrounds including valid zero tissue, optional masks, affine mismatch, empty/disjoint lesions, internal holes, anisotropic distances/margins, rotation/translation and inverse mappings.
- Native:report each arm's fit/heldout negativeMI, determinant/singular values, sourceFOV fraction and fixed-reference three-plane overlays. >5% excluded fixed support or target pathology footprint ->coverageFAIL for that output. A singular/invalid map, nonfinite MRI, vanished label or source/hash mismatch fails explicitly. A superior MI alone never passes clinical alignment.

> #commentfromcodex: 2026-12-05 - Review suggestion before execution:compute native-FOV loss against the full fixed raw support and, separately, each nonempty original pathology footprint before fit-mask erosion/pathology exclusion. The denominator must not shrink to the fitting mask or the already-covered intersection. Empty pathology yields NA for that footprint, not perfect coverage; retain arm-specific coverage failures and all attempted starts/timeouts.
- Review six source PRE/POST support/exclusion figures and native candidates in three planes; preserve worse cases. Independent saved-output recomputation and exact source/config/test snapshots required.
- Engineering support replacement may be supported if all invariants/core checks hold and overlays support its role. Native outputs remain REVIEW_REQUIRED without anatomical validation. No promotion of U2, pressure/stiffness interpretation, learned collapse range or D3 reopening.
- Fail handling:ambiguous source support ->per-caseNA, never guessed threshold; missing/mismatched native ->keep support-only result and mark nativeNOT_RUN/FAIL; poor native alignment ->retain originals/candidates and reject adoption, no mask expansion to hide mismatch. FullRC and surviving-tissue-motion questions remain separate.

## Outputs and run evidence (complete after execution)

- New run only:qc/brain_support_roi_20261205_r1. PRE/POST raw support, envelope, known exclusions, remaining0/far10 ROIs, outer-distance proxy, optional pairedROI, native candidate MRI/FOV and same-grid source labels; immutable identity, per-case records, CSV and Vietnamese gallery/report.
- Implementation remains in new Python modules; no authoritative notebook logic. No changes to frozen compression_*.py, geometry_signal*.py, native_pilot*.py or historical source alignment scripts.
- Tests/run evidence/independent findings/decision:pending execution.

> #commentfromcodex: 2026-12-05 - Prospective review restriction:source-support reuse addresses the support-role error; it cannot by itself repair LV predictions, biased mirror references, missing postoperative cavity annotations or prove tissue motion. Keep those unresolved rather than interpreting improved core containment as general anatomical accuracy.


## Execution amendment before real pilot - 2026-12-05

The researcher explicitly requests execution on their Colab rather than local CPU/GPU. No realMRI/support/registration job for this new pilot has run locally. Implementation and small synthetic-fixture checks only are local; all patient-volume execution remains NOT_RUN until the researcher launches the notebook. No fixedGPU metadata or model authentication is needed; NumPy/SciPy/SimpleITK stages use CPU even in aGPU runtime.

- Default portable source_mode=export uses EXP-001 archived PRE/POST image,label,foreground,FOV arrays and the recorded PRE-derived frame. It preserves the supplied boolean supports, including valid zero-valued normalized tissue, rather than deriving a mask from clipped intensities. The POST target is already resampled into the PRE frame; do not apply its transform twice. Units/crop/normalization and original-source validation limits are recorded. Explicit original mode reads original NIfTI via manifest paths/backgrounds instead; modes are never mixed automatically per case.
- Build all24 aliases from the complete acceptedTRAIN split/policy before selecting fixedsix. Config freezes canonical JSON fingerprints (sort_keys,compactseparators,ensure_ascii=True) of manifest/split/policy, while recording raw hashes at runtime. This permits equivalent LF/CRLF JSON serialization, not altered roles/content. No manifest rebuilding or DICOM scan is needed for phase1.
- Prior local QC runs, anatomy baseline and decoded native files are optional. Source support/ROI phase runs from Drive EXP-001 exports alone. Native phase requires the six decoded MRI plus bound visit/series/source and initial mappings; absent inputs give NOT_AVAILABLE without blocking phase1 or inventing identity transforms. Export-mode POST initialization composes native-post pull with the already recorded PRE-to-POST source pull; original mode retains its own-visit reference.
- Notebook clones the fork at a reviewed code SHA, uses an isolated pinnedCPU backend, mounts approved Drive, calls Python functions/CLI, and writes local-runtime results then syncs through existing DriveRun API with serverMD5 confirmation. A new RUN_TAG is required for changed config/code/input bindings; verified same-run artifacts can resume. No manual code upload or local patient processing is required.

> #commentfromcodex: 2026-12-05 - Measured notebook workflow finding, not a data exclusion:the researcher's saved brain_support_roi_r1 notebook ran only preflight, with6/6 source patients READY and exit0. Support/native were NOT_RUN and0 PNGs was expected. The single PHASE default made Run-all stop at input validation. A mocked replay of the actual notebook phase cell reproduced the problem (2failed/2passed). Minimal correction within the approved workflow:separate preflight, support, optional native (off by default) and report cells, so Run-all processes support and shows the most advanced report snapshot. Preserve the saved notebook and existing run; keep the backend code SHA, all scientific thresholds/splits and source data unchanged. Acceptance:default calls preflight/support/report; optional native is between support/report; preflight failure stops subsequent calls. This does not assert that patient support/native processing has succeeded.

> #commentfromcodex: 2026-12-05 - Verification after the notebook-only correction:9focused workflow/Drive-mock tests passed in0.35s; Ruff passed. Actual reviewed notebook phase cells are replayed with a mocked runner, including default/support sequencing, optional native, early-stop on preflight failure and selecting a processed snapshot over a newer preflight snapshot. All9code cells parse, Vietnamese text is UTF-8, outputs are clear and no GPU metadata was added. Backend remains b9ac2c5a1ff74bfa8c78c6fa330c3062a913b2d9. The researcher's executed notebook is byte-preserved; full private evidence copy retained locally. MRI processing on Colab remains to be launched by the researcher.
- This amendment changes execution/source availability, not clinical meaning, thresholds, roles, baseline results or promotion rules. Native success and patient-level metrics must not be claimed before actual Colab results exist.

## Implementation verification and Colab handoff - 2026-12-05

- Implemented four CLI phases in new brain_support Python modules and a thin RHUH_GBM_Colab_brain_support_roi.ipynb. Isolated CPU requirements; Git commit pin; no accelerator metadata, Torch, model downloads or manual uploads. Existing DriveRun API handles output sync and recursive restore with server MD5. A matching notebook_run.json is explicitly permitted before the first scientific identity is created.
- Tested export and original-source paths, negative backgrounds/valid zero tissue, geometry and mm linkage, explicit original-mode optional-sidecar failure, fixed PRE denominators, independent saved-NIfTI pair-pull/coverage recomputation, native transform composition, full-support/per-label FOV, budget-stop reporting and mocked Drive recovery. 94 synthetic/mock/physical-transform tests passed in6.31s; Ruff passed. Notebook's six code cells parse, outputs are empty and accelerator metadata is absent.
- Independent review found missing original-mode provenance, optional baseline/sidecar coupling, overly limited paired-output verification and budget-stop ambiguity. These implementation issues were corrected before handoff, without changing scientific thresholds or frozen producer files. Source/core containment still does not validate healthy tissue, full cavity anatomy or clinical alignment.
- Real patient run ID:NOT_RUN. Source denominator planned6 patients/12 volumes; optional native planned3 patients/6 volumes. No new measured patient endpoint, baseline effect or CI exists. No new MRI/support/registration/model jobs were run on the researcher's local CPU/GPU. User launches Colab; no U2/D3 promotion or expensive training is authorized by this handoff.
- Output path is explicitly chosen by RUN_TAG at notebook launch under Drive RHUH-GBM/qc/RUN_TAG. Each report is an immutable snapshot reports/<content-hash>/ containing REPORT_vi.md, summary.csv, gallery.html and report.json. Missing native inputs remain NOT_AVAILABLE and cannot suppress source support results.
