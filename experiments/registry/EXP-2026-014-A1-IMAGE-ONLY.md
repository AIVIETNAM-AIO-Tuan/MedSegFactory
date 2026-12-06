# EXP-2026-014-A1-IMAGE-ONLY — Isolate the image generator from joint mask synthesis

## Identifiers and authorization

- Date: 2026-12-06. Owner: researcher; implementation: Codex.
- Status: IMPLEMENTATION AUTHORIZED, GPU RESULT NOT RUN.
- User request: train only the image branch and inspect whether images become normal.
- RQ1 diagnostic; parent: EXP-2026-014-A1-TEXT3D-PILOT, completed `gpu_main_r3`.
- Reference implementation: `37c289b0f34fd5ebfb5ed587c0b39ba076f097cb`; r3 actually ran `6e68c9a4547af39ed93867143733c570b99b5f2b`.
- New notebook and new run directory only. Preserve all completed runs and executed notebooks.

## Hypothesis, null, and intervention

Removing joint image-mask attention (JCA) and mask denoising supervision may reduce the gray/noisy edited-region failure seen in r3. The null is that the failure persists because initialization, insufficient adaptation, spatial supervision, encoding, or other image-generator limitations dominate. This tests the combined contribution of mask generation/JCA; it does not separate the two mechanisms or prove that MSF itself is unsuitable.

Train **one arm I12**: the same 12 input channels as H12 (`noisy MRI[4] + clean PRE latent[4] + PRE label fractions[3] + SDF[1]`), but **no noisy mask rows, no mask output, no mask denoising loss and no cross-stream attention**. Retain text conditioning, real POST MRI denoising targets, PRE conditions, K1 initialization, dataset, sampler and source initialization. PRE labels remain legitimate conditioning; this is not an image-without-any-label-prior experiment.

> #commentfromcodex: 2026-12-06 — Source inspection finding, not a GPU result: the vendored transformer adds `attn_output` outside its `dual_attention` conditional. Setting that flag false would reuse an earlier attention output. Instead replace each verified JCA `attn3` residual contribution with a parameter-free zero-output module, retaining the branch flag. Validate all replacements, remove JCA parameters, and test actual small vendored UNets at batch sizes 1 and 3. Do not modify the historical transformer implementation.

Convert **after** loading K1 and expanding input channels. K1's retained image weights have previously seen joint training: this is an image-only continuation ablation, not training an independent image architecture from scratch. At reload, convert the architecture before strict-loading I12 weights. Inference uses only PRE, PRE labels, a declared hypothetical scenario and random noise; POST is accessed afterward for evaluation, never for inference.

## Frozen matched recipe

- Same 24 accepted RHUH TRAIN patients, frozen split/policy and exact export hashes; no validation/test patient or LUMIERE addition.
- Same private TRAIN bundle; 19 supplied training anchors and 5 missing-anchor zero-channel sentinels. No new anchor fitting or case exclusion.
- Legacy weak cavity reference may only define the **unchanged slice sampling pools**. Do not encode it as a target, feed it to the model, score it as cavity truth, or use it during inference.
- Real POST image VAE posterior mean/log-variance only. PRE image latent, PRE mask fractions, SDF and image text embeddings cached locally once. No mask VAE target cache.
- K1_r1 step1000, verified original-author checkpoint; VAE/CLIP frozen. Existing tested dependency pins and gradient-checkpoint compatibility helper.
- 500 optimizer updates; checkpoints at250/500; AdamW lr1e-5, weight decay0.01; microbatch2 x accumulation10 = effective20; seed2026; original patient/class-balanced sampling and prompt dropout. No separate overfit run, loss additions or clipping changes.
- Loss = **0.5 x mean image epsilon MSE**. Original global loss is `(image_MSE + mask_MSE)/2`; this preserves the image term coefficient. Log both raw image MSE and optimized loss. Historical total joint losses are not numerically comparable with image-only losses.
- Same source fill f=0.5, q=1, margin5mm, SDF clip10mm, crop192mm, output512px, cell8, ramp10mm, halo2, clipping limit5%.
- Same inference t_start501, DDIM configured50 steps and its corresponding suffix, CFG7.5, AR(1) rho0.9 and image-noise seed11. Same initial image innovations as the dual-stream path, verified by test. No z-TV in either r3 reference or I12: adding it now would confound this ablation. This does not abandon z-TV for a later quality experiment.
- No dummy mask half-batch. CFG duplicates image rows only. Source anchoring uses the original noise at every step. Raw and composed MRI saved separately.
- T16 (declared rET present), T15 (declared absent), scenarios zero/requested; default requested +10mm superior. Both are TRAIN diagnostics, not generalization evidence.
- Use the user's Colab GPU, no fixed GPU model metadata. Full optimizer/cache stay local; compact250/500 weights and results publish by groups using shared Drive inventory. No capacity/probe checks or per-step Drive writes.

## Evaluation and controls

Always show real PRE, registered real POST, filled initialization, I12 raw output, and I12 composed output at the same three physical planes and display window. Where completed r3 is available, include H11/H12 at the same planes. Use the same source/family/hash/affine checks; baseline absence is explicit, not filled by screenshot numbers.

Primary purpose is a **diagnostic comparison of edited MRI appearance**, not a clinical-quality claim. Report per-case normalized MAE and axial-window SSIM on the same historical common-core ROI (minimum500 voxels, excluded coverage <=5%; otherwise NA with reason), differences versus PRE-copy, fill and H12. Requested-to-real-POST numbers are descriptive counterfactual comparisons; an alternative scenario need not reproduce the actual operation.

Inspect raw as well as composed images for gray homogeneous fill, noise/stripes, cavity-like structure, bright rims and apparent residual enhancement. Score outside-edit changes separately; composition's exact preservation is mechanical and is not evidence of learned anatomy preservation. Store finite values and aligned NIfTI, with composed preservation <=1e-6 outside zero-weight region as an engineering invariant.

**Dice and segmentation FP are NA for I12 because it does not generate a label.** Do not fabricate an all-zero mask. No cavity Dice without trusted cavity GT; a visually dark region alone does not establish a cavity. MAE/SSIM alone cannot certify realistic tissue or rET.

There are two TRAIN patients and one seed, so no pooled confidence interval, generalization claim, clinical acceptance rate, or PROMOTE decision. Record a diagnostic signal only if quality improves coherently in the raw images and the paired reference readouts without a preservation violation. Mixed evidence is INCONCLUSIVE. Persistent gray/noisy regions despite a technically verified image-only path reject the claim that simply removing the mask path is sufficient; they do not prove masks have no influence. A positive result motivates a replicated controlled follow-up, not replacement of the paired-image-mask objective.

## Pre-GPU verification and failures

Tests must cover actual tiny vendored UNet forward/backward with odd/single-image batches, no JCA invocation or mask parameters, finite image gradients, exact loss coefficient, strict checkpoint reload, frozen conditions, DDIM suffix/anchoring, image-noise matching, preprocessing/exposure contracts, source hashes, no target-MRI inference dependency, NIfTI geometry, NA metrics and report rendering. Use CPU fixtures; do not call them a full checkpoint or Colab GPU run.

Stop and save evidence on nonfinite loss/gradients, incompatible checkpoints or altered split/source hashes. Do not silently reduce steps, substitute a different model, skip cases, change shape/geometry, or overwrite an existing run. Drive publication failures leave local files pending and visible; they do not silently erase training results. Missing old r3 outputs permit a self-contained I12 run but its report must state that the historical paired comparison is unavailable.

## Amendment 2026-12-06: paired z-TV inference comparison

Researcher approved adding z-TV to this notebook after the image-only ablation was delivered. The original I12 training recipe and OFF sampler remain unchanged. This amendment adds a **generation-only** comparison from one saved I12 step500 checkpoint; it must not retrain I12 or overwrite its run.

- Hypothesis: in-loop z-TV reduces inter-slice variation in the edited MRI. Null: it gives no useful reduction or only blurs tissue/rET. It is not proposed as a proven remedy for the gray-region appearance failure.
- Generate OFF and ON anew in the same runtime for T16/T15, zero/requested, seed11: eight planned outputs. Each pair uses identical checkpoint, source, PRE conditions, SDF, text, AR(1) rho0.9 innovations and DDIM suffix. Reuse the parent's saved command/config, not newly edited notebook text.
- Reuse EXP-2026-013's float32 TVStep/TV proximal solver on the full image-latent Z sequence after CFG epsilon prediction and before every DDIM step. No mask stream. Freeze lambda=0.025 (the weaker previous grid value), tau=sigma=0.24, theta=1, tolerance=1e-4, cap1000. This is an engineering setting, not a clinically validated optimum.
- Calibrate four channel scales once from the same24 frozen TRAIN **PRE** images only, using the existing equal-patient IQR/1.349 rule, seed20261203, up to4096 cells/patient, floor0.001. Save scale and source hashes; no POST, validation or test fitting. Frozen VAE encoding is inference, not retraining.
- TV support follows the **requested intervention envelope R_valid**, eroded1mm, intersected with PRE support/crop coverage and edit weight1. A latent cell requires all8x8 pixels eligible; edges join consecutive1mm slices only. This adapts the old core-only support to the displaced scenario and does not require containing legacy C_ref. No POST-derived cavity/rET protection is available. This limitation makes the detail/bright-structure check mandatory.
- Save OFF/ON raw and composed NIfTI separately, support/edge counts, solver logs and input hashes. No eligible edges means NO_TV_EDGES (no smoothing performed), not evidence of improvement. A nonconvergent solve fails that output with its logs; never silently return OFF under an ON label.
- Show PRE, POST, fill, OFF/ON raw and OFF/ON composed on the same three physical planes. Report the existing descriptive MAE/SSIM, paired changes, Z roughness and in-plane detail on one fixed common ROI; denominators/NA reasons explicit. Dice remains NA because I12 has no generated labels. Outside-edit composition tolerance remains1e-6.
- Acceptance is technical completion with matched inputs, finite geometry-valid outputs and preservation; quality remains a two-TRAIN-patient, one-seed diagnostic. A reduction in Z roughness accompanied by lost in-plane detail/bright structure is not a success. No held-out claim or promotion and no strength selection from these two cases.
- Notebook supports skipping training and loading an existing I12 run from Drive into a new immutable TV_RUN_TAG. Shared Drive inventory, grouped publication, no capacity checks. CPU fixture tests before delivery; actual GPU synthesis is for the user's Colab.

> #commentfromcodex: 2026-12-06 — Approved extension, not a measured improvement: OFF is kept as the original image-only ablation; ON tests smoothing separately with the same learned weights. TV cannot establish cavity/rET realism or replace visual inspection.

Verification of this amendment: **88 CPU tests PASS** (80 regression/model/runner/launcher tests in63.35s; 8 review tests in53.27s), Ruff PASS. The OFF sampler matches the unchanged historical sampler's image arithmetic on fixtures. Actual TV proximal solves, full-Z CFG-to-TV-to-DDIM ordering, support-local changes, outside anchoring, cap failures and no-edge identity are covered. The actual eight-output family/support/NIfTI/export producer-to-reader path was exercised with mocked neural/calibration execution; its phantom gallery was visually checked. This is not eight patient generations. Review caught and corrected the distinction between prepared support READY, solved TV SOLVED and no-edge internal/outer statuses. Saved-checkpoint loading, parent immutability and no-training execution are covered. No Colab GPU synthesis or measured patient-quality improvement was run here.

## Original image-only implementation evidence

> #commentfromcodex: 2026-12-06 — Implementation verified on CPU fixtures, not a synthesis-quality result. Five new Python modules implement image-only conversion/loss/sampling, MRI-only caching, training/export, Colab launch and CPU review. The notebook is a thin caller. No historical model code, dataset, split, completed run or executed notebook was changed.

- **48 focused CPU tests PASS in29.50s; Ruff PASS**, with Diffusers0.40.0 and Transformers5.17.0. Tests use Python3.11/local Torch, not the full Python3.13 Colab/GPU runtime.
- Actual small vendored UNet forward/backward at B1/B3, checkpointing on/off, no JCA invocation, retained-parameter equality, strict reload, one real optimizer update, finite-gradient stop, coefficient0.5 and26-step501 suffix verified. A mocked500-update fixture checks10000 exposures/checkpoints, not500 real GPU optimizer steps.
- Same historical image-noise innovations verified. Training posterior/noise/timestep draws differ in the single-stream path. VAE encoding microbatches also differ; no claim of bit-identical GPU conditioning latents.
- The pre-training sampler audit stops before model construction if an available H12 record has different draws/tallies. Invalid command/flag combinations stop before training. Existing r3 runtime files are reused before fetching Drive output arrays.
- Actual family/export producer-to-reviewer integration verified, including arrays, affine, physical units and hashes. It caught and fixed the extra `family.json.exports` field mismatch before delivery. Phantom comparison figure visually inspected; it is not patient evidence.
- CPU fixtures also cover frozen config, immutability, no quota/probe calls, optional-baseline absence, failure persistence, unavailable ROI metrics, and absence of fabricated output labels/Dice.
- Private test archive and JUnit are retained under `data/_runtime/`; tests remain Git-ignored as requested. No data, checkpoint or generated volume is published to Git.
- New GPU training, paired image-quality effect, and clinical review: **NOT RUN**. Use a new `image_only_r1` run in the delivered Colab notebook.
