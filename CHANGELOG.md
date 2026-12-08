# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.0] - 2026-12-08

The first release on PyPI (`pip install sigmutsel`). Every model of
the articles' production refits was fitted with a commit of this
release's history (`2e88197`), and each saved model records which.

### Changed
- `figures.comparison_with_observed(expected, observed, save=None,
  show=True)` saves to the path given in `save` and returns the figure.
  It saved to a fixed `../presentations/images/` when given a name
  (`fig_name_additional`, removed) and returned the R² (shown on the
  figure).
- `figures.plot_signature_correlations` runs on matplotlib 3.9 and
  later (it called the removed `cm.get_cmap`).
  `Model.plot_signature_correlations` takes `covariates=` (default the
  model's own), reads the signature matrix from the dataset rather
  than a fixed path under the MAF directory, and returns the figure
  and its two axes.
- `figures.plot_signature_profile` writes percent ticks with as many
  decimals as they need (whole percents made 0%, 0%, 1%, 1%, ... of a
  profile under 3%).
- `figures.plot_posteriors_vs_counts` takes `prob` (the interval's
  mass, default 0.94); `Model.plot_gamma_results` passes it on and
  returns the figure.
- `compute_channel_base_mus()` computes what it needs when it is not
  there, logged at INFO: the type rates (`compute_mu_taus`) and the
  merged baseline (`compute_base_mus`), tau-dependent unless an earlier
  call or the constructor chose otherwise (it raised before), so the
  recommended model is `Model(dataset)`, `assign_cov_matrix`,
  `compute_channel_base_mus()`. `estimate_site_weights()` computes the
  type rates too; on per-signature ones it raises `TypeError` (it
  raised `ValueError`).
- `build_full_dataset(regenerate_mutation_db=None)` is the default: the
  mutation database is built from the MAFs only if none is loaded, so
  the calls `run_two_pass_signature_decomposition` cleaned are kept
  (the default was `True`, which silently rebuilt them uncleaned
  unless `False` was passed). `True` still forces a rebuild, `False`
  still requires a loaded database; arguments meant for the rebuild
  are named in a warning when it is skipped.
- `gene_universe` defaults to `"wes_target"` in `build_full_dataset`
  and `generate_contexts_by_gene` (it was `"own_cohort"`, which drops
  the genes no tumor mutated and so inflates every rate);
  `generate_consequence_contexts_by_gene` defaults to the universe the
  dataset's contexts were built with, so the two tables cannot
  disagree. To reproduce a dataset built with the old
  default, pass `gene_universe="own_cohort"`. Datasets saved without a
  recorded universe still load as `"own_cohort"`, as they were built.

### Added
- A first-week tutorial, `tutorials/selection_in_hnsc.py` (rendered as
  `tutorials/selection_in_hnsc.md`): a public TCGA cohort (HNSC) from
  the GDC to rates per tumor and variant, gene, channel and variant
  gammas with their intervals, the selection call and its strength,
  and two projects (frequency is not selection; selection in smokers
  and never-smokers), with every step's runtime and memory.
- `download_tcga_data.download_project_maf_files(project, destination)`:
  a TCGA project's open MAFs from the GDC through gdcfetch, unpacked
  into one directory, without `gdc-client`.
- `setup.install_reference_genome` and step 10 of `sigmutsel-setup`:
  SigProfilerMatrixGenerator's GRCh38 genome (about 3 GB), which
  every dataset build needs (without it rates silently differ);
  `--skip-genome` leaves it out. Setup also builds the WES-target
  gene list (step 9), so `sigmutsel-check-data` is all found after it.
- `docs/api.md`, the API reference, generated from the code
  (`scripts/build_api_reference.py`; `tests/test_api_reference.py`
  checks it is current and that the tutorial's functions document
  their parameters, return value and an example).

### Fixed
- Importing or running SigProfilerAssignment and
  SigProfilerMatrixGenerator no longer changes the session:
  SigProfilerAssignment switched matplotlib to Agg (no figure showed
  in Jupyter afterwards) and SigProfilerMatrixGenerator configured
  the root logger at INFO (every library's INFO messages printed).
  sigmutsel imports and calls them inside
  `_global_state.keep_global_state`, which blocks the backend switch
  while they run (restoring it afterwards left Jupyter's inline
  figure display unregistered) and restores the root logger. A program
  that wants sigmutsel's INFO messages now configures logging itself
  (`logging.basicConfig(level=logging.INFO)`).
- `sigmutsel-setup --data-dir` sent some files to the package
  directory (paths are resolved at import): it now reruns itself
  with `SIGMUTSEL_DATA_DIR` set.
- Under a custom `SIGMUTSEL_DATA_DIR` the files bundled with the
  package (signature tables, gene lists) were missing, and
  `sigmutsel-setup` could not restore them: they are now found in the
  package when the data directory lacks them.
- `liftover.in_intervals` compared every position's chromosome with
  every key of the intervals (hundreds of RepeatMasker contigs): an
  HNSC dataset's first repeat exclusion ran over ten minutes in it;
  now one pass over the chromosomes (53x faster on 5M positions, the
  same result).
- `--keep-fasta-compressed` warns that a dataset build reads the
  uncompressed FASTA.
- Docstrings, tests and the bundled signature tables no longer name
  private downstream repositories or machines;
  `scripts/check_no_private_refs.py` checks every tracked file, not
  only Markdown.
- README, SETUP_GUIDE and TUTORIAL brought to the current API (the
  recommended settings, which several defaults are not).
- Indel hold-out for gamma: `MutationDataset.indel_db` (built from
  the dataset's MAFs by `build_indel_db`, via
  `load_maf_files.read_coding_indels`; manifest version 9) holds the
  non-silent coding insertions and deletions, and
  `estimate_gamma(hold_out_indel=True)` leaves a tumor with one in a
  gene out of that gene's and its variants' absent sets, recorded as
  `n_tumors_held_out_indel`. With the same-gene hold-out, a variant's
  absent set is then cancereffectsizeR's, except that tumors whose
  only hit in the gene is synonymous stay in.
- `presence_clip` (`estimate_gamma_from_mus`, `Model.estimate_gamma`):
  False scores the exact likelihood (`log_absence_probability`)
  instead of clipping P(present) at 1e-12, which caps an absent
  tumor's cost at 27.6 nats. With no dispersion, no mu cut and
  `absence_floor=0` the likelihood is then cancereffectsizeR's
  `sswm_lik`, and the MAP its maximum-likelihood estimate (tested in
  `tests/test_ces_parity.py`).
- Spectrum shrinkage (`spectrum_shrinkage`): each tumor's per-type
  spectrum is the signature reconstruction shrunk toward the
  cohort's passenger pool with a 10% share of SBS5 (`kappa_1`), then
  the tumor's own passenger counts shrunk toward that (`kappa_2`).
  Every type keeps a positive rate, and high-burden tumors follow
  their own spectrum. The kappas are per-cohort parameters, chosen on
  held-out mutations (`heldout_spectrum_scores`, `select_kappas`,
  with a nested cross-validation over tumors that reports the
  choice's optimism), stored with the dataset
  (`MutationDataset.set_spectrum_shrinkage`, manifest version 8) and
  applied by `Model.compute_mu_taus`
  (`Model.baseline_spectrum_shrinkage` records them).
- Genes with incomplete covariates get a rate instead of being
  dropped. With a PCA-reduced covariate matrix, such a gene is
  projected onto the complete genes' components from the covariates
  it has (`utils.project_onto_pca`; a missing standardized value is
  the column mean) and shifted by one fitted factor per covariate
  block it misses (`Model.estimate_fallback_shifts`,
  `estimate_rg.fit_fallback_shifts`), fitted after, and without
  changing, the complete genes' coefficients. `assign_cov_matrix`
  takes the column-to-block map as `missing_blocks`; the affected
  genes are `Model.covariate_fallback_genes`, and their `r_g`, the
  channel offset and the mu-posterior draws all apply. Gamma fits
  record `covariate_fallback` and `covariate_fallback_blocks` in
  `posterior.attrs`. Without PCA the fallback is the baseline rate.
- `MutationDataset.counts_by` cross-tabulates per-variant or
  per-gene tumor counts against a caller-supplied grouping of the
  tumors, in counts or in per-group prevalence.
- `estimate_gammas.presence_probability` exposes the link from
  gamma to P(present) as its own function, and
  `estimate_gamma_from_mus(presence_model=...)` replaces it.
- Compound variants: `compound_variants.define_compound_variants`
  groups variants by annotation columns and genomic proximity, and
  `Model.estimate_gamma_compound` fits one shared gamma over a
  group (rates summed, presence ORed).
- Gamma fits now record how many tumors they used --
  `n_tumors_with` / `_without` / `_included` / `_excluded` /
  `_held_out` in `posterior.attrs`, tabulated by
  `Model.gamma_sample_accounting()`.
- `signature_attribution.compute_signature_probabilities` returns
  the full per-mutation, per-signature attribution frame (the
  breakdown behind the existing gene-level and summed-mass
  functions).
- `signature_attribution.compute_signature_effect_shares` and
  `Model.signature_effect_shares` compute the share of a cohort's
  selection attributable to each signature -- attribution weighted
  by each unit's gamma, normalized per tumor and averaged over
  tumors -- against the signatures' plain source shares.
- Saved datasets and models now record their provenance: the
  `sigmutsel` version and git commit that wrote them (warned about
  on load if the running build differs), and a `run_history` of the
  calls that produced them, exposed as
  `MutationDataset.run_history` / `Model.run_history`. Manifest
  schema versions bumped accordingly (dataset 3 -> 4, model 1 -> 2);
  manifests written before this load unchanged.

### Changed
- `Model.aggregate_signatures` now raises `TypeError` (was
  `ValueError`) when `base_mus` isn't signature-separated -- it's a
  type check, not a value check. Callers catching `ValueError`
  specifically from this method should catch `TypeError` instead.

### Fixed
- Per-type rates for a gene without covariates (the basis of its
  variant rates) omitted the non-synonymous channel's `delta`
  offset.

## [0.1.1] - 2025-12-24

### Fixed
- Fixed signature class to variant type mapping in MAF file processing
- SBS, DBS, and RNA-SBS signature classes now correctly map to SNP, DBP variant types
- Resolved "'NoneType' object is not subscriptable" error when using signature_class="SBS"

## [0.1.0] - 2025-12-24

### Added
- Initial release
- Core functionality for mutation rate estimation
- Selection coefficient inference
- Multi-signature support
