"""Data models for mutation rate analysis."""

import contextlib
import inspect
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import provenance
from .provenance import record_call

logger = logging.getLogger(__name__)

# The consequence channels a gene gamma can be scored on, and the call
# channels (channel_universe.CHANNELS) each one counts. "nonsyn" is the
# gene gamma as always; "plof" pools nonsense and essential splice
# (predicted loss-of-function, pLoF: an essential-splice change need
# not truncate the protein, so "truncating" is avoided in the docs);
# "syn" is a negative control, expected near 1; "esyn" is the exon-end
# synonymous sites, which can act through splicing.
GAMMA_CHANNELS = {
    "nonsyn": ("mis", "non", "spl"),
    "mis": ("mis",),
    "plof": ("non", "spl"),
    "non": ("non",),
    "spl": ("spl",),
    "syn": ("syn",),
    "esyn": ("esyn",),
}
# Channels whose rate carries no delta_intercept (it is the
# non-synonymous channel's offset) and whose gamma holds no tumor out.
_SILENT_GAMMA_CHANNELS = ("syn", "esyn")


def _gamma_posterior_draws(result):
    """Flatten a gamma result's posterior draws to a 1-D array."""
    if hasattr(result, "posterior"):
        return np.asarray(result.posterior["gamma"]).reshape(-1)
    return np.atleast_1d(np.asarray(result, dtype=float))


def _gamma_point_estimate(result, statistic):
    """Reduce a gamma result to a single selection intensity."""
    draws = _gamma_posterior_draws(result)
    return float(
        np.mean(draws) if statistic == "mean" else np.median(draws)
    )


def _gamma_draws(result, n_draws, rng):
    """Resample `n_draws` gammas from a posterior."""
    draws = _gamma_posterior_draws(result)
    return rng.choice(draws, size=n_draws, replace=True)


@dataclass(repr=False)
class MutationDataset:
    """Container for mutation and variant data.

    This class groups all the raw data that is shared across
    different models. Most data is lazy-loaded since not all
    analyses require it.

    Attributes
    ----------
    location_maf_files : str or Path
        Path to directory containing raw MAF files.
    signature_class : str, default "SBS"
        COSMIC signature class. Must be one of:
        - "SBS": Single base substitution signatures
        - "DBS": Doublet base substitution signatures
        - "ID": Insertion/deletion signatures
        - "CN": Copy number signatures
        - "SV": Structural variant signatures
        - "RNA-SBS": RNA single base substitution signatures
    source_maf : str or pathlib.Path, optional
        Path to a single multi-sample MAF file. If provided and
        ``location_maf_files`` does not yet contain per-sample
        ``.maf`` files, the file is split automatically on
        dataset creation. Skipped if per-sample files already
        exist.
    mutation_db : pd.DataFrame or None
        Mutation database with individual mutation records.
        Columns include: gene, tumor_sample_barcode,
        ensembl_gene_id, chromosome, position, variant, etc.
        Lazy-loaded via generate_mutation_db() or load_dataset().
    genes_present : pd.DataFrame or None
        Binary matrix (genes × samples) indicating which genes
        are mutated in which samples. Lazy-loaded.
    genes_present_non_silent : pd.DataFrame or None
        Same as genes_present but for non-silent mutations
        only. Lazy-loaded.
    genes_present_silent : pd.DataFrame or None
        Same as genes_present but for silent (synonymous)
        mutations only -- the other half of the consequence split,
        and the one that stays selection-free in driver genes too.
        Lazy-loaded.
    genes_counts_silent, genes_counts_non_silent : pd.DataFrame or None
        The same two matrices *before* they are censored to 0/1:
        mutation counts per gene per sample. Presence is a censored
        count, and the censoring throws away most of the information
        precisely in the hypermutated samples that carry most of a
        cohort's mutation mass. Lazy-loaded.
    variant_db : pd.DataFrame or None
        Table of unique variants annotated with genomic context
        and mutation types. Lazy-loaded via generate_variant_db()
        or load_dataset().
    variants_present : pd.DataFrame or None
        Binary matrix (variants × samples) indicating which variants
        are present in which samples. Lazy-loaded.
    sig_assignments : pd.DataFrame or None
        Signature assignment matrix (samples × signatures) from
        COSMIC signature decomposition. Each value represents the
        number of mutations attributed to each signature in each
        sample. Lazy-loaded via run_signature_decomposition().
    signature_matrix : pd.DataFrame or None
        Normalized signature matrix (mutation types × signatures)
        from COSMIC signature decomposition. Each column represents
        a signature and sums to 1, showing the probability
        distribution over mutation types for that signature.
        Automatically loaded after run_signature_decomposition().
    contexts_by_gene : pd.DataFrame or None
        Trinucleotide context counts by gene (genes × contexts). Each
        value represents the count of a specific trinucleotide context
        in a gene's coding sequence. Lazy-loaded via
        generate_contexts_by_gene(), whose `gene_universe` argument
        controls which genes are included ("wes_target", the
        default: the genes in the mutation database and MC3's TCGA
        WES-target gene set, the right denominator for a gene's share
        of a tumor's mutations; "own_cohort": the genes in the
        mutation database only, which inflates every rate). These values are needed to compute later the
        probability that a mutation of a certain type lands on a
        gene. Thus, gene mutation rates can only be obtained for
        genes with this information, and so the index of
        contexts_by_gene is the maximal scope of the analysis.
    contexts_by_gene_syn, contexts_by_gene_nonsyn : pd.DataFrame or None
        Consequence-split opportunity counts (genes × 96 canonical SBS
        types): the synonymous and non-synonymous share of the same
        opportunities `contexts_by_gene` counts, so that
        ``syn[τ] + nonsyn[τ] == contexts_by_gene[context(τ)]`` for
        every type τ -- unless a germline mask is set, when the left
        side is smaller and is :attr:`type_opportunity`. SBS-only (see
        generate_consequence_contexts_by_gene()) and lazy-loaded --
        nothing in the default pipeline populates or consumes them
        yet.
    signature_reference_genome : str or None
        Reference genome (same as genome_build) used when generating
        mutational matrices for signature decomposition. Populated
        when run_signature_decomposition() succeeds.
    signature_exome : bool or None
        Whether exome-normalized signatures were used during
        decomposition. Populated when run_signature_decomposition()
        succeeds.
    signature_cosmic_version : float or None
        COSMIC signature release used during decomposition. Populated
        when run_signature_decomposition() succeeds.
    signature_genome_build : str or None
        Genome build passed to signature decomposition. Populated when
        run_signature_decomposition() succeeds.

    Parameters
    ----------
    location_maf_files : str or Path
        Directory of per-tumor ``.maf`` files (one per tumor;
        select TCGA's with
        :func:`~sigmutsel.tcga_sample_selection.select_tcga_maf_files`).
    signature_class : str, default "SBS"
        COSMIC signature class (see Attributes). The rate model and
        selection estimates are built on SBS.
    source_maf : str or Path, optional
        One multi-tumor MAF to split into ``location_maf_files``.

    Examples
    --------
    The recommended build (each step explained in the tutorial,
    ``tutorials/selection_in_hnsc.md``):

    >>> from sigmutsel import MutationDataset
    >>> from sigmutsel.qc import load_repeat_intervals
    >>> from sigmutsel.setup import download_repeatmasker_bed
    >>> dataset = MutationDataset("hnsc/all_maf_files", signature_class="SBS")
    >>> dataset.generate_mutation_db(
    ...     qc_mode=True,
    ...     qc_kwargs={"repeat_intervals": load_repeat_intervals(
    ...         download_repeatmasker_bed("hg38"))},
    ...     germline_mask_af=1.5e-4)
    >>> dataset.run_two_pass_signature_decomposition(
    ...     exclude_signature_subgroups="HNSC", treatment_naive=True,
    ...     genome_build="GRCh38", exome=True, cosmic_version=3.6,
    ...     treatment_load_threshold=0.2,
    ...     prevalence_override_min_fraction=0.15)
    >>> dataset.build_full_dataset()  # keeps the cleaned calls
    >>> dataset.save_dataset("hnsc/HNSC_dataset")
    >>> dataset.n_samples, len(dataset.model_db)
    (392, 59453)
    """

    location_maf_files: str
    signature_class: str = "SBS"
    source_maf: str | None = None

    # Lazy-loaded attributes
    _mutation_db: pd.DataFrame = None
    _genes_present: pd.DataFrame = None
    _genes_present_non_silent: pd.DataFrame = None
    _genes_present_silent: pd.DataFrame = None
    _genes_counts_silent: pd.DataFrame = None
    _genes_counts_non_silent: pd.DataFrame = None
    _variant_db: pd.DataFrame = None
    _variants_present: pd.DataFrame = None
    _sig_assignments: pd.DataFrame = None
    _signature_matrix: pd.DataFrame = None
    _signature_reference_genome: str | None = None
    _signature_exome: bool | None = None
    _signature_cosmic_version: float | None = None
    _signature_genome_build: str | None = None
    _contexts_by_gene: pd.DataFrame = None
    _contexts_by_gene_gene_universe: str | None = None
    _contexts_by_gene_syn: pd.DataFrame = None
    _contexts_by_gene_nonsyn: pd.DataFrame = None
    _contexts_by_gene_mis: pd.DataFrame = None
    _contexts_by_gene_non: pd.DataFrame = None
    _contexts_by_gene_spl: pd.DataFrame = None
    _contexts_by_gene_esyn: pd.DataFrame = None
    _gene_transcripts: pd.DataFrame = None
    _channel_universe: dict | None = None
    _spectrum_shrinkage: dict | None = None
    _sample_qc_flags: pd.DataFrame = None
    _multi_base_db: pd.DataFrame = None
    _homdel_db: pd.DataFrame = None
    _indel_db: pd.DataFrame = None
    _qc_ledger: pd.DataFrame = None
    _assay_table: pd.DataFrame = None
    dataset_directory: str | None = field(
        default=None, init=False, repr=False
    )
    _run_history: list = field(
        default_factory=list, init=False, repr=False
    )

    def __post_init__(self):
        """Split source MAF or warn if MAF directory is empty."""
        maf_dir = Path(self.location_maf_files)
        maf_files_exist = maf_dir.exists() and any(
            maf_dir.glob("*.maf")
        )

        if self.source_maf is not None:
            from sigmutsel.split_maf_file import split_maf_file

            split_maf_file(self.source_maf, maf_dir)
        elif not maf_files_exist:
            logger.warning(
                f"No .maf files found in {maf_dir}. "
                "If you have a single multi-sample MAF file, "
                "pass it as source_maf='path/to/file.maf' "
                "when creating the dataset."
            )

    def __repr__(self):
        """Show loaded status of lazy attributes (custom repr)."""
        loaded = []
        if self._mutation_db is not None:
            loaded.append(
                f"mutation_db: {self._mutation_db.shape[0]} rows"
            )
        if self._genes_present is not None:
            loaded.append(
                f"genes_present: {self._genes_present.shape}"
            )
        if self._genes_present_non_silent is not None:
            loaded.append(
                f"genes_present_non_silent: "
                f"{self._genes_present_non_silent.shape}"
            )
        if self._genes_present_silent is not None:
            loaded.append(
                f"genes_present_silent: "
                f"{self._genes_present_silent.shape}"
            )
        if self._genes_counts_silent is not None:
            loaded.append(
                "genes_counts_silent/non_silent: "
                f"{self._genes_counts_silent.shape}"
            )
        if self._variant_db is not None:
            loaded.append(
                f"variant_db: {self._variant_db.shape[0]} variants"
            )
        if self._variants_present is not None:
            loaded.append(
                f"variants_present: {self._variants_present.shape}"
            )
        if self._sig_assignments is not None:
            loaded.append(
                f"sig_assignments: {self._sig_assignments.shape}"
            )
        if self._signature_matrix is not None:
            loaded.append(
                f"signature_matrix: {self._signature_matrix.shape}"
            )
        if self._contexts_by_gene is not None:
            loaded.append(
                f"contexts_by_gene: {self._contexts_by_gene.shape}"
            )
        if self._contexts_by_gene_syn is not None:
            loaded.append(
                "contexts_by_gene_syn/nonsyn: "
                f"{self._contexts_by_gene_syn.shape}"
            )
        if self._sample_qc_flags is not None:
            loaded.append(
                f"sample_qc_flags: {self._sample_qc_flags.shape[0]} "
                "samples"
            )

        loaded_str = "\n  ".join(loaded) if loaded else "None"

        return (
            f"MutationDataset(\n"
            f"  signature_class={self.signature_class!r}\n"
            f"  location_maf_files={self.location_maf_files!r}\n"
            f"  loaded_data:\n  {loaded_str}\n"
            f")"
        )

    def save_dataset(self, directory, overwrite=False):
        """Persist loaded dataset artifacts to a directory.

        Parameters
        ----------
        directory : str or Path
            Where to write the dataset.
        overwrite : bool, default False
            Replace an existing dataset without asking. The default
            prompts interactively, which is right at a console but
            hangs an unattended pipeline -- pass True from scripts,
            mirroring :meth:`Model.save_model`.

        Returns
        -------
        None

        Examples
        --------
        >>> dataset.save_dataset("hnsc/HNSC_dataset")
        >>> dataset.save_dataset("hnsc/HNSC_dataset", overwrite=True)
        """

        directory = Path(directory)
        manifest_path = directory / "dataset_manifest.json"

        if manifest_path.exists() and not overwrite:
            response = (
                input(
                    f"Dataset already exists at {directory}. "
                    "Overwrite? [y/N]: "
                )
                .strip()
                .lower()
            )
            if response not in {"y", "yes"}:
                raise FileExistsError(
                    f"Dataset directory {directory} already exists."
                )

        directory.mkdir(parents=True, exist_ok=True)

        data_specs = [
            (
                "mutation_db",
                "_mutation_db",
                "mutation_db.parquet",
                "parquet",
            ),
            (
                "genes_present",
                "_genes_present",
                "genes_present.parquet",
                "parquet",
            ),
            (
                "genes_present_non_silent",
                "_genes_present_non_silent",
                "genes_present_non_silent.parquet",
                "parquet",
            ),
            (
                "genes_present_silent",
                "_genes_present_silent",
                "genes_present_silent.parquet",
                "parquet",
            ),
            (
                "genes_counts_silent",
                "_genes_counts_silent",
                "genes_counts_silent.parquet",
                "parquet",
            ),
            (
                "genes_counts_non_silent",
                "_genes_counts_non_silent",
                "genes_counts_non_silent.parquet",
                "parquet",
            ),
            (
                "variant_db",
                "_variant_db",
                "variant_db.parquet",
                "parquet",
            ),
            (
                "variants_present",
                "_variants_present",
                "variants_present.parquet",
                "parquet",
            ),
            (
                "sig_assignments",
                "_sig_assignments",
                "sig_assignments.parquet",
                "parquet",
            ),
            (
                "signature_matrix",
                "_signature_matrix",
                "signature_matrix.parquet",
                "parquet",
            ),
            (
                "contexts_by_gene",
                "_contexts_by_gene",
                "contexts_by_gene.csv",
                "csv",
            ),
            (
                "contexts_by_gene_syn",
                "_contexts_by_gene_syn",
                "contexts_by_gene_syn.csv",
                "csv",
            ),
            (
                "contexts_by_gene_nonsyn",
                "_contexts_by_gene_nonsyn",
                "contexts_by_gene_nonsyn.csv",
                "csv",
            ),
            (
                "contexts_by_gene_mis",
                "_contexts_by_gene_mis",
                "contexts_by_gene_mis.csv",
                "csv",
            ),
            (
                "contexts_by_gene_non",
                "_contexts_by_gene_non",
                "contexts_by_gene_non.csv",
                "csv",
            ),
            (
                "contexts_by_gene_spl",
                "_contexts_by_gene_spl",
                "contexts_by_gene_spl.csv",
                "csv",
            ),
            (
                "contexts_by_gene_esyn",
                "_contexts_by_gene_esyn",
                "contexts_by_gene_esyn.csv",
                "csv",
            ),
            (
                "gene_transcripts",
                "_gene_transcripts",
                "gene_transcripts.csv",
                "csv",
            ),
            (
                "sample_qc_flags",
                "_sample_qc_flags",
                "sample_qc_flags.parquet",
                "parquet",
            ),
            (
                "multi_base_db",
                "_multi_base_db",
                "multi_base_db.parquet",
                "parquet",
            ),
            (
                "homdel_db",
                "_homdel_db",
                "homdel_db.parquet",
                "parquet",
            ),
            (
                "indel_db",
                "_indel_db",
                "indel_db.parquet",
                "parquet",
            ),
            (
                "qc_ledger",
                "_qc_ledger",
                "qc_ledger.parquet",
                "parquet",
            ),
            (
                "assay_table",
                "_assay_table",
                "assay_table.parquet",
                "parquet",
            ),
        ]

        saved_files = {}

        for public_name, private_name, filename, fmt in data_specs:
            value = getattr(self, private_name)
            if value is None:
                continue

            file_path = directory / filename
            file_path.parent.mkdir(parents=True, exist_ok=True)

            if fmt == "parquet":
                # Convert list columns to JSON strings for parquet compatibility
                value_to_save = value.copy()
                for col in value_to_save.columns:
                    if (
                        value_to_save[col]
                        .apply(lambda x: isinstance(x, list))
                        .any()
                    ):
                        value_to_save[col] = value_to_save[col].apply(
                            lambda x: (
                                json.dumps(x)
                                if isinstance(x, list)
                                else x
                            )
                        )
                value_to_save.to_parquet(file_path)
            elif fmt == "csv":
                value.to_csv(file_path)
            else:
                raise ValueError(
                    f"Unsupported format {fmt} for {public_name}"
                )

            saved_files[public_name] = {
                "filename": filename,
                "format": fmt,
            }

        manifest = {
            # Bumped 2 -> adds sample_qc_flags (see the L_low
            # low-burden-correction plan); 3 -> adds the optional
            # consequence-split opportunity tables
            # (contexts_by_gene_syn/nonsyn). Not read/validated on
            # load -- documentary only, so an old manifest (version
            # 1, no sample_qc_flags file) still loads fine, and a
            # version-3 manifest without the split tables is the
            # normal case, not a defect. 4 -> adds the provenance
            # stamp and run_history, which *are* read on load, by
            # provenance.check_provenance (a warning, never a
            # failure: an older manifest carries no stamp and loads
            # silently). 5 -> the channel universe: mutation_db gains
            # `channel`/`in_universe` (and the columns classify_calls
            # adds), the per-channel opportunity tables and the
            # per-gene transcript record are saved, and
            # `channel_universe` records how they were built. A
            # dataset without it is a pre-channel-universe build and
            # reads every call, as before. 6 -> adds multi_base_db, the
            # single-base rows of doublets and other multi-base events,
            # kept aside for the gamma hold-out; a dataset without it
            # simply has no such hold-out. 7 -> adds homdel_db, the
            # (tumor, gene) pairs with a homozygous deletion. 8 -> adds
            # spectrum_shrinkage, the per-cohort kappas of
            # :mod:`spectrum_shrinkage` (None: no shrinkage). 9 -> adds
            # indel_db, the non-silent coding indels kept for the
            # gamma hold-out; a dataset without it holds out none.
            # 10 -> adds qc_ledger, what each QC step removed per
            # tumor (:mod:`qc_ledger`); a dataset without it simply
            # has no record of its load-time QC.
            "version": 10,
            **provenance.package_provenance(),
            "run_history": list(self._run_history),
            "signature_class": self.signature_class,
            "location_maf_files": str(self.location_maf_files),
            "source_maf": (
                str(self.source_maf)
                if self.source_maf is not None
                else None
            ),
            "files": saved_files,
            "contexts_by_gene_gene_universe": (
                self._contexts_by_gene_gene_universe
            ),
            "channel_universe": self._channel_universe,
            "spectrum_shrinkage": self._spectrum_shrinkage,
            "signature_parameters": {
                "reference_genome": self._signature_reference_genome,
                "exome": self._signature_exome,
                "cosmic_version": self._signature_cosmic_version,
                "genome_build": self._signature_genome_build,
            },
        }

        manifest_path.write_text(json.dumps(manifest, indent=2))
        self.dataset_directory = str(directory)

    @classmethod
    def load_dataset(cls, directory):
        """Load dataset artifacts from a directory created by save_dataset.

        Parameters
        ----------
        directory : str or Path
            A directory written by :meth:`save_dataset`.

        Returns
        -------
        MutationDataset
            With every table that was saved; the MAF files are not
            needed again. A dataset saved by an older version warns
            when its provenance stamp differs.

        Examples
        --------
        >>> from sigmutsel import MutationDataset
        >>> dataset = MutationDataset.load_dataset("hnsc/HNSC_dataset")
        >>> dataset.n_samples
        392
        """

        directory = Path(directory)
        manifest_path = directory / "dataset_manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"Dataset manifest not found at {manifest_path}. "
                "Ensure save_dataset() was run first."
            )

        manifest = json.loads(manifest_path.read_text())
        provenance.check_provenance(manifest, "dataset", directory)
        dataset = cls(
            location_maf_files=manifest.get("location_maf_files"),
            signature_class=manifest.get("signature_class", "SBS"),
            source_maf=manifest.get("source_maf"),
        )
        dataset._run_history = list(manifest.get("run_history", []))
        # Manifests predating this field used the (then-only)
        # own-cohort-restricted behavior, so that's the correct
        # default for old manifests, not an unknown/null state.
        dataset._contexts_by_gene_gene_universe = manifest.get(
            "contexts_by_gene_gene_universe", "own_cohort"
        )
        dataset._channel_universe = manifest.get("channel_universe")
        dataset._spectrum_shrinkage = manifest.get(
            "spectrum_shrinkage"
        )

        for attr_name, info in manifest.get("files", {}).items():
            filename = info["filename"]
            fmt = info.get(
                "format", Path(filename).suffix.lstrip(".")
            )
            file_path = directory / filename

            if fmt == "parquet":
                value = pd.read_parquet(file_path)
                # Convert JSON strings back to lists for columns like
                # mut_types. Test every value, as save_dataset does:
                # a column mixes plain strings and lists (a variant
                # with several SNV routes), so its first value says
                # nothing about the rest -- testing only that left
                # every multi-route variant a string, and a rate of 0.
                for col in value.columns:
                    looks_json = value[col].map(
                        lambda x: isinstance(x, str)
                        and x.startswith("[")
                    )
                    if looks_json.any():
                        try:
                            value[col] = value[col].apply(
                                lambda x: (
                                    json.loads(x)
                                    if isinstance(x, str)
                                    and x.startswith("[")
                                    else x
                                )
                            )
                        except (json.JSONDecodeError, TypeError):
                            # If it's not valid JSON, leave it as is
                            pass
            elif fmt == "csv":
                value = pd.read_csv(file_path, index_col=0)
            else:
                raise ValueError(
                    f"Unsupported file format {fmt} for {attr_name}"
                )

            setattr(dataset, attr_name, value)

        signature_params = manifest.get("signature_parameters", {})
        dataset._signature_reference_genome = signature_params.get(
            "reference_genome"
        )
        dataset._signature_exome = signature_params.get("exome")
        dataset._signature_cosmic_version = signature_params.get(
            "cosmic_version"
        )
        dataset._signature_genome_build = signature_params.get(
            "genome_build"
        )

        dataset.dataset_directory = str(directory)
        return dataset

    @property
    def mutation_db(self):
        """Mutation database (lazy loaded)."""
        if self._mutation_db is None:
            raise ValueError(
                "Mutation database not loaded. "
                "Call generate_mutation_db() or load_dataset() first."
            )
        return self._mutation_db

    @mutation_db.setter
    def mutation_db(self, value):
        """Set mutation database."""
        self._mutation_db = value

    @property
    def multi_base_db(self):
        """Single-base rows of multi-base events, kept aside (or None).

        The rows the call QC tags as one event split by the caller
        (:data:`qc.MULTI_BASE_PROBLEMS`: an adjacent doublet, ``"dbs"``,
        or a cluster within 2 bp, ``"mnv"``), with the same columns as
        :attr:`mutation_db` and their kind in ``multi_base``. They are
        not SBS calls, so no rate, burden, signature or presence table
        reads them; the gamma hold-out does
        (:meth:`multi_base_hits`).
        """
        return self._multi_base_db

    @multi_base_db.setter
    def multi_base_db(self, value):
        self._multi_base_db = value

    def multi_base_hits(self, gene_id):
        """Tumors with a non-silent multi-base event in a gene.

        A component counts when it is in the channel universe and its
        own consequence is ``mis``, ``non`` or ``spl`` (without the
        universe, when its MAF class is not ``Silent``). Two components
        that are each synonymous but change one codon together are
        missed; that combination is rare.

        Returns
        -------
        pandas.Index
            Tumor barcodes; empty without :attr:`multi_base_db`.
        """
        db = self._multi_base_db
        if db is None or db.empty:
            return pd.Index([])

        def non_silent(rows):
            if "in_universe" in rows.columns:
                return rows[
                    rows["in_universe"].astype(bool)
                    & rows["channel"].isin(["mis", "non", "spl"])
                ]
            return rows[rows["Variant_Classification"] != "Silent"]

        return self._tumors_by_gene("multi_base", db, non_silent).get(
            gene_id, pd.Index([])
        )

    def _tumors_by_gene(self, name, db, prepare=None):
        """``{gene_id: tumors}`` of a per-call table, built once per table.

        The hold-out lookups (:meth:`multi_base_hits`,
        :meth:`homdel_hits`, :meth:`indel_hits`) are asked once per gene
        and per gamma, and filtering the table each time was most of a
        selection table's per-gene cost. The index is rebuilt whenever
        the table object is replaced; ``prepare`` filters the rows
        first. Each gene's tumors are in order of first appearance,
        as ``rows["Tumor_Sample_Barcode"].unique()`` gives them.
        """
        cache = self.__dict__.setdefault("_tumors_by_gene_cache", {})
        hit = cache.get(name)
        if hit is None or hit[0] is not db:
            rows = db if prepare is None else prepare(db)
            index = {
                gene: pd.Index(tumors.unique())
                for gene, tumors in rows.groupby(
                    "ensembl_gene_id", sort=False, observed=True
                )["Tumor_Sample_Barcode"]
            }
            cache[name] = hit = (db, index)
        return hit[1]

    def genes_present_channel(self, channel):
        """0/1 genes x tumors: a call of one consequence channel.

        ``channel`` is a key of :data:`GAMMA_CHANNELS`; the calls are
        the model's (:attr:`model_db`), and the tumors are those of
        :attr:`genes_present_non_silent`, in its order. A gene with no
        such call has no row. Computed on demand, not saved.
        """
        if channel not in GAMMA_CHANNELS:
            raise ValueError(
                f"channel must be one of {sorted(GAMMA_CHANNELS)}; "
                f"got {channel!r}."
            )
        if not self.has_channel_universe():
            raise ValueError(
                "Per-channel presence needs the channel universe "
                "(classify_mutation_db)."
            )
        calls = self.model_db
        calls = calls[calls["channel"].isin(GAMMA_CHANNELS[channel])]
        tumors = self.genes_present_non_silent.columns
        present = (
            pd.crosstab(
                calls["ensembl_gene_id"],
                calls["Tumor_Sample_Barcode"],
            )
            > 0
        )
        return present.reindex(
            columns=tumors, fill_value=False
        ).astype(int)

    @property
    def homdel_db(self):
        """(tumor, gene) pairs with a homozygous deletion (or None).

        From :func:`sample_qc.homozygously_deleted_genes`; read by the
        gamma hold-out (:meth:`homdel_hits`).
        """
        return self._homdel_db

    @homdel_db.setter
    def homdel_db(self, value):
        self._homdel_db = value

    def homdel_hits(self, gene_id):
        """Tumors with a homozygous deletion of a gene.

        Returns
        -------
        pandas.Index
            Tumor barcodes; empty without :attr:`homdel_db`.
        """
        db = self._homdel_db
        if db is None or db.empty:
            return pd.Index([])
        return self._tumors_by_gene("homdel", db).get(
            gene_id, pd.Index([])
        )

    @property
    def qc_ledger(self):
        """What each quality-control step removed, per tumor (or None).

        One row per (tumor, step): see :mod:`qc_ledger` for the columns
        and steps. Written by :meth:`generate_mutation_db` with
        ``qc_mode=True`` (the load-time call QC) and
        :meth:`run_two_pass_signature_decomposition` (its
        treatment-signature tumors and artifact-signature calls); a
        caller can add its own earlier steps (which MAF files were
        used) with :meth:`record_qc_steps`. None for a dataset built
        without ``qc_mode`` or saved before the ledger existed.
        """
        return self._qc_ledger

    @qc_ledger.setter
    def qc_ledger(self, value):
        self._qc_ledger = value

    def record_qc_steps(self, rows, steps=None):
        """Add rows to :attr:`qc_ledger`, replacing their steps.

        Parameters
        ----------
        rows : pandas.DataFrame
            Rows with :data:`qc_ledger.LEDGER_COLUMNS`.
        steps : iterable of str or None
            The steps *rows* stand for; their old rows are dropped
            first, so rerunning a step does not count it twice.
            None: the steps present in *rows*; ``()`` adds *rows* to
            what is there.
        """
        from .qc_ledger import LEDGER_COLUMNS, concat, empty_ledger

        missing = set(LEDGER_COLUMNS) - set(rows.columns)
        if missing:
            raise ValueError(f"ledger rows lack {sorted(missing)}")
        steps = set(rows["step"]) if steps is None else set(steps)
        ledger = self._qc_ledger
        if ledger is None:
            ledger = empty_ledger()
        merged = concat(
            [
                ledger[~ledger["step"].isin(steps)],
                rows[LEDGER_COLUMNS],
            ]
        )
        # Rows of one tumor and step are summed (an added rerun).
        self._qc_ledger = concat(
            [
                merged.groupby(
                    ["tumor", "level", "step", "order"],
                    as_index=False,
                )["n"].sum()
            ]
        )

    @property
    def indel_db(self):
        """Non-silent coding insertions and deletions (or None).

        From :func:`.load_maf_files.read_coding_indels`, built by
        :meth:`build_indel_db`. Not SBS calls: no rate, burden,
        signature or presence table reads them; the gamma hold-out
        does (:meth:`indel_hits`).
        """
        return self._indel_db

    @indel_db.setter
    def indel_db(self, value):
        self._indel_db = value

    def indel_hits(self, gene_id):
        """Tumors with a non-silent coding indel in a gene.

        Returns
        -------
        pandas.Index
            Tumor barcodes; empty without :attr:`indel_db`.
        """
        db = self._indel_db
        if db is None or db.empty:
            return pd.Index([])
        return self._tumors_by_gene("indel", db).get(
            gene_id, pd.Index([])
        )

    @record_call
    def build_indel_db(self, location_gene_set=None):
        """Read the non-silent coding indels of the dataset's MAFs.

        The SBS build keeps single-base calls only, so a tumor whose
        hit in a gene is a frameshift or an in-frame indel looks
        unmutated there. This reads the same MAFs for those indels
        (:func:`.load_maf_files.read_coding_indels`), keeps the
        tumors the dataset has, and stores them in :attr:`indel_db`;
        nothing else changes, so fitted models stay valid.

        Parameters
        ----------
        location_gene_set : str, Path, None or "default", default None
            HGNC table for the gene identifiers. None (the default)
            keeps the MAF's, as :meth:`generate_mutation_db` does by
            default: the hold-out matches indels to genes by these
            identifiers, so they must be the ones :attr:`mutation_db`
            carries. ``"default"`` uses the package's HGNC table, for a
            dataset whose mutation table was built with it.

        Returns
        -------
        pandas.Series
            Calls per ``Variant_Classification``.

        Examples
        --------
        >>> dataset.build_indel_db()
        >>> dataset.save_dataset("hnsc/HNSC_dataset", overwrite=True)
        """
        from .load_maf_files import read_coding_indels

        kwargs = (
            {}
            if location_gene_set == "default"
            else {"location_gene_set": location_gene_set}
        )
        db = read_coding_indels(self.location_maf_files, **kwargs)
        if self._mutation_db is not None:
            db = db[
                db["Tumor_Sample_Barcode"].isin(
                    self._mutation_db["Tumor_Sample_Barcode"]
                )
            ]
        self._indel_db = db.reset_index(drop=True)
        return self._indel_db["Variant_Classification"].value_counts()

    def _split_multi_base(self):
        """Move the multi-base rows out of :attr:`mutation_db`."""
        db = self._mutation_db
        if db is None or "multi_base" not in db.columns:
            return
        aside = db["multi_base"].notna()
        self._multi_base_db = db[aside].reset_index(drop=True)
        self._mutation_db = (
            db[~aside]
            .drop(columns="multi_base")
            .reset_index(drop=True)
        )
        logger.info(
            "Multi-base events: %d single-base rows kept aside "
            "(%s), out of every SBS input",
            int(aside.sum()),
            self._multi_base_db["multi_base"]
            .value_counts()
            .to_dict(),
        )

    @property
    def model_db(self):
        """The calls every model input reads.

        With the channel universe (see :meth:`classify_mutation_db`),
        the in-universe calls of :attr:`mutation_db`; otherwise all of
        them. :attr:`mutation_db` itself always keeps every call --
        intron, UTR and flank calls are stored, just not modelled.
        """
        from .channel_universe import model_calls

        return model_calls(self.mutation_db)

    def has_channel_universe(self):
        """Whether the mutation table carries the channel universe."""
        return (
            self._mutation_db is not None
            and "in_universe" in self._mutation_db.columns
        )

    @property
    def channel_universe(self):
        """How the channel universe was built (None if it was not)."""
        return self._channel_universe

    @property
    def germline_mask_af(self):
        """The germline mask's allele-frequency threshold, or None."""
        return (self._channel_universe or {}).get("germline_mask_af")

    @property
    def spectrum_shrinkage(self):
        """The per-cohort spectrum shrinkage (:mod:`spectrum_shrinkage`).

        A :class:`spectrum_shrinkage.SpectrumShrinkage`, or None.
        :meth:`Model.compute_mu_taus` applies it unless told otherwise.
        """
        from .spectrum_shrinkage import SpectrumShrinkage

        return SpectrumShrinkage.from_dict(self._spectrum_shrinkage)

    def set_spectrum_shrinkage(self, shrinkage):
        """Set (or clear, with None) the per-cohort spectrum shrinkage.

        Like :meth:`set_site_weights`, a per-cohort parameter chosen
        once and saved with the dataset; no table changes here, and
        models built after it take it into their baselines.

        Parameters
        ----------
        shrinkage : spectrum_shrinkage.SpectrumShrinkage, dict or None
            The chosen kappas (:func:`spectrum_shrinkage.select_kappas`)
            or their dict; None clears them.

        Returns
        -------
        None

        Examples
        --------
        >>> from sigmutsel.spectrum_shrinkage import (
        ...     heldout_spectrum_scores, select_kappas)
        >>> signatures = dataset.signature_matrix  # 96 types x signatures
        >>> scores = heldout_spectrum_scores(dataset.mutation_db, signatures)
        >>> dataset.set_spectrum_shrinkage(select_kappas(scores))
        >>> dataset.spectrum_shrinkage.label()
        'kappa_1 100, kappa_2 1000'
        """
        from .spectrum_shrinkage import SpectrumShrinkage

        shrinkage = SpectrumShrinkage.from_dict(shrinkage)
        self._spectrum_shrinkage = (
            None if shrinkage is None else shrinkage.to_dict()
        )

    @property
    def site_weights(self):
        """The opportunity's site weights (:mod:`site_weights`), or None."""
        from .site_weights import SiteWeights

        return SiteWeights.from_dict(
            (self._channel_universe or {}).get("site_weights")
        )

    @property
    def capture(self):
        """The opportunity's capture territory (:mod:`capture`), or None."""
        from .capture import CaptureTerritory

        return CaptureTerritory.from_dict(
            (self._channel_universe or {}).get("capture")
        )

    @record_call
    def set_capture(self, capture):
        """Set (or clear, with None) the capture territory.

        Like :meth:`set_site_weights`: no call changes; the
        opportunity tables are rebuilt with every site weighted by its
        capture observability (:func:`capture.capture_weights`), and
        each variant's route weights take it too. The site weights, if
        any, are cleared: they were fitted against the opportunity
        without the capture, so they must be refitted on top of it.
        """
        if not self.has_channel_universe():
            raise ValueError(
                "A capture territory needs the channel universe; this "
                "dataset was built without it."
            )
        params = dict(self._channel_universe or {})
        params["capture"] = (
            None if capture is None else capture.to_dict()
        )
        if params.get("site_weights") is not None:
            logger.warning(
                "set_capture clears the site weights: refit them on "
                "the captured opportunity."
            )
            params["site_weights"] = None
        self._channel_universe = params
        if self._contexts_by_gene is not None:
            universe = self._contexts_by_gene_gene_universe
            if universe is None:
                self.generate_contexts_by_gene()
            else:
                self.generate_contexts_by_gene(gene_universe=universe)
        self._attach_route_weights()

    @property
    def assay_table(self):
        """Each tumor's assay (one row per tumor, column ``assay``), or None.

        Set by :meth:`set_assays`; see :attr:`assays`.
        """
        return self._assay_table

    @assay_table.setter
    def assay_table(self, value):
        self._assay_table = value

    @property
    def assay_of_tumor(self):
        """Tumor -> assay name (a pandas Series), or None."""
        if self._assay_table is None:
            return None
        return self._assay_table["assay"].astype(str)

    @property
    def assays(self):
        """Assay name -> its :class:`capture.CaptureTerritory`, or None."""
        from .capture import CaptureTerritory

        specs = (self._channel_universe or {}).get("assays")
        if not specs:
            return None
        return {
            name: CaptureTerritory.from_dict(d)
            for name, d in specs.items()
        }

    @record_call
    def set_assays(self, assay_of_tumor, captures, primary=None):
        """Give each tumor the capture territory of its assay.

        Tumors sequenced under different designs (capture kits, panels,
        processing batches) see different territories. Each assay
        ``K`` gets its own opportunity tables, built with
        ``captures[K]``, and a tumor's rates are computed against its
        assay's tables and per-type denominators ``D^K``
        (:meth:`Model._by_assay` joins the assays' tumor columns). The
        dataset's own tables are the ``primary`` assay's (default: the
        one with most tumors). Like :meth:`set_capture`, this clears
        the site weights, to be refitted on the assays' opportunity.

        Parameters
        ----------
        assay_of_tumor : mapping or pandas.Series
            Tumor barcode -> assay name, for every tumor of the dataset.
        captures : dict
            Assay name -> :class:`capture.CaptureTerritory`.
        primary : str, optional
            The assay whose tables the dataset holds.
        """
        assay_of_tumor = pd.Series(
            assay_of_tumor, dtype=object
        ).astype(str)
        unknown = sorted(set(assay_of_tumor) - set(captures))
        if unknown:
            raise ValueError(f"Assays without a capture: {unknown}")
        if self._mutation_db is not None:
            tumors = pd.Index(
                self._mutation_db["Tumor_Sample_Barcode"].unique()
            )
            missing = tumors.difference(assay_of_tumor.index)
            if len(missing):
                raise ValueError(
                    f"{len(missing)} tumors have no assay "
                    f"(e.g. {list(missing[:3])})."
                )
        if primary is None:
            primary = assay_of_tumor.value_counts().index[0]
        params = dict(self._channel_universe or {})
        params["assays"] = {
            name: cap.to_dict() for name, cap in captures.items()
        }
        params["primary_assay"] = primary
        self._channel_universe = params
        table = assay_of_tumor.rename("assay").to_frame()
        table.index.name = "Tumor_Sample_Barcode"
        self._assay_table = table
        self.__dict__.pop("_assay_cache", None)
        self.set_capture(captures[primary])

    def assay_groups(self, tumors):
        """Assay name -> the given tumors on it (order kept), or None.

        None when the dataset has no assays. A tumor without an assay
        takes the primary one (with a warning).
        """
        a = self.assay_of_tumor
        if a is None or not self.assays:
            return None
        tumors = pd.Index(tumors)
        primary = (self._channel_universe or {}).get("primary_assay")
        of = a.reindex(tumors)
        if of.isna().any():
            logger.warning(
                "%d tumors have no assay; they take the primary %r.",
                int(of.isna().sum()),
                primary,
            )
            of = of.fillna(primary)
        return {
            name: tumors[(of == name).to_numpy()]
            for name in pd.unique(of.to_numpy())
        }

    def assay_view(self, name):
        """The dataset as assay ``name`` sees it (:class:`AssayView`)."""
        cache = self.__dict__.setdefault("_assay_cache", {})
        if name not in cache:
            cache[name] = AssayView(self, name)
        return cache[name]

    @record_call
    @record_call
    def relabel_exon_end_synonymous(self):
        """Move exon-end synonymous calls and sites to the ``esyn`` channel.

        For a dataset classified before the ``esyn`` channel existed
        (:data:`channel_universe.EXON_END_BASES`): its synonymous calls
        within three bases of an exon-exon junction are relabelled
        ``esyn`` and their routes restricted to that channel's sites,
        the opportunity tables are rebuilt with the same territory,
        germline mask and site weights, and every table that reads the
        silent channel is recomputed (silent presence, channel counts,
        the variant catalogue and its route weights, variant presence).
        No call is added or removed, and the site weights stay valid:
        they weigh a (site, alternate base), whatever its channel.

        Returns
        -------
        int
            Calls relabelled ``esyn``.
        """
        from .channel_universe import (
            _BUILD_VERSION,
            classify_calls,
            load_or_build_transcript_models,
            territory_masks,
        )

        if not self.has_channel_universe():
            raise ValueError(
                "Relabelling needs the channel universe; this dataset "
                "was built without it."
            )
        params = dict(self._channel_universe or {})
        models = load_or_build_transcript_models()
        if params.get("territory", "mc3") == "mc3":
            coding_in, splice_in = territory_masks(
                models,
                splice_padding=params.get("splice_padding", 0),
                exclude_repeats=params.get("exclude_repeats", False),
                exclude_overlaps=params.get(
                    "exclude_overlaps", False
                ),
            )
        else:
            coding_in = splice_in = None
        db = self._mutation_db.copy()
        syn = db["channel"].eq("syn").to_numpy()
        got = classify_calls(db[syn], models, coding_in, splice_in)
        db.loc[syn, "channel"] = got["channel"].to_numpy()
        db.loc[syn, "routes"] = got["routes"].to_numpy()
        self._mutation_db = db
        self._classify_multi_base(models, coding_in, splice_in)
        params["build_version"] = _BUILD_VERSION
        self._channel_universe = params

        if self._contexts_by_gene is not None:
            universe = self._contexts_by_gene_gene_universe
            if universe is None:
                self.generate_contexts_by_gene()
            else:
                self.generate_contexts_by_gene(gene_universe=universe)
        self._recompute_call_tables()
        n = int(db["channel"].eq("esyn").sum())
        logger.info(
            "Relabelled %d exon-end synonymous calls esyn.", n
        )
        return n

    @record_call
    def set_exclude_repeats(self, exclude=True):
        """Move the territory off (or back onto) RepeatMasker regions.

        Like :meth:`set_germline_mask`, QC on both sides: the call QC
        drops every call in a repeat, so with ``exclude`` the
        territory leaves those sites out too
        (:func:`channel_universe.territory_masks`). Every call is
        placed again (a call in a repeat, rare after the QC, leaves
        the universe as ``outside_territory``), the opportunity tables
        are rebuilt with the same mask and site weights, and every
        table built from the calls is recomputed. Saved with the
        dataset; the first call on a dataset takes minutes (it
        rebuilds the opportunity).

        Parameters
        ----------
        exclude : bool, default True
            Take the repeats out (True) or put them back (False).

        Returns
        -------
        pandas.Series
            Calls per ``universe_reason`` after the change.

        Examples
        --------
        >>> if not (dataset.channel_universe or {}).get("exclude_repeats"):
        ...     dataset.set_exclude_repeats(True)
        """
        from .channel_universe import (
            classify_calls,
            load_or_build_transcript_models,
            territory_masks,
        )

        if not self.has_channel_universe():
            raise ValueError(
                "The repeat mask needs the channel universe; this "
                "dataset was built without it."
            )
        params = dict(self._channel_universe or {})
        params["exclude_repeats"] = bool(exclude)
        self._channel_universe = params
        models = load_or_build_transcript_models()
        if params.get("territory", "mc3") == "mc3":
            coding_in, splice_in = territory_masks(
                models,
                splice_padding=params.get("splice_padding", 0),
                exclude_repeats=bool(exclude),
                exclude_overlaps=params.get(
                    "exclude_overlaps", False
                ),
            )
        else:
            coding_in = splice_in = None
        db = self._mutation_db.copy()
        got = classify_calls(db, models, coding_in, splice_in)
        for column in (
            "channel",
            "in_universe",
            "universe_reason",
            "transcript_id",
            "routes",
        ):
            db[column] = got[column]
        if "variant_maf" in db.columns:
            db["variant"] = db["variant_maf"].where(
                ~got["in_universe"], got["variant_label"]
            )
        self._mutation_db = db
        self._classify_multi_base(models, coding_in, splice_in)
        if self._contexts_by_gene is not None:
            universe = self._contexts_by_gene_gene_universe
            if universe is None:
                self.generate_contexts_by_gene()
            else:
                self.generate_contexts_by_gene(gene_universe=universe)
        self._recompute_call_tables()
        return db["universe_reason"].value_counts()

    @record_call
    def set_exclude_overlaps(self, exclude=True):
        """Give each coding position and splice site to one gene.

        Overlapping genes (readthroughs, novel clone-based genes over a
        named one) each counted a shared position in their opportunity,
        while the MAF credited its calls to only one of them. With
        ``exclude``, a position belongs to its owner
        (:func:`channel_universe.position_owners`): it leaves the
        other genes' territory, and calls labelled with a losing gene
        move to the owner (:func:`channel_universe.credit_calls_to_owners`).
        Every call is placed again and the tables rebuilt, as in
        :meth:`set_exclude_repeats`.

        Parameters
        ----------
        exclude : bool, default True
            One gene per position (True), or every overlapping gene
            counting it (False).

        Returns
        -------
        (pandas.Series, int)
            Calls per ``universe_reason`` after the change, and how
            many calls moved to their position's owner.

        Examples
        --------
        >>> reasons, moved = dataset.set_exclude_overlaps(True)
        """
        from .channel_universe import (
            classify_calls,
            credit_calls_to_owners,
            load_or_build_transcript_models,
            territory_masks,
        )

        if not self.has_channel_universe():
            raise ValueError(
                "One gene per position needs the channel universe; this "
                "dataset was built without it."
            )
        params = dict(self._channel_universe or {})
        params["exclude_overlaps"] = bool(exclude)
        self._channel_universe = params
        models = load_or_build_transcript_models()
        if params.get("territory", "mc3") == "mc3":
            coding_in, splice_in = territory_masks(
                models,
                splice_padding=params.get("splice_padding", 0),
                exclude_repeats=params.get("exclude_repeats", False),
                exclude_overlaps=bool(exclude),
            )
        else:
            coding_in = splice_in = None
        db = self._mutation_db.copy()
        moved = 0
        if exclude:
            db, moved = credit_calls_to_owners(db, models)
        elif "ensembl_gene_id_maf" in db.columns:
            db["ensembl_gene_id"] = db["ensembl_gene_id_maf"]
            db["gene"] = db["gene_maf"]
        got = classify_calls(db, models, coding_in, splice_in)
        for column in (
            "channel",
            "in_universe",
            "universe_reason",
            "transcript_id",
            "routes",
        ):
            db[column] = got[column]
        if "variant_maf" in db.columns:
            db["variant"] = db["variant_maf"].where(
                ~got["in_universe"], got["variant_label"]
            )
        self._mutation_db = db
        self._classify_multi_base(models, coding_in, splice_in)
        if self._contexts_by_gene is not None:
            universe = self._contexts_by_gene_gene_universe
            if universe is None:
                self.generate_contexts_by_gene()
            else:
                self.generate_contexts_by_gene(gene_universe=universe)
        self._recompute_call_tables()
        logger.info(
            "%d calls moved to their position's owner.", moved
        )
        return db["universe_reason"].value_counts(), moved

    def _recompute_call_tables(self):
        """Rebuild every table derived from the calls that exists."""
        if self._genes_present is not None:
            self.compute_gene_presence()
        if self._genes_present_non_silent is not None:
            self.compute_gene_presence_non_silent()
        self.compute_gene_presence_silent()
        self.compute_gene_counts_channels()
        if self._variant_db is not None:
            self.generate_variant_db()
            self.compute_variants_present()

    def set_site_weights(self, site_weights):
        """Set (or clear, with None) site weights on the opportunity.

        Like :meth:`set_germline_mask`: no call changes; the
        opportunity tables are rebuilt with the weights, and each
        variant of :attr:`variant_db` gets the weights of its routes
        (``route_weights``, aligned with ``mut_types``), which
        :func:`estimate_mus.compute_mu_m_per_tumor` multiplies in.
        """
        if not self.has_channel_universe():
            raise ValueError(
                "Site weights need the channel universe; this dataset "
                "was built without it."
            )
        params = dict(self._channel_universe or {})
        params["site_weights"] = (
            None if site_weights is None else site_weights.to_dict()
        )
        self._channel_universe = params
        if self._contexts_by_gene is not None:
            universe = self._contexts_by_gene_gene_universe
            if universe is None:
                self.generate_contexts_by_gene()
            else:
                self.generate_contexts_by_gene(gene_universe=universe)
        self._attach_route_weights()

    def _attach_route_weights(self):
        """Give each variant of :attr:`variant_db` its route weights.

        ``route_weights`` (aligned with ``mut_types``) is each route's
        site weight, 0 where its allele is germline-masked
        (:func:`site_weights.variant_route_weights`);
        :func:`estimate_mus.compute_mu_m_per_tumor` multiplies them in.
        Dropped when there are neither site weights nor a mask.
        Every assay's view is dropped too: it keeps the route weights
        it built, from the weights of that moment.
        """
        self.__dict__.pop("_assay_cache", None)
        if (
            self._variant_db is None
            or not self.has_channel_universe()
        ):
            return
        self._variant_db = self._variant_db.drop(
            columns=["route_weights"], errors="ignore"
        )
        sw = self.site_weights
        mask_af = self.germline_mask_af
        capture = self.capture
        if sw is None and mask_af is None and capture is None:
            return
        from .channel_universe import (
            load_or_build_transcript_models,
            territory_masks,
        )
        from .site_weights import variant_route_weights

        params = self._channel_universe or {}
        models = load_or_build_transcript_models()
        coding_in = None
        if params.get("territory", "mc3") == "mc3":
            coding_in, _ = territory_masks(
                models,
                splice_padding=params.get("splice_padding", 0),
                exclude_repeats=params.get("exclude_repeats", False),
                exclude_overlaps=params.get(
                    "exclude_overlaps", False
                ),
            )
        masked_keys = None
        if mask_af is not None:
            from .germline_mask import load_germline_mask

            masked_keys = load_germline_mask(mask_af)
        capture_w = None
        if capture is not None:
            from .capture import capture_weights

            capture_w = capture_weights(models, capture)
        weights = variant_route_weights(
            self.model_db,
            models,
            coding_in,
            sw,
            masked_keys=masked_keys,
            capture_w=capture_w,
        )
        key = (
            self._variant_db["variant"]
            if "variant" in self._variant_db.columns
            else self._variant_db.index.to_series()
        )
        self._variant_db["route_weights"] = key.map(
            weights
        ).to_numpy()

    @property
    def type_opportunity(self):
        """Genes x 96 opportunity of each type over all channels.

        ``contexts_by_gene_syn + contexts_by_gene_nonsyn`` (plus
        ``contexts_by_gene_esyn`` when the dataset has it) when a
        germline mask is set, None otherwise. Under a mask a type's
        opportunity is no longer its context's position count, so the
        rate builders take their ``p(g | tau)`` numerator and
        denominator from this table; without one, None keeps them on
        ``contexts_by_gene`` exactly as before.
        """
        params = self._channel_universe or {}
        if (
            (
                self.germline_mask_af is None
                and params.get("site_weights") is None
                and params.get("capture") is None
            )
            or self._contexts_by_gene_syn is None
            or self._contexts_by_gene_nonsyn is None
        ):
            return None
        total = self._contexts_by_gene_syn.add(
            self._contexts_by_gene_nonsyn, fill_value=0.0
        )
        if self._contexts_by_gene_esyn is not None:
            # Exon-end synonymous sites left the silent channel but not
            # the genome: a mutation of the type can still land there.
            total = total.add(
                self._contexts_by_gene_esyn, fill_value=0.0
            )
        return total

    @record_call
    def set_germline_mask(self, germline_mask_af):
        """Set (or clear, with None) the germline mask.

        The mask removes the alleles GDC-style pipelines filter calls
        on from the opportunity, and, symmetrically, every call on
        them from the model's data: each call gets ``germline_masked``
        and :func:`channel_universe.model_calls` leaves the marked ones
        out (they stay in :attr:`mutation_db`). Those are the few calls
        a pipeline rescued onto a masked allele; the model gives such
        an allele no opportunity, so it must not count them either.
        The opportunity tables, the call-derived tables that exist
        (gene presence and counts, the variant catalogue and its
        presence) and the route weights are rebuilt. Upstream fits
        built from the calls (signature decomposition, mutational
        matrices) are not: rebuild the dataset for those.
        """
        if not self.has_channel_universe():
            raise ValueError(
                "A germline mask needs the channel universe; this "
                "dataset was built without it."
            )
        params = dict(self._channel_universe or {})
        params["germline_mask_af"] = (
            None
            if germline_mask_af is None
            else float(germline_mask_af)
        )
        self._channel_universe = params
        if self._contexts_by_gene is not None:
            universe = self._contexts_by_gene_gene_universe
            if universe is None:
                self.generate_contexts_by_gene()
            else:
                self.generate_contexts_by_gene(gene_universe=universe)
        self._mark_germline_masked_calls()
        self._refresh_call_tables()

    def _mark_germline_masked_calls(self):
        """Mark every call on an allele of the germline mask.

        Sets ``germline_masked`` on :attr:`mutation_db` (all False
        without a mask) and records ``mask_calls`` in
        :attr:`channel_universe`, so a model can tell whether its data
        had them removed.
        """
        if (
            self._mutation_db is None
            or not self.has_channel_universe()
        ):
            return
        db = self._mutation_db.copy()
        af = self.germline_mask_af
        if af is None:
            db["germline_masked"] = False
        else:
            from .germline_mask import (
                calls_on_masked_alleles,
                load_germline_mask,
            )

            db["germline_masked"] = calls_on_masked_alleles(
                db, load_germline_mask(af)
            ).to_numpy()
            inside = db["in_universe"].astype(bool)
            logger.info(
                "Germline mask: %d of %d in-universe calls sit on a "
                "masked allele and leave the model's data",
                int((db["germline_masked"] & inside).sum()),
                int(inside.sum()),
            )
        self._mutation_db = db
        params = dict(self._channel_universe or {})
        params["mask_calls"] = af is not None
        self._channel_universe = params

    def _refresh_call_tables(self):
        """Recompute the call-derived tables that exist, after the
        model's calls changed, and the route weights."""
        if self._genes_present is not None:
            self.compute_gene_presence()
        if self._genes_present_non_silent is not None:
            self.compute_gene_presence_non_silent()
        if self._genes_present_silent is not None:
            self.compute_gene_presence_silent()
        if (
            self._genes_counts_silent is not None
            or self._genes_counts_non_silent is not None
        ):
            self.compute_gene_counts_channels()
        if self._variant_db is not None:
            self.generate_variant_db()
            if self._variants_present is not None:
                self.compute_variants_present()
        else:
            self._attach_route_weights()

    @property
    def calls_masked(self):
        """Whether calls on germline-masked alleles are out of the data."""
        return bool((self._channel_universe or {}).get("mask_calls"))

    @property
    def gene_transcripts(self):
        """Per-gene transcript record of the channel universe.

        One row per gene with an opportunity: the chosen transcript,
        the rule that chose it (``mane_select``, ``ensembl_canonical``
        or ``longest_cds``) and its CDS length. None without the
        channel universe.
        """
        return self._gene_transcripts

    @gene_transcripts.setter
    def gene_transcripts(self, value):
        self._gene_transcripts = value

    @property
    def contexts_by_gene_mis(self):
        """Missense opportunity counts by gene (channel universe)."""
        return self._contexts_by_gene_mis

    @contexts_by_gene_mis.setter
    def contexts_by_gene_mis(self, value):
        self._contexts_by_gene_mis = value

    @property
    def contexts_by_gene_non(self):
        """Nonsense opportunity counts by gene (channel universe)."""
        return self._contexts_by_gene_non

    @contexts_by_gene_non.setter
    def contexts_by_gene_non(self, value):
        self._contexts_by_gene_non = value

    @property
    def contexts_by_gene_spl(self):
        """Essential-splice opportunity counts by gene (channel universe)."""
        return self._contexts_by_gene_spl

    @contexts_by_gene_spl.setter
    def contexts_by_gene_spl(self, value):
        self._contexts_by_gene_spl = value

    @property
    def contexts_by_gene_esyn(self):
        """Exon-end synonymous opportunity counts by gene.

        The ``esyn`` channel (:data:`channel_universe.EXON_END_BASES`):
        synonymous sites next to an exon-exon junction, out of the
        neutral ``syn`` channel. None for a dataset built before it,
        whose ``syn`` table still holds these sites.
        """
        return self._contexts_by_gene_esyn

    @contexts_by_gene_esyn.setter
    def contexts_by_gene_esyn(self, value):
        self._contexts_by_gene_esyn = value

    @property
    def contexts_by_gene_channels(self):
        """The channel opportunity tables, or None.

        ``{"syn", "mis", "non", "spl", "esyn"}`` -> genes x 96 types
        (``esyn`` only for a dataset built with it); see
        :mod:`channel_universe`.
        """
        if self._contexts_by_gene_mis is None:
            return None
        tables = {
            "syn": self._contexts_by_gene_syn,
            "mis": self._contexts_by_gene_mis,
            "non": self._contexts_by_gene_non,
            "spl": self._contexts_by_gene_spl,
        }
        if self._contexts_by_gene_esyn is not None:
            tables["esyn"] = self._contexts_by_gene_esyn
        return tables

    @property
    def n_samples(self):
        """Number of tumor samples in the dataset."""
        if self._genes_present is not None:
            return self._genes_present.shape[1]
        # Fallback: compute from mutation_db
        if self._mutation_db is None:
            raise ValueError(
                "Cannot compute n_samples: mutation database not "
                "loaded. Call generate_mutation_db() or load_dataset() first."
            )
        return self._mutation_db["Tumor_Sample_Barcode"].nunique()

    @property
    def n_genes(self):
        """Number of genes in the dataset."""
        if self._genes_present is not None:
            return self._genes_present.shape[0]
        # Fallback: compute from mutation_db
        if self._mutation_db is None:
            raise ValueError(
                "Cannot compute n_genes: mutation database not "
                "loaded. Call generate_mutation_db() or load_dataset() first."
            )
        return self._mutation_db["ensembl_gene_id"].nunique()

    @property
    def genes_present(self):
        """Gene presence matrix (lazy loaded)."""
        if self._genes_present is None:
            raise ValueError(
                "Gene presence matrix not computed. "
                "Call compute_gene_presence() first."
            )
        return self._genes_present

    @genes_present.setter
    def genes_present(self, value):
        """Set gene presence matrix."""
        self._genes_present = value

    @property
    def genes_present_non_silent(self):
        """Gene presence matrix for non-silent mutations (lazy loaded)."""
        if self._genes_present_non_silent is None:
            raise ValueError(
                "Non-silent gene presence matrix not computed. "
                "Call compute_gene_presence_non_silent() first."
            )
        return self._genes_present_non_silent

    @genes_present_non_silent.setter
    def genes_present_non_silent(self, value):
        """Set non-silent gene presence matrix."""
        self._genes_present_non_silent = value

    @property
    def genes_present_silent(self):
        """Gene presence matrix for silent mutations (lazy loaded)."""
        if self._genes_present_silent is None:
            raise ValueError(
                "Silent gene presence matrix not computed. "
                "Call compute_gene_presence_silent() first."
            )
        return self._genes_present_silent

    @genes_present_silent.setter
    def genes_present_silent(self, value):
        """Set silent gene presence matrix."""
        self._genes_present_silent = value

    @property
    def genes_counts_silent(self):
        """Silent mutation counts per gene per tumor (lazy loaded)."""
        if self._genes_counts_silent is None:
            raise ValueError(
                "Silent gene count matrix not computed. "
                "Call compute_gene_counts_channels() first."
            )
        return self._genes_counts_silent

    @genes_counts_silent.setter
    def genes_counts_silent(self, value):
        """Set silent gene count matrix."""
        self._genes_counts_silent = value

    @property
    def genes_counts_non_silent(self):
        """Non-silent mutation counts per gene per tumor (lazy)."""
        if self._genes_counts_non_silent is None:
            raise ValueError(
                "Non-silent gene count matrix not computed. "
                "Call compute_gene_counts_channels() first."
            )
        return self._genes_counts_non_silent

    @genes_counts_non_silent.setter
    def genes_counts_non_silent(self, value):
        """Set non-silent gene count matrix."""
        self._genes_counts_non_silent = value

    @property
    def variant_db(self):
        """Variant database (lazy loaded)."""
        if self._variant_db is None:
            logger.warning(
                "Variant database not loaded. "
                "Call generate_variant_db() or load_dataset() first."
            )
            raise ValueError(
                "Variant database not loaded. "
                "Call generate_variant_db() or load_dataset() first."
            )
        return self._variant_db

    @variant_db.setter
    def variant_db(self, value):
        """Set variant database."""
        self._variant_db = value

    @property
    def variants_present(self):
        """Variant presence matrix (lazy loaded)."""
        if self._variants_present is None:
            raise ValueError(
                "Variant presence matrix not computed. "
                "Call compute_variants_present() first."
            )
        return self._variants_present

    @variants_present.setter
    def variants_present(self, value):
        """Set variant presence matrix."""
        self._variants_present = value

    @property
    def sample_qc_flags(self):
        """Per-sample QC flag (lazy loaded), e.g. from
        :func:`sample_qc.combine_sample_flags`.

        Unlike the other lazy attributes here, this one is not
        computed by any method on this class -- it is TCGA-specific
        (purity/VAF-shape evidence, sourced by the caller from
        outside `sigmutsel`, see :mod:`sample_qc`) and is expected to
        be assigned directly by the pipeline that builds this
        dataset (see the tutorial's sample-QC step).

        Returns
        -------
        pandas.Series
            Boolean, indexed by ``Tumor_Sample_Barcode``. ``True``
            means flagged (drop or downweight).
        """
        if self._sample_qc_flags is None:
            raise ValueError(
                "sample_qc_flags not set. Assign "
                "dataset.sample_qc_flags = combine_sample_flags(...) "
                "first."
            )
        return self._sample_qc_flags["flag"]

    @sample_qc_flags.setter
    def sample_qc_flags(self, value):
        """Set per-sample QC flags. Accepts a boolean Series or a
        single-column DataFrame (the latter is what `load_dataset`
        passes in, since parquet round-trips as a DataFrame)."""
        if isinstance(value, pd.Series):
            value = value.rename("flag").to_frame()
        elif value.shape[1] != 1:
            raise ValueError(
                "sample_qc_flags must be a Series or single-column "
                f"DataFrame, got {value.shape[1]} columns."
            )
        else:
            value = value.set_axis(["flag"], axis=1)
        self._sample_qc_flags = value.astype(bool)

    @property
    def n_variants(self):
        """Number of variants in the dataset.

        If variants haven't been loaded, computes from mutation_db.
        """
        if self._variant_db is not None:
            return self._variant_db.shape[0]

        if self._mutation_db is None:
            raise ValueError(
                "Cannot compute n_variants: mutation database "
                "not loaded. Call generate_mutation_db() or "
                "load_dataset() first."
            )
        return self.model_db["variant"].nunique()

    @property
    def variant_counts(self):
        """Number of tumors each variant appears in.

        Returns
        -------
        pd.Series
            Variant counts sorted descending by frequency.
        """
        return (
            self.model_db.groupby("variant")["Tumor_Sample_Barcode"]
            .nunique()
            .sort_values(ascending=False)
        )

    def counts_by(
        self,
        by,
        level="variant",
        units=None,
        scope="any",
        prevalence=False,
    ):
        """Tumor counts per variant or gene, split by tumor group.

        :attr:`variant_counts` and :attr:`gene_counts` are cohort
        totals. This is the same count cross-tabulated against a
        grouping of the tumors -- subtype, treatment, burden class,
        a QC flag -- which is what turns "this hotspot is in 30
        tumors" into "and 28 of them are one subtype".

        The grouping comes from the caller, not from a sample table:
        this package keeps no general per-sample annotation, and
        inventing one to hold a label the caller already has would
        be a bigger change than the question deserves.

        Parameters
        ----------
        by : pd.Series, mapping, or str
            Tumor group labels, indexed or keyed by
            ``Tumor_Sample_Barcode``; or the name of a column of
            ``mutation_db`` to group by. Tumors with no label are
            dropped, and their number is reported in the result's
            ``attrs["unlabeled_tumors"]``.
        level : {"variant", "gene"}, default "variant"
            Whether rows are variants or ``ensembl_gene_id``.
        units : sequence, optional
            Restrict to these variants or genes.
        scope : {"any", "silent", "non-silent"}, default "any"
            Which mutations count. Gene-level presence is normally
            read on the non-silent channel; this does not default
            to it, because the right scope depends on what the
            table is for.
        prevalence : bool, default False
            Return each count as a fraction of its *group's* tumors
            rather than as a count. The denominators are the
            group sizes in `by`, not the tumors that appear in
            `mutation_db`, so a tumor with no mutation of the
            requested scope still counts against its group.

        Returns
        -------
        pd.DataFrame
            Units x groups, sorted by total descending, with
            ``attrs["tumors_per_group"]`` giving the denominators
            and ``attrs["unlabeled_tumors"]`` how many tumors `by`
            did not name.
        """
        if level not in ("variant", "gene"):
            raise ValueError(
                f"level must be 'variant' or 'gene', got {level!r}."
            )

        from .channel_universe import model_calls

        if scope not in ("any", "silent", "non-silent"):
            raise ValueError(
                "scope must be 'any', 'silent' or 'non-silent'; "
                f"got {scope!r}."
            )
        db = model_calls(self.mutation_db, scope)

        if isinstance(by, str):
            if by not in db.columns:
                raise ValueError(
                    f"{by!r} is not a column of mutation_db; pass a "
                    "Series or mapping of tumor labels instead."
                )
            groups = db[by]
            unlabeled = int(groups.isna().sum())
        else:
            labels = pd.Series(by)
            groups = db["Tumor_Sample_Barcode"].map(labels)
            unlabeled = int(
                db.loc[
                    groups.isna(), "Tumor_Sample_Barcode"
                ].nunique()
            )

        unit_column = (
            "variant" if level == "variant" else "ensembl_gene_id"
        )
        table = db.assign(_group=groups)
        table = table[table["_group"].notna()]
        if units is not None:
            table = table[table[unit_column].isin(list(units))]

        counts = (
            table.groupby([unit_column, "_group"])[
                "Tumor_Sample_Barcode"
            ]
            .nunique()
            .unstack("_group")
            .fillna(0)
            .astype(int)
        )
        counts = counts.loc[
            counts.sum(axis=1).sort_values(ascending=False).index
        ]
        counts.columns.name = None

        if isinstance(by, str):
            sizes = (
                self.mutation_db.groupby(by)["Tumor_Sample_Barcode"]
                .nunique()
                .to_dict()
            )
        else:
            sizes = pd.Series(by).value_counts().to_dict()

        if prevalence:
            denominators = pd.Series(
                {group: sizes.get(group, 0) for group in counts}
            )
            counts = counts.div(denominators.replace(0, np.nan))

        counts.attrs["tumors_per_group"] = sizes
        counts.attrs["unlabeled_tumors"] = unlabeled
        return counts

    @property
    def gene_counts(self):
        """Number of tumors each gene is mutated in.

        Returns
        -------
        pd.DataFrame
            DataFrame with gene as index, ensembl_gene_id column,
            and count column, sorted descending by count.
        """
        # Get counts per gene
        counts = (
            self.model_db.groupby("gene")["Tumor_Sample_Barcode"]
            .nunique()
            .rename("count")
        )

        # Get ensembl_gene_id mapping (one per gene symbol)
        gene_mapping = (
            self.model_db[["gene", "ensembl_gene_id"]]
            .drop_duplicates("gene")
            .set_index("gene")
        )

        # Combine and sort
        result = counts.to_frame().join(gene_mapping)
        return result.sort_values("count", ascending=False)

    @property
    def variant_type_counts(self):
        """Number of different types each variant has.

        Returns
        -------
        pd.Series
            Variant type counts sorted descending.
        """
        return (
            self.model_db.groupby("variant")["type"]
            .nunique()
            .sort_values(ascending=False)
        )

    @property
    def variant_summary(self):
        """Summary of variants by number of types and tumors.

        Returns
        -------
        pd.DataFrame
            DataFrame with columns num_types and num_tumors,
            indexed by variant, sorted by types then tumors.
        """
        return (
            self.model_db.groupby("variant")
            .agg(
                num_types=("type", "nunique"),
                num_tumors=("Tumor_Sample_Barcode", "nunique"),
            )
            .reset_index()
            .sort_values(
                by=["num_types", "num_tumors"],
                ascending=[False, False],
            )
            .set_index("variant")
        )

    @property
    def run_history(self):
        """Calls that produced this dataset, oldest first.

        A list of entries recorded by
        :func:`.provenance.record_call`, saved with the dataset and
        restored on load. :func:`.provenance.format_run_history`
        renders it for printing.
        """
        return list(self._run_history)

    def has_mutation_db(self):
        """Check if mutation database has been loaded."""
        return self._mutation_db is not None

    @record_call
    def generate_mutation_db(
        self,
        location_gene_set=None,
        channel_universe=True,
        territory="mc3",
        splice_padding=0,
        germline_mask_af=None,
        **kwargs,
    ):
        """Generate mutation database from MAF files.

        This method wraps :func:`load_maf_files.generate_compact_db`
        and stores the result in the dataset's _mutation_db attribute.
        For SBS, it then places every call in the channel universe
        (:meth:`classify_mutation_db`) unless ``channel_universe`` is
        False.

        For ID signature class, automatically sets seqinfo_dir to
        `{location_maf_files}/output/vcf_files/ID/` if not
        explicitly provided.

        Parameters
        ----------
        location_gene_set : str, Path, or None, default None
            Path to a gene set file for gene name standardization
            (e.g. ``locations.location_hgnc_complete_set``). If None
            (default), gene names are kept as in the MAF files: unlike
            :func:`load_maf_files.generate_compact_db`, whose default
            is the HGNC complete set, this method passes None through,
            which skips the update.
        channel_universe : bool, default True
            Classify the calls into the channel universe (SBS only).
            False keeps the pre-universe behaviour, where every call
            is modelled and consequence comes from the MAF.
        territory, splice_padding, germline_mask_af
            Forwarded to :meth:`classify_mutation_db`.
        **kwargs : dict
            Additional arguments passed to
            :func:`load_maf_files.generate_compact_db`.

            **For ID signature class:**
            - seqinfo_dir : str or Path, optional
                Directory containing *_seqinfo.txt files from
                SigProfilerMatrixGenerator. These files provide
                COSMIC ID-83 mutation type annotations for indels.
                If not provided, automatically uses
                `{location_maf_files}/output/vcf_files/ID/`.

        Notes
        -----
        The signature class used is determined by the dataset's
        signature_class attribute, which must be one of the
        COSMIC signature classes: SBS, DBS, ID, CN, SV, RNA-SBS.

        For ID (indel) signature class, seqinfo files are
        automatically located at the standard output location
        from SigProfilerMatrixGenerator. You only need to provide
        seqinfo_dir explicitly if the files are in a custom
        location.

        Returns
        -------
        None
            The calls are in :attr:`mutation_db` (and, with ``qc_mode``,
            what the QC removed in :attr:`qc_ledger`); save with
            :meth:`save_dataset`.

        Examples
        --------
        >>> # SBS calls with the call QC and the germline mask
        >>> from sigmutsel.qc import load_repeat_intervals
        >>> from sigmutsel.setup import download_repeatmasker_bed
        >>> dataset = MutationDataset(
        ...     location_maf_files="data/maf_files",
        ...     signature_class="SBS")
        >>> dataset.generate_mutation_db(
        ...     qc_mode=True,
        ...     qc_kwargs={"repeat_intervals": load_repeat_intervals(
        ...         download_repeatmasker_bed("hg38"))},
        ...     germline_mask_af=1.5e-4)
        >>>
        >>> # Generate ID database (seqinfo_dir auto-detected)
        >>> dataset_id = MutationDataset(
        ...     location_maf_files="data/maf_files",
        ...     signature_class="ID")
        >>> dataset_id.generate_mutation_db()
        >>> # seqinfo_dir automatically set to:
        >>> # data/maf_files/output/vcf_files/ID/

        See Also
        --------
        load_maf_files.generate_compact_db : Core generation function
        """
        from pathlib import Path

        from .load_maf_files import generate_compact_db

        # Auto-set seqinfo_dir for ID signature class if not provided
        if (
            self.signature_class == "ID"
            and "seqinfo_dir" not in kwargs
        ):
            kwargs["seqinfo_dir"] = (
                Path(self.location_maf_files)
                / "output"
                / "vcf_files"
                / "ID"
            )

        # The call QC tags the single-base rows of a multi-base event;
        # keep them aside rather than drop them (see multi_base_db).
        # With the call QC, keep its counts too (qc_ledger).
        ledger = bool(kwargs.get("qc_mode"))
        if ledger and self.signature_class == "SBS":
            kwargs.setdefault("keep_multi_base", True)

        # Use generate_compact_db and store result
        result = generate_compact_db(
            self.location_maf_files,
            signature_class=self.signature_class,
            location_gene_set=location_gene_set,
            return_ledger=ledger,
            **kwargs,
        )
        if ledger:
            self._mutation_db, self._qc_ledger = result
        else:
            self._mutation_db, self._qc_ledger = result, None
        self._multi_base_db = None
        self._split_multi_base()
        self._channel_universe = None
        if channel_universe and self.signature_class == "SBS":
            self.classify_mutation_db(
                territory=territory,
                splice_padding=splice_padding,
                germline_mask_af=germline_mask_af,
            )

    @record_call
    def classify_mutation_db(
        self,
        territory="mc3",
        splice_padding=0,
        germline_mask_af=None,
        exclude_repeats=False,
    ):
        """Place every call in the channel universe.

        Adds to :attr:`mutation_db` the columns of
        :func:`channel_universe.classify_calls` -- ``channel``
        (``syn``, ``mis``, ``non``, ``spl``, or None),
        ``in_universe``, ``universe_reason``, ``transcript_id`` and
        ``routes`` -- and relabels ``variant`` for in-universe calls
        with the protein change on the chosen transcript. The MAF's own
        label is kept in ``variant_maf`` and its classification in
        ``Variant_Classification``. No call is removed: out-of-universe
        calls stay in the table and are skipped by every model input
        (:attr:`model_db`).

        Parameters
        ----------
        territory : {"mc3", None}, default "mc3"
            ``"mc3"`` keeps only calls inside the MC3 capture
            territory; None keeps calls anywhere on the transcript.
        splice_padding : int, default 0
            Bases of BED padding for essential splice sites.
        germline_mask_af : float or None, default None
            The germline mask the calls were filtered with, recorded
            with the territory so the opportunity removes the same
            alleles (:func:`channel_universe.channel_opportunity`).
            For GDC's masked MAFs, gnomAD v2.1.1 exomes above an
            allele frequency. Calls a pipeline rescued onto a masked
            allele are marked ``germline_masked`` and left out of the
            model's data, as the opportunity leaves out their alleles.
            See also :meth:`set_germline_mask`.
        exclude_repeats : bool, default False
            Leave RepeatMasker regions out of the territory, as the
            call QC leaves their calls out
            (:func:`channel_universe.territory_masks`). See also
            :meth:`set_exclude_repeats`.

        Returns
        -------
        pandas.Series
            Calls per ``universe_reason``.
        """
        from .channel_universe import (
            _BUILD_VERSION,
            classify_calls,
            load_or_build_transcript_models,
            territory_masks,
        )

        if self.signature_class != "SBS":
            raise ValueError(
                "The channel universe is SBS-only; this dataset has "
                f"signature_class={self.signature_class!r}."
            )
        db = self.mutation_db
        missing = {"Reference_Allele", "Tumor_Seq_Allele2"} - set(
            db.columns
        )
        if missing:
            raise ValueError(
                f"mutation_db lacks {sorted(missing)}, which a table "
                "built before the channel universe did not keep. "
                "Regenerate it with generate_mutation_db()."
            )
        if territory not in ("mc3", None):
            raise ValueError(
                f"territory must be 'mc3' or None, got {territory!r}."
            )

        models = load_or_build_transcript_models()
        if territory == "mc3":
            coding_in, splice_in = territory_masks(
                models,
                splice_padding=splice_padding,
                exclude_repeats=exclude_repeats,
            )
        else:
            coding_in = splice_in = None

        db = db.copy()
        if "variant_maf" not in db.columns:
            db["variant_maf"] = db["variant"]
        classified = classify_calls(db, models, coding_in, splice_in)
        for column in (
            "channel",
            "in_universe",
            "universe_reason",
            "transcript_id",
            "routes",
        ):
            db[column] = classified[column]
        db["variant"] = db["variant_maf"].where(
            ~classified["in_universe"], classified["variant_label"]
        )
        self._mutation_db = db
        self._classify_multi_base(models, coding_in, splice_in)
        self._channel_universe = {
            "territory": territory,
            "splice_padding": int(splice_padding),
            "build_version": _BUILD_VERSION,
            "n_genes_with_transcript": len(models.selection),
            "germline_mask_af": (
                None
                if germline_mask_af is None
                else float(germline_mask_af)
            ),
            "exclude_repeats": bool(exclude_repeats),
        }

        self._mark_germline_masked_calls()
        db = self._mutation_db

        reasons = db["universe_reason"].value_counts()
        n = len(db)
        logger.info(
            "Channel universe: %d of %d calls (%.2f%%) in the universe; "
            "by reason: %s",
            int(db["in_universe"].sum()),
            n,
            100 * db["in_universe"].mean() if n else 0.0,
            reasons.to_dict(),
        )
        return reasons

    def _classify_multi_base(self, models, coding_in, splice_in):
        """Place each multi-base component on its gene's transcript.

        The same classification as :meth:`classify_mutation_db`, one
        component at a time, so :meth:`multi_base_hits` can tell a
        non-silent event from a silent one.
        """
        from .channel_universe import classify_calls

        mb = self._multi_base_db
        if mb is None or mb.empty:
            return
        mb = mb.copy()
        if "variant_maf" not in mb.columns:
            mb["variant_maf"] = mb["variant"]
        got = classify_calls(mb, models, coding_in, splice_in)
        for column in (
            "channel",
            "in_universe",
            "universe_reason",
            "transcript_id",
        ):
            mb[column] = got[column]
        mb["variant"] = mb["variant_maf"].where(
            ~got["in_universe"], got["variant_label"]
        )
        self._multi_base_db = mb

    @record_call
    def build_multi_base_db(
        self, qc_kwargs=None, location_gene_set=None
    ):
        """Recover the multi-base rows of a dataset built without them.

        A dataset built before :attr:`multi_base_db` existed dropped
        them. This reads the MAFs again with the same call QC, keeps
        only the multi-base rows, and classifies them with the
        dataset's own channel universe; nothing else in the dataset
        changes, so its models stay valid. ``qc_kwargs`` must match
        the build's for the tags to be the same (the germline and
        duplicate checks run before the multi-base one; the repeat
        check runs after it and does not affect it).

        Returns
        -------
        pandas.Series
            Single-base rows per kind (``dbs``, ``mnv``).
        """
        from .load_maf_files import generate_compact_db

        if self.signature_class != "SBS":
            raise ValueError(
                "Multi-base events are an SBS-dataset notion."
            )
        db = generate_compact_db(
            self.location_maf_files,
            signature_class=self.signature_class,
            location_gene_set=location_gene_set,
            qc_mode=True,
            qc_kwargs=qc_kwargs,
            keep_multi_base=True,
        )
        aside = db["multi_base"].notna()
        if self._mutation_db is not None:
            # Tumors the build dropped (e.g. the two-pass decomposition's
            # treatment flag) are not in the dataset; neither are theirs.
            aside &= db["Tumor_Sample_Barcode"].isin(
                self._mutation_db["Tumor_Sample_Barcode"]
            )
        self._multi_base_db = db[aside].reset_index(drop=True)
        params = self._channel_universe
        if params is not None:
            from .channel_universe import (
                load_or_build_transcript_models,
                territory_masks,
            )

            models = load_or_build_transcript_models()
            coding_in = splice_in = None
            if params.get("territory", "mc3") == "mc3":
                coding_in, splice_in = territory_masks(
                    models,
                    splice_padding=params.get("splice_padding", 0),
                    exclude_repeats=params.get(
                        "exclude_repeats", False
                    ),
                    exclude_overlaps=params.get(
                        "exclude_overlaps", False
                    ),
                )
            self._classify_multi_base(models, coding_in, splice_in)
        return self._multi_base_db["multi_base"].value_counts()

    def has_gene_presence(self):
        """Check if gene presence matrix has been computed."""
        return self._genes_present is not None

    def has_non_silent_presence(self):
        """Check if non-silent gene presence has been computed."""
        return self._genes_present_non_silent is not None

    def has_silent_presence(self):
        """Check if silent gene presence has been computed."""
        return self._genes_present_silent is not None

    def has_channel_counts(self):
        """Check if both channels' count matrices exist."""
        return (
            self._genes_counts_silent is not None
            and self._genes_counts_non_silent is not None
        )

    def has_variants(self):
        """Check if variants have been loaded."""
        return self._variant_db is not None

    @record_call
    def generate_variant_db(self, position_tolerance=3):
        """Generate variant database from the mutation database.

        Parameters
        ----------
        position_tolerance : int, default 3
            Maximum positional deviation (bp) allowed when collapsing
            variants across tumors (see extract_variants_from_db()).

        Returns
        -------
        pd.DataFrame
            Variant annotation table with mutation types.
        """
        from .variant_annotation import (
            annotate_variants_with_types,
            extract_variants_from_db,
        )

        if self._mutation_db is None:
            raise ValueError(
                "Mutation database not loaded. "
                "Call generate_mutation_db() or load_dataset() first."
            )

        # Only the calls the model describes: with the channel
        # universe, a variant is an in-universe protein change on the
        # chosen transcript, and its types are every route to it.
        variants = extract_variants_from_db(
            self.model_db, position_tolerance=position_tolerance
        )
        variants = annotate_variants_with_types(
            variants, self.model_db
        )

        self._variant_db = variants
        self._attach_route_weights()
        return self._variant_db

    def compute_gene_presence(self):
        """Compute gene presence matrix from mutation database.

        Calls compute_genes_present() to create a binary matrix
        indicating which genes are mutated in which samples.
        """
        from .estimate_presence import compute_genes_present

        self._genes_present = compute_genes_present(self.mutation_db)

    def compute_gene_presence_non_silent(self):
        """Compute non-silent gene presence matrix.

        Calls compute_genes_present() with scope='non-silent'
        to create a binary matrix for non-silent mutations only.
        """
        from .estimate_presence import compute_genes_present

        self._genes_present_non_silent = compute_genes_present(
            self.mutation_db, scope="non-silent"
        )

    def compute_gene_presence_silent(self):
        """Compute silent (synonymous) gene presence matrix.

        Calls compute_genes_present() with scope='silent' to create a
        binary matrix for silent mutations only -- the mirror of
        :meth:`compute_gene_presence_non_silent`, and the channel
        that stays selection-free inside driver genes.
        """
        from .estimate_presence import compute_genes_present

        self._genes_present_silent = compute_genes_present(
            self.mutation_db, scope="silent"
        )

    def compute_gene_counts_channels(self):
        """Compute per-channel mutation *count* matrices.

        The uncensored counterparts of
        :meth:`compute_gene_presence_silent` and
        :meth:`compute_gene_presence_non_silent`, stored in
        ``genes_counts_silent`` / ``genes_counts_non_silent``. Both
        are built in one call because the count likelihood always
        needs the pair, and computing one without the other invites
        scoring a model against a channel it was not fit on.

        Nothing new is extracted from the MAFs -- these are the same
        mutations ``compute_genes_present`` groups, just not
        collapsed to 0/1.
        """
        from .estimate_presence import compute_genes_counts

        self._genes_counts_silent = compute_genes_counts(
            self.mutation_db, scope="silent"
        )
        self._genes_counts_non_silent = compute_genes_counts(
            self.mutation_db, scope="non-silent"
        )
        return (
            self._genes_counts_silent,
            self._genes_counts_non_silent,
        )

    def compute_variants_present(self):
        """Compute variant presence matrix.

        Requires variant_db to be loaded first (via
        generate_variant_db() or load_dataset()).
        """
        from .estimate_presence import compute_variants_present

        if self._variant_db is None:
            raise ValueError(
                "Variants database not loaded. "
                "Call generate_variant_db() or load_dataset() first."
            )

        self._variants_present = compute_variants_present(
            self.mutation_db, self._variant_db
        )

    @property
    def sig_assignments(self):
        """Signature assignments (lazy loaded)."""
        if self._sig_assignments is None:
            raise ValueError(
                "Signature assignments not loaded. "
                "Call run_signature_decomposition() first."
            )
        return self._sig_assignments

    @sig_assignments.setter
    def sig_assignments(self, value):
        """Set signature assignments."""
        self._sig_assignments = value

    @property
    def signature_matrix(self):
        """Normalized signature matrix (lazy loaded)."""
        if self._signature_matrix is None:
            raise ValueError(
                "Signature matrix not loaded. "
                "Call run_signature_decomposition() first."
            )
        return self._signature_matrix

    @signature_matrix.setter
    def signature_matrix(self, value):
        """Set normalized signature matrix."""
        self._signature_matrix = value

    @property
    def signature_reference_genome(self):
        """Reference genome used for mutational matrices (equals genome_build)."""
        if self._signature_reference_genome is None:
            raise ValueError(
                "Reference genome not recorded. "
                "Call run_signature_decomposition() first."
            )
        return self._signature_reference_genome

    @property
    def signature_exome(self):
        """Whether exome-normalized signatures were used."""
        if self._signature_exome is None:
            raise ValueError(
                "Exome flag not recorded. "
                "Call run_signature_decomposition() first."
            )
        return self._signature_exome

    @property
    def signature_cosmic_version(self):
        """COSMIC version used for signature decomposition."""
        if self._signature_cosmic_version is None:
            raise ValueError(
                "COSMIC version not recorded. "
                "Call run_signature_decomposition() first."
            )
        return self._signature_cosmic_version

    @property
    def signature_genome_build(self):
        """Genome build used for signature decomposition."""
        if self._signature_genome_build is None:
            raise ValueError(
                "Genome build not recorded. "
                "Call run_signature_decomposition() first."
            )
        return self._signature_genome_build

    @property
    def contexts_by_gene(self):
        """Trinucleotide context counts by gene (lazy loaded)."""
        if self._contexts_by_gene is None:
            raise ValueError(
                "Contexts by gene not loaded. "
                "Call generate_contexts_by_gene() or load_dataset() first."
            )
        return self._contexts_by_gene

    @contexts_by_gene.setter
    def contexts_by_gene(self, value):
        """Set trinucleotide context counts by gene."""
        self._contexts_by_gene = value

    @property
    def contexts_by_gene_syn(self):
        """Synonymous SBS opportunity counts by gene (lazy loaded)."""
        if self._contexts_by_gene_syn is None:
            raise ValueError(
                "Synonymous opportunity counts not loaded. Call "
                "generate_consequence_contexts_by_gene() or "
                "load_dataset() first."
            )
        return self._contexts_by_gene_syn

    @contexts_by_gene_syn.setter
    def contexts_by_gene_syn(self, value):
        """Set synonymous SBS opportunity counts by gene."""
        self._contexts_by_gene_syn = value

    @property
    def contexts_by_gene_nonsyn(self):
        """Non-synonymous SBS opportunity counts by gene (lazy)."""
        if self._contexts_by_gene_nonsyn is None:
            raise ValueError(
                "Non-synonymous opportunity counts not loaded. Call "
                "generate_consequence_contexts_by_gene() or "
                "load_dataset() first."
            )
        return self._contexts_by_gene_nonsyn

    @contexts_by_gene_nonsyn.setter
    def contexts_by_gene_nonsyn(self, value):
        """Set non-synonymous SBS opportunity counts by gene."""
        self._contexts_by_gene_nonsyn = value

    def has_consequence_contexts_by_gene(self):
        """Whether the consequence-split opportunity tables exist."""
        return (
            self._contexts_by_gene_syn is not None
            and self._contexts_by_gene_nonsyn is not None
        )

    def has_mutational_matrices(self):
        """Check if mutational matrices have been generated.

        Checks for the existence of the output directory created by
        SigProfilerMatrixGenerator at
        `location_maf_files/output/`.

        Returns
        -------
        bool
            True if mutational matrices exist, False otherwise.

        Examples
        --------
        >>> dataset = MutationDataset(
        ...     location_maf_files="data/maf_files",
        ...     signature_class="SBS")
        >>> if not dataset.has_mutational_matrices():
        ...     dataset.generate_mutational_matrices()
        """
        from pathlib import Path

        output_dir = Path(self.location_maf_files) / "output"
        return output_dir.exists()

    @record_call
    def generate_mutational_matrices(
        self,
        reference_genome="GRCh38",
        force_generation=False,
        **kwargs,
    ):
        """Generate mutational matrices using SigProfilerMatrixGenerator.

        Runs
        :func:`mutational_matrices_generator.mutational_matrices_generation`
        on the dataset's MAF files. Matrices are saved to
        `location_maf_files/output/`.

        Parameters
        ----------
        reference_genome : str, optional
            Reference genome assembly. Default is 'GRCh38'.
        force_generation : bool, optional
            If True, deletes existing output directory and
            regenerates all matrices. Default is False.
        **kwargs : dict
            Additional keyword arguments passed to
            :func:`mutational_matrices_generator.mutational_matrices_generation`.
            Common options:
            - exome : bool (default True)
            - seqInfo : bool (default True, required for ID)
            - plot : bool (default False)

        Returns
        -------
        Path
            Path to the output directory containing generated
            matrices.

        Notes
        -----
        **IMPORTANT for ID signature class**: The seqInfo parameter
        defaults to True, which is required for proper ID mutation
        type annotation. Do not set it to False when
        signature_class='ID'.

        Examples
        --------
        >>> # Generate matrices for SBS
        >>> dataset = MutationDataset(
        ...     location_maf_files="data/maf_files",
        ...     signature_class="SBS")
        >>> output_path = dataset.generate_mutational_matrices()
        >>>
        >>> # Generate with custom parameters
        >>> output_path = dataset.generate_mutational_matrices(
        ...     reference_genome='GRCh37',
        ...     exome=True,
        ...     plot=True)

        See Also
        --------
        mutational_matrices_generator.mutational_matrices_generation
        has_mutational_matrices : Check if matrices exist
        run_signature_decomposition : Decompose signatures

        """
        from .mutational_matrices_generator import (
            mutational_matrices_generation,
        )

        return mutational_matrices_generation(
            path_to_input_files=self.location_maf_files,
            reference_genome=reference_genome,
            force_generation=force_generation,
            **kwargs,
        )

    @record_call
    def run_signature_decomposition(
        self,
        force_generation=False,
        exome=None,
        cosmic_version=None,
        genome_build="GRCh38",
        **kwargs,
    ):
        """Run COSMIC signature decomposition on mutational matrices.

        Runs signature decomposition using the appropriate mutational
        matrix based on the dataset's signature_class. If the required
        mutational matrices are missing, they will be generated first
        using :func:`generate_mutational_matrices`, passing through the
        reference genome and exome flag specified here.

        Results are automatically saved to:
        `{location_maf_files}/signature_decomposition/{signature_class}/`

        Parameters
        ----------
        exome : bool, optional
            Whether exome-normalized signatures are expected. When
            None (default), falls back to values provided via ``kwargs``
            or True. Passed both to mutational matrix generation (if
            needed) and to the signature decomposition step.
        cosmic_version : float, optional
            COSMIC signature version to use. Default is 3.4 unless
            overridden via ``kwargs``. Stored for future reference.
        genome_build : str, optional
            Genome build used both for mutational matrix generation
            (as the reference genome) and for the signature
            decomposition step. Default is 'GRCh38' unless overridden
            via ``kwargs``.
        force_generation : bool, optional
            If True, deletes existing results and re-runs
            decomposition. Default is False.
        **kwargs : dict
            Additional keyword arguments passed to
            :func:`signature_decomposition.signature_decomposition`.
            Common options:
            - exome : bool (default matches matrix)
            - cosmic_version : float (default 3.4)
            - genome_build : str (default 'GRCh38')
            - exclude_signature_subgroups : list or tuple
            - include_signature_subgroups : list or tuple
        For backward compatibility, `exome`, `cosmic_version`, and
        `genome_build` can also be provided via ``kwargs`` when the
        dedicated parameters are left as None.

        Returns
        -------
        pd.DataFrame
            Signature assignment matrix with samples as index and
            signatures as columns. Values are the number of
            mutations attributed to each signature in each sample.

        Raises
        ------
        FileNotFoundError
            If mutational matrices cannot be located even after
            attempting to generate them automatically. In that case
            re-run generate_mutational_matrices() manually to inspect
            the failure.

        Notes
        -----
        The function automatically:
        - Selects the appropriate matrix file based on
          signature_class (SBS96, DBS78, or ID83)
        - Sets input_type='matrix'
        - Sets collapse_to_SBS96=False for DBS and ID signature
          classes

        Standard matrix resolutions used:
        - SBS: SBS96 (96 trinucleotide contexts)
        - DBS: DBS78 (78 doublet base substitution contexts)
        - ID: ID83 (83 indel contexts)

        The results are stored in the dataset's _sig_assignments
        attribute and can be accessed via the sig_assignments
        property. The genome build (used both as reference genome and
        for COSMIC signatures), exome flag, and COSMIC version are
        also recorded for future reference.

        Examples
        --------
        >>> dataset = MutationDataset(
        ...     location_maf_files="data/maf_files",
        ...     signature_class="SBS")
        >>>
        >>> # Run signature decomposition (generates matrices if needed)
        >>> assignments = dataset.run_signature_decomposition(
        ...     exome=True,
        ...     cosmic_version=3.4)
        >>>
        >>> # Access results and normalized signature matrix
        >>> print(dataset.sig_assignments.head())
        >>> print(dataset.signature_matrix.head())

        See Also
        --------
        signature_decomposition.signature_decomposition
        generate_mutational_matrices : Generate matrices first
        has_mutational_matrices : Check if matrices exist
        """
        title = "Signature decomposition"
        print("=" * len(title))
        print(title)
        print("=" * len(title))

        import logging
        from pathlib import Path

        from .signature_decomposition import (
            signature_decomposition as run_sig_decomp,
        )

        logger = logging.getLogger(__name__)

        if exome is None:
            exome = kwargs.pop("exome", True)
        else:
            kwargs.pop("exome", None)

        if cosmic_version is None:
            cosmic_version = kwargs.pop("cosmic_version", 3.4)
        else:
            kwargs.pop("cosmic_version", None)

        if genome_build is None:
            genome_build = kwargs.pop("genome_build", "GRCh38")
        else:
            kwargs.pop("genome_build", None)

        # With the channel universe the matrix is built from the
        # in-universe calls of mutation_db itself, not from the raw
        # MAF files, so the fit sees exactly the calls the burden and
        # the opportunity describe. It gets its own matrix file and
        # results directory: a fit cached from the MAF-wide matrix
        # must never be served for it.
        universe = (
            self.has_channel_universe()
            and self.signature_class == "SBS"
        )
        if universe:
            from .signature_decomposition import (
                build_sbs96_matrix_from_mutation_db,
            )

            universe_matrix = (
                Path(self.location_maf_files)
                / "output"
                / "SBS"
                / "mutational_matrix.SBS96.exome.channel_universe"
            )
            build_sbs96_matrix_from_mutation_db(
                self.mutation_db, universe_matrix
            )
        elif not self.has_mutational_matrices():
            logger.info(
                "Mutational matrices not found. "
                "Generating them before signature decomposition..."
            )
            matrix_kwargs = {}
            if exome is not None:
                matrix_kwargs["exome"] = exome
            self.generate_mutational_matrices(
                reference_genome=genome_build,
                force_generation=False,
                **matrix_kwargs,
            )
            logger.info("...done.")
            print()

        if not universe and not self.has_mutational_matrices():
            raise FileNotFoundError(
                f"Mutational matrices not found at "
                f"{self.location_maf_files}/output/. "
                "Automatic generation failed. "
                "Run generate_mutational_matrices() manually for "
                "more details."
            )

        # Determine which matrix to use based on signature_class
        matrix_map = {
            "SBS": "SBS96",
            "DBS": "DBS78",
            "ID": "ID83",
        }

        # Provide helpful error for common mistakes
        if self.signature_class not in matrix_map:
            # Suggest correction for old aliases
            if self.signature_class == "SNP":
                raise ValueError(
                    "signature_class='SNP' is not supported. "
                    "Use signature_class='SBS' instead. "
                    "Create a new dataset with: "
                    "MutationDataset(location_maf_files=..., "
                    "signature_class='SBS')"
                )
            elif self.signature_class == "INDEL":
                raise ValueError(
                    "signature_class='INDEL' is not supported. "
                    "Use signature_class='ID' instead. "
                    "Create a new dataset with: "
                    "MutationDataset(location_maf_files=..., "
                    "signature_class='ID')"
                )
            else:
                raise ValueError(
                    f"Signature decomposition not supported for "
                    f"signature_class='{self.signature_class}'. "
                    f"Supported classes: {list(matrix_map.keys())}"
                )

        matrix_resolution = matrix_map[self.signature_class]
        matrix_filename = (
            f"mutational_matrix.{matrix_resolution}.exome"
        )

        # Build path to matrix file
        output_dir = Path(self.location_maf_files) / "output"
        matrix_dir = output_dir / self.signature_class
        matrix_path = (
            universe_matrix
            if universe
            else matrix_dir / matrix_filename
        )

        # Check that the specific matrix file exists
        if not matrix_path.exists():
            raise FileNotFoundError(
                f"Matrix file not found at {matrix_path}. "
                f"Expected {matrix_resolution} matrix for "
                f"{self.signature_class} signature class. "
                "Run generate_mutational_matrices() first."
            )

        # Create results directory in standard location
        sig_decomp_dir = (
            Path(self.location_maf_files) / "signature_decomposition"
        )
        sig_decomp_dir.mkdir(parents=True, exist_ok=True)

        results_dir = sig_decomp_dir / (
            f"{self.signature_class}_channel_universe"
            if universe
            else self.signature_class
        )

        # Check if results already exist
        solution_dir = results_dir / "Assignment_Solution"
        results_exist = solution_dir.exists() and not force_generation

        if results_exist:
            logger.info(
                f"Signature decomposition for {self.signature_class} "
                f"was previously run and will be loaded from "
                f"{results_dir}. To re-run decomposition, use "
                f"force_generation=True."
            )
        else:
            logger.info(
                f"Running signature decomposition for "
                f"{self.signature_class} using matrix: {matrix_path}"
            )

        # Set collapse_to_SBS96=False for ID and DBS
        collapse_to_SBS96 = (
            self.signature_class == "SBS"
            if "collapse_to_SBS96" not in kwargs
            else kwargs.pop("collapse_to_SBS96")
        )

        # Run signature decomposition
        self._sig_assignments = run_sig_decomp(
            results_dir=str(results_dir),
            input_data=str(matrix_path),
            input_type="matrix",
            collapse_to_SBS96=collapse_to_SBS96,
            force_generation=force_generation,
            exome=exome,
            cosmic_version=cosmic_version,
            genome_build=genome_build,
            **kwargs,
        )

        if not results_exist:
            logger.info("... done with signature decomposition.")
            print()

        # Load the normalized signature matrix
        sig_matrix_path = (
            solution_dir
            / "Signatures"
            / "Assignment_Solution_Signatures.txt"
        )

        if sig_matrix_path.exists():
            self._signature_matrix = pd.read_csv(
                sig_matrix_path, sep="\t", index_col=0
            )
            logger.info(
                f"Loaded normalized signature matrix from "
                f"{sig_matrix_path}"
            )
            print()
        else:
            logger.warning(
                f"Signature matrix not found at {sig_matrix_path}"
            )
            self._signature_matrix = None

        self._signature_reference_genome = genome_build
        self._signature_exome = exome
        self._signature_cosmic_version = cosmic_version
        self._signature_genome_build = genome_build

        print()
        return self._sig_assignments

    @record_call
    def run_two_pass_signature_decomposition(
        self,
        artifact_threshold=0.5,
        force_generation=False,
        exome=None,
        cosmic_version=None,
        genome_build="GRCh38",
        treatment_load_threshold=None,
        prevalence_override_min_fraction=None,
        min_burden_for_diagnostics=100,
        **kwargs,
    ):
        """Two-pass, diagnostic-aware signature decomposition.

        Fits signature decomposition twice rather than once. Pass A is
        a fully unrestricted diagnostic fit -- no per-cancer-type
        table, no `treatment_naive`, artifact signatures included --
        used to compute up to three independent signals before pass B:

        1. **Artifact-mutation detection** (always on): each
           mutation's probability mass on
           `constants.ARTIFACT_SIGNATURES`
           (`signature_attribution.compute_signature_probability_mass`),
           used to drop (:func:`qc.flag_artifact_signature_mutations`)
           mutations dominantly attributed to a technical artifact --
           without simply excluding artifact signatures from the fit,
           which would just force their mutations onto whichever real
           signature fits next-best (see this project's plan for the
           full rationale).
        2. **Treatment-signature-load sample QC** (opt-in via
           `treatment_load_threshold`): TCGA's "treatment-naive"
           clinical annotation is retrospective self-report and can
           miss real cases. A sample whose *unrestricted* fit
           attributes an implausible fraction of its burden to
           `constants.TREATMENT_ASSOCIATED_SIGNATURES` is dropped
           entirely (:func:`qc.flag_treatment_signature_samples`) --
           sample-level, not mutation-level, because real treatment
           mutagenesis reshapes a tumor's whole subsequent
           evolutionary history, unlike a sequencing artifact. Gated
           by `min_burden_for_diagnostics`: a naive threshold with no
           burden gate is dominated by low-count NNLS noise, not real
           contamination (see this project's plan and TODO.md's
           2026-08-25 groundwork).
        3. **Prevalence-based per-cancer-type table override** (opt-in
           via `prevalence_override_min_fraction`): a signature the
           table excludes for this cancer type but that recurs across
           enough of the cohort's own adequately-powered tumors is
           kept in pass B's basis instead
           (`signature_decomposition.compute_prevalence_overrides`) --
           a prior override, not a table replacement, and it never
           touches the treatment or artifact lists (see that
           function's docstring for the full rationale). Computed
           *after* step 2 removes treatment-flagged samples, so a
           contaminated tumor about to be dropped can't inflate the
           apparent prevalence of whatever signature it leaks into.

        Then:

        - Samples flagged by step 2 and mutations flagged by step 1
          are dropped from `self.mutation_db` -- guaranteeing they're
          excluded from burden, gene presence, and every other
          downstream calculation that reads `mutation_db`, not just
          from pass B's fit.
        - **Pass B**: rebuild the SBS96 matrix directly from the
          cleaned `mutation_db` (not the original MAF files -- single
          source of truth with what `mutation_db` now holds) and refit
          with the final exclusion set (per-cancer-type table, net of
          any step-3 overrides, unioned with the treatment list if
          `treatment_naive` and always with `ARTIFACT_SIGNATURES`).
          This becomes the "official" result: ``self.sig_assignments``
          / ``self.signature_matrix`` are overwritten with pass B's,
          and ``self.mutation_db`` is overwritten with the cleaned
          version, once this method returns.

        Requires ``self.mutation_db`` to already be built (e.g.
        ``self.generate_mutation_db(qc_mode=True, ...)``) *before*
        calling this -- pass A's diagnostics need it, and it can't be
        built afterward without regenerating over the cleaned data.
        :meth:`build_full_dataset` afterwards keeps the cleaned
        ``mutation_db`` by default; passing it
        ``regenerate_mutation_db=True`` would rebuild the original,
        uncleaned one from the MAFs.

        **Caching pitfall, found the hard way (2026-08-26): pass A and
        pass B cache in *two separate directories*, and
        `force_generation=False`'s cache check is existence-only, with
        no awareness of `cosmic_version`/exclusion lists/thresholds
        changing between calls.** Pass A caches under the standard
        ``{location_maf_files}/signature_decomposition/{signature_class}/``
        directory (shared with any plain :meth:`run_signature_decomposition`
        call); pass B caches separately, under a
        ``..._{signature_class}_artifact_cleaned`` directory. Clearing
        or backing up only one of the two before a rerun with
        different parameters (e.g. a COSMIC version bump) lets the
        *other* one silently serve stale results with no error and no
        warning -- caught only because pass B's stale cache reflected
        a different set of cleaned tumors than pass A's fresh one,
        producing a one-tumor mismatch between ``mutation_db`` and
        ``sig_assignments`` that surfaced as an all-NaN row deep in
        downstream covariate-effect estimation, far from the actual
        cause. Any rerun with different fit parameters must clear (or
        back up) **both** directories, not just one. Since 2026-09-30
        each cache also stores a fingerprint of its input matrix and
        settings (:func:`signature_decomposition.signature_decomposition`)
        and is refitted when they differ, so a rebuilt matrix -- e.g.
        without the calls on germline-masked alleles -- can no longer
        load old exposures.

        Only supports ``signature_class="SBS"`` (the matrix rebuild
        uses `constants.canonical_types_order`, which is SBS96-specific).

        Parameters
        ----------
        artifact_threshold : float, default 0.5
            Forwarded to `qc.flag_artifact_signature_mutations`. Not
            derived from theory -- tune against the real distribution
            observed on a few pilot cohorts (see this project's plan).
        treatment_load_threshold : float, optional
            Forwarded to `qc.flag_treatment_signature_samples` as
            `threshold`. `None` (default) disables step 2 entirely --
            no sample is dropped for treatment-signature load.
        prevalence_override_min_fraction : float, optional
            Forwarded to `signature_decomposition.compute_prevalence_overrides`
            as `min_prevalence`. `None` (default) disables step 3
            entirely -- the per-cancer-type table is used as-is.
        min_burden_for_diagnostics : int, default 100
            Minimum fitted mutation count (pass A's per-sample
            assignment total) for a sample to be eligible for any of
            steps 1-3 -- all three read pass A's per-sample fit, which
            is too noisy to trust below this count (see this
            project's plan). Below it no mutation is flagged by step
            1, no sample by step 2, and none contributes to step 3's
            prevalence counts. Step 1 took no gate until 2026-10-04:
            low-burden tumors lost 4-9% of their calls, driver
            hotspots among them.
        force_generation, exome, cosmic_version, genome_build :
            Forwarded to both passes (see :meth:`run_signature_decomposition`
            for defaults).
        **kwargs : dict
            Forwarded to pass A unchanged, *except*
            `exclude_signature_subgroups` and `treatment_naive`, which
            this method consumes itself (pass A must not receive
            either -- it has to stay fully unrestricted to serve as
            steps 2 and 3's diagnostic fit) and re-applies to pass B
            after resolving step 3's overrides.
            `exclude_signature_subgroups` may be a cancer-type
            shorthand, a `(location, cancer_type)` tuple, or an
            explicit signature list (e.g. main.py's missing-PCAWG-row
            fallback); step 3 only has a table to override against for
            the first two forms. `exclude_artifacts` is set explicitly
            by this method for each pass and must not be passed here.

        Returns
        -------
        pd.DataFrame
            Pass B's signature assignments (also stored in
            ``self.sig_assignments``).

        Examples
        --------
        After :meth:`generate_mutation_db` (QC on), with the settings the
        tutorial uses:

        >>> dataset.run_two_pass_signature_decomposition(
        ...     exclude_signature_subgroups="HNSC", treatment_naive=True,
        ...     genome_build="GRCh38", exome=True, cosmic_version=3.6,
        ...     artifact_threshold=0.5, treatment_load_threshold=0.2,
        ...     prevalence_override_min_fraction=0.15,
        ...     min_burden_for_diagnostics=100)
        >>> dataset.sig_assignments.shape  # tumors x signatures
        """
        if self.signature_class != "SBS":
            raise NotImplementedError(
                "run_two_pass_signature_decomposition only supports "
                "signature_class='SBS' (the pass-B matrix rebuild "
                "uses constants.canonical_types_order, which is "
                "SBS96-specific)."
            )
        if not self.has_mutation_db():
            raise ValueError(
                "mutation_db must be built first (e.g. "
                "generate_mutation_db(qc_mode=True, ...)) -- pass A's "
                "diagnostics need it."
            )
        if "exclude_artifacts" in kwargs:
            raise TypeError(
                "exclude_artifacts is set explicitly per pass by "
                "this method and must not be passed to "
                "run_two_pass_signature_decomposition."
            )

        from .constants import (
            ARTIFACT_SIGNATURES,
            TREATMENT_ASSOCIATED_SIGNATURES,
        )
        from .qc import (
            flag_artifact_signature_mutations,
            flag_treatment_signature_samples,
        )
        from .signature_attribution import (
            compute_signature_probability_mass,
        )
        from .signature_decomposition import (
            build_sbs96_matrix_from_mutation_db,
            compute_prevalence_overrides,
            resolve_exclusion_list,
        )
        from .signature_decomposition import (
            signature_decomposition as run_sig_decomp,
        )

        # Consumed here, not forwarded to pass A -- pass A must be
        # fully unrestricted to serve as the diagnostic fit for steps
        # 2 and 3 below, which is a real change from a design where
        # pass A already excluded the table and treatment signatures.
        raw_exclude = kwargs.pop("exclude_signature_subgroups", None)
        treatment_naive = kwargs.pop("treatment_naive", True)

        title = "Two-pass signature decomposition: pass A (unrestricted diagnostic fit)"
        print("=" * len(title))
        print(title)
        print("=" * len(title))
        self.run_signature_decomposition(
            force_generation=force_generation,
            exome=exome,
            cosmic_version=cosmic_version,
            genome_build=genome_build,
            exclude_artifacts=False,
            **kwargs,
        )
        pass_a_assignments = self._sig_assignments
        pass_a_signature_matrix = self._signature_matrix
        if pass_a_signature_matrix is None:
            raise RuntimeError(
                "Pass A's normalized signature matrix wasn't loaded "
                "-- can't compute per-mutation artifact probabilities."
            )
        print()

        pass_a_totals = pass_a_assignments.sum(axis=1)

        # --- Step 2: treatment-signature-load sample QC (opt-in) ---
        working_db = self.mutation_db
        if treatment_load_threshold is not None:
            treatment_cols = [
                c
                for c in TREATMENT_ASSOCIATED_SIGNATURES
                if c in pass_a_assignments.columns
            ]
            treatment_totals = (
                pass_a_assignments[treatment_cols].sum(axis=1)
                if treatment_cols
                else pd.Series(0.0, index=pass_a_assignments.index)
            )
            # np.nan, not pd.NA: a zero-burden tumor (all-zero
            # exposures) made the ratio an object column holding
            # pd.NA, which astype(float) cannot convert.
            treatment_load = treatment_totals.astype(
                float
            ) / pass_a_totals.astype(float).replace(0, np.nan)
            # Below the burden gate, an unrestricted fit's fraction is
            # too noisy to trust as a QC signal -- never flag these
            # (NaN > threshold is False, so this is sufficient).
            treatment_load[
                pass_a_totals < min_burden_for_diagnostics
            ] = float("nan")

            tagged_samples_db = flag_treatment_signature_samples(
                working_db,
                treatment_load,
                threshold=treatment_load_threshold,
            )
            flagged_mask = (
                tagged_samples_db["problem"]
                == "treatment_signature_sample"
            )
            n_samples_flagged = tagged_samples_db.loc[
                flagged_mask, "Tumor_Sample_Barcode"
            ].nunique()
            logger.info(
                f"Pass A: {n_samples_flagged} sample(s) flagged as "
                "treatment-signature-contaminated "
                f"(threshold={treatment_load_threshold}, "
                f"min_burden={min_burden_for_diagnostics}) and "
                "dropped entirely."
            )
            working_db = tagged_samples_db[
                tagged_samples_db["problem"].isna()
            ].drop(columns="problem")
            treated_calls = tagged_samples_db.loc[
                flagged_mask, "Tumor_Sample_Barcode"
            ].value_counts()
        else:
            treated_calls = pd.Series(dtype="int64")

        surviving_samples = set(
            working_db["Tumor_Sample_Barcode"].unique()
        )
        diagnostic_pool = pass_a_assignments.loc[
            pass_a_assignments.index.isin(surviving_samples)
            & (pass_a_totals >= min_burden_for_diagnostics)
        ]

        # --- Resolve pass B's exclusion set, always explicit -------
        # Built by hand rather than forwarded as a cancer-type
        # shorthand, so `exclude_artifacts` is never silently a no-op
        # (it only has an effect when exclude_signature_subgroups
        # resolves from a string/tuple, not when it's already a list
        # -- true for the missing-PCAWG-row fallback case below, so
        # this method never relies on that parameter at all).
        location = None
        cancer_type = None
        if isinstance(raw_exclude, str):
            cancer_type = raw_exclude
        elif isinstance(raw_exclude, tuple) and len(raw_exclude) == 2:
            location, cancer_type = raw_exclude

        if cancer_type is not None:
            base_table_exclusion = set(
                resolve_exclusion_list(
                    cancer_type,
                    location=location,
                    treatment_naive=False,
                    exclude_artifacts=False,
                )
            )
        elif raw_exclude is None:
            base_table_exclusion = set()
        else:
            # Already an explicit list.
            base_table_exclusion = (
                set(raw_exclude)
                - set(TREATMENT_ASSOCIATED_SIGNATURES)
                - set(ARTIFACT_SIGNATURES)
            )

        # --- Step 3: prevalence-based table override (opt-in) ------
        overrides = set()
        if (
            prevalence_override_min_fraction is not None
            and base_table_exclusion
        ):
            overrides = compute_prevalence_overrides(
                diagnostic_pool,
                base_table_exclusion,
                min_prevalence=prevalence_override_min_fraction,
            )
            if overrides:
                logger.info(
                    f"Pass A: prevalence override -- {sorted(overrides)} "
                    f"recur in >= {100 * prevalence_override_min_fraction:.0f}% "
                    f"of {len(diagnostic_pool)} adequately-powered "
                    "tumors despite the per-cancer-type table "
                    "excluding them; kept in pass B's basis."
                )

        final_exclusion = base_table_exclusion - overrides
        if treatment_naive:
            final_exclusion |= set(TREATMENT_ASSOCIATED_SIGNATURES)
        final_exclusion |= set(ARTIFACT_SIGNATURES)

        logger.info(
            "Computing per-mutation artifact-signature probability "
            "mass from pass A's fit..."
        )
        artifact_mass = compute_signature_probability_mass(
            working_db,
            pass_a_assignments,
            pass_a_signature_matrix,
            target_signatures=ARTIFACT_SIGNATURES,
        )
        artifact_mass = pd.Series(
            artifact_mass, index=working_db.index
        )
        # Below the burden gate a tumor's pass A fit is a handful of
        # mutations spread over whichever signatures happen to fit
        # them, and a mutation whose type only the artifact
        # signature can emit gets artifact mass 1 -- real driver
        # hotspots included (thyroid BRAF V600E, thymoma GTF2I L424H).
        # Never flag a mutation there, as steps 2 and 3 never use
        # such a tumor.
        low_burden = working_db["Tumor_Sample_Barcode"].map(
            pass_a_totals < min_burden_for_diagnostics
        )
        low_burden = low_burden.fillna(True).astype(bool)
        n_gated = int(
            (low_burden & (artifact_mass > artifact_threshold)).sum()
        )
        if n_gated:
            logger.info(
                f"Pass A: {n_gated} mutation(s) above the artifact "
                "threshold kept: their tumors' pass A burden is below "
                f"{min_burden_for_diagnostics}."
            )
        artifact_mass = artifact_mass.where(~low_burden, 0.0)

        tagged_db = flag_artifact_signature_mutations(
            working_db,
            artifact_mass,
            threshold=artifact_threshold,
        )
        n_flagged = (
            tagged_db["problem"] == "artifact_signature_mutation"
        ).sum()
        logger.info(
            f"Pass A: {n_flagged}/{len(tagged_db)} mutations "
            f"({100 * n_flagged / len(tagged_db):.2f}%) flagged as "
            "artifact-signature-attributed "
            f"(threshold={artifact_threshold})."
        )
        cleaned_db = tagged_db[tagged_db["problem"].isna()].drop(
            columns="problem"
        )
        artifact_calls = tagged_db.loc[
            tagged_db["problem"] == "artifact_signature_mutation",
            "Tumor_Sample_Barcode",
        ].value_counts()

        # Pass B's input: rebuilt directly from the cleaned mutation
        # set, not re-derived from the original MAF files.
        matrix_dir = (
            Path(self.location_maf_files)
            / "output"
            / self.signature_class
        )
        suffix = (
            ".channel_universe" if self.has_channel_universe() else ""
        )
        pass_b_matrix_path = (
            matrix_dir
            / f"mutational_matrix.SBS96.exome{suffix}.artifact_cleaned"
        )
        build_sbs96_matrix_from_mutation_db(
            cleaned_db, pass_b_matrix_path
        )

        pass_b_results_dir = (
            Path(self.location_maf_files)
            / "signature_decomposition"
            / (
                f"{self.signature_class}"
                f"{suffix.replace('.', '_')}_artifact_cleaned"
            )
        )

        title = "Two-pass signature decomposition: pass B (final fit)"
        print("=" * len(title))
        print(title)
        print("=" * len(title))

        resolved_exome = True if exome is None else exome
        resolved_cosmic_version = (
            3.4 if cosmic_version is None else cosmic_version
        )

        pass_b_assignments = run_sig_decomp(
            results_dir=str(pass_b_results_dir),
            input_data=str(pass_b_matrix_path),
            input_type="matrix",
            collapse_to_SBS96=True,
            force_generation=force_generation,
            exome=resolved_exome,
            cosmic_version=resolved_cosmic_version,
            genome_build=genome_build,
            exclude_signature_subgroups=sorted(final_exclusion),
            **kwargs,
        )

        pass_b_sig_matrix_path = (
            pass_b_results_dir
            / "Assignment_Solution"
            / "Signatures"
            / "Assignment_Solution_Signatures.txt"
        )
        if pass_b_sig_matrix_path.exists():
            pass_b_signature_matrix = pd.read_csv(
                pass_b_sig_matrix_path, sep="\t", index_col=0
            )
        else:
            logger.warning(
                f"Pass B signature matrix not found at "
                f"{pass_b_sig_matrix_path}"
            )
            pass_b_signature_matrix = None

        # Pass B is the official result: everything downstream (burden,
        # mu_tau, gene presence, R^2) must see the same cleaned
        # mutation set pass B was fit on.
        self._mutation_db = cleaned_db
        # Recorded here, where the removals take effect, and added to
        # what earlier runs recorded: a rerun on the cleaned set counts
        # only what it removes itself, and a run that fails before
        # this point records nothing.
        if self._qc_ledger is not None:
            from .qc_ledger import ledger_rows

            self.record_qc_steps(
                pd.concat(
                    [
                        ledger_rows(
                            treated_calls.clip(upper=1),
                            "tumors",
                            "treatment_signature_load",
                        ),
                        ledger_rows(
                            treated_calls,
                            "calls",
                            "treatment_signature_sample",
                        ),
                        ledger_rows(
                            artifact_calls,
                            "calls",
                            "artifact_signature_mutation",
                        ),
                    ],
                    ignore_index=True,
                ),
                steps=(),
            )
        self._sig_assignments = pass_b_assignments
        self._signature_matrix = pass_b_signature_matrix

        print()
        return pass_b_assignments

    @record_call
    def generate_contexts_by_gene(
        self, fastas=None, gene_universe="wes_target"
    ):
        """Generate trinucleotide context counts by gene.

        Computes trinucleotide context counts from FASTA files and
        stores them in ``self._contexts_by_gene``.

        Parameters
        ----------
        fastas : str, Path, list, or None, default None
            Path to FASTA file(s) containing gene sequences. Can be:
            - Single FASTA file path (str or Path)
            - List of FASTA file paths
            - None: automatically uses locations.location_cds_fasta
        gene_universe : {"wes_target", "own_cohort"}, default "wes_target"
            Which genes to compute contexts (and, downstream, mutation
            rates) for:

            - ``"wes_target"`` (the default; it was ``"own_cohort"``
              until November 2026): the union of genes
              present in this dataset's own mutation database *and*
              MC3's TCGA WES-target gene set
              (:func:`sigmutsel.wes_target.get_wes_target_gene_ids`)
              -- a principled, cohort-independent approximation of
              which genes were actually capturable by TCGA's
              sequencing. Always a superset of ``"own_cohort"``'s
              result: genes with real mutation evidence are never
              dropped just because they're absent from the WES-target
              set (which can happen for genes annotated only in
              newer GENCODE releases than the target BED's hg19
              build). Right for whole-exome data; a targeted panel
              needs its own gene list, which this method does not
              take yet.
            - ``"own_cohort"``: restricted to genes present in this
              dataset's own mutation database. Dropping the genes no
              tumor happened to mutate shrinks the denominator of
              each tumor's gene shares, so every rate comes out too
              high, most in low-burden cohorts. Kept to reproduce
              datasets built before the default changed.

        Returns
        -------
        pd.DataFrame
            DataFrame with genes as index and trinucleotide contexts
            as columns. Each entry is the count of that context
            in that gene's sequence.

        Notes
        -----
        The mutation database must be loaded before calling this
        method (e.g., via generate_mutation_db() or load_dataset()).

        Trinucleotide contexts are represented as 3-letter strings
        (e.g., 'ACA', 'TCG'). The counts represent how many times
        each trinucleotide appears in the gene's coding sequence.

        Examples
        --------
        >>> from locations import location_cds_fasta
        >>>
        >>> # Generate mutation database first
        >>> dataset.generate_mutation_db()
        >>>
        >>> # Generate contexts (caching handled internally)
        >>> contexts = dataset.generate_contexts_by_gene(
        ...     location_cds_fasta)
        >>>
        >>> # Access the data
        >>> print(dataset.contexts_by_gene.head())
        """
        from .contexts_by_gene import compute_contexts_by_gene

        restrict_to_db = self._resolve_gene_universe(gene_universe)

        if self.has_channel_universe():
            self._generate_channel_opportunity(restrict_to_db, fastas)
            self._contexts_by_gene_gene_universe = gene_universe
            return self._contexts_by_gene

        self._contexts_by_gene = compute_contexts_by_gene(
            fastas, restrict_to_db=restrict_to_db
        )
        self._contexts_by_gene_gene_universe = gene_universe

        return self._contexts_by_gene

    def _generate_channel_opportunity(self, keep_ids, fastas=None):
        """Fill every opportunity table from the channel universe.

        One pass builds them all, so they cannot disagree:
        ``contexts_by_gene`` (the site count behind the common
        denominator), the four channel tables, ``contexts_by_gene_syn``
        and ``contexts_by_gene_nonsyn`` (``mis + non + spl``, which the
        rate model pools in this stage), and the per-gene transcript
        record. The territory and splice padding are the ones the
        calls were classified with, read from
        :attr:`channel_universe`, so calls and opportunity always
        cover one territory.
        """
        from .channel_universe import (
            channel_opportunity,
            load_or_build_transcript_models,
            resolve_keep_ids_for_universe,
        )

        params = self._channel_universe or {
            "territory": "mc3",
            "splice_padding": 0,
        }
        models = load_or_build_transcript_models(fasta_paths=fastas)
        mask_af = params.get("germline_mask_af")
        from .site_weights import SiteWeights

        tables = channel_opportunity(
            keep_ids=resolve_keep_ids_for_universe(keep_ids),
            territory=params["territory"],
            splice_padding=params["splice_padding"],
            models=models,
            germline_mask_af=mask_af,
            site_weights=SiteWeights.from_dict(
                params.get("site_weights")
            ),
            exclude_repeats=params.get("exclude_repeats", False),
            exclude_overlaps=params.get("exclude_overlaps", False),
            capture=self.capture,
        )
        self._contexts_by_gene = tables["contexts"]
        self._contexts_by_gene_syn = tables["syn"]
        self._contexts_by_gene_mis = tables["mis"]
        self._contexts_by_gene_non = tables["non"]
        self._contexts_by_gene_spl = tables["spl"]
        self._contexts_by_gene_esyn = tables["esyn"]
        self._contexts_by_gene_nonsyn = (
            tables["mis"] + tables["non"] + tables["spl"]
        )
        self._gene_transcripts = tables["transcripts"]
        # Each assay's view holds the tables it saw first (the primary's
        # are these very frames): rebuilt tables make every view stale.
        self.__dict__.pop("_assay_cache", None)
        logger.info(
            "Channel opportunity for %d genes (%s)",
            len(self._contexts_by_gene),
            tables["transcripts"]["rule"].value_counts().to_dict(),
        )
        if mask_af is not None:
            from .germline_mask import (
                calls_on_masked_alleles,
                load_germline_mask,
                mask_label,
            )

            db = self.mutation_db
            db = db[db["in_universe"].astype(bool)]
            on = calls_on_masked_alleles(
                db, load_germline_mask(mask_af)
            )
            logger.info(
                "Germline mask %s: opportunity removed per channel %s; "
                "%d of %d in-universe calls sit on a masked allele "
                "(rescued by a pipeline; out of the model's data once "
                "marked)",
                mask_label(mask_af),
                tables["report"].get("masked_opportunity"),
                int(on.sum()),
                len(on),
            )

    def _resolve_gene_universe(self, gene_universe):
        """Turn a gene_universe name into a `restrict_to_db` argument.

        Shared by :meth:`generate_contexts_by_gene` and
        :meth:`generate_consequence_contexts_by_gene` so the two
        opportunity tables can never be built over different gene
        sets. See :meth:`generate_contexts_by_gene` for what the
        accepted values mean.
        """
        if self._mutation_db is None:
            raise ValueError(
                "Mutation database must be loaded before computing "
                "contexts. Call generate_mutation_db() or "
                "load_dataset() first."
            )

        # A gene is "observed" through the calls the model reads.
        db = self.model_db

        if gene_universe == "own_cohort":
            return db

        if gene_universe == "wes_target":
            from .wes_target import get_wes_target_gene_ids

            own_mask = db["variant"].notna() & (
                db["ensembl_gene_id"].notna()
            )
            own_ids = set(
                db.loc[own_mask, "ensembl_gene_id"].astype(str)
            )
            return get_wes_target_gene_ids() | own_ids

        raise ValueError(
            f"Unknown gene_universe {gene_universe!r}; expected "
            "'own_cohort' or 'wes_target'."
        )

    @record_call
    def generate_consequence_contexts_by_gene(
        self, fastas=None, gene_universe=None
    ):
        """Generate synonymous/non-synonymous opportunity counts.

        Splits the same per-gene CDS opportunities that
        :meth:`generate_contexts_by_gene` counts into a synonymous and
        a non-synonymous channel, bucketed by the 96 canonical SBS
        types, and stores them in ``self._contexts_by_gene_syn`` and
        ``self._contexts_by_gene_nonsyn``. See
        :mod:`sigmutsel.consequence_contexts_by_gene` for the exact
        counting rules and caveats.

        Nothing in the default pipeline calls this method or consumes
        its output yet: it is additive infrastructure for the
        consequence-split rate model, and
        :meth:`build_full_dataset` deliberately does not run it (it
        costs a second full pass over the CDS FASTA).

        Parameters
        ----------
        fastas : str, Path, list, or None, default None
            Forwarded to
            :func:`consequence_contexts_by_gene.compute_consequence_contexts_by_gene`.
            Must be a **CDS** FASTA (the default,
            ``locations.location_cds_fasta``, is one) -- a sequence
            with no reading frame has no synonymous channel.
        gene_universe : {"wes_target", "own_cohort"} or None, default None
            Same meaning as in :meth:`generate_contexts_by_gene`. None
            takes the universe :meth:`generate_contexts_by_gene` used
            for this dataset (``"wes_target"`` if it has not run). The
            two must agree: the sum identity below only holds
            gene-by-gene for genes present in both tables.

        Returns
        -------
        (pd.DataFrame, pd.DataFrame)
            ``(contexts_by_gene_syn, contexts_by_gene_nonsyn)``, both
            genes × 96 canonical SBS types.

        Raises
        ------
        ValueError
            If ``signature_class`` is not ``"SBS"``. "Synonymous" is a
            codon-level concept that only makes sense for single-base
            substitutions; DBS/ID/CN/SV have no analogue and are left
            structurally untouched by this mechanism.

        Notes
        -----
        For every gene and every SBS type τ::

            contexts_by_gene_syn[τ] + contexts_by_gene_nonsyn[τ]
                == contexts_by_gene[extract_context(τ)]

        which is what makes ``p_gτ^(syn) + p_gτ^(nonsyn) == p_gτ``
        exact downstream.
        """
        from .consequence_contexts_by_gene import (
            compute_consequence_contexts_by_gene,
        )

        if self.signature_class != "SBS":
            raise ValueError(
                "Consequence-split opportunity counts are SBS-only; "
                f"this dataset has signature_class="
                f"{self.signature_class!r}. Synonymous/non-synonymous "
                "is a codon-level distinction with no clean analogue "
                "for DBS/ID/CN/SV."
            )

        if gene_universe is None:
            gene_universe = (
                self._contexts_by_gene_gene_universe or "wes_target"
            )
        restrict_to_db = self._resolve_gene_universe(gene_universe)

        if self.has_channel_universe():
            self._generate_channel_opportunity(restrict_to_db, fastas)
            return (
                self._contexts_by_gene_syn,
                self._contexts_by_gene_nonsyn,
            )

        (
            self._contexts_by_gene_syn,
            self._contexts_by_gene_nonsyn,
        ) = compute_consequence_contexts_by_gene(
            fastas, restrict_to_db=restrict_to_db
        )

        return (
            self._contexts_by_gene_syn,
            self._contexts_by_gene_nonsyn,
        )

    @record_call
    def build_full_dataset(
        self,
        fastas=None,
        gene_universe="wes_target",
        regenerate_mutation_db=None,
        **kwargs,
    ):
        """Run the full data-generation pipeline for this dataset.

        Parameters
        ----------
        fastas : str, Path, list, or None, default None
            Forwarded to :meth:`generate_contexts_by_gene`.
        gene_universe : {"wes_target", "own_cohort"}, default "wes_target"
            Forwarded to :meth:`generate_contexts_by_gene`.
        regenerate_mutation_db : bool or None, default None
            Whether to build the mutation database from the MAFs
            first (:meth:`generate_mutation_db`). None (the default)
            builds it only if none is loaded yet, so a database built
            and cleaned before -- by
            :meth:`run_two_pass_signature_decomposition`, which needs
            it *before* it can find artifact mutations and removes
            them in place -- is kept. True rebuilds it from the MAFs
            even if one is loaded (discarding any cleaning); False
            requires one to be loaded and raises otherwise. (The
            default was True until November 2026, which silently
            replaced a cleaned database with an uncleaned one unless
            False was passed.)
        **kwargs : dict
            Forwarded to :meth:`generate_mutation_db` -- e.g.
            `qc_mode=True` (optionally with `qc_kwargs`) to enable
            the structured QC pipeline in :mod:`qc` instead of the
            default silent validation. Ignored (with a warning) when
            the loaded database is used instead.

        Returns
        -------
        None
            The tables are set on the dataset (gene presence, contexts by
            gene, variants); save it with :meth:`save_dataset`.

        Examples
        --------
        After :meth:`run_two_pass_signature_decomposition`:

        >>> dataset.build_full_dataset()  # keeps the cleaned database
        """
        if regenerate_mutation_db is None:
            regenerate_mutation_db = not self.has_mutation_db()
        if not regenerate_mutation_db and kwargs:
            logger.warning(
                "build_full_dataset: using the mutation database "
                "already loaded, so %s are ignored; pass "
                "regenerate_mutation_db=True to rebuild it from the "
                "MAFs with them.",
                sorted(kwargs),
            )
        title = (
            "Mutation data: building compact mutation database."
            if regenerate_mutation_db
            else "Mutation data: using the mutation database loaded."
        )
        print("=" * len(title))
        print(title)
        print("=" * len(title))
        if regenerate_mutation_db:
            self.generate_mutation_db(**kwargs)
        elif not self.has_mutation_db():
            raise ValueError(
                "regenerate_mutation_db=False but no mutation_db is "
                "loaded -- call generate_mutation_db() (or "
                "run_two_pass_signature_decomposition()) first."
            )
        print()

        title = "Gene presence: computing matrices."
        print("=" * len(title))
        print(title)
        print("=" * len(title))
        self.compute_gene_presence()
        self.compute_gene_presence_non_silent()
        print()

        title = "Contexts by gene: computing opportunities."
        print("=" * len(title))
        print(title)
        print("=" * len(title))
        self.generate_contexts_by_gene(
            fastas=fastas, gene_universe=gene_universe
        )
        print()

        title = "Variant data: generating annotations and presence."
        print("=" * len(title))
        print(title)
        print("=" * len(title))
        self.generate_variant_db()
        self.compute_variants_present()
        print()


def _aggregate_signature_dict(
    sig_dict, signature_selection, include_other=False
):
    """Aggregate a {signature: DataFrame} dict per signature_selection.

    Shared grouping logic behind :meth:`Model.aggregate_signatures`,
    factored out so it can also be applied to ``mu_taus`` (not just
    ``base_mus``) when a model was built with ``signature_selection``
    --- summation commutes with the later gene/type mixing, so
    aggregating raw per-signature ``mu_taus`` first gives the same
    result as aggregating the derived per-signature ``base_mus``.
    See :meth:`Model.aggregate_signatures` for the grouping rules.
    """
    aggregated = {}
    matched_signatures = set()

    for item in signature_selection:
        if isinstance(item, (tuple, list)):
            group_name = "+".join(item)
            group_sum = None
            for sig in item:
                if sig in sig_dict:
                    matched_signatures.add(sig)
                    if group_sum is None:
                        group_sum = sig_dict[sig].copy()
                    else:
                        group_sum += sig_dict[sig]
            if group_sum is not None:
                aggregated[group_name] = group_sum

        elif isinstance(item, str):
            if item in sig_dict:
                aggregated[item] = sig_dict[item].copy()
                matched_signatures.add(item)
            else:
                matching_sigs = [
                    sig for sig in sig_dict if sig.startswith(item)
                ]

                if matching_sigs:
                    agg_sum = None
                    for sig in matching_sigs:
                        matched_signatures.add(sig)
                        if agg_sum is None:
                            agg_sum = sig_dict[sig].copy()
                        else:
                            agg_sum += sig_dict[sig]
                    aggregated[item] = agg_sum

    if include_other:
        other_sigs = [
            sig for sig in sig_dict if sig not in matched_signatures
        ]

        if other_sigs:
            other_sum = None
            for sig in other_sigs:
                if other_sum is None:
                    other_sum = sig_dict[sig].copy()
                else:
                    other_sum += sig_dict[sig]
            aggregated["other"] = other_sum

    return aggregated


def _cut_kwargs(
    use_mu_posterior,
    shared_mu_uncertainty,
    mu_uncertainty,
    gamma_prior,
):
    """estimate_gamma_from_mus arguments for the cut mode and the prior.

    Only what differs from that function's defaults is passed, so a
    call with every default reaches it exactly as before. "shared" is
    a form of the cut and needs ``use_mu_posterior``; "draws" also
    runs on point rates (the grid with mu known).
    """
    from .estimate_gammas import _resolve_mu_uncertainty

    mode = _resolve_mu_uncertainty(
        mu_uncertainty, shared_mu_uncertainty
    )
    extra = {}
    if mode == "draws" or (mode == "shared" and use_mu_posterior):
        extra["mu_uncertainty"] = mode
    if gamma_prior != "uniform":
        extra["gamma_prior"] = gamma_prior
    return extra


def _rows_of(mu_taus, tumors):
    """``mu_taus`` (a frame or a dict of frames) on ``tumors`` only."""
    if isinstance(mu_taus, dict):
        return {k: v.loc[tumors] for k, v in mu_taus.items()}
    return mu_taus.loc[tumors]


def _join_tumor_columns(outs, order):
    """Join per-assay outputs along their tumor columns, in ``order``."""
    first = outs[0]
    if isinstance(first, dict):
        return {
            k: _join_tumor_columns([o[k] for o in outs], order)
            for k in first
        }
    if isinstance(first, tuple):
        return tuple(
            _join_tumor_columns([o[i] for o in outs], order)
            for i in range(len(first))
        )
    if isinstance(first, pd.DataFrame):
        joined = pd.concat(outs, axis=1)
        cols = [c for c in order if c in joined.columns]
        rest = [c for c in joined.columns if c not in set(cols)]
        return joined[cols + rest]
    raise TypeError(
        f"Cannot join per-assay outputs of type {type(first)}"
    )


class AssayView:
    """A :class:`MutationDataset` as one assay's tumors see it.

    Everything is the dataset's, except what depends on the territory:
    the opportunity tables (``contexts_by_gene_syn``, ``_mis``, ``_non``,
    ``_spl``, ``_esyn``, ``_nonsyn``, :attr:`type_opportunity`), each
    variant's ``route_weights`` in :attr:`variant_db`, and
    :attr:`capture` are the assay's (built on first use from its
    :class:`capture.CaptureTerritory`, with the dataset's territory,
    mask and site weights). The position counts ``contexts_by_gene``
    are the dataset's: they never carry weights.
    """

    _OWN = ("syn", "mis", "non", "spl", "esyn")

    def __init__(self, dataset, name):
        self._dataset = dataset
        self.assay_name = name
        self._tables = None
        self._assay_variant_db = None

    def __getattr__(self, attr):
        return getattr(self._dataset, attr)

    @property
    def capture(self):
        return self._dataset.assays[self.assay_name]

    def _load_tables(self):
        if self._tables is not None:
            return self._tables
        ds = self._dataset
        if self.assay_name == (ds.channel_universe or {}).get(
            "primary_assay"
        ):
            self._tables = {
                h: getattr(ds, f"_contexts_by_gene_{h}")
                for h in self._OWN
            }
            return self._tables
        from .channel_universe import (
            channel_opportunity,
            load_or_build_transcript_models,
        )
        from .site_weights import SiteWeights

        params = ds.channel_universe or {}
        tables = channel_opportunity(
            keep_ids=ds.contexts_by_gene.index,
            territory=params.get("territory", "mc3"),
            splice_padding=params.get("splice_padding", 0),
            models=load_or_build_transcript_models(),
            germline_mask_af=params.get("germline_mask_af"),
            site_weights=SiteWeights.from_dict(
                params.get("site_weights")
            ),
            exclude_repeats=params.get("exclude_repeats", False),
            exclude_overlaps=params.get("exclude_overlaps", False),
            capture=self.capture,
        )
        index = ds.contexts_by_gene.index
        self._tables = {
            h: tables[h].reindex(index).fillna(0.0) for h in self._OWN
        }
        return self._tables

    @property
    def contexts_by_gene_syn(self):
        return self._load_tables()["syn"]

    @property
    def contexts_by_gene_mis(self):
        return self._load_tables()["mis"]

    @property
    def contexts_by_gene_non(self):
        return self._load_tables()["non"]

    @property
    def contexts_by_gene_spl(self):
        return self._load_tables()["spl"]

    @property
    def contexts_by_gene_esyn(self):
        return self._load_tables()["esyn"]

    @property
    def contexts_by_gene_nonsyn(self):
        t = self._load_tables()
        return t["mis"] + t["non"] + t["spl"]

    @property
    def type_opportunity(self):
        t = self._load_tables()
        total = t["syn"].add(
            t["mis"] + t["non"] + t["spl"], fill_value=0.0
        )
        if t["esyn"] is not None:
            total = total.add(t["esyn"], fill_value=0.0)
        return total

    @property
    def variant_db(self):
        """The dataset's variants, with this assay's route weights."""
        if self._assay_variant_db is not None:
            return self._assay_variant_db
        ds = self._dataset
        db = ds.variant_db
        if db is None or self.assay_name == (
            ds.channel_universe or {}
        ).get("primary_assay"):
            return db
        from .capture import capture_weights
        from .channel_universe import (
            load_or_build_transcript_models,
            territory_masks,
        )
        from .germline_mask import load_germline_mask
        from .site_weights import variant_route_weights

        params = ds.channel_universe or {}
        models = load_or_build_transcript_models()
        coding_in = None
        if params.get("territory", "mc3") == "mc3":
            coding_in, _ = territory_masks(
                models,
                splice_padding=params.get("splice_padding", 0),
                exclude_repeats=params.get("exclude_repeats", False),
                exclude_overlaps=params.get(
                    "exclude_overlaps", False
                ),
            )
        mask_af = ds.germline_mask_af
        weights = variant_route_weights(
            ds.model_db,
            models,
            coding_in,
            ds.site_weights,
            masked_keys=(
                None
                if mask_af is None
                else load_germline_mask(mask_af)
            ),
            capture_w=capture_weights(models, self.capture),
        )
        db = db.copy()
        key = (
            db["variant"]
            if "variant" in db.columns
            else db.index.to_series()
        )
        db["route_weights"] = key.map(weights).to_numpy()
        self._assay_variant_db = db
        return db


@dataclass(repr=False, init=False)
class Model:
    """Signature based, mutation and selection model.

    Each Model instance represents one specific analysis with a fixed
    set of covariates. To test different covariate combinations,
    create multiple Model instances.

    Parameters
    ----------
    dataset : MutationDataset, str or Path
        The dataset, or a directory saved by
        :meth:`MutationDataset.save_dataset`.
    cov_matrix : pandas.DataFrame, optional
        Gene covariates (genes x columns), assigned with
        :meth:`assign_cov_matrix`'s defaults. To reduce them by PCA
        or to pass published components, leave it None and call
        :meth:`assign_cov_matrix` yourself.
    cov_effects_kwargs : dict, optional
        Default keyword arguments of :meth:`estimate_cov_effects`
        (the older single-channel model).
    L_low, L_high, cut_at_L_low : optional
        A burden correction for low-burden tumors, superseded by
        sample QC (flag such tumors and pass them as
        ``excluded_samples``); leave them None.
    cov_effects_per_sigma : bool, optional
        Separate covariate effects per signature (older models).
        Setting it (False or True) computes the per-tumor type rates
        at construction.
    prob_g_tau_tau_independent : bool, optional
        Whether the share of a tumor's mutations of type ``tau`` that
        falls in gene ``g`` ignores the tumor's spectrum. Leave it
        unset for the recommended channel model:
        :meth:`compute_channel_base_mus` then uses False (the share
        follows the tumor's spectrum) and computes what it needs.
        Setting it (False or True) computes the baselines at
        construction; True is an older, simpler model.
    signature_selection : list, optional
        Signatures to keep separate (:meth:`aggregate_signatures`).
    include_other : bool, default False
        With ``signature_selection``, pool the other signatures into
        one ``"other"`` group instead of dropping them.

    Attributes
    ----------
    dataset : MutationDataset
        Reference to the shared mutation dataset.
    cov_matrix : pd.DataFrame or None
        Covariate matrix (genes × covariates) for THIS model.
        Should contain only the covariates this model uses.
        If None, this is a baseline model with no covariates.
        If provided during initialization, it will be automatically
        reindexed to match dataset.contexts_by_gene.index via
        assign_cov_matrix().
    cov_effects : np.ndarray or None
        Estimated covariate effect coefficients from MAP estimation.
        Lazy-loaded.
    cov_effects_posteriors : object or None
        Posterior samples from MCMC (arviz.InferenceData).
        Lazy-loaded.
    mu_taus : pd.DataFrame or dict or None
        Baseline mutation rates per type per tumor. Can be:
        - pd.DataFrame for signature-independent models
        - dict of DataFrames for signature-separated models (when
          separate_per_sigma=True)
        Lazy-loaded via compute_mu_taus().
    base_mus : dict or pd.DataFrame or None
        Baseline mutation rates per gene per tumor. Can be:
        - pd.DataFrame for signature-independent models
        - dict of DataFrames for signature-separated models
        Lazy-loaded via compute_base_mus().
    mu_gs : pd.DataFrame or None
        Mutation rates per gene per sample, incorporating covariate
        effects. Always a DataFrame with genes as index and samples
        as columns, regardless of whether base_mus is
        signature-separated.
        Lazy-loaded via compute_mu_gs().
    mu_ms : pd.DataFrame or None
        Mutation rates per variant per sample. Lazy-loaded.
    Auto-initialization parameters
        Optional keyword arguments ``L_low``, ``L_high``,
        ``cut_at_L_low``,
        ``cov_effects_per_sigma``,
        ``prob_g_tau_tau_independent``, ``signature_selection``, and
        ``include_other`` can be provided at initialization to
        automatically run the corresponding setup steps (mutation
        burdens, baseline rates, and optional signature
        aggregation). ``include_other`` (default False) is forwarded
        to :meth:`aggregate_signatures`: set it to True to bucket
        every signature not named in ``signature_selection`` into a
        single ``"other"`` group instead of dropping it from
        coefficient fitting entirely.
    prob_g_tau_tau_independent : bool or None
        Flag indicating whether base_mus were computed using
        type-independent gene probabilities. Set by
        compute_base_mus().
    cov_effects_kwargs : dict
        Keyword arguments for MAP estimation
        (estimate_cov_effects).
    passenger_genes_r2 : float or None
        R² value comparing model predictions with observed data of
        passenger genes. Lazy-loaded.
    saved_location : str or None
        Filesystem path where the model snapshot was last saved or
        loaded from. None until save_model() or load_model() runs.

    Examples
    --------
    The recommended (consequence-split channel) model, on published
    covariate components (``tutorials/selection_in_hnsc.md``):

    >>> import pandas as pd
    >>> import sigmutselcovs
    >>> pcs = sigmutselcovs.fetch_covariate_matrix("HNSC")
    >>> files = sigmutselcovs.fetch_covariate_artifacts(
    ...     "HNSC", artifacts=("pca_indicators",))
    >>> design = pd.concat(
    ...     [pcs.iloc[:, :300], pd.read_parquet(files["pca_indicators"])],
    ...     axis=1)
    >>> model = Model(dataset)
    >>> model.assign_cov_matrix(design)
    >>> model.compute_channel_base_mus()  # type rates and baselines
    >>> model.estimate_channel_rg_cov_effects(
    ...     excluded_samples=excluded, include_drivers=True,
    ...     sample="full")
    >>> model.save_model("hnsc/model")

    The older single-channel models:

    >>> # Create a baseline model (no covariates)
    >>> model_no_cov = Model(dataset, None)
    >>> model_no_cov.has_covariates()
    False
    >>> model_no_cov.n_covariates
    0

    >>> # Create a simple model with MRT covariate
    >>> model = Model(
    ...     dataset,
    ...     cov_matrix_full[['mrt']])
    >>> model.has_covariates()
    True
    >>> model.n_covariates
    1

    >>> # Create a model with multiple covariates
    >>> model = Model(
    ...     dataset,
    ...     cov_matrix_full[['mrt', 'log1p_gexp', 'log1p_atac']])
    >>> model.n_covariates
    3
    >>> # Note: cov_matrix is automatically reindexed to match
    >>> # dataset.contexts_by_gene.index during initialization

    >>> # Compute baseline mutation rates
    >>> model.compute_mu_taus()
    >>> model.compute_base_mus()
    >>> model.has_sig_dependent_mus()
    False

    """

    dataset: MutationDataset | str | Path
    cov_matrix: pd.DataFrame | None = None
    cov_effects_kwargs: dict = field(default_factory=dict)

    # Results (populated by run functions, lazy-loaded)
    _base_mus: dict | pd.DataFrame = None
    _base_mus_syn: dict | pd.DataFrame = None
    _base_mus_nonsyn: dict | pd.DataFrame = None
    cov_effects: np.ndarray = None
    _n_in_cov_effects_estimation: int = None
    _passenger_genes_r2: float = None
    _passenger_genes_r2_non_silent: float = None
    _passenger_genes_r2_non_silent_counts: float = None
    _rg_theta: float = None
    _rg_statistics: dict = None
    _rg_fallback_statistics: dict = None
    _fallback_cov: pd.DataFrame = None
    _fallback_indicators: pd.DataFrame = None
    _fallback_shifts: pd.Series = None
    _covariate_incomplete: str = "project"
    _rg_separate_c: bool | str = False
    _rg_delta_intercept: float = None
    _baseline_germline_mask_af: float = None
    _baseline_site_weights: dict = None
    _baseline_spectrum_shrinkage: dict = None
    _baseline_calls_masked: bool = None
    _rg_fit_rg: bool = True
    _rg_use_silent_channel: bool = True
    _rg_map_diagnostics: dict = None
    gene_tumor_dispersion_trend: dict = None
    _channel_cov_effects: np.ndarray = None
    cov_effects_posteriors: object = None
    _mu_gs: pd.DataFrame = None
    mu_ms: pd.DataFrame = None
    _mu_taus: pd.DataFrame | dict = None
    _prob_g_tau_tau_independent: bool | None = None
    gammas: dict = field(default_factory=dict, init=False, repr=False)
    # Tracks which entries in `gammas` are literally the object
    # load_model() read from disk (see save_model's re-save guard).
    _gammas_loaded_from_disk: dict = field(
        default_factory=dict, init=False, repr=False
    )
    _saved_location: str | None = field(
        default=None, init=False, repr=False
    )
    _auto_mu_taus_kwargs: dict = field(
        default_factory=dict, init=False, repr=False
    )
    _auto_cov_effects_per_sigma: bool | None = field(
        default=None, init=False, repr=False
    )
    _auto_prob_g_tau_tau_independent: bool | None = field(
        default=None, init=False, repr=False
    )
    _auto_signature_selection: list | None = field(
        default=None, init=False, repr=False
    )
    _auto_include_other: bool = field(
        default=False, init=False, repr=False
    )

    def __init__(
        self,
        dataset: MutationDataset | str | Path,
        cov_matrix: pd.DataFrame | None = None,
        *,
        cov_effects_kwargs: dict | None = None,
        L_low: float | None = None,
        L_high: float | None = None,
        cut_at_L_low: bool | None = None,
        cov_effects_per_sigma: bool | None = None,
        prob_g_tau_tau_independent: bool | None = None,
        signature_selection: list | tuple | None = None,
        include_other: bool = False,
    ):
        self._run_history = []
        self.dataset = dataset
        self.cov_matrix = cov_matrix
        self.cov_effects_kwargs = (
            cov_effects_kwargs.copy() if cov_effects_kwargs else {}
        )

        self._base_mus = None
        self._base_mus_syn = None
        self._base_mus_nonsyn = None
        self.cov_effects = None
        self._n_in_cov_effects_estimation = None
        self._passenger_genes_r2 = None
        self._passenger_genes_r2_non_silent = None
        self._passenger_genes_r2_non_silent_counts = None
        self._rg_theta = None
        self._rg_statistics = None
        self._rg_fallback_statistics = None
        self._fallback_cov = None
        self._fallback_indicators = None
        self._fallback_shifts = None
        self._covariate_incomplete = "project"
        self._rg_separate_c = False
        self._rg_delta_intercept = None
        self._baseline_germline_mask_af = None
        self._baseline_site_weights = None
        self._baseline_spectrum_shrinkage = None
        self._baseline_calls_masked = None
        self._rg_fit_rg = True
        self._rg_use_silent_channel = True
        self._rg_map_diagnostics = None
        self.gene_tumor_dispersion_trend = None
        self._channel_cov_effects = None
        self.cov_effects_posteriors = None
        self._mu_gs = None
        self.mu_ms = None
        # Pentanucleotide context factors in the placement mode
        # (set_site_context); None: off.
        self.site_context = None
        self._mu_taus = None
        self._prob_g_tau_tau_independent = None
        self.gammas = {}
        self._gammas_loaded_from_disk = {}
        # The gene selection table and its prior (gene_selection_table).
        self.selection_table = None
        self.selection_prior = None

        self._auto_mu_taus_kwargs = {
            "L_low": L_low,
            "L_high": L_high,
            "cut_at_L_low": cut_at_L_low,
        }
        self._auto_cov_effects_per_sigma = cov_effects_per_sigma
        self._auto_prob_g_tau_tau_independent = (
            prob_g_tau_tau_independent
        )
        self._auto_signature_selection = (
            list(signature_selection)
            if signature_selection is not None
            else None
        )
        self._auto_include_other = include_other
        self._saved_location = None

        self.__post_init__()
        self._apply_auto_configuration()

    def __post_init__(self):
        """Post-initialization processing.

        If a covariate matrix is provided during initialization,
        automatically calls assign_cov_matrix() to properly reindex
        it to match the genes in contexts_by_gene.
        """
        if isinstance(self.dataset, (str, Path)):
            self.dataset = MutationDataset.load_dataset(self.dataset)

        if self.cov_matrix is not None:
            # Store the original cov_matrix temporarily
            cov_matrix_input = self.cov_matrix
            # Reset to None to avoid issues in assign_cov_matrix
            self.cov_matrix = None
            # Call assign_cov_matrix to properly reindex
            self.assign_cov_matrix(cov_matrix_input)

    def _apply_auto_configuration(self):
        """Apply automatic mu_taus/base_mus/signature setup if requested."""
        auto_mu_kwargs = {
            key: value
            for key, value in self._auto_mu_taus_kwargs.items()
            if value is not None
        }

        need_mu_taus = (
            bool(auto_mu_kwargs)
            or self._auto_cov_effects_per_sigma is not None
            or self._auto_prob_g_tau_tau_independent is not None
            or self._auto_signature_selection is not None
        )

        if need_mu_taus and self._mu_taus is None:
            separate = bool(self._auto_cov_effects_per_sigma)
            self.compute_mu_taus(
                separate_per_sigma=separate, **auto_mu_kwargs
            )

        if (
            self._auto_prob_g_tau_tau_independent is not None
            and self._base_mus is None
        ):
            self.compute_base_mus(
                prob_g_tau_tau_independent=(
                    self._auto_prob_g_tau_tau_independent
                )
            )

        if self._auto_signature_selection and self._base_mus is None:
            self.compute_base_mus(prob_g_tau_tau_independent=False)

        if self._auto_signature_selection:
            self.aggregate_signatures(
                self._auto_signature_selection,
                include_other=self._auto_include_other,
            )

    def __repr__(self):
        """Show model configuration and loaded results (custom repr)."""
        # Model configuration
        parts = ["Model("]

        config = []
        config.append(f"n_covariates={self.n_covariates}")

        if self.n_covariates > 0:
            cov_names = ", ".join(self.covariate_names[:3])
            if self.n_covariates > 3:
                cov_names += f", ... (+{self.n_covariates - 3} more)"
            config.append(f"covariates=[{cov_names}]")

        parts.append("  " + ", ".join(config))

        # Loaded results (only show non-None attributes)
        loaded = []
        if self._base_mus is not None:
            if isinstance(self._base_mus, dict):
                loaded.append(
                    f"base_mus: dict with {len(self._base_mus)} signatures"
                )
            else:
                loaded.append(f"base_mus: {self._base_mus.shape}")
        if self._mu_taus is not None:
            if isinstance(self._mu_taus, dict):
                loaded.append(
                    f"mu_taus: dict with {len(self._mu_taus)} signatures"
                )
            else:
                loaded.append(f"mu_taus: {self._mu_taus.shape}")
        if self.cov_effects is not None:
            loaded.append(f"cov_effects: {self.cov_effects.shape}")
        if self._passenger_genes_r2 is not None:
            loaded.append(f"R²={self._passenger_genes_r2:.4f}")
        if self._passenger_genes_r2_non_silent is not None:
            loaded.append(
                "R²(non-silent)="
                f"{self._passenger_genes_r2_non_silent:.4f}"
            )
        if self._passenger_genes_r2_non_silent_counts is not None:
            loaded.append(
                "R²(non-silent counts)="
                f"{self._passenger_genes_r2_non_silent_counts:.4f}"
            )
        if self.cov_effects_posteriors is not None:
            loaded.append("posteriors: available")
        if self._mu_gs is not None:
            loaded.append(f"mu_gs: {self._mu_gs.shape}")
        if self.mu_ms is not None:
            loaded.append(f"mu_ms: {self.mu_ms.shape}")

        if loaded:
            loaded_str = "\n    ".join(loaded)
            parts.append(f"  loaded_results:\n    {loaded_str}")

        parts.append(")")
        return "\n".join(parts)

    @property
    def covariate_names(self):
        """List of covariate names used in this model."""
        if self.cov_matrix is None:
            return []
        return list(self.cov_matrix.columns)

    @property
    def n_covariates(self):
        """Number of covariates in this model."""
        if self.cov_matrix is None:
            return 0
        return self.cov_matrix.shape[1]

    def has_covariates(self):
        """Check if model uses covariates (not a baseline model)."""
        return self.cov_matrix is not None

    @property
    def covariate_fallback_genes(self):
        """Genes with a baseline rate but no complete covariate row.

        Such a gene is not dropped. With a PCA-reduced covariate
        matrix it is placed in the same PC basis from the covariates
        it does have (a missing standardized value is 0, the mean),
        and shifted by the fitted ``d_B`` of each covariate block it
        is missing -- see :meth:`_fallback_eta`. Without PCA it falls
        back to its baseline. Either way, everything downstream of the
        covariate term -- the non-synonymous channel's
        ``delta_intercept``, ``r_g`` and the gene-tumor dispersion --
        applies to it exactly as to any other gene. Gammas resting on
        such a gene carry a ``covariate_fallback`` attribute.

        Empty for a model without covariates, where no gene is
        covariate-corrected and so none falls back.
        """
        from .estimate_mus import covariate_complete_genes

        if self.cov_matrix is None:
            return pd.Index([])
        base = next(
            (
                b
                for b in (self._base_mus_nonsyn, self._base_mus)
                if b is not None
            ),
            None,
        )
        if base is None:
            raise ValueError(
                "Baseline rates not computed. Call "
                "compute_base_mus() first."
            )
        if isinstance(base, dict):
            base = next(iter(base.values()))
        return base.index.difference(
            covariate_complete_genes(self.cov_matrix)
        )

    @property
    def covariate_incomplete_genes(self):
        """Genes whose covariate row is incomplete, however they enter.

        With ``incomplete="project"`` these are
        :attr:`covariate_fallback_genes`; with ``"impute"`` no gene
        falls back, and these are the genes with an imputed value
        (any block indicator set).
        """
        if self._covariate_incomplete == "impute":
            ind = self._fallback_indicators
            if ind is None:
                return pd.Index([])
            return ind.index[ind.to_numpy().any(axis=1)]
        return self.covariate_fallback_genes

    @property
    def pca_basis(self):
        """The covariate PCA's basis, as the model saves it.

        ``None`` unless ``cov_matrix`` is a PCA (its attrs hold the
        decomposition, :func:`utils.run_pca_on_covariates`). Otherwise
        a dict:

        - ``"loadings"``: components x input columns, float32 (the
          principal axes in standardized column space);
        - ``"columns"``: per input column its ``center`` and ``scale``
          (the mean and standard deviation that standardized it) and
          ``pca_mean`` (the PCA's own centring of the standardized
          column, ~0);
        - ``"genes"``: every gene in the PCA's fit with ``complete``
          (all input columns observed; under ``incomplete="impute"``
          the others had their missing values set to the column mean
          before standardizing, i.e. to 0);
        - ``"meta"``: solver, random state, how missing values were
          handled, the number of components, the explained variance
          ratios and the indicator columns (``"impute"`` mode).

        A gene's scores are ``((x - center) / scale - pca_mean) @
        loadings.T`` (:func:`utils.project_onto_pca`).
        """
        cov = self.cov_matrix
        if cov is None or "components" not in cov.attrs:
            return None
        attrs = cov.attrs
        columns = list(attrs["input_columns"])
        pcs = [c for c in cov.columns if str(c).startswith("PC")]
        components = np.asarray(attrs["components"])[: len(pcs)]
        loadings = pd.DataFrame(
            components.astype(np.float32), index=pcs, columns=columns
        )
        table = pd.DataFrame(
            {
                "center": pd.Series(attrs["center"]).reindex(columns),
                "scale": pd.Series(attrs["scale"]).reindex(columns),
                "pca_mean": np.asarray(
                    attrs["pca_mean"], dtype=float
                ),
            },
            index=pd.Index(columns, name="column"),
        )
        incomplete = self.covariate_incomplete_genes
        genes = pd.DataFrame(
            {"complete": ~cov.index.isin(incomplete)},
            index=pd.Index(cov.index, name="gene"),
        )
        ratio = attrs.get("explained_variance_ratio")
        meta = {
            "n_components": len(pcs),
            "n_input_columns": len(columns),
            "svd_solver": attrs.get("svd_solver"),
            "random_state": attrs.get("random_state"),
            "dropna": attrs.get("dropna"),
            "incomplete": self._covariate_incomplete,
            "explained_variance_ratio": (
                None
                if ratio is None
                else [float(v) for v in np.asarray(ratio)[: len(pcs)]]
            ),
            "indicator_columns": list(
                attrs.get("indicator_columns", [])
            ),
        }
        return {
            "loadings": loadings,
            "columns": table,
            "genes": genes,
            "meta": meta,
        }

    def _restore_pca_attrs(self, basis_files, meta, directory):
        """Put a saved :attr:`pca_basis` back into ``cov_matrix.attrs``.

        The loadings come back as float32 values: a projection with
        them agrees with the fit to ~1e-6, not bit for bit.
        """
        loadings = pd.read_parquet(
            directory / basis_files["loadings"]
        )
        table = pd.read_parquet(directory / basis_files["columns"])
        attrs = self.cov_matrix.attrs
        attrs["components"] = loadings.to_numpy(dtype=float)
        attrs["input_columns"] = list(loadings.columns)
        attrs["center"] = table["center"]
        attrs["scale"] = table["scale"]
        attrs["pca_mean"] = table["pca_mean"].to_numpy()
        for key in ("svd_solver", "random_state", "dropna"):
            attrs[key] = meta.get(key)
        if meta.get("explained_variance_ratio") is not None:
            attrs["explained_variance_ratio"] = np.asarray(
                meta["explained_variance_ratio"]
            )
        if meta.get("indicator_columns"):
            attrs["indicator_columns"] = list(
                meta["indicator_columns"]
            )

    def _fallback_projection_usable(self):
        """Whether fallback genes can be placed in the PC basis.

        Needs the projection :meth:`assign_cov_matrix` stores for a
        PCA-reduced matrix, a 1-D ``cov_effects``, and a ``cov_matrix``
        whose columns are among the projected ones (the nested
        ladder's zero-column matrix qualifies; an unrelated matrix
        assigned by hand does not).
        """
        if (
            self._fallback_cov is None
            or self.cov_matrix is None
            or self.cov_effects is None
            or np.asarray(self.cov_effects).ndim != 1
        ):
            return False
        if not set(self.cov_matrix.columns) <= set(
            self._fallback_cov.columns
        ):
            logger.warning(
                "cov_matrix has columns the fallback projection does "
                "not: fallback genes get their baseline instead."
            )
            return False
        return True

    def _fallback_covariates(self, genes):
        """Projected PC scores of ``genes``, aligned to cov_matrix."""
        return self._fallback_cov.reindex(
            index=genes, columns=self.cov_matrix.columns
        ).fillna(0.0)

    def _fallback_shift_terms(self, genes):
        """``m_g . d`` for ``genes`` (0 before the shifts are fitted)."""
        if (
            self._fallback_shifts is None
            or self._fallback_indicators is None
        ):
            return pd.Series(0.0, index=genes)
        indicators = self._fallback_indicators.reindex(
            index=genes, columns=self._fallback_shifts.index
        ).fillna(0.0)
        return pd.Series(
            indicators.to_numpy() @ self._fallback_shifts.to_numpy(),
            index=genes,
        )

    def _fallback_eta(self, shifts=True):
        """Covariate log-scale of every covariate-fallback gene.

        With a PCA-reduced matrix, a ``pd.Series`` over
        :attr:`covariate_fallback_genes`:

            eta_g = c_0 + c . x~_g + sum_B d_B m_gB

        ``x~_g`` is the gene's projection onto the PC basis the
        complete genes define, from the covariates it has (see
        :func:`utils.project_onto_pca`), ``c`` is the fit on the
        complete genes, unchanged, and ``m_gB = 1`` when the gene
        misses (part of) block ``B``. ``d_B`` is fitted afterwards on
        the fallback genes alone (:meth:`estimate_fallback_shifts`),
        because the missingness is informative: across TCGA cohorts,
        genes missing expression covariates run at a third of what
        their observed covariates predict. So the complete genes'
        rates, and everything fitted on them, are exactly what they
        would be without any fallback.

        Measured by gene cross-validation, this predicts held-out
        fallback genes far better than their baseline or than a
        single fitted intercept, in every cohort tested.

        Without a projection (covariates not PCA-reduced -- zero is
        the mean only for centered columns) it is ``0.0``: the
        baseline, ``nu = mu_bar``.
        """
        if not self._fallback_projection_usable():
            return 0.0
        genes = self.covariate_fallback_genes
        c = np.asarray(self.cov_effects, dtype=float)
        eta = (
            c[0] + self._fallback_covariates(genes).to_numpy() @ c[1:]
        )
        eta = pd.Series(eta, index=genes)
        if shifts:
            eta = eta + self._fallback_shift_terms(genes)
        return eta

    def _record_covariate_fallback(self, result, gene_ids):
        """Mark a gamma whose rate rests on a covariate fallback.

        Written into ``posterior.attrs`` beside the sample accounting:
        ``covariate_fallback`` is 1 if any gene behind the gamma lacks
        complete covariates (see :attr:`covariate_incomplete_genes`:
        projected and shifted, or imputed), else 0, and
        ``covariate_fallback_blocks`` names the blocks they miss. A
        model without covariates writes nothing.
        """
        if (
            not hasattr(result, "posterior")
            or self.cov_matrix is None
        ):
            return result
        fallback = self.covariate_incomplete_genes
        hit = [g for g in gene_ids if g in fallback]
        result.posterior.attrs["covariate_fallback"] = int(bool(hit))
        blocks = set()
        if hit and self._fallback_indicators is not None:
            rows = self._fallback_indicators.reindex(hit).fillna(0.0)
            blocks = set(rows.columns[rows.to_numpy().any(axis=0)])
        result.posterior.attrs["covariate_fallback_blocks"] = (
            ",".join(sorted(blocks))
        )
        return result

    @record_call
    def estimate_fallback_shifts(self, min_genes=30, bound=2.0):
        """Fit ``d_B`` for the covariate-fallback genes.

        :meth:`estimate_channel_rg_cov_effects` calls this itself,
        after ``c``, ``delta`` and ``theta``, which stay fixed: the
        shifts are fitted on the fallback genes' own counts (silent,
        and non-silent for passengers, exactly the data ``c`` uses
        for the complete genes) and cannot move anything fitted on
        the complete genes. See :func:`estimate_rg.fit_fallback_shifts`.

        Parameters
        ----------
        min_genes : int, default 30
            A block missing in fewer fallback genes gets no shift of
            its own; its genes keep their projection and the shifts of
            any other block they miss. Two blocks missing on exactly
            the same genes share one shift.
        bound : float, default 2.0
            ``|d_B| <= bound``, as ``c`` is bounded.

        Returns
        -------
        pd.Series or None
            ``d`` by block, also stored; None when there is nothing to
            fit (no projection, no fallback statistics, or no block
            reaching ``min_genes``).
        """
        from .estimate_rg import fit_fallback_shifts

        self._fallback_shifts = None
        stats = self._rg_fallback_statistics
        if (
            stats is None
            or self._fallback_indicators is None
            or not self._fallback_projection_usable()
        ):
            return None
        genes = stats["genes"]
        indicators = self._fallback_indicators.reindex(genes).fillna(
            0.0
        )
        indicators = indicators.loc[:, indicators.sum() >= min_genes]
        indicators = indicators.T.drop_duplicates().T
        if indicators.shape[1] == 0:
            return None
        eta = self._fallback_eta(shifts=False).reindex(genes)
        d = fit_fallback_shifts(
            counts_silent=stats["counts_silent"].to_numpy(),
            counts_non_silent=stats["counts_non_silent"].to_numpy(),
            baseline_silent=stats["baseline_silent"].to_numpy(),
            baseline_non_silent=stats[
                "baseline_non_silent"
            ].to_numpy(),
            eta=eta.to_numpy(),
            indicators=indicators.to_numpy(),
            delta=self._rg_delta_intercept,
            theta=self._rg_theta if self._rg_fit_rg else None,
            bound=bound,
        )
        self._fallback_shifts = pd.Series(d, index=indicators.columns)
        logger.info(
            "Covariate-fallback shifts over %d genes: %s",
            len(genes),
            ", ".join(
                f"{k} x{np.exp(v):.2f}"
                for k, v in self._fallback_shifts.items()
            ),
        )
        return self._fallback_shifts

    @property
    def n_in_cov_effects_estimation(self):
        """Number of passenger genes used in covariate effects estimation.

        Returns the count of passenger genes with complete covariate
        data (no NaN values) that are used for estimating covariate
        effects. This provides insight into the sample size for the
        estimation.

        If `estimate_cov_effects()` has not been called yet, this
        property computes the expected count based on current data
        and warns that the actual value will be set during
        estimation.

        Returns
        -------
        int
            Number of passenger genes with complete covariates used
            in covariate effects estimation.

        Raises
        ------
        ValueError
            If covariate matrix is not assigned. Call
            assign_cov_matrix() first.
        ValueError
            If contexts_by_gene is not loaded (needed to identify
            which genes are available).

        Notes
        -----
        The count is computed by:
        1. Identifying passenger genes (not in Cancer Gene Census)
        2. Filtering to genes in contexts_by_gene
        3. Filtering to genes with no NaN values in any covariate

        A warning is issued if this property is accessed before
        calling `estimate_cov_effects()`, as the returned value is
        a preview based on current data rather than the actual genes
        used in estimation.

        Examples
        --------
        >>> # Check how many genes will be used before estimation
        >>> model.assign_cov_matrix(cov_matrix_full[['mrt']])
        >>> print(f"Will use {model.n_in_cov_effects_estimation} genes")
        UserWarning: n_in_cov_effects_estimation not set yet...
        >>>
        >>> # After estimation, no warning
        >>> model.estimate_cov_effects()
        >>> print(f"Used {model.n_in_cov_effects_estimation} genes")
        """
        from .estimate_presence import filter_passenger_genes_ensembl

        if self.cov_effects is None:
            logger.warning(
                "Covariate effects have not been estimated yet. "
                "Run estimate_cov_effects() to set "
                "n_in_cov_effects_estimation."
            )

        # If already set, return it
        if self._n_in_cov_effects_estimation is not None:
            return self._n_in_cov_effects_estimation

        # Otherwise compute it and warn
        if self.cov_matrix is None:
            raise ValueError(
                "Covariate matrix not assigned. "
                "Call assign_cov_matrix() first."
            )

        if self.dataset._contexts_by_gene is None:
            raise ValueError(
                "Trinucleotide contexts by gene not loaded. "
                "Call dataset.generate_contexts_by_gene() or "
                "load_dataset() first."
            )

        # Identify passenger genes with complete covariate data
        passenger_gene_ids = filter_passenger_genes_ensembl(
            self.cov_matrix.index
        )

        # Filter to genes with no NaN values in any covariate
        passenger_cov = self.cov_matrix.loc[passenger_gene_ids]
        complete_mask = ~passenger_cov.isna().any(axis=1)
        n_complete = complete_mask.sum()

        # Warn that this is a preview
        logger.warning(
            "n_in_cov_effects_estimation not set yet. "
            "Returning preview value (%s) based on current "
            "passenger genes with complete covariates. "
            "This will be set to the actual value when "
            "estimate_cov_effects() is called.",
            n_complete,
        )

        return n_complete

    @property
    def passenger_genes_r2(self):
        """R² for passenger gene mutation frequency predictions.

        Returns the R² score comparing predicted vs observed mutation
        frequency for passenger genes. For models without covariates,
        this property automatically calls `estimate_passenger_genes_r2()`
        if not yet computed.

        Returns
        -------
        float
            R² score for passenger genes. Values range from -∞ to 1.

        Notes
        -----
        **Automatic computation for baseline models:**

        For models without a covariate matrix (baseline models), this
        property automatically computes the R² if it hasn't been set
        yet. This provides convenient access without requiring explicit
        method calls.

        For models with covariates, R² is automatically computed by
        `estimate_cov_effects()`, so this property simply returns the
        stored value.

        Examples
        --------
        >>> # Baseline model - automatic computation
        >>> model_no_cov = Model(dataset, None)
        >>> model_no_cov.compute_mu_taus()
        >>> model_no_cov.compute_base_mus()
        >>> r2 = model_no_cov.passenger_genes_r2  # Computed automatically
        >>> print(f"Baseline R²: {r2:.4f}")
        >>>
        >>> # Model with covariates - already computed
        >>> model = Model(dataset)
        >>> model.assign_cov_matrix(cov_matrix)
        >>> model.compute_mu_taus()
        >>> model.compute_base_mus()
        >>> model.estimate_cov_effects()  # R² computed here
        >>> r2 = model.passenger_genes_r2  # Just returns stored value
        >>> print(f"R²: {r2:.4f}")
        """
        # If already computed, return it
        if self._passenger_genes_r2 is not None:
            return self._passenger_genes_r2

        # For baseline models (no covariates), compute automatically
        if self.cov_matrix is None:
            self.estimate_passenger_genes_r2()
            return self._passenger_genes_r2

        # If covariate effects exist, compute R² now
        if self.cov_effects is not None:
            logger.info(
                "Passenger genes R² not yet computed; running "
                "estimate_passenger_genes_r2() now."
            )
            self.estimate_passenger_genes_r2()
            return self._passenger_genes_r2

        logger.info(
            "Passenger genes R² unavailable: "
            "estimate_cov_effects() has not been run yet."
        )

        # For models with covariates but no R² yet, return None (user
        # should call estimate_cov_effects or
        # estimate_passenger_genes_r2)
        return None

    @property
    def passenger_genes_r2_non_silent_counts(self):
        """Passenger-gene R² against the non-silent *count* target.

        The headline for a count (Poisson) fit: expected
        ``Σ_j μ_g^(nonsyn,j)`` against observed
        ``Σ_j N_g^(nonsyn,j)``, with no ``1 - exp(-μ)`` censoring
        step. Never computed automatically -- call
        ``estimate_passenger_genes_r2(target="non_silent_counts")``.
        """
        return self._passenger_genes_r2_non_silent_counts

    @property
    def passenger_genes_r2_non_silent(self):
        """Passenger-gene R² against the non-silent target.

        The honest number whenever the model being scored has seen
        silent counts (see
        :meth:`estimate_passenger_genes_r2`'s ``target``). Unlike
        :attr:`passenger_genes_r2`, this is never computed
        automatically -- call
        ``estimate_passenger_genes_r2(target="non_silent")``
        explicitly, since it needs the consequence-split baselines.
        """
        return self._passenger_genes_r2_non_silent

    @record_call
    def assign_cov_matrix(
        self,
        cov_matrix,
        run_pca=False,
        pca_kwargs=None,
        dr_method=None,
        dr_kwargs=None,
        missing_blocks=None,
        incomplete="project",
    ):
        """Assign covariate matrix, restricting to dataset genes.

        This method assigns a covariate matrix to the model after
        reindexing it to match the genes in contexts_by_gene.
        Optionally applies dimensionality reduction to the covariates.

        Note: This method is automatically called during Model
        initialization if a cov_matrix is provided to the constructor
        (e.g., Model(dataset, cov_matrix)).

        This ensures that:
        1. Only genes with context information are included
        2. Gene order matches dataset.contexts_by_gene.index
        3. Missing genes are handled appropriately
        4. (Optional) Covariates are transformed via PCA or
           Riemannian STATS

        Parameters
        ----------
        cov_matrix : pd.DataFrame
            Covariate matrix with genes as index and covariates as
            columns. Index should be Ensembl gene IDs.
        run_pca : bool, default False
            Deprecated shorthand for ``dr_method='pca'``. If True
            and ``dr_method`` is None, PCA is used.
        pca_kwargs : dict or None, default None
            Deprecated. Use ``dr_kwargs`` instead. Forwarded to
            :func:`utils.run_pca_on_covariates` when ``run_pca=True``
            and ``dr_kwargs`` is None.
        dr_method : str or None, default None
            Dimensionality reduction method. Options:

            - ``'pca'``: sklearn PCA (see
              :func:`utils.run_pca_on_covariates`)
            - ``'riemannian_stats'``: Riemannian STATS (see
              :func:`utils.run_riemannian_stats_on_covariates`)
            - ``None``: no reduction, use covariates as-is

        dr_kwargs : dict or None, default None
            Keyword arguments forwarded to the chosen DR function.
            Common options for both methods:
            - n_components : int, number of components to keep
            - columns : list[str], subset of columns to include
            - standardize : bool, default True
            - dropna : str, default 'any'
            Riemannian-only:
            - n_neighbors : int, default 15
            - min_dist : float, default 0.1
            - metric : str, default 'euclidean'
        missing_blocks : Mapping[str, str] or pd.Series or None
            Column -> block name, for the covariate-fallback genes'
            block indicators (see :meth:`_fallback_eta`). ``None``
            makes every column one block. Columns absent from the
            mapping form a block ``"other"``. Only used with PCA.
        incomplete : {"project", "impute"}, default "project"
            How genes with incomplete covariates enter (PCA only).
            ``"project"``: the PCA, and later ``c``, are fitted on the
            complete genes; each incomplete gene is projected onto that
            basis from the columns it has and shifted by one fitted
            factor per block it misses (:meth:`_fallback_eta`), so the
            complete genes are exactly what they would be without it.
            ``"impute"``: every gene's missing standardized values are
            set to 0 (the column mean), the PCA is fitted on every gene,
            and one 0/1 column per block ("this gene misses part of
            block B") is appended to the components, so ``c`` and the
            blocks' coefficients are fitted on every gene together and
            no gene falls back. Columns with no observed value or a
            single value are left out of the PCA; identical indicator
            columns are kept once.

        Returns
        -------
        pd.DataFrame
            The reindexed (and optionally PCA-transformed) covariate
            matrix that was assigned to self.cov_matrix.

        Raises
        ------
        ValueError
            If contexts_by_gene has not been loaded in the dataset.
            Call dataset.generate_contexts_by_gene() or load_dataset() first.

        Notes
        -----
        **Reindexing behavior:**

        The input cov_matrix is reindexed using
        `dataset.contexts_by_gene.index`. This means:
        - Only genes with trinucleotide context information are kept
        - Genes are ordered to match contexts_by_gene
        - If a gene in contexts_by_gene is missing from cov_matrix,
          it will have NaN values for all covariates

        **PCA transformation:**

        When run_pca=True, the method performs:
        1. Reindex to dataset genes (as above)
        2. Run PCA using :func:`utils.run_pca_on_covariates`
        3. Replace covariates with principal components (PC1, PC2, ...)

        The PCA transformation is useful for:
        - Reducing dimensionality when many correlated covariates exist
        - Creating orthogonal features for modeling
        - Avoiding multicollinearity issues

        **Typical workflow:**

        1. Generate mutation database and contexts:
            >>> dataset.generate_mutation_db("data/mutations.parquet")
            >>> dataset.generate_contexts_by_gene(...)

        2. Create full covariate matrix for all genes:
            >>> cov_matrix_full = pd.DataFrame({
            ...     'mrt': mrt_per_gene,
            ...     'log1p_gexp': np.log1p(gexp_per_gene),
            ...     'log1p_atac': np.log1p(atac_per_gene)})

        3. Create model and assign restricted covariate matrix:
            >>> model = Model(dataset)
            >>> model.assign_cov_matrix(cov_matrix_full[['mrt', 'log1p_gexp']])

        This ensures the covariate matrix exactly matches the genes
        with trinucleotide context information, which determines the
        base_mus genes.

        Examples
        --------
        >>> # Basic usage: assign covariates
        >>> cov_matrix_full = pd.DataFrame({
        ...     'mrt': mrt_per_gene,
        ...     'log1p_gexp': np.log1p(gexp_per_gene)},
        ...     index=all_gene_ids)
        >>>
        >>> model = Model(dataset)
        >>> model.assign_cov_matrix(cov_matrix_full)
        >>>
        >>> # Check that genes match
        >>> assert (model.cov_matrix.index ==
        ...         dataset.contexts_by_gene.index).all()
        >>>
        >>> # Assign different subset of covariates
        >>> model.assign_cov_matrix(cov_matrix_full[['mrt']])
        >>>
        >>> # Run PCA to reduce dimensionality
        >>> model_pca = Model(dataset)
        >>> model_pca.assign_cov_matrix(
        ...     cov_matrix_full,
        ...     run_pca=True,
        ...     pca_kwargs={'n_components': 3})
        >>> # Now model_pca.cov_matrix has columns: PC1, PC2, PC3
        >>>
        >>> # PCA on subset of columns
        >>> model_pca2 = Model(dataset)
        >>> model_pca2.assign_cov_matrix(
        ...     cov_matrix_full,
        ...     run_pca=True,
        ...     pca_kwargs={
        ...         'columns': ['log1p_gexp', 'log1p_atac', 'log1p_h3k4me3'],
        ...         'n_components': 2,
        ...         'standardize': True})

        See Also
        --------
        generate_contexts_by_gene : Must be called first on dataset
        utils.run_pca_on_covariates : PCA implementation
        """
        # Ensure contexts_by_gene has been loaded
        if self.dataset._contexts_by_gene is None:
            raise ValueError(
                "Trinucleotide contexts by gene not loaded in dataset. "
                "Call dataset.generate_contexts_by_gene() or "
                "load_dataset() first."
            )

        # Reindex to match contexts_by_gene
        reindexed = cov_matrix.reindex(
            self.dataset.contexts_by_gene.index
        )

        # backwards-compat: run_pca=True maps to dr_method='pca'
        if run_pca and dr_method is None:
            dr_method = "pca"

        if dr_method == "pca":
            from .utils import run_pca_on_covariates

            kwargs = (
                dr_kwargs
                if dr_kwargs is not None
                else (pca_kwargs or {})
            )
            if incomplete == "impute":
                self._assign_imputed_covariates(
                    reindexed, missing_blocks, kwargs
                )
                self._fallback_shifts = None
                return self.cov_matrix
            if incomplete != "project":
                raise ValueError(
                    "incomplete must be 'project' or 'impute', got "
                    f"{incomplete!r}"
                )
            self.cov_matrix = run_pca_on_covariates(
                reindexed, **kwargs
            )
            self._assign_fallback_projection(
                reindexed, missing_blocks
            )
        elif dr_method == "riemannian_stats":
            from .utils import run_riemannian_stats_on_covariates

            self.cov_matrix = run_riemannian_stats_on_covariates(
                reindexed, **(dr_kwargs or {})
            )
        else:
            self.cov_matrix = reindexed

        if dr_method != "pca":
            if incomplete != "project":
                raise ValueError(
                    "incomplete='impute' needs dr_method='pca': zero is "
                    "the mean only for standardized columns"
                )
            self._fallback_cov = None
            self._fallback_indicators = None
        self._covariate_incomplete = "project"
        self._fallback_shifts = None
        return self.cov_matrix

    def _assign_imputed_covariates(self, raw, missing_blocks, kwargs):
        """``incomplete="impute"``: zero-imputed PCs over every gene
        plus one 0/1 column per block a gene misses (part of).

        The indicators of the incomplete genes are kept in
        ``_fallback_indicators`` (saved with the model), so gammas on
        them are still flagged (:meth:`_record_covariate_fallback`).
        """
        from .utils import run_pca_on_covariates

        kwargs = dict(kwargs)
        if kwargs.get("dropna", "none") != "none":
            raise ValueError(
                "incomplete='impute' fits the PCA on every gene; "
                "dropna must be 'none'"
            )
        kwargs["dropna"] = "none"
        columns = kwargs.pop("columns", None)
        numeric = [
            c
            for c in (raw.columns if columns is None else columns)
            if pd.api.types.is_numeric_dtype(raw[c])
        ]
        usable = [
            c
            for c in numeric
            if raw[c].notna().any()
            and raw[c].nunique(dropna=True) > 1
        ]
        pcs = run_pca_on_covariates(raw, columns=usable, **kwargs)
        if missing_blocks is None:
            blocks = pd.Series("covariates", index=numeric)
        else:
            blocks = (
                pd.Series(missing_blocks)
                .reindex(numeric)
                .fillna("other")
            )
        by_block = raw[numeric].isna().T.groupby(blocks).any().T
        by_block = by_block.loc[:, by_block.any()]
        # Blocks missing on exactly the same genes give identical
        # columns, whose coefficients are not separately identifiable:
        # keep one. The design names them "miss_<block>"; the stored
        # indicators keep the bare block names, as in "project" mode.
        indicators = by_block.T.drop_duplicates().T.astype(float)
        design = pd.concat(
            [pcs, indicators.add_prefix("miss_")], axis=1
        )
        design.attrs = dict(pcs.attrs)
        design.attrs["indicator_columns"] = [
            f"miss_{b}" for b in indicators.columns
        ]
        self.cov_matrix = design
        self._fallback_cov = None
        self._fallback_indicators = indicators.loc[
            indicators.to_numpy().any(axis=1)
        ]
        self._covariate_incomplete = "impute"

    def _assign_fallback_projection(self, raw, missing_blocks):
        """Project the incomplete rows of ``raw`` onto the new PC basis.

        Stores their PC scores and 0/1 block-missing indicators; see
        :meth:`_fallback_eta`. A gene absent from the covariate matrix
        altogether projects to 0 (the mean) and misses every block.
        """
        from .utils import project_onto_pca

        pcs = self.cov_matrix
        columns = pcs.attrs.get("input_columns")
        if columns is None:
            self._fallback_cov = None
            self._fallback_indicators = None
            return
        rows = raw.loc[raw.index.difference(pcs.index), columns]
        self._fallback_cov = project_onto_pca(rows, pcs)
        if missing_blocks is None:
            blocks = pd.Series("covariates", index=columns)
        else:
            blocks = (
                pd.Series(missing_blocks)
                .reindex(columns)
                .fillna("other")
            )
        self._fallback_indicators = (
            rows.isna().T.groupby(blocks).any().T.astype(float)
        )

    @property
    def base_mus(self):
        """Baseline mutation rates per gene per tumor (lazy loaded)."""
        if self._base_mus is None:
            raise ValueError(
                "Baseline mutation rates not computed. "
                "Call compute_base_mus() first."
            )
        return self._base_mus

    @property
    def base_mus_syn(self):
        """Synonymous-channel baseline rates (lazy loaded)."""
        if self._base_mus_syn is None:
            raise ValueError(
                "Synonymous-channel baseline rates not computed. "
                "Call compute_channel_base_mus() first."
            )
        return self._base_mus_syn

    @property
    def base_mus_nonsyn(self):
        """Non-synonymous-channel baseline rates (lazy loaded)."""
        if self._base_mus_nonsyn is None:
            raise ValueError(
                "Non-synonymous-channel baseline rates not computed. "
                "Call compute_channel_base_mus() first."
            )
        return self._base_mus_nonsyn

    @property
    def baseline_germline_mask_af(self):
        """Germline mask of the opportunity the baselines were built on.

        Recorded when :meth:`compute_base_mus` or
        :meth:`compute_channel_base_mus` runs and saved with the model,
        so a model whose dataset was later moved onto another mask can
        be told apart: its dataset reports the new mask, the baselines
        still carry this one. None for no mask (and for every model
        saved before masks existed).
        """
        return self._baseline_germline_mask_af

    @property
    def baseline_spectrum_shrinkage(self):
        """Spectrum shrinkage (as a dict) the mu_taus were built with.

        None: the signature reconstruction as is (or a model saved
        before the shrinkage existed).
        """
        return self._baseline_spectrum_shrinkage

    @property
    def baseline_site_weights(self):
        """Site weights (as a dict) the baselines were built on, or None."""
        return self._baseline_site_weights

    @property
    def baseline_calls_masked(self):
        """Whether the baselines' data left out calls on masked alleles.

        None for a model built before this was recorded (its data kept
        them).
        """
        return self._baseline_calls_masked

    @record_call
    def estimate_site_weights(
        self,
        pseudo_count=50.0,
        excluded_samples=None,
        cpg_term=None,
        method="raking",
        distance="junction",
        priors=None,
        edge_outside="fit",
    ):
        """Fit per-cohort site weights and put them on the opportunity.

        Distance-to-junction and strand factors (:mod:`site_weights`)
        are fitted on the passenger genes' in-universe coding calls of
        both channels, against the expectation of the per-tumor type
        rates alone (``sum_j mu_{j,tau} / D_tau`` per substitution,
        observability included), so the covariates -- which act per
        gene -- play no part. Then :meth:`MutationDataset.set_site_weights`
        rebuilds the opportunity. It computes the type rates
        (:meth:`compute_mu_taus`) if they are missing; call it
        **before** :meth:`compute_base_mus` (and so before
        :meth:`compute_channel_base_mus`): baselines built earlier are
        on the old opportunity. ``cpg_term`` adds the CpG C>T term of
        :class:`site_weights.SiteWeights`: ``"flat"`` fits it freely, a
        ``(mean, cov)`` pair with that Gaussian prior (per-cohort values
        shrunk by the between-cohort spread); None (default) has no term.

        Parameters
        ----------
        pseudo_count : float, default 50.0
            Expected calls added to every margin of the fit, which
            pulls each weight toward 1 where calls are few.
        excluded_samples : collection of str, optional
            Tumors (QC-flagged) left out of the fit.
        cpg_term : None, "flat" or (mean, cov)
            The CpG C>T term, as above.
        method : {"raking", "within"}, default "raking"
            ``"raking"``: the distance and strand factors raked against
            the type rates across genes, with ``pseudo_count``
            (:func:`site_weights.fit_site_weights`). ``"within"``: every
            factor fitted jointly within genes, a Poisson model with a
            free rate per gene
            (:func:`site_weights.fit_site_weights_within_sites`), so no
            factor can absorb a gene-level rate difference. A call on a
            site or allele the opportunity gives no expectation (outside
            an assay's observable territory, say) cannot enter that
            likelihood: it is left out, with a warning giving the count.
        distance : {"junction", "edge", "both", None}, default "junction"
            For ``method="within"``: the distance factor by exon
            junction (:data:`site_weights.DIST_LABELS`, the single-exon
            bin held at 1), by capture-target edge (the factor goes into
            every assay's :class:`capture.CaptureTerritory` as ``edge``,
            and the site weights' distance factor is 1; the assays must
            share one target BED), both ("both") or none.
        priors : dict, optional
            For ``method="within"``: family ("distance", "edge",
            "strand") -> ``(mean, sd)`` of its centred log factors, e.g.
            a mean over cohorts and a shrinkage scale; a family without
            one gets a N(0, 1) ridge on each log factor.
        edge_outside : {"fit", "tied"}, default "fit"
            For the edge factor: fit its outside-the-targets level
            within genes, or tie it to the inside levels' mean so the
            capture's outside sensitivity stands
            (:func:`site_weights.fit_site_weights_within_sites`).

        Returns
        -------
        site_weights.SiteWeights
            The fitted weights, also set on the dataset (saved with
            it); ``n_calls`` is how many calls they were fitted on.

        Examples
        --------
        >>> from sigmutsel import Model
        >>> probe = Model(dataset)  # its type rates computed on the way
        >>> weights = probe.estimate_site_weights(excluded_samples=excluded)
        >>> dataset.save_dataset("hnsc/HNSC_dataset", overwrite=True)
        """
        import dataclasses

        from .channel_universe import (
            _coding_site_table,
            load_or_build_transcript_models,
            territory_masks,
        )
        from .constants import canonical_types_order
        from .estimate_presence import filter_passenger_genes_ensembl
        from .germline_mask import allele_keys, load_germline_mask
        from .site_weights import fit_site_weights, position_bins

        if method not in ("raking", "within"):
            raise ValueError(
                f"method: raking or within, not {method!r}"
            )
        if method == "raking" and distance != "junction":
            raise ValueError(
                'method="raking" fits the junction distance.'
            )
        strip_edge = method == "within" and distance in (
            "edge",
            "both",
        )

        def _cap(c):
            # The expectation the edge factor is fitted against has none.
            return (
                dataclasses.replace(c, edge=None) if strip_edge else c
            )

        if self._mu_taus is None:
            logger.info(
                "estimate_site_weights: computing the per-tumor type "
                "rates first (compute_mu_taus())."
            )
            self.compute_mu_taus()
        if isinstance(self._mu_taus, dict):
            raise TypeError(
                "estimate_site_weights needs aggregate mu_taus (tumors x "
                "96), not per-signature ones."
            )
        ds = self.dataset
        params = ds.channel_universe or {}
        models = load_or_build_transcript_models()
        coding_in, _ = territory_masks(
            models,
            splice_padding=params.get("splice_padding", 0),
            exclude_repeats=params.get("exclude_repeats", False),
            exclude_overlaps=params.get("exclude_overlaps", False),
        )
        gene, types, _cons, idx, _ = _coding_site_table(
            models, coding_in
        )
        dbin_all, orient_all = position_bins(models)
        dbin, orient = dbin_all[idx], orient_all[idx]
        ref = models.codes[idx].astype(np.int64)
        minus = (models.selection["strand"].to_numpy() == "-")[gene]
        alts = np.stack([(ref + k) % 4 for k in (1, 2, 3)], axis=1)
        alive = np.ones(types.shape)
        if ds.germline_mask_af is not None:
            g_alt = np.where(minus[:, None], 3 - alts, alts)
            key = allele_keys(
                models.chrom_of[idx], models.gpos[idx], 0
            )
            alive = 1.0 - np.isin(
                key[:, None] + g_alt,
                load_germline_mask(ds.germline_mask_af),
            ).astype(float)
        mt = self._mu_taus[list(canonical_types_order)]
        if excluded_samples is not None:
            mt = mt.loc[
                mt.index.difference(pd.Index(excluded_samples))
            ]

        def expected_of(alive_k, mt_k):
            # sum_j mu_{j,tau} / D_tau per substitution, observability
            # included: the per-tumor type rates alone.
            D = np.bincount(
                types.ravel(), weights=alive_k.ravel(), minlength=96
            )
            rate = np.divide(
                mt_k.sum(axis=0).to_numpy(float),
                D,
                out=np.zeros(96),
                where=D > 0,
            )
            return rate[types] * alive_k

        from .capture import capture_weights

        groups = (
            ds.assay_groups(mt.index)
            if hasattr(ds, "assay_groups")
            else None
        )
        if groups is not None:
            # Each assay's tumors against their own captured
            # opportunity (see :meth:`MutationDataset.set_assays`).
            assays = ds.assays
            core = np.zeros(types.shape)
            parts = []
            for name, tumors in groups.items():
                cap = capture_weights(models, _cap(assays[name]))[0]
                part = expected_of(
                    alive * cap[idx][:, None], mt.loc[tumors]
                )
                core += part
                if method == "within" and len(groups) > 1:
                    parts.append(part)
        else:
            if ds.capture is not None:
                # The capture observability is part of the opportunity
                # the factors are fitted against (see :mod:`capture`).
                cap = capture_weights(models, _cap(ds.capture))[0]
                alive = alive * cap[idx][:, None]
            core = expected_of(alive, mt)
        gene_ids = pd.Index(models.gene_ids)
        passengers = pd.Index(
            filter_passenger_genes_ensembl(ds.contexts_by_gene.index)
        )
        is_pas = gene_ids.isin(passengers)[gene]
        expected = core * is_pas[:, None]

        db = ds.model_db
        db = db[db["channel"].isin(["syn", "esyn", "mis", "non"])]
        if excluded_samples is not None:
            db = db[
                ~db["Tumor_Sample_Barcode"].isin(excluded_samples)
            ]
        db = db[db["ensembl_gene_id"].isin(passengers)]
        g_call = gene_ids.get_indexer(db["ensembl_gene_id"])
        ckey = g_call.astype(np.int64) * (1 << 31) + db[
            "Start_Position"
        ].to_numpy(np.int64)
        skey = gene.astype(np.int64) * (1 << 31) + models.gpos[idx]
        order = np.argsort(skey)
        where = np.clip(
            np.searchsorted(skey[order], ckey), 0, len(order) - 1
        )
        found = (skey[order][where] == ckey) & (g_call >= 0)
        rows = order[where]
        code = {"A": 0, "C": 1, "G": 2, "T": 3}
        g_alt = db["Tumor_Seq_Allele2"].map(code).to_numpy()
        ok = found & ~pd.isna(g_alt)
        rows = rows[ok]
        c_tumor = db["Tumor_Sample_Barcode"].to_numpy()[ok]
        c_alt = g_alt[ok].astype(np.int64)
        c_alt = np.where(minus[rows], 3 - c_alt, c_alt)
        k = (c_alt - ref[rows]) % 4 - 1
        good = k >= 0
        cpg = None
        cpg_prior = None
        if cpg_term is not None:
            from .capture import exon_gc, exon_index

            exon_all = exon_index(models)
            cpg = (
                exon_all[idx],
                gene,
                exon_gc(models, exon_all) - 0.5,
            )
            cpg_prior = None if cpg_term == "flat" else cpg_term
        if method == "raking":
            sw = fit_site_weights(
                dbin,
                orient,
                types,
                expected,
                rows[good],
                k[good],
                pseudo_count=pseudo_count,
                cpg=cpg,
                cpg_prior=cpg_prior,
            )
            ds.set_site_weights(sw)
        else:
            call_groups = None
            if groups is not None and len(groups) > 1:
                # Each assay's (type) opportunity is renormalised on
                # its own: the expectation by assay, each call in its
                # tumor's.
                expected = np.stack(
                    [p * is_pas[:, None] for p in parts]
                )
                del parts
                of = {
                    t: i
                    for i, tumors in enumerate(groups.values())
                    for t in tumors
                }
                call_groups = np.array(
                    [of[t] for t in c_tumor[good]], dtype=np.int64
                )
            sw = self._set_site_weights_within(
                models,
                idx,
                gene,
                dbin,
                orient,
                types,
                expected,
                rows[good],
                k[good],
                call_groups,
                cpg,
                cpg_prior,
                distance,
                priors,
                groups is not None,
                edge_outside,
            )
        logger.info(
            "Site weights from %d passenger calls: distance %s; strand %s",
            sw.n_calls,
            np.round(sw.distance, 3).tolist(),
            np.round(sw.strand, 3).tolist(),
        )
        return sw

    def _set_site_weights_within(
        self,
        models,
        idx,
        gene,
        dbin,
        orient,
        types,
        expected,
        call_rows,
        call_alts,
        call_groups,
        cpg,
        cpg_prior,
        distance,
        priors,
        with_assays,
        edge_outside="fit",
    ):
        """The within-gene fit of :meth:`estimate_site_weights`, set."""
        import dataclasses

        from .capture import target_edge_bins
        from .site_weights import fit_site_weights_within_sites

        ds = self.dataset
        ebin = None
        if distance in ("edge", "both"):
            caps = ds.assays if with_assays else {"_": ds.capture}
            if None in caps.values():
                raise ValueError(
                    'distance="edge" needs a capture territory.'
                )
            shas = {c.to_dict()["bed_sha1"] for c in caps.values()}
            if len(shas) != 1:
                raise NotImplementedError(
                    'distance="edge" with assays on different target '
                    "BEDs."
                )
            ebin = target_edge_bins(
                models, next(iter(caps.values()))
            )[0][idx]
        sw, fit = fit_site_weights_within_sites(
            dbin,
            orient,
            types,
            expected,
            call_rows,
            call_alts,
            gene,
            distance=distance,
            ebin=ebin,
            cpg=cpg,
            cpg_prior=cpg_prior,
            priors=priors,
            call_groups=call_groups,
            edge_outside=edge_outside,
            unobservable="drop",
        )
        if distance in ("edge", "both"):
            edge = tuple(float(v) for v in fit.factors["edge"])
            if with_assays:
                params = ds._channel_universe or {}
                ds.set_assays(
                    ds.assay_of_tumor,
                    {
                        n: dataclasses.replace(c, edge=edge)
                        for n, c in ds.assays.items()
                    },
                    primary=params.get("primary_assay"),
                )
            else:
                ds.set_capture(
                    dataclasses.replace(ds.capture, edge=edge)
                )
            logger.info("Capture edge factor: %s", np.round(edge, 3))
        ds.set_site_weights(sw)
        return sw

    def has_channel_base_mus(self):
        """Whether both consequence channels' baselines exist."""
        return (
            self._base_mus_syn is not None
            and self._base_mus_nonsyn is not None
        )

    @base_mus.setter
    def base_mus(self, value):
        """Set baseline mutation rates.

        Validates that the gene index matches contexts_by_gene.
        """

        # Allow None
        if value is None:
            self._base_mus = value
            self._prob_g_tau_tau_independent = None
            return

        # Check if contexts_by_gene is loaded
        if self.dataset._contexts_by_gene is None:
            logger.warning(
                "Cannot validate base_mus index: "
                "contexts_by_gene not loaded in dataset. "
                "Call dataset.generate_contexts_by_gene() or "
                "load_dataset() to ensure gene indices match."
            )
            self._base_mus = value
            return

        # Validate index for DataFrames
        if isinstance(value, pd.DataFrame):
            if not value.index.equals(
                self.dataset.contexts_by_gene.index
            ):
                logger.warning(
                    "base_mus index does not match "
                    "dataset.contexts_by_gene.index. "
                    "This may cause errors when computing mutation "
                    "rates. To fix: reindex base_mus to match "
                    "contexts_by_gene.index, or recompute base_mus "
                    "after loading contexts_by_gene."
                )

        # Validate index for dicts of DataFrames (signature-separated)
        elif isinstance(value, dict):
            for sig_name, df in value.items():
                if isinstance(
                    df, pd.DataFrame
                ) and not df.index.equals(
                    self.dataset.contexts_by_gene.index
                ):
                    logger.warning(
                        "base_mus['%s'] index does not match "
                        "dataset.contexts_by_gene.index. "
                        "This may cause errors when computing "
                        "mutation rates. To fix: reindex all "
                        "base_mus DataFrames to match "
                        "contexts_by_gene.index, or recompute "
                        "base_mus after loading contexts_by_gene.",
                        sig_name,
                    )
                    break  # Only warn once

        self._base_mus = value

    def has_base_mus(self):
        """Check if baseline mutation rates have been computed."""
        return self._base_mus is not None

    def has_sig_dependent_mus(self):
        """Check if base_mus are signature-dependent (dict).

        Returns
        -------
        bool
            True if base_mus is a dict (signature-separated),
            False if it's a DataFrame (signature-independent).
        """
        if self._base_mus is None:
            raise ValueError(
                "Baseline mutation rates not computed. "
                "Call compute_base_mus() first."
            )
        return isinstance(self._base_mus, dict)

    def has_cov_effects(self):
        """Check if covariate effects have been estimated."""
        return self.cov_effects is not None

    def has_cov_effects_posteriors(self):
        """Check if covariate-effect posterior samples exist."""
        return self.cov_effects_posteriors is not None

    def has_mu_gs(self):
        """Check if gene-level mutation rates have been computed."""
        return self._mu_gs is not None

    def has_mu_ms(self):
        """Check if variant-level mutation rates have been computed."""
        return self.mu_ms is not None

    @property
    def prob_g_tau_tau_independent(self):
        """Whether base_mus were computed with type-independent p(g)."""
        if self._prob_g_tau_tau_independent is None:
            raise ValueError(
                "prob_g_tau_tau_independent not set. "
                "Call compute_base_mus() first."
            )
        return self._prob_g_tau_tau_independent

    @prob_g_tau_tau_independent.setter
    def prob_g_tau_tau_independent(self, value):
        """Set the probability independence flag."""
        self._prob_g_tau_tau_independent = value

    def is_submodel_of(self, other):
        """Check if this model is a submodel of another model."""
        if not isinstance(other, Model):
            return False

        if self.dataset is not other.dataset:
            return False

        if self._base_mus is not other._base_mus:
            return False

        if self._mu_taus is not other._mu_taus:
            return False

        if self.cov_matrix is None or other.cov_matrix is None:
            return self.cov_matrix is other.cov_matrix

        return set(self.cov_matrix.columns).issubset(
            other.cov_matrix.columns
        )

    def is_supermodel_of(self, other):
        """Check if this model is a supermodel of another model."""
        if not isinstance(other, Model):
            return False
        return other.is_submodel_of(self)

    def with_covariates_removed(self, covariates):
        """Return a copy of the model without the specified covariates.

        Parameters
        ----------
        covariates : str | Iterable[str]
            Covariate name or collection of names to remove from the
            covariate matrix. Names must exist in ``self.covariate_names``.

        Returns
        -------
        Model
            A new Model instance sharing the same dataset, mu_taus,
            base_mus, and other non-covariate results, but with
            covariates removed from the covariate matrix.
        """
        if self.cov_matrix is None:
            raise ValueError(
                "Model has no covariates to remove. "
                "Assign a covariate matrix first."
            )

        if isinstance(covariates, str):
            covariate_set = {covariates}
        else:
            covariate_set = set(covariates)

        invalid = covariate_set - set(self.covariate_names)
        if invalid:
            raise ValueError(
                f"Covariate(s) not found in model: {sorted(invalid)}"
            )

        remaining_columns = [
            col
            for col in self.covariate_names
            if col not in covariate_set
        ]

        new_model = self.copy()
        if remaining_columns:
            new_model.cov_matrix = self.cov_matrix[remaining_columns]
        else:
            new_model.cov_matrix = None
        return new_model

    @record_call
    def estimate_gamma(
        self,
        item,
        level=None,
        upper_bound_prior=None,
        store=True,
        non_silent=True,
        excluded_samples=None,
        use_mu_posterior=False,
        r_g_variant="none",
        gene_tumor_dispersion=None,
        hold_out_same_gene_samples=True,
        hold_out_multi_base=True,
        hold_out_homdel=True,
        hold_out_indel=True,
        channel=None,
        absence_floor=None,
        presence_clip=True,
        spectrum_draws=False,
        shared_mu_uncertainty=False,
        mu_uncertainty=None,
        gamma_prior="uniform",
        rng=None,
    ):
        """Estimate selection coefficient for a variant or gene.

        Parameters
        ----------
        item : str
            Variant identifier (e.g., "ZZZ3 p.Y721H"), gene name
            (e.g., "BRAF"), or ensembl_gene_id
            (e.g., "ENSG00000157764").
        level : str or None, optional
            Type of item: 'variant', 'gene', or None (auto-detect).
            Default None.
        upper_bound_prior : float or None, optional
            Upper bound for gamma prior. If None (default), uses
            :func:`estimate_gammas.estimate_gamma_from_mus`'s own
            default -- that function also auto-expands the bound if
            the posterior turns out to be bound-limited, so an
            explicit value here is only needed to change the
            starting point.
        store : bool, optional
            Whether to store result in self.gammas. Default True.
        non_silent : bool, optional
            For genes, whether to use non-silent mutations only.
            Default True.
        excluded_samples : collection of str or None, default None
            Tumor barcodes to drop from both the "present" and
            "absent" masks before estimation. See
            `_estimate_gamma_variant`/`_estimate_gamma_gene` for
            details.
        use_mu_posterior : bool, default False
            Propagate the stage-1 mu posterior into gamma's credible
            interval as a "cut" (see
            :func:`estimate_gammas.estimate_gamma_from_mus`'s "mu
            posterior cut" note and
            :meth:`compute_mu_g_posterior_draws`/
            :meth:`compute_mu_m_posterior_draws`) instead of treating
            each tumor's mu as a fixed point estimate. Requires a
            channel-split model (:meth:`has_channel_base_mus`) with
            a covariate-effect posterior already fit
            (``estimate_channel_rg_cov_effects(sample="full")``);
            for a gene item, also requires ``non_silent=True`` --
            there is no mu-posterior equivalent for the merged/
            silent-channel rate.
        r_g_variant : {"none", "production", "evaluation"}, default "none"
            Which ``r_g`` feeds the mu draws when
            ``use_mu_posterior=True``; ignored otherwise. There is
            deliberately no default other than ``"none"``:
            ``"production"`` (both channels) partly absorbs selection
            itself and would bias gamma downward -- see
            :meth:`compute_mu_g_posterior_draws`.
        spectrum_draws : bool, default False
            With ``use_mu_posterior=True``, also draw each tumor's
            spectrum from its hybrid spectrum's Dirichlet, so the cut
            carries the spectrum's uncertainty into gamma (see
            :meth:`compute_mu_g_posterior_draws`); ignored otherwise.
        shared_mu_uncertainty : bool, default False
            With ``use_mu_posterior=True``, keep the uncertainty the
            tumors' mu draws share (covariate scale, ``r_g``) as one
            latent instead of one independent latent per tumor, which
            averages it away (see
            :func:`.estimate_gammas.estimate_gamma_from_mus`); ignored
            otherwise. The same as ``mu_uncertainty="shared"``.
        mu_uncertainty : {"independent", "shared", "draws"} or None
            How the cut carries the rate draws into gamma (see
            :func:`.estimate_gammas.estimate_gamma_from_mus`): one
            lognormal per tumor, plus a shared latent, or the draws
            themselves (the exact cut, on a grid, no MCMC). ``None``
            reads ``shared_mu_uncertainty``. "draws" without
            ``use_mu_posterior`` is the grid with the point rates.
        gamma_prior : {"uniform", "jeffreys", "loguniform"}
            Prior on gamma (see
            :func:`.estimate_gammas.estimate_gamma_from_mus`); the
            default "uniform" is the one cancereffectsizeR parity is
            checked with. With few carriers, "jeffreys" when the
            interval is read against gamma = 1, "uniform" when the
            estimate itself is reported (see there).
        rng : numpy.random.Generator, optional
            Draws the stage-1 posterior draws need (the ``r_g`` draws)
            and the exact cut's gamma samples. Default: unseeded for
            the former, ``constants.random_seed`` for the latter, as
            before. One generator per item
            (:func:`.parallel.item_rng`) makes a gamma independent of
            the order items are fitted in, which is what lets
            :meth:`estimate_gammas` run them in parallel.
        gene_tumor_dispersion : None, float or "fitted", default None
            Gene-tumor dispersion in the presence likelihood (see
            :func:`estimate_gammas.estimate_gamma_from_mus`). ``None``
            keeps the dispersion-free likelihood; a float is used as
            ``phi`` directly; ``"fitted"`` takes ``phi`` for the
            gene's own non-silent mutation count from
            :attr:`gene_tumor_dispersion_trend` (see
            :meth:`estimate_gene_tumor_dispersion`). For a gene, only with
            ``non_silent=True``. For a variant, the variant inherits
            its gene's per-tumor dispersion: the multiplier acts on the
            (gene, tumor) pair, so each tumor's Gamma shape is
            ``phi_gene * p_gene,j`` with ``p`` the gene's allocation of
            rate across tumors and ``phi_gene`` taken at the gene's own
            mutation count.
        hold_out_same_gene_samples : bool, default True
            Variants only (ignored for a gene). Leave out of the
            "without" set every tumor that carries a *different*
            non-silent mutation in the variant's gene, rather than
            counting it as evidence against selection: under mutual
            exclusivity such a tumor may have met the same selective
            pressure by another hit. The "with" set is untouched. See
            :meth:`_estimate_gamma_variant`.
        hold_out_multi_base : bool, default True
            Genes and variants. Leave out of the "without" set every
            tumor with a non-silent multi-base event (a doublet, or a
            cluster within 2 bp) in the gene
            (:meth:`MutationDataset.multi_base_hits`). The rates are
            SBS rates and gamma is about SBS hits; such a tumor has met
            the gene's selective pressure by an event the SBS model does
            not describe, so its lack of an SBS hit is not evidence
            against selection. Only that gene's (and its variants')
            likelihood changes. Recorded as
            ``n_tumors_held_out_multi_base`` (and in
            ``n_tumors_held_out``). Without
            :attr:`MutationDataset.multi_base_db` it holds out nobody.
        hold_out_homdel : bool, default True
            Genes and variants. Leave out of the "without" set every
            tumor with a homozygous deletion of the gene
            (:meth:`MutationDataset.homdel_hits`): it has no
            opportunity for a point mutation where the gene is gone,
            and a tumor suppressor lost this way has met its pressure.
            Recorded as ``n_tumors_held_out_homdel``. Without
            :attr:`MutationDataset.homdel_db` it holds out nobody.
        hold_out_indel : bool, default True
            Genes and variants. Leave out of the "without" set every
            tumor with a non-silent coding insertion or deletion in
            the gene (:meth:`MutationDataset.indel_hits`): the rates
            are single-base rates, and a tumor that reached the gene
            by a frameshift or an in-frame indel has met its
            pressure by an event they do not describe. With
            ``hold_out_same_gene_samples`` this gives a variant the
            same absent set as cancereffectsizeR's same-gene
            hold-out, which reads every call in the gene, except that
            a tumor whose only hit there is synonymous stays in.
            Recorded as ``n_tumors_held_out_indel``. Without
            :attr:`MutationDataset.indel_db` it holds out nobody.
        channel : str or None, default None
            Genes only, channel-split models only. None (or
            ``"nonsyn"``) is the gene gamma on its whole non-synonymous
            rate. Otherwise one consequence channel
            (:data:`GAMMA_CHANNELS`): ``"mis"``, ``"plof"`` (predicted
            loss-of-function: nonsense plus essential splice), ``"non"``, ``"spl"``, or ``"syn"``
            (a negative control, expected near 1). Presence counts that
            channel's calls, the rate is the gene's on that channel, a
            dispersed fit inherits the gene's per-tumor dispersion, and
            no other channel's hits are held out. Stored under
            ``"<gene_id>__<channel>"``. A gene gamma averages over every
            site of the channel, so for an oncogene report variant
            gammas; the channel gammas are for tumor suppressors and for
            telling the two apart. ``"esyn"`` is the exon-end
            synonymous channel.
        absence_floor : float or None, default None
            ``u``, the least probability that a tumor does not carry
            the mutation whatever its rate: the declared robust
            likelihood of :func:`.estimate_gammas.presence_probability`.
            None uses :data:`.estimate_gammas.ABSENCE_FLOOR`; 0 keeps
            only the numerical clip, as before it existed.
        presence_clip : bool, default True
            The numerical clip on P(present) (see
            :func:`.estimate_gammas.estimate_gamma_from_mus`). False
            scores the exact likelihood: with
            ``gene_tumor_dispersion=None``, ``use_mu_posterior=False``
            and ``absence_floor=0`` it is cancereffectsizeR's.

        Returns
        -------
        dict
            Estimation results for the item.

        Examples
        --------
        >>> # Auto-detect variant
        >>> model.estimate_gamma("ZZZ3 p.Y721H")
        >>> # Auto-detect gene by name
        >>> model.estimate_gamma("BRAF")
        >>> # Auto-detect gene by ensembl_gene_id
        >>> model.estimate_gamma("ENSG00000157764")
        >>> # Explicit level specification
        >>> model.estimate_gamma("BRAF", level='gene', non_silent=True)
        >>> # Mu-posterior cut, evaluation r_g (channel-split model)
        >>> model.estimate_gamma(
        ...     "BRAF", use_mu_posterior=True, r_g_variant="evaluation"
        ... )
        """

        # Auto-detect level if not specified
        if level is None:
            level = self._detect_item_level(item)

        if level == "variant" and channel not in (None, "nonsyn"):
            raise ValueError("channel applies to gene gammas only.")
        if level == "variant":
            result = self._estimate_gamma_variant(
                item,
                upper_bound_prior=upper_bound_prior,
                store=store,
                excluded_samples=excluded_samples,
                use_mu_posterior=use_mu_posterior,
                r_g_variant=r_g_variant,
                gene_tumor_dispersion=gene_tumor_dispersion,
                hold_out_same_gene_samples=hold_out_same_gene_samples,
                hold_out_multi_base=hold_out_multi_base,
                hold_out_homdel=hold_out_homdel,
                hold_out_indel=hold_out_indel,
                absence_floor=absence_floor,
                presence_clip=presence_clip,
                spectrum_draws=spectrum_draws,
                shared_mu_uncertainty=shared_mu_uncertainty,
                mu_uncertainty=mu_uncertainty,
                gamma_prior=gamma_prior,
                rng=rng,
            )
        elif level == "gene":
            result = self._estimate_gamma_gene(
                item,
                upper_bound_prior=upper_bound_prior,
                store=store,
                non_silent=non_silent,
                excluded_samples=excluded_samples,
                use_mu_posterior=use_mu_posterior,
                r_g_variant=r_g_variant,
                gene_tumor_dispersion=gene_tumor_dispersion,
                hold_out_multi_base=hold_out_multi_base,
                hold_out_homdel=hold_out_homdel,
                hold_out_indel=hold_out_indel,
                channel=channel or "nonsyn",
                absence_floor=absence_floor,
                presence_clip=presence_clip,
                spectrum_draws=spectrum_draws,
                shared_mu_uncertainty=shared_mu_uncertainty,
                mu_uncertainty=mu_uncertainty,
                gamma_prior=gamma_prior,
                rng=rng,
            )
        else:
            raise ValueError(
                f"Invalid level: {level!r}. "
                "Must be 'variant', 'gene', or None."
            )

        self._report_gamma_posterior(result)
        return result

    def estimate_gammas(self, requests, *, seed=None, n_jobs=None):
        """Several gammas, one :meth:`estimate_gamma` call each, in parallel.

        Each request is a dict of :meth:`estimate_gamma`'s arguments
        with the item under ``"item"`` (``store`` and ``rng`` are set
        here). The calls are independent, so they run across
        ``n_jobs`` forked processes (:func:`.parallel.map_ordered`),
        and each result is stored in :attr:`gammas` under the key
        :meth:`estimate_gamma` gives it, as a serial call would.

        With ``seed``, every item draws from its own generator
        (:func:`.parallel.item_rng`, keyed by the item and its
        channel), so its gamma is the same however many processes run
        and in whatever order: ``n_jobs=1`` and ``n_jobs=8`` give equal
        posteriors. Without it the draws are unseeded, as in a plain
        :meth:`estimate_gamma` call.

        Parameters
        ----------
        requests : list of dict
        seed : int, optional
        n_jobs : int, optional
            Default :data:`.constants.n_jobs` (1, the serial path).

        Returns
        -------
        list of (str or None, object)
            Per request, in order: the key the gamma was stored under
            and its result, or ``None`` and the exception
            :meth:`estimate_gamma` raised (nothing is stored for it).
            Each call's run-history entry is recorded on this model
            either way.

        Examples
        --------
        >>> settings = dict(excluded_samples=excluded, use_mu_posterior=True,
        ...                 mu_uncertainty="draws", r_g_variant="evaluation",
        ...                 gene_tumor_dispersion="fitted")
        >>> requests = [dict(item=g, level="gene", **settings)
        ...             for g in ("TP53", "PIK3CA", "NOTCH1")]
        >>> results = model.estimate_gammas(requests, seed=0, n_jobs=3)
        >>> [key for key, _ in results]
        """
        from . import provenance
        from .parallel import item_rng, map_ordered, numpy_backed

        self.cov_effects_posteriors = numpy_backed(
            self.cov_effects_posteriors
        )

        def one(request):
            kwargs = dict(request)
            item = kwargs.pop("item")
            channel = kwargs.get("channel")
            tag = f"{item}__{channel}" if channel else item
            saved = getattr(self, "_run_history", None)
            self._run_history = []
            try:
                result = self.estimate_gamma(
                    item,
                    store=True,
                    rng=item_rng(seed, tag),
                    **kwargs,
                )
                key = next(
                    k for k, v in self.gammas.items() if v is result
                )
                out = (key, result)
            except Exception as error:  # noqa: BLE001 -- returned
                out = (None, error)
            finally:
                entries = self._run_history
                self._run_history = saved
            return out, entries

        results = []
        for (key, result), entries in map_ordered(
            one, requests, n_jobs=n_jobs
        ):
            history = provenance._history(self)
            for entry in entries:
                provenance._append(history, entry)
            if key is not None:
                self.gammas[key] = result
            results.append((key, result))
        return results

    def _detect_item_level(self, item):
        """Detect whether item is a variant or gene.

        Parameters
        ----------
        item : str
            Item to detect.

        Returns
        -------
        str
            'variant' or 'gene'.

        Raises
        ------
        ValueError
            If item cannot be identified.
        """
        # Check if it's a variant
        if self.mu_ms is not None and item in self.mu_ms.index:
            return "variant"
        if (
            hasattr(self.dataset, "_variants_present")
            and self.dataset._variants_present is not None
            and item in self.dataset._variants_present.index
        ):
            return "variant"

        # Check if it's an ensembl_gene_id
        if self._mu_gs is not None and item in self.mu_gs.index:
            return "gene"
        if (
            hasattr(self.dataset, "_genes_present")
            and self.dataset._genes_present is not None
            and item in self.dataset._genes_present.index
        ):
            return "gene"

        # Check if it's a gene name in mutation database
        if hasattr(self.dataset, "mutation_db"):
            mapping = (
                self.dataset.mutation_db[["gene", "ensembl_gene_id"]]
                .drop_duplicates()
                .set_index("gene")["ensembl_gene_id"]
            )
            if item in mapping.index:
                return "gene"

        raise ValueError(
            f"Could not identify {item!r} as a variant or gene. "
            "Please specify 'level' parameter explicitly."
        )

    def _report_gamma_posterior(self, result):
        """Print posterior summary for gamma inference if available."""
        try:
            import arviz as az
        except ImportError:  # pragma: no cover - optional dependency
            logger.warning(
                "arviz is not installed; cannot summarize gamma posterior."
            )
            return

        if not hasattr(result, "posterior"):
            return

        # This is purely a convenience print; any az.summary failure
        # should degrade to a warning, not break the caller.
        try:
            summary = az.summary(result, var_names=["gamma"])
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Failed to summarize gamma posterior: %s", exc
            )
            return

        print("Gamma posterior summary:")
        print(summary.to_string())

    def _estimate_gamma_variant(
        self,
        variant,
        upper_bound_prior=None,
        store=True,
        excluded_samples=None,
        use_mu_posterior=False,
        r_g_variant="none",
        gene_tumor_dispersion=None,
        hold_out_same_gene_samples=True,
        hold_out_multi_base=True,
        hold_out_homdel=True,
        hold_out_indel=True,
        absence_floor=None,
        presence_clip=True,
        spectrum_draws=False,
        shared_mu_uncertainty=False,
        mu_uncertainty=None,
        gamma_prior="uniform",
        rng=None,
    ):
        """Estimate selection coefficient for a variant.

        Parameters
        ----------
        variant : str
            Variant identifier.
        upper_bound_prior : float or None, optional
            Upper bound for gamma prior. If None, uses
            :func:`estimate_gammas.estimate_gamma_from_mus`'s own
            default (which also auto-expands if bound-limited).
        store : bool, optional
            Whether to store result.
        excluded_samples : collection of str or None, optional
            Tumor sample barcodes to drop entirely (from both the
            present and absent sets) before estimating gamma, e.g.
            samples flagged by :func:`sample_qc.combine_sample_flags`.
            Inverse-variance downweighting is not implemented here --
            see `Model.estimate_cov_effects`'s docstring for why.
        use_mu_posterior : bool, default False
            Use :meth:`compute_mu_m_posterior_draws` instead of the
            fixed-point ``mu_ms`` estimate -- see
            :meth:`estimate_gamma`'s docstring.
        r_g_variant : {"none", "production", "evaluation"}, default "none"
            Which ``r_g`` feeds the mu draws when
            ``use_mu_posterior=True``; ignored otherwise.
        spectrum_draws : bool, default False
            See :meth:`estimate_gamma`.
        gene_tumor_dispersion : None, float or "fitted", default None
            The variant's gene's ``phi`` (see :meth:`estimate_gamma`).
        hold_out_same_gene_samples : bool, default True
            Drop from the absent set every tumor that carries another
            non-silent mutation in the variant's gene
            (``genes_present_non_silent``: in-universe ``mis``,
            ``non`` or ``spl`` calls with the channel universe),
            cancereffectsizeR's default for a single variant. The
            count is recorded as ``n_tumors_held_out``.
        hold_out_multi_base : bool, default True
            See :meth:`estimate_gamma`. Applied after the same-gene
            hold-out, so a tumor both would remove counts once, as
            same-gene.
        hold_out_homdel, hold_out_indel : bool, default True
            See :meth:`estimate_gamma`.

        Returns
        -------
        dict
            Estimation results.
        """
        from .estimate_gammas import estimate_gamma_from_mus

        if self.mu_ms is None:
            self.compute_mu_ms()

        if variant not in self.mu_ms.index:
            raise ValueError(
                f"Variant {variant!r} not found in mutation rates."
            )

        variants_present = self.dataset.variants_present
        present_mask = variants_present.loc[variant] == 1
        absent_mask = ~present_mask
        if excluded_samples is not None:
            not_excluded = ~present_mask.index.isin(excluded_samples)
            present_mask &= not_excluded
            absent_mask &= not_excluded
        held_out = 0
        if hold_out_same_gene_samples:
            same_gene = self._same_gene_mutated(
                variant, absent_mask.index
            )
            hold = absent_mask & same_gene
            held_out = int(hold.sum())
            absent_mask &= ~hold
        absent_mask, held_by = self._gene_hold_outs(
            self._variant_gene_id(variant),
            absent_mask,
            multi_base=hold_out_multi_base,
            homdel=hold_out_homdel,
            indel=hold_out_indel,
        )

        extra = (
            {}
            if upper_bound_prior is None
            else {"upper_bound_prior": upper_bound_prior}
        )
        if absence_floor is not None:
            extra["absence_floor"] = absence_floor
        if not presence_clip:
            extra["presence_clip"] = False
        extra.update(
            _cut_kwargs(
                use_mu_posterior,
                shared_mu_uncertainty,
                mu_uncertainty,
                gamma_prior,
            )
        )
        yes_ids = present_mask.index[present_mask]
        no_ids = absent_mask.index[absent_mask]
        phi = None
        if gene_tumor_dispersion is not None:
            gene_id = self._variant_gene_id(variant)
            phi = self._resolve_gene_tumor_dispersion(
                gene_tumor_dispersion,
                gene_id,
                present_mask | absent_mask,
            )
            if phi is not None:
                shapes = self._gene_tumor_shapes(
                    gene_id, phi, yes_ids.union(no_ids)
                )
                extra["gene_tumor_shape"] = (
                    shapes.loc[yes_ids].to_numpy(),
                    shapes.loc[no_ids].to_numpy(),
                )
        if use_mu_posterior:
            draws = self.compute_mu_m_posterior_draws(
                variant,
                r_g_variant=r_g_variant,
                spectrum_draws=spectrum_draws,
                rng=rng,
            )
            if rng is not None:
                extra["rng"] = rng
            result = estimate_gamma_from_mus(
                draws.loc[:, yes_ids].to_numpy(),
                draws.loc[:, no_ids].to_numpy(),
                **extra,
            )
        else:
            result = estimate_gamma_from_mus(
                self.mu_ms.loc[variant, yes_ids],
                self.mu_ms.loc[variant, no_ids],
                **extra,
            )

        if phi is not None and hasattr(result, "posterior"):
            result.posterior.attrs["gene_tumor_dispersion"] = float(
                phi
            )
        self._record_sample_accounting(
            result,
            present_mask,
            absent_mask,
            held_out=held_out + sum(held_by.values()),
            held_out_by=held_by,
        )
        if self.cov_matrix is not None:
            self._record_covariate_fallback(
                result, [self._variant_gene_id(variant)]
            )

        if store:
            self.gammas[variant] = result

        return result

    def _same_gene_mutated(self, variant, tumors):
        """Whether each tumor has a non-silent mutation in the variant's gene.

        Read from ``genes_present_non_silent``; a gene absent from it
        (no non-silent call anywhere) gives all False.
        """
        gene_id = self._variant_gene_id(variant)
        presence = self.dataset.genes_present_non_silent
        if gene_id not in presence.index:
            return pd.Series(False, index=tumors)
        return (
            presence.loc[gene_id]
            .reindex(tumors, fill_value=0)
            .astype(bool)
        )

    def _multi_base_mutated(self, gene_id, tumors):
        """Whether each tumor has a non-silent multi-base event in a gene.

        From :meth:`MutationDataset.multi_base_hits`; all False for a
        dataset without :attr:`MutationDataset.multi_base_db`.
        """
        hits_of = getattr(self.dataset, "multi_base_hits", None)
        if hits_of is None:
            return pd.Series(False, index=tumors)
        return pd.Series(tumors.isin(hits_of(gene_id)), index=tumors)

    def _homdel_mutated(self, gene_id, tumors):
        """Whether each tumor has a homozygous deletion of a gene.

        From :meth:`MutationDataset.homdel_hits`; all False for a
        dataset without :attr:`MutationDataset.homdel_db`.
        """
        hits_of = getattr(self.dataset, "homdel_hits", None)
        if hits_of is None:
            return pd.Series(False, index=tumors)
        return pd.Series(tumors.isin(hits_of(gene_id)), index=tumors)

    def _indel_mutated(self, gene_id, tumors):
        """Whether each tumor has a non-silent coding indel in a gene.

        From :meth:`MutationDataset.indel_hits`; all False for a
        dataset without :attr:`MutationDataset.indel_db`.
        """
        hits_of = getattr(self.dataset, "indel_hits", None)
        if hits_of is None:
            return pd.Series(False, index=tumors)
        return pd.Series(tumors.isin(hits_of(gene_id)), index=tumors)

    def _gene_hold_outs(
        self, gene_id, absent_mask, multi_base, homdel, indel=False
    ):
        """Remove from the absent set the tumors a gene-level rule holds out.

        ``multi_base``: a non-silent doublet or other multi-base event
        in the gene. ``homdel``: a homozygous deletion of the gene --
        no point mutation can occur where the gene is gone, and a
        tumor suppressor deleted this way has met its pressure.
        ``indel``: a non-silent coding insertion or deletion in the
        gene. A tumor several rules would remove counts once, under
        the first (multi-base, then homdel, then indel).

        Returns
        -------
        (pandas.Series, dict)
            The absent mask, and tumors held out per rule.
        """
        held_by = {}
        for reason, on, lookup in (
            ("multi_base", multi_base, self._multi_base_mutated),
            ("homdel", homdel, self._homdel_mutated),
            ("indel", indel, self._indel_mutated),
        ):
            n = 0
            if on:
                hold = absent_mask & lookup(
                    gene_id, absent_mask.index
                )
                n = int(hold.sum())
                absent_mask = absent_mask & ~hold
            held_by[reason] = n
        return absent_mask, held_by

    @record_call
    def estimate_gamma_compound(
        self,
        variants,
        name=None,
        upper_bound_prior=None,
        store=True,
        excluded_samples=None,
        use_mu_posterior=False,
        r_g_variant="none",
        gene_tumor_dispersion=None,
        hold_out_same_gene_samples=False,
        absence_floor=None,
        presence_clip=True,
    ):
        """Estimate one gamma shared by several variants.

        A compound variant treats a set of distinct substitutions as
        interchangeable: a hotspot codon's three routes, a tumor
        suppressor's predicted loss-of-function variants, any group that plausibly
        shares a selection coefficient and is individually too rare
        to fit. The members are mutually exclusive in one tumor, so
        their rates add, and a tumor carries the compound if it
        carries any member -- one gamma against that pair, fitted
        exactly as a single variant's is.

        :func:`.compound_variants.define_compound_variants` builds
        the groups; this fits one of them.

        Parameters
        ----------
        variants : sequence of str
            The member variant keys, as in ``mu_ms``' index.
        name : str, optional
            Key to store the result under. Default: the members
            joined by ``" + "``.
        upper_bound_prior, store, excluded_samples, use_mu_posterior, r_g_variant
            As in :meth:`estimate_gamma`.
        gene_tumor_dispersion : None, float or "fitted", default None
            As in :meth:`estimate_gamma`, but ``"fitted"`` requires
            every member to sit in the **same gene**: `phi` is a
            per-gene quantity, and a compound spanning genes has no
            single one to inherit. Pass a number to override.
        hold_out_same_gene_samples : bool, default False
            As in :meth:`estimate_gamma`, over the union of the
            members' genes. Off by default, as in cancereffectsizeR:
            a compound usually *is* the gene's interchangeable hits,
            so a tumor with another hit in the gene is exactly what
            it should count.

        Returns
        -------
        The gamma result, also stored in :attr:`gammas` under `name`
        unless ``store=False``.

        Notes
        -----
        With ``use_mu_posterior=True`` the members' rate draws are
        summed draw-wise. Members of one gene share their `r_g` and
        covariate draws, so that sum is a draw from the compound's
        own posterior. Across genes the draws are independent, and
        pairing them by index propagates their uncertainty without
        representing a joint posterior -- the same caveat as
        elsewhere in this package.
        """
        import json

        from .compound_variants import (
            compound_presence,
            compound_rates,
        )
        from .estimate_gammas import estimate_gamma_from_mus

        variants = list(variants)
        if not variants:
            raise ValueError("A compound variant needs members.")
        if len(set(variants)) != len(variants):
            raise ValueError(
                "Repeated members would double-count a rate: "
                f"{sorted({v for v in variants if variants.count(v) > 1})}."
            )

        if self.mu_ms is None:
            self.compute_mu_ms()
        missing = [v for v in variants if v not in self.mu_ms.index]
        if missing:
            raise ValueError(
                f"Variant(s) not found in mutation rates: {missing}."
            )

        name = " + ".join(variants) if name is None else name

        variants_present = self.dataset.variants_present
        present_mask = compound_presence(variants_present, variants)
        absent_mask = ~present_mask
        if excluded_samples is not None:
            not_excluded = ~present_mask.index.isin(excluded_samples)
            present_mask &= not_excluded
            absent_mask &= not_excluded
        held_out = 0
        if hold_out_same_gene_samples:
            same_gene = pd.Series(False, index=absent_mask.index)
            for member in variants:
                same_gene |= self._same_gene_mutated(
                    member, absent_mask.index
                )
            hold = absent_mask & same_gene
            held_out = int(hold.sum())
            absent_mask &= ~hold

        extra = (
            {}
            if upper_bound_prior is None
            else {"upper_bound_prior": upper_bound_prior}
        )
        if absence_floor is not None:
            extra["absence_floor"] = absence_floor
        if not presence_clip:
            extra["presence_clip"] = False
        yes_ids = present_mask.index[present_mask]
        no_ids = absent_mask.index[absent_mask]

        phi = None
        if gene_tumor_dispersion is not None:
            # Only resolved here: a compound needs no gene at all
            # unless a per-gene phi is being asked for.
            gene_ids = {self._variant_gene_id(v) for v in variants}
            if len(gene_ids) > 1 and isinstance(
                gene_tumor_dispersion, str
            ):
                raise ValueError(
                    "gene_tumor_dispersion='fitted' needs one gene: "
                    f"this compound spans {sorted(gene_ids)}. Pass a "
                    "number to set phi explicitly."
                )
            phi = self._resolve_gene_tumor_dispersion(
                gene_tumor_dispersion,
                next(iter(gene_ids)),
                present_mask | absent_mask,
            )
            if phi is not None:
                shapes = self._gene_tumor_shapes(
                    next(iter(gene_ids)),
                    phi,
                    yes_ids.union(no_ids),
                )
                extra["gene_tumor_shape"] = (
                    shapes.loc[yes_ids].to_numpy(),
                    shapes.loc[no_ids].to_numpy(),
                )

        if use_mu_posterior:
            draws = [
                self.compute_mu_m_posterior_draws(
                    variant, r_g_variant=r_g_variant
                )
                for variant in variants
            ]
            n_draws = {frame.shape[0] for frame in draws}
            if len(n_draws) > 1:
                raise ValueError(
                    "Members' mu posteriors have different draw "
                    f"counts ({sorted(n_draws)}), so they cannot be "
                    "summed draw-wise."
                )
            columns = draws[0].columns
            total = sum(
                frame.loc[:, columns].to_numpy() for frame in draws
            )
            total = pd.DataFrame(total, columns=columns)
            result = estimate_gamma_from_mus(
                total.loc[:, yes_ids].to_numpy(),
                total.loc[:, no_ids].to_numpy(),
                **extra,
            )
        else:
            rates = compound_rates(self.mu_ms, variants)
            result = estimate_gamma_from_mus(
                rates.loc[yes_ids], rates.loc[no_ids], **extra
            )

        if hasattr(result, "posterior"):
            if phi is not None:
                result.posterior.attrs["gene_tumor_dispersion"] = (
                    float(phi)
                )
            result.posterior.attrs["compound_members"] = json.dumps(
                variants
            )
        self._record_sample_accounting(
            result, present_mask, absent_mask, held_out=held_out
        )
        if self.cov_matrix is not None:
            self._record_covariate_fallback(
                result, [self._variant_gene_id(v) for v in variants]
            )

        if store:
            self.gammas[name] = result

        return result

    def _estimate_gamma_gene(
        self,
        gene,
        upper_bound_prior=None,
        store=True,
        non_silent=True,
        excluded_samples=None,
        use_mu_posterior=False,
        r_g_variant="none",
        gene_tumor_dispersion=None,
        hold_out_multi_base=True,
        hold_out_homdel=True,
        hold_out_indel=True,
        channel="nonsyn",
        absence_floor=None,
        presence_clip=True,
        spectrum_draws=False,
        shared_mu_uncertainty=False,
        mu_uncertainty=None,
        gamma_prior="uniform",
        rng=None,
    ):
        """Estimate selection coefficient for a gene.

        Parameters
        ----------
        gene : str
            Gene name or ensembl_gene_id.
        upper_bound_prior : float or None, optional
            Upper bound for gamma prior. If None, uses
            :func:`estimate_gammas.estimate_gamma_from_mus`'s own
            default (which also auto-expands if bound-limited).
        store : bool, optional
            Whether to store result.
        non_silent : bool, optional
            Whether to use non-silent mutations only. For a
            channel-split model (``has_channel_base_mus()``), this
            also switches which rate gamma is scored against: the
            non-synonymous channel's own rate
            (:meth:`compute_channel_mu_gs`, which includes that
            channel's ``delta_intercept`` after a
            ``separate_c="intercept"`` fit) rather than the merged
            ``mu_gs`` -- the same distinction
            :meth:`estimate_passenger_genes_r2` already makes for its
            ``"non_silent"``/``"non_silent_counts"`` targets. Scoring
            non-silent presence against the merged rate would
            overstate mu (it includes the silent channel's baseline
            and omits the channel intercept), biasing gamma downward.
        excluded_samples : collection of str or None, optional
            Tumor sample barcodes to drop entirely (from both the
            present and absent sets) before estimating gamma, e.g.
            samples flagged by :func:`sample_qc.combine_sample_flags`.
            Inverse-variance downweighting is not implemented here --
            see `Model.estimate_cov_effects`'s docstring for why.
        use_mu_posterior : bool, default False
            Use :meth:`compute_mu_g_posterior_draws` instead of the
            fixed-point rate estimate -- see :meth:`estimate_gamma`'s
            docstring. Requires ``non_silent=True``.
        r_g_variant : {"none", "production", "evaluation"}, default "none"
            Which ``r_g`` feeds the mu draws when
            ``use_mu_posterior=True``; ignored otherwise.
        spectrum_draws : bool, default False
            See :meth:`estimate_gamma`.
        gene_tumor_dispersion : None, float or "fitted", default None
            See :meth:`estimate_gamma`.
        hold_out_multi_base, hold_out_homdel, hold_out_indel : bool, default True
            See :meth:`estimate_gamma`.
        channel : str, default "nonsyn"
            See :meth:`estimate_gamma`.

        Returns
        -------
        dict
            Estimation results.
        """
        from .estimate_gammas import estimate_gamma_from_mus

        if use_mu_posterior and not non_silent:
            raise ValueError(
                "use_mu_posterior=True requires non_silent=True -- "
                "there is no mu-posterior equivalent for the merged/"
                "silent-channel rate."
            )

        if gene_tumor_dispersion is not None and not non_silent:
            raise ValueError(
                "gene_tumor_dispersion requires non_silent=True -- phi is "
                "estimated on the non-silent channel."
            )

        if self._mu_gs is None:
            self.compute_mu_gs()

        part = channel != "nonsyn"
        if part:
            if channel not in GAMMA_CHANNELS:
                raise ValueError(
                    f"channel must be one of {sorted(GAMMA_CHANNELS)}; "
                    f"got {channel!r}."
                )
            if not non_silent or not self.has_channel_base_mus():
                raise ValueError(
                    "A per-channel gamma needs a channel-split model "
                    "(compute_channel_base_mus) and non_silent=True."
                )
            gene_presence = self.dataset.genes_present_channel(
                channel
            )
            mu_source = self.compute_channel_mu_gs(channel)
        else:
            gene_presence = (
                self.dataset.genes_present_non_silent
                if non_silent
                else self.dataset.genes_present
            )
            if non_silent and self.has_channel_base_mus():
                mu_source = self.compute_channel_mu_gs("nonsyn")
            else:
                mu_source = self.mu_gs

        # Try to get ensembl_gene_id if gene is a name
        if gene in mu_source.index:
            gene_id = gene
        else:
            mapping = (
                self.dataset.mutation_db[["gene", "ensembl_gene_id"]]
                .drop_duplicates()
                .set_index("gene")["ensembl_gene_id"]
            )
            if gene not in mapping:
                raise ValueError(
                    f"Gene {gene!r} not found in mutation database."
                )
            gene_id = mapping[gene]

        if gene_id not in mu_source.index:
            raise ValueError(
                f"Gene ID {gene_id!r} not found in mu_gs."
            )

        if gene_id in gene_presence.index:
            present_mask = gene_presence.loc[gene_id] == 1
        else:  # a channel the gene has no call in
            present_mask = pd.Series(
                False, index=gene_presence.columns
            )
        absent_mask = ~present_mask
        if excluded_samples is not None:
            not_excluded = ~present_mask.index.isin(excluded_samples)
            present_mask &= not_excluded
            absent_mask &= not_excluded
        # The synonymous gamma is a control: no hold-out applies to it.
        absent_mask, held_by = self._gene_hold_outs(
            gene_id,
            absent_mask,
            multi_base=hold_out_multi_base
            and channel not in _SILENT_GAMMA_CHANNELS,
            homdel=hold_out_homdel
            and channel not in _SILENT_GAMMA_CHANNELS,
            indel=hold_out_indel
            and channel not in _SILENT_GAMMA_CHANNELS,
        )

        extra = (
            {}
            if upper_bound_prior is None
            else {"upper_bound_prior": upper_bound_prior}
        )
        if absence_floor is not None:
            extra["absence_floor"] = absence_floor
        if not presence_clip:
            extra["presence_clip"] = False
        extra.update(
            _cut_kwargs(
                use_mu_posterior,
                shared_mu_uncertainty,
                mu_uncertainty,
                gamma_prior,
            )
        )
        phi = self._resolve_gene_tumor_dispersion(
            gene_tumor_dispersion, gene_id, present_mask | absent_mask
        )
        if phi is not None and not part:
            extra["gene_tumor_dispersion"] = phi
        elif phi is not None:
            # A channel inherits the gene's per-tumor dispersion, as a
            # variant does: the random rate acts on the (gene, tumor)
            # pair, whichever channel a call falls in.
            yes_ids = present_mask.index[present_mask]
            no_ids = absent_mask.index[absent_mask]
            shapes = self._gene_tumor_shapes(
                gene_id, phi, yes_ids.union(no_ids)
            )
            extra["gene_tumor_shape"] = (
                shapes.loc[yes_ids].to_numpy(),
                shapes.loc[no_ids].to_numpy(),
            )
        if use_mu_posterior:
            draws = self.compute_mu_g_posterior_draws(
                gene_id,
                r_g_variant=r_g_variant,
                channel=channel,
                spectrum_draws=spectrum_draws,
                rng=rng,
            )
            if rng is not None:
                extra["rng"] = rng
            result = estimate_gamma_from_mus(
                draws.loc[
                    :, present_mask.index[present_mask]
                ].to_numpy(),
                draws.loc[
                    :, absent_mask.index[absent_mask]
                ].to_numpy(),
                **extra,
            )
        else:
            result = estimate_gamma_from_mus(
                mu_source.loc[gene_id][present_mask],
                mu_source.loc[gene_id][absent_mask],
                **extra,
            )

        if phi is not None and hasattr(result, "posterior"):
            result.posterior.attrs["gene_tumor_dispersion"] = float(
                phi
            )
        self._record_sample_accounting(
            result,
            present_mask,
            absent_mask,
            held_out=sum(held_by.values()),
            held_out_by=held_by,
        )
        self._record_covariate_fallback(result, [gene_id])
        if part and hasattr(result, "posterior"):
            result.posterior.attrs["channel"] = channel

        if store:
            # Always store with ensembl_gene_id for consistency; a
            # channel's gamma under "<gene_id>__<channel>".
            key = f"{gene_id}__{channel}" if part else gene_id
            self.gammas[key] = result

        return result

    @staticmethod
    def _record_sample_accounting(
        result,
        present_mask,
        absent_mask,
        held_out=0,
        held_out_by=None,
    ):
        """Stamp which tumors a gamma fit actually used.

        A gamma is a statement about a denominator -- the tumors
        that could have carried the mutation and did not -- and
        that denominator moves silently: ``excluded_samples`` drops
        QC-flagged tumors, and a future same-gene hold-out rule
        would drop more. Without the counts beside the posterior, a
        gamma that moved because the sample set changed cannot be
        told from one that moved for any other reason.

        Written into ``posterior.attrs``, which survives the
        netCDF round trip, like ``gene_tumor_dispersion`` above.

        There is deliberately no ``uncovered`` count, the fourth of
        cancereffectsizeR's: it has per-sample coverage intervals
        and this package has one fixed capture-target gene universe
        applied to every sample, so the number would always be a
        fabricated zero. ``upper_bound_only`` is 1 when no tumor
        carries the mutation: such a gamma is reported as an upper
        bound (:func:`.estimate_gammas.summarize_gamma`).
        ``n_tumors_held_out`` counts the tumors the
        same-gene hold-out removed from the absent set
        (``hold_out_same_gene_samples``) and the multi-base hold-out
        (``hold_out_multi_base``) together; they are in neither
        ``n_tumors_without`` nor ``n_tumors_excluded``.
        ``n_tumors_held_out_<reason>`` gives each gene-level hold-out's
        part (``multi_base``, ``homdel``, ``indel``; see
        :meth:`_gene_hold_outs`).

        ``n_tumors_without`` is the absent set handed to the fit.
        The fit then drops absent tumors whose rate is zero (they
        carry no information) and stamps that count as
        ``n_zero_rate_absent_dropped``; ``n_tumors_informative`` is
        the absent tumors that actually entered the likelihood,
        ``n_tumors_without - n_zero_rate_absent_dropped``, so no
        reader has to remember which convention the other count
        follows.
        """
        if not hasattr(result, "posterior"):
            return result

        n_with = int(present_mask.sum())
        n_without = int(absent_mask.sum())
        dropped = int(
            result.posterior.attrs.get(
                "n_zero_rate_absent_dropped", 0
            )
        )
        result.posterior.attrs.update(
            {
                "n_tumors_with": n_with,
                "n_tumors_without": n_without,
                "n_tumors_informative": n_without - dropped,
                "n_tumors_included": n_with + n_without,
                "n_tumors_excluded": int(
                    len(present_mask) - n_with - n_without - held_out
                ),
                "n_tumors_held_out": int(held_out),
                # No carrier: the posterior bounds gamma from above
                # and nothing more (estimate_gammas.summarize_gamma).
                "upper_bound_only": int(n_with == 0),
                **{
                    f"n_tumors_held_out_{reason}": int(n)
                    for reason, n in (held_out_by or {}).items()
                },
            }
        )
        return result

    def gamma_sample_accounting(self, keys=None):
        """Tumor counts behind each stored gamma, as a table.

        Parameters
        ----------
        keys : iterable, optional
            Which of :attr:`gammas` to report. Default: all of them.

        Returns
        -------
        pd.DataFrame
            Indexed by gamma key, with the columns
            :meth:`_record_sample_accounting` writes. A result
            fitted before this existed, or one that is not a
            posterior at all, gives a row of NaN rather than being
            dropped -- a gamma with no accounting is exactly what
            the table should make visible.
        """
        columns = [
            "n_tumors_with",
            "n_tumors_without",
            "n_tumors_informative",
            "n_tumors_included",
            "n_tumors_excluded",
            "n_tumors_held_out",
            "upper_bound_only",
        ]
        keys = list(self.gammas) if keys is None else list(keys)
        rows = {}
        for key in keys:
            attrs = getattr(
                getattr(self.gammas[key], "posterior", None),
                "attrs",
                {},
            )
            rows[key] = {
                column: attrs.get(column, np.nan)
                for column in columns
            }

        return pd.DataFrame.from_dict(
            rows, orient="index", columns=columns
        )

    def _resolve_gene_tumor_dispersion(
        self, gene_tumor_dispersion, gene_id, kept
    ):
        """Turn a ``gene_tumor_dispersion`` argument into a ``phi`` or None."""
        if gene_tumor_dispersion is None:
            return None
        if isinstance(gene_tumor_dispersion, str):
            if gene_tumor_dispersion != "fitted":
                raise ValueError(
                    "gene_tumor_dispersion must be None, a number or "
                    f"'fitted'; got {gene_tumor_dispersion!r}."
                )
            if self.gene_tumor_dispersion_trend is None:
                raise ValueError(
                    "gene_tumor_dispersion='fitted' needs a fitted trend -- "
                    "call estimate_gene_tumor_dispersion() first."
                )
            from .gene_tumor_dispersion import phi_for_count

            counts = self.dataset.genes_counts_non_silent
            cols = kept.index[kept].intersection(counts.columns)
            n = (
                float(counts.loc[gene_id, cols].sum())
                if gene_id in counts.index
                else 0.0
            )
            phi = phi_for_count(self.gene_tumor_dispersion_trend, n)
            # "none": the held-out check found no support for
            # dispersion, so the dispersion-free likelihood is used.
            return phi if np.isfinite(phi) else None
        return float(gene_tumor_dispersion)

    def _variant_gene_id(self, variant):
        """The ensembl_gene_id a variant belongs to."""
        vdb = getattr(self.dataset, "_variant_db", None)
        if vdb is not None and variant in vdb.index:
            return vdb.loc[variant, "ensembl_gene_id"]
        db = self.dataset.mutation_db
        hit = db.loc[db["variant"] == variant, "ensembl_gene_id"]
        if hit.empty:
            raise ValueError(
                f"Cannot find the gene of variant {variant!r}."
            )
        return hit.iloc[0]

    def _dispersion_baseline(self):
        """Per-tumor rates the dispersion is defined against.

        The non-synonymous channel's baseline for a channel-split model,
        otherwise the merged baseline. Only the allocation across
        tumors matters -- per-gene scalars cancel -- so the covariate
        scale and ``r_g`` are not needed.
        """
        for base in (self._base_mus_nonsyn, self._base_mus):
            if base is not None and not isinstance(base, dict):
                return base
        raise ValueError(
            "Gene-tumor dispersion needs signature-independent "
            "baseline "
            "rates; call compute_base_mus() (or "
            "compute_channel_base_mus()) first."
        )

    def _gene_tumor_shapes(self, gene_id, phi, tumors):
        """``phi * p_gene,j`` over ``tumors``, as a Series."""
        row = (
            self._dispersion_baseline()
            .loc[gene_id]
            .reindex(tumors)
            .fillna(0.0)
            .astype(float)
        )
        total = row.sum()
        if total <= 0:
            raise ValueError(
                f"Gene {gene_id!r} has no baseline rate in these tumors."
            )
        # A tumor with zero gene rate has zero variant rate too, so its
        # shape never matters; keep it positive for the likelihood.
        return (phi * row / total).clip(lower=1e-12)

    @record_call
    def estimate_gene_tumor_dispersion(
        self, excluded_samples=None, strata=None, min_genes=15
    ):
        """Fit the gene-tumor dispersion trend on passenger genes.

        Uses how passenger genes' non-silent mutations are allocated
        across tumors, against the non-synonymous channel's per-tumor
        rates for a channel-split model and the merged baseline
        otherwise -- the same rates non-silent gammas are scored
        against. Driver genes are excluded:
        their allocation reflects selection, not rate. The rate
        model's own fit is not touched -- the allocation likelihood
        conditions on each gene's total, so ``phi`` is estimable from
        the per-tumor rates alone. See :mod:`.gene_tumor_dispersion`.

        Parameters
        ----------
        excluded_samples : collection of str or None
            Tumors to leave out, as in :meth:`estimate_gamma`.
        strata, min_genes
            Passed to
            :func:`.gene_tumor_dispersion.fit_gene_tumor_dispersion_trend`.

        Returns
        -------
        dict
            The trend, also stored as :attr:`gene_tumor_dispersion_trend`.

        Examples
        --------
        Fit it once, before any gamma with ``gene_tumor_dispersion="fitted"``:

        >>> trend = model.estimate_gene_tumor_dispersion(excluded_samples=excluded)
        >>> trend["method"], trend["slope"]
        """
        from .estimate_presence import filter_passenger_genes_ensembl
        from .gene_tumor_dispersion import (
            DEFAULT_STRATA,
            fit_gene_tumor_dispersion_trend,
        )

        base = self._dispersion_baseline()
        samples = base.columns
        if excluded_samples is not None:
            samples = samples[~samples.isin(list(excluded_samples))]
        genes = pd.Index(filter_passenger_genes_ensembl(base.index))
        counts = (
            self.dataset.genes_counts_non_silent.reindex(
                index=genes, columns=samples, fill_value=0
            )
            .fillna(0)
            .to_numpy(dtype=float)
        )
        baseline = (
            base.reindex(index=genes, columns=samples)
            .fillna(0.0)
            .to_numpy(dtype=float)
        )
        trend = fit_gene_tumor_dispersion_trend(
            counts,
            baseline,
            strata=DEFAULT_STRATA if strata is None else strata,
            min_genes=min_genes,
        )
        self.gene_tumor_dispersion_trend = trend
        logger.info(
            "Gene-tumor dispersion (%s): log phi = %.3f + %.3f "
            "log N_g; "
            "pooled phi %.4g",
            trend["method"],
            trend["intercept"],
            trend["slope"],
            trend["pooled_phi"],
        )
        return trend

    def signature_effect_shares(
        self,
        level="gene",
        gammas=None,
        samples=None,
        statistic="mean",
        n_draws=0,
        random_seed=None,
    ):
        """Share of this cohort's selection due to each signature.

        Weighs every mutation's signature attribution
        ``P(sigma|tau,j)`` by the selection intensity ``gamma`` of
        the gene or variant it hit, normalizes within each tumor and
        averages over tumors -- the cohort's *effect* shares, to be
        read against its *source* shares (the plain average of the
        per-sample signature proportions). A signature above its
        source share drives oncogenesis out of proportion to the
        mutations it causes. See
        :func:`.signature_attribution.compute_signature_effect_shares`
        for the computation and its reference.

        Parameters
        ----------
        level : {"gene", "variant"}, default "gene"
            Which of :attr:`gammas`' keys to use. ``"gene"`` reads
            each tumor's **non-silent** mutations in the fitted
            genes; ``"variant"`` reads the mutations at the fitted
            variants themselves.
        gammas : dict, optional
            Gamma results keyed as in :attr:`gammas`, if not this
            model's own. Values may be ``arviz.InferenceData`` or
            plain floats.
        samples : sequence, optional
            Restrict to these tumors. Default: all of them.
        statistic : {"mean", "median"}, default "mean"
            How a posterior is reduced to the gamma used for the
            point estimate.
        n_draws : int, default 0
            If positive, also return that many draws of the cohort
            shares, by resampling each unit's gamma posterior. The
            units were fitted separately, so a draw pairs
            independent posteriors -- it propagates their
            uncertainty, it does not represent a joint posterior.
        random_seed : int, optional
            Seed for that resampling.

        Returns
        -------
        dict
            As
            :func:`.signature_attribution.compute_signature_effect_shares`
            returns, with ``"level"`` added.

        Notes
        -----
        **The answer is only as wide as the gammas it is given.**
        Fitting gammas costs an MCMC run apiece, so a cohort
        typically has them for a few top genes or variants, and
        tumors carrying none of those units drop out of the average
        entirely -- as do the effects of every gene that was not
        fitted. Both the tumor count and the unit count are returned
        for that reason: read them before quoting a share.
        """
        from .compute_alphas import estimate_alphas
        from .signature_attribution import (
            compute_signature_effect_shares,
            compute_signature_probabilities,
        )

        if level not in ("gene", "variant"):
            raise ValueError(
                f"level must be 'gene' or 'variant', got {level!r}."
            )
        if statistic not in ("mean", "median"):
            raise ValueError(
                "statistic must be 'mean' or 'median', got "
                f"{statistic!r}."
            )

        gammas = self.gammas if gammas is None else gammas
        if not gammas:
            raise ValueError(
                "No gamma results to attribute. Run "
                "estimate_gamma() first."
            )

        from .channel_universe import model_calls

        db = self.dataset.mutation_db
        if samples is not None:
            db = db[db["Tumor_Sample_Barcode"].isin(list(samples))]

        unit_column = (
            "ensembl_gene_id" if level == "gene" else "variant"
        )
        # Gamma is fitted on the non-synonymous channel (in-universe
        # mis/non/spl calls with the channel universe), so the silent
        # mutations in a fitted gene are not what it selected on.
        db = model_calls(
            db, "non-silent" if level == "gene" else None
        )

        # gammas holds both levels' keys; a key of the other level
        # simply never matches this level's column.
        units = db[unit_column]
        point_gammas = {
            key: _gamma_point_estimate(result, statistic)
            for key, result in gammas.items()
            if key in set(units)
        }
        if not point_gammas:
            raise ValueError(
                f"None of the {len(gammas)} gamma keys match the "
                f"{unit_column!r} of any mutation; is level="
                f"{level!r} right for them?"
            )

        db = db[units.isin(point_gammas)]

        L_low = self._auto_mu_taus_kwargs.get("L_low")
        L_high = self._auto_mu_taus_kwargs.get("L_high")
        alphas = estimate_alphas(
            self.dataset.mutation_db,
            self.dataset.sig_assignments,
            L_low,
            L_high,
        )

        probabilities = compute_signature_probabilities(
            db,
            self.dataset.sig_assignments,
            self.dataset.signature_matrix,
            L_low=L_low,
            L_high=L_high,
            alphas=alphas,
        )

        gamma_draws = None
        if n_draws > 0:
            rng = np.random.default_rng(random_seed)
            gamma_draws = {
                key: _gamma_draws(gammas[key], n_draws, rng)
                for key in point_gammas
            }

        result = compute_signature_effect_shares(
            probabilities,
            db["Tumor_Sample_Barcode"].values,
            db[unit_column].values,
            point_gammas,
            source_shares=alphas,
            gamma_draws=gamma_draws,
        )
        result["level"] = level
        return result

    def plot_gamma_results(
        self,
        keys=None,
        level=None,
        change_gene_ids_to_names=True,
        **kwargs,
    ):
        """Plot posterior vs counts for selection results.

        Parameters
        ----------
        keys : str, list of str, or None, optional
            Keys to select from self.gammas for plotting.
            - If str: plot single result for that key
            - If list: plot results for those keys
            - If None: plot all results in self.gammas
            Default None.
        level : {'variant', 'gene'} or None, optional
            Level of results being plotted. If None, auto-detects
            based on whether keys are in variants_present or
            genes_present. Default None.
        change_gene_ids_to_names : bool, default True
            If True and level is 'gene', convert ensembl_gene_ids
            to gene names in the plot legend. If False or level is
            'variant', use the original keys.
        **kwargs
            Additional keyword arguments passed to
            plot_posteriors_vs_counts (e.g., save, show,
            max_shift_x, prob).

        Returns
        -------
        matplotlib.figure.Figure
            The figure (:func:`figures.plot_posteriors_vs_counts`).

        Examples
        --------
        >>> # Plot all gamma results
        >>> model.plot_gamma_results()
        >>>
        >>> # Plot specific variants
        >>> model.plot_gamma_results(
        ...     keys=['KRAS p.G12D', 'BRAF p.V600E'],
        ...     level='variant',
        ...     save='variant_selection.png',
        ...     show=True)
        >>>
        >>> # Plot specific genes by ensembl_gene_id
        >>> model.plot_gamma_results(
        ...     keys=['ENSG00000133703', 'ENSG00000157764'],
        ...     level='gene',
        ...     max_shift_x=250)
        >>>
        >>> # Plot genes with ensembl IDs kept in legend
        >>> model.plot_gamma_results(
        ...     keys=['ENSG00000133703'],
        ...     level='gene',
        ...     change_gene_ids_to_names=False)
        """
        from .estimate_presence import filter_passenger_genes
        from .figures import plot_posteriors_vs_counts

        if not self.gammas:
            raise ValueError(
                "No gamma results to plot. "
                "Call estimate_gamma() first."
            )

        # Select results based on keys
        if keys is None:
            # Plot all results
            results = self.gammas
        elif isinstance(keys, str):
            # Single key
            if keys not in self.gammas:
                raise ValueError(
                    f"Key {keys!r} not found in gamma results."
                )
            results = {keys: self.gammas[keys]}
        else:
            # List of keys
            results = {}
            for key in keys:
                if key not in self.gammas:
                    raise ValueError(
                        f"Key {key!r} not found in gamma results."
                    )
                results[key] = self.gammas[key]

        # Auto-detect level if not specified
        if level is None:
            # Check first key to determine level
            first_key = next(iter(results.keys()))
            if (
                hasattr(self.dataset, "_variants_present")
                and self.dataset._variants_present is not None
                and first_key in self.dataset._variants_present.index
            ):
                level = "variant"
            elif (
                hasattr(self.dataset, "_genes_present")
                and self.dataset._genes_present is not None
                and first_key in self.dataset._genes_present.index
            ):
                level = "gene"
            else:
                raise ValueError(
                    f"Could not auto-detect level for key {first_key!r}. "
                    "Please specify level='variant' or level='gene'."
                )

        # Build counts dictionary from dataset
        if level == "variant":
            if self.dataset._variants_present is None:
                raise ValueError(
                    "Variant presence matrix not computed. "
                    "Call dataset.compute_variants_present() first."
                )
            variant_counts = self.dataset.variants_present.sum(
                axis=1
            ).astype(int)
            counts = {
                key: int(variant_counts.get(key, 0))
                for key in results
            }
            passenger_genes = set(
                filter_passenger_genes(self.dataset.mutation_db)
            )
            results_for_plot = results
        else:  # level == 'gene'
            if self.dataset._genes_present_non_silent is None:
                raise ValueError(
                    "Gene presence matrix not computed. "
                    "Call dataset.compute_gene_presence_non_silent() first."
                )
            gene_presence = self.dataset.genes_present_non_silent
            gene_counts = gene_presence.sum(axis=1).astype(int)

            mapping_df = (
                self.dataset.mutation_db[["ensembl_gene_id", "gene"]]
                .dropna()
                .drop_duplicates()
            )
            id_to_name = dict(
                zip(mapping_df["ensembl_gene_id"], mapping_df["gene"])
            )
            name_to_id = dict(
                zip(mapping_df["gene"], mapping_df["ensembl_gene_id"])
            )
            passenger_gene_names = set(
                filter_passenger_genes(self.dataset.mutation_db)
            )

            results_for_plot = {}
            counts = {}
            passenger_genes = set()

            for key, idata in results.items():
                gene_id = key
                if gene_id not in gene_counts.index:
                    gene_id = name_to_id.get(gene_id)
                if gene_id is None:
                    raise ValueError(
                        f"Gene key {key!r} not found in dataset. "
                        "Ensure gamma results were generated for valid "
                        "Ensembl IDs or gene symbols."
                    )

                if change_gene_ids_to_names:
                    base_label = id_to_name.get(gene_id, gene_id)
                    label = base_label
                    if label in results_for_plot:
                        label = f"{base_label} ({gene_id})"
                else:
                    label = gene_id

                results_for_plot[label] = idata
                counts[label] = int(gene_counts.get(gene_id, 0))

                gene_name = id_to_name.get(gene_id, gene_id)
                if gene_name in passenger_gene_names:
                    passenger_genes.add(label)

        return plot_posteriors_vs_counts(
            results_for_plot,
            counts,
            passenger_genes,
            level=level,
            **kwargs,
        )

    def plot_signature_correlations(
        self,
        top_n=None,
        figsize=None,
        mutations_log_scale=False,
        save_path=None,
        show=True,
        covariates=None,
    ):
        """Plot signature correlations with covariates.

        Each gene's calls are attributed to the signatures (each
        tumor's exposures times the signatures' probability of the
        call's type), and the per-gene totals of each signature are
        correlated with each covariate: bars, with the calls
        attributed to the signature as a line on a second axis.

        Parameters
        ----------
        top_n : int, optional
            If provided, only plot the top N signatures by
            mutation count. Default None (plot all).
        figsize : tuple, optional
            Figure size. Default None.
        mutations_log_scale : bool, optional
            If True, use log scale for mutations y-axis.
            Default False.
        save_path : str or Path, optional
            Path to save the figure. If None, doesn't save.
        show : bool, optional
            Whether to display the figure. Default True.
        covariates : pandas.DataFrame, optional
            Genes x covariates to correlate with, e.g. a few raw
            columns of a covariate matrix. Default: the model's own
            covariates (:attr:`cov_matrix`), which for principal
            components are not interpretable one by one.

        Returns
        -------
        (matplotlib.figure.Figure, Axes, Axes)
            The figure, its correlation axis and its calls axis.

        Raises
        ------
        ValueError
            If no covariates are given or set, or the dataset has no
            signature decomposition.

        Examples
        --------
        >>> # Plot all signature correlations
        >>> model.plot_signature_correlations(show=True)
        >>>
        >>> # Plot top 5 signatures only
        >>> model.plot_signature_correlations(
        ...     top_n=5,
        ...     save_path='sig_corr.png')
        >>>
        >>> # Use log scale for mutations
        >>> model.plot_signature_correlations(
        ...     mutations_log_scale=True,
        ...     figsize=(12, 8))
        """
        import tempfile
        from pathlib import Path

        from .figures import plot_signature_correlations

        if covariates is None:
            covariates = self.cov_matrix
        if covariates is None:
            raise ValueError(
                "No covariates: pass covariates= or set the model's "
                "(assign_cov_matrix)."
            )
        if self.dataset._signature_matrix is None:
            raise ValueError(
                "The dataset has no signature matrix: run the "
                "signature decomposition first."
            )

        # Get L_low and L_high from auto kwargs (whatever compute_mu_taus
        # was actually run with -- None if no correction was applied)
        L_low = self._auto_mu_taus_kwargs.get("L_low")
        L_high = self._auto_mu_taus_kwargs.get("L_high")

        cov_matrix_for_corr = {
            col: covariates[col] for col in covariates.columns
        }

        # The dataset's signature matrix, through a temporary file
        # (what the plotting function reads), as compute_mu_taus does.
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".txt", delete=False
        ) as tmp_file:
            self.dataset.signature_matrix.to_csv(
                tmp_file.name, sep="\t"
            )
            location_sig_matrix_norm = tmp_file.name
        try:
            return plot_signature_correlations(
                db=self.dataset.mutation_db,
                assignments=self.dataset.sig_assignments,
                location_sig_matrix_norm=location_sig_matrix_norm,
                L_low=L_low,
                L_high=L_high,
                cov_matrix_for_corr=cov_matrix_for_corr,
                top_n=top_n,
                figsize=figsize,
                mutations_log_scale=mutations_log_scale,
                save_path=save_path,
                show=show,
            )
        finally:
            Path(location_sig_matrix_norm).unlink(missing_ok=True)

    def _compute_mu_g_taus(
        self, use_cov_effects=True, channel="nonsyn", taus=None
    ):
        """Per-type rates (:meth:`_compute_mu_g_taus_single`), per assay."""
        return self._by_assay(
            lambda: self._compute_mu_g_taus_single(
                use_cov_effects=use_cov_effects,
                channel=channel,
                taus=taus,
            )
        )

    def _compute_mu_g_taus_single(
        self, use_cov_effects=True, channel="nonsyn", taus=None
    ):
        """Compute per-gene, per-type, per-sample mutation rates.

        Mirrors :meth:`compute_mu_gs`, but keeps mutation type τ as
        a separate axis instead of summing over it: this is
        ``mu_{g,tau}^{j}``, the quantity :meth:`compute_mu_ms`
        needs (and divides by ``n_{g,c(tau)}``) to derive
        variant-level rates. Using the gene *total* (summed over
        all 96 types, as ``mu_gs`` is) there would be wrong --- it
        would divide an all-type total by a single type's context
        count.

        Parameters
        ----------
        use_cov_effects : bool, default True
            Scale by the covariate effects when they are available.
        channel : {"nonsyn", "syn", "esyn"}, default "nonsyn"
            Which consequence channel's per-type rates a channel-split
            model returns: the non-synonymous one (with its
            ``delta_intercept``), or the synonymous or exon-end
            synonymous one (without it), which a synonymous variant
            needs. Ignored for a merged model.
        taus : list of str or None, default None
            Restrict to these types (all 96 when None).

        Returns
        -------
        dict[str, pd.DataFrame]
            Mapping from mutation type τ (from
            ``constants.canonical_types_order``) to a Genes ×
            Tumors DataFrame of ``mu_{g,tau}^{j}``, covariate-scaled
            when ``use_cov_effects`` and covariate effects are
            available (same scaling ``compute_mu_gs`` applies, just
            not yet summed over τ).

        Notes
        -----
        ``compute_mu_ms`` is this method's only caller. For a
        channel-split model (``has_channel_base_mus()``) and the
        default ``channel="nonsyn"``, this routes through the
        non-synonymous channel's own opportunity table (:func:`estimate_mus.compute_mu_g_channel_per_tumor`)
        and applies that fit's ``delta_intercept`` -- the same
        channel-rate distinction :meth:`compute_channel_mu_gs` makes
        and :meth:`_estimate_gamma_gene` was fixed to make. Using the
        merged (syn+nonsyn) table here overstates mu and biases
        every variant gamma from a channel model downward, the same
        way the unfixed gene path did.
        """
        from .constants import canonical_types_order
        from .estimate_mus import (
            compute_mu_g_channel_per_tumor,
            compute_mu_g_per_tumor,
            compute_mus_per_gene_per_sample,
        )

        if channel not in ("nonsyn", "syn", "esyn"):
            raise ValueError(
                "channel must be 'nonsyn', 'syn' or 'esyn', got "
                f"{channel!r}"
            )
        is_channel = self.has_channel_base_mus()
        channel_table = None
        if is_channel:
            channel_table = {
                "syn": self.dataset.contexts_by_gene_syn,
                "esyn": self.dataset.contexts_by_gene_esyn,
                "nonsyn": self.dataset.contexts_by_gene_nonsyn,
            }[channel]
        signature_separated = isinstance(self._mu_taus, dict)

        # self._base_mus may have been aggregated (e.g. 30 raw
        # signatures -> 5 signature_selection groups, via
        # aggregate_signatures), while self._mu_taus stays
        # un-aggregated -- cov_effects is fit against the aggregated
        # groups, so it must be applied to per-tau mu_taus grouped
        # the same way. Summation commutes with the later gene/type
        # mixing, so aggregating raw mu_taus first is equivalent to
        # aggregating the derived base_mus, as aggregate_signatures
        # does.
        mu_taus_for_g_taus = self._mu_taus
        if (
            signature_separated
            and isinstance(self._base_mus, dict)
            and set(self._mu_taus.keys())
            != set(self._base_mus.keys())
        ):
            # _auto_signature_selection is a construction-time
            # convenience field and isn't restored by
            # load_model(), so prefer it when available (it may
            # carry tuple/'+' groupings) but fall back to
            # reconstructing the grouping from base_mus' own
            # keys, splitting any "sigA+sigB" name back into a
            # tuple. This matches what aggregate_signatures
            # would have been called with, since base_mus'
            # keys *are* the resulting group names. The synthetic
            # "other" key (from aggregate_signatures'
            # include_other=True) has no corresponding raw
            # signature name to split back out of -- reconstruct
            # it via _aggregate_signature_dict's own
            # include_other mechanism instead of naming it
            # explicitly in the selection.
            if self._auto_signature_selection is not None:
                selection = self._auto_signature_selection
                include_other = self._auto_include_other
            else:
                selection = [
                    tuple(key.split("+")) if "+" in key else key
                    for key in self._base_mus
                    if key != "other"
                ]
                include_other = "other" in self._base_mus
            mu_taus_for_g_taus = _aggregate_signature_dict(
                self._mu_taus, selection, include_other=include_other
            )

        use_cov = (
            use_cov_effects
            and self.cov_effects is not None
            and self.cov_matrix is not None
        )

        # Computed one tau at a time (not separate_per_tau=True for
        # all 96 at once): a full genes x tumors x 96-types x
        # n_signatures tensor can be tens of GB for realistic gene
        # and sample counts, so each tau's baseline is built,
        # covariate-scaled, and freed before moving to the next.
        result = {}
        type_opportunity = getattr(
            self.dataset, "type_opportunity", None
        )
        # The baselines of a few types at a time: each call rebuilds
        # the per-type probabilities over every gene (and checks the
        # gene sets), which one type at a time was most of this
        # method's cost; all 96 at once would hold 96 genes x tumors
        # frames. Every type's rate is computed exactly as alone.
        tau_order = canonical_types_order if taus is None else taus
        batch = 1 if signature_separated else 8
        batches = {}
        for start in range(0, len(tau_order), batch):
            chunk = list(tau_order[start : start + batch])
            for tau in chunk:
                batches[tau] = chunk
        cached = {}
        for tau in tau_order:
            if tau not in cached:
                cached.clear()
                if is_channel:
                    cached.update(
                        compute_mu_g_channel_per_tumor(
                            mu_taus=mu_taus_for_g_taus,
                            channel_contexts_by_gene=channel_table,
                            contexts_by_gene=self.dataset.contexts_by_gene,
                            prob_g_tau_tau_independent=(
                                self.prob_g_tau_tau_independent
                            ),
                            separate_per_tau=batches[tau],
                            type_opportunity=type_opportunity,
                        )
                        if not signature_separated
                        else {
                            tau: compute_mu_g_channel_per_tumor(
                                mu_taus=mu_taus_for_g_taus,
                                channel_contexts_by_gene=channel_table,
                                contexts_by_gene=self.dataset.contexts_by_gene,
                                prob_g_tau_tau_independent=(
                                    self.prob_g_tau_tau_independent
                                ),
                                separate_per_tau=[tau],
                                type_opportunity=type_opportunity,
                            )
                        }
                    )
                else:
                    cached.update(
                        compute_mu_g_per_tumor(
                            mu_taus=mu_taus_for_g_taus,
                            contexts_by_gene=self.dataset.contexts_by_gene,
                            prob_g_tau_tau_independent=(
                                self.prob_g_tau_tau_independent
                            ),
                            separate_per_tau=batches[tau],
                            type_opportunity=type_opportunity,
                        )
                        if not signature_separated
                        else {
                            tau: compute_mu_g_per_tumor(
                                mu_taus=mu_taus_for_g_taus,
                                contexts_by_gene=self.dataset.contexts_by_gene,
                                prob_g_tau_tau_independent=(
                                    self.prob_g_tau_tau_independent
                                ),
                                separate_per_tau=[tau],
                                type_opportunity=type_opportunity,
                            )
                        }
                    )
            if signature_separated:
                base_g_tau = cached.pop(tau)
            else:
                base_g_tau = {tau: cached.pop(tau)}

            if signature_separated:
                baseline_tau = {
                    sigma: base_g_tau[sigma][tau]
                    for sigma in base_g_tau
                }
                baseline_total = sum(baseline_tau.values())
            else:
                baseline_tau = base_g_tau[tau]
                baseline_total = baseline_tau

            if not use_cov:
                result[tau] = baseline_total
                continue

            # Genes without covariate coverage fall back to their
            # baseline here, BEFORE the channel intercept below, so
            # that their non-synonymous rate carries delta like every
            # other gene's. (It used to be appended after it, which
            # left every such gene's non-synonymous variants without
            # delta.)
            scaled = compute_mus_per_gene_per_sample(
                db=self.dataset.mutation_db,
                base_mus=baseline_tau,
                cov_effect=self.cov_effects,
                cov_matrix=self.cov_matrix,
                fallback_log_scale=self._fallback_eta(),
            )

            # A separate_c="intercept" fit puts the non-synonymous
            # channel's own intercept in _rg_delta_intercept rather
            # than in cov_effects -- see compute_channel_mu_gs. The
            # synonymous channel has no such offset.
            if (
                is_channel
                and channel == "nonsyn"
                and self._rg_delta_intercept is not None
            ):
                scaled = scaled * np.exp(self._rg_delta_intercept)

            result[tau] = scaled

        return result

    @record_call
    def compute_mu_ms(self, use_cov_effects=True, **kwargs):
        """Per-variant rates (:meth:`_compute_mu_ms_single`), per assay."""
        self.mu_ms = self._by_assay(
            lambda: self._compute_mu_ms_single(
                use_cov_effects=use_cov_effects, **kwargs
            )
        )
        return self.mu_ms

    def _compute_mu_ms_single(self, use_cov_effects=True, **kwargs):
        """Compute per-variant mutation rates per sample.

        Wraps :func:`estimate_mus.compute_mu_m_per_tumor` to convert
        gene-level mutation rates and variant annotations into
        variant-level expectations. Results are stored in `self.mu_ms`.

        .. note::
            This method is automatically called by
            :meth:`estimate_cov_effects` after estimating covariate
            effects. You typically do not need to call this manually
            unless you want to recompute variant rates with different
            parameters.

        Parameters
        ----------
        use_cov_effects : bool, optional
            If True (default) and covariate effects have been estimated,
            use mutation rates that include covariate effects (mu_gs).
            If False or if cov_effects is None, use baseline rates
            (base_mus) without covariate adjustments. Default True.
        **kwargs : dict
            Additional keyword arguments forwarded to
            :func:`estimate_mus.compute_mu_m_per_tumor`. Refer to that
            function for supported options (e.g., float_type).

        Returns
        -------
        pd.DataFrame
            Variants × tumors mutation rate matrix.

        See Also
        --------
        estimate_cov_effects : Automatically calls this method after
            estimating covariate effects
        compute_mu_gs : Computes gene-level mutation rates
        estimate_mus.compute_mu_m_per_tumor : Underlying computation
        """
        from .estimate_mus import compute_mu_m_per_tumor

        if self.dataset._mutation_db is None:
            raise ValueError(
                "Mutation database not loaded in dataset. "
                "Call dataset.generate_mutation_db() or "
                "dataset.load_dataset() first."
            )

        if self._base_mus is None:
            raise ValueError(
                "Baseline mutation rates (base_mus) not computed. "
                "Call compute_base_mus() first."
            )

        if self.dataset._variant_db is None:
            raise ValueError(
                "Variant database not loaded. "
                "Call generate_variant_db() or load_dataset() first."
            )

        if self._prob_g_tau_tau_independent is None:
            raise ValueError(
                "prob_g_tau_tau_independent flag not set. "
                "Call compute_base_mus() first."
            )

        # Per-type gene rates: mu_ms needs the type-tau-specific share
        # of each gene's rate, not the gene total (self.mu_gs / self.
        # base_mus), so that dividing by the type's sites is correct.
        variants = self._variants_with_route_contexts(
            self.dataset.variant_db
        )
        common = dict(
            contexts_by_gene=self.dataset.contexts_by_gene,
            prob_g_tau_tau_independent=self.prob_g_tau_tau_independent,
            placement=self._placement_context(),
            **kwargs,
        )
        if not self.has_channel_base_mus():
            # Under a germline mask the merged rate's numerator is the
            # masked opportunity, so its divisor must be too.
            self.mu_ms = compute_mu_m_per_tumor(
                variants_df=variants,
                mu_g_tau_j=self._compute_mu_g_taus(
                    use_cov_effects=use_cov_effects
                ),
                opportunity_by_type=getattr(
                    self.dataset, "type_opportunity", None
                ),
                **common,
            )
            return self.mu_ms

        # A channel model gives each variant its own consequence
        # channel's rate, spread over that channel's own sites of the
        # type -- see variant_site_denominators. Almost every variant
        # is non-silent; a synonymous one (p.X=) takes the synonymous
        # channel, which carries no delta_intercept.
        labels = self._silent_variant_labels()
        silent = variants.index.isin(labels["syn"] | labels["esyn"])
        parts = [
            compute_mu_m_per_tumor(
                variants_df=variants[~silent],
                mu_g_tau_j=self._compute_mu_g_taus(
                    use_cov_effects=use_cov_effects
                ),
                opportunity_by_type=self.dataset.contexts_by_gene_nonsyn,
                **common,
            )
        ]
        for channel in ("syn", "esyn"):
            these = variants.index.isin(labels[channel])
            if not these.any():
                continue
            taus = sorted(
                {
                    t
                    for mt in variants.loc[these, "mut_types"]
                    for t in ([mt] if isinstance(mt, str) else mt)
                }
            )
            parts.append(
                compute_mu_m_per_tumor(
                    variants_df=variants[these],
                    mu_g_tau_j=self._compute_mu_g_taus(
                        use_cov_effects=use_cov_effects,
                        channel=channel,
                        taus=taus,
                    ),
                    opportunity_by_type=(
                        self.dataset.contexts_by_gene_syn
                        if channel == "syn"
                        else self.dataset.contexts_by_gene_esyn
                    ),
                    **common,
                )
            )
        self.mu_ms = pd.concat(parts).loc[variants.index]
        return self.mu_ms

    def set_site_context(self, factors):
        """Turn the context factor's placement mode on (or off, None).

        ``factors``: :class:`site_context.ContextFactors` (or a dict or
        JSON path of one). Every variant rate -- :meth:`compute_mu_ms`
        and :meth:`compute_mu_m_posterior_draws`, so gamma -- then
        multiplies each route, per tumor, by its placement
        multiplier (:meth:`site_context.PlacementContext.multipliers`):
        the factor renormalised within the route's gene, channel table
        and type, so gene rates, channel rates and everything fitted
        on them are unchanged. A splice route uses its splice site's
        exact genomic context. Recompute
        ``mu_ms`` after changing it.
        """
        from .site_context import as_factors

        self.site_context = as_factors(factors)
        self.__dict__.pop("_placement_cache", None)

    def _placement_context(self):
        """The placement context of the current dataset or assay view."""
        if self.site_context is None:
            return None
        from .site_context import PlacementContext
        from .site_rates import site_table_of

        cache = self.__dict__.setdefault("_placement_cache", {})
        key = getattr(self.dataset, "assay_name", None)
        if key not in cache:
            base = getattr(self.dataset, "_dataset", self.dataset)
            frame = (
                next(iter(self._mu_taus.values()))
                if isinstance(self._mu_taus, dict)
                else self._mu_taus
            )
            cache[key] = PlacementContext(
                self.site_context,
                site_table_of(self.dataset),
                base.sig_assignments,
                base.signature_matrix,
                list(frame.index),
            )
        return cache[key]

    def _variants_with_route_contexts(self, variants):
        """``variants`` with ``route_contexts`` (placement mode only).

        Read from the base dataset's calls once (a route's context does
        not depend on the assay) and kept on the model.
        """
        if self.site_context is None or "route_contexts" in variants:
            return variants
        if "_route_contexts" not in self.__dict__:
            from .channel_universe import (
                load_or_build_transcript_models,
                territory_masks,
            )
            from .site_weights import variant_route_contexts

            base = getattr(self.dataset, "_dataset", self.dataset)
            params = base.channel_universe or {}
            models = load_or_build_transcript_models()
            coding_in = None
            if params.get("territory", "mc3") == "mc3":
                coding_in, _ = territory_masks(
                    models,
                    splice_padding=params.get("splice_padding", 0),
                    exclude_repeats=params.get(
                        "exclude_repeats", False
                    ),
                    exclude_overlaps=params.get(
                        "exclude_overlaps", False
                    ),
                )
            self.__dict__["_route_contexts"] = variant_route_contexts(
                base.model_db, models, coding_in
            )
        rc = self.__dict__["_route_contexts"]
        key = (
            variants["variant"]
            if "variant" in variants.columns
            else variants.index.to_series()
        )
        return variants.assign(route_contexts=key.map(rc).to_numpy())

    def _silent_variant_labels(self):
        """Variant labels whose calls are synonymous, by channel.

        A variant label is one protein-level change at one codon, so
        it is silent in every call or in none. With the channel
        universe these are the ``syn`` and ``esyn`` channels (read off
        ``variant_db``'s ``channel`` when it has one); otherwise the
        MAF's ``Silent``, all under ``syn``. Returns ``{"syn": set,
        "esyn": set}``, empty when the catalogue has no ``variant``
        column.
        """
        from .channel_universe import model_calls

        vdb = self.dataset._variant_db
        if vdb is not None and "channel" in vdb.columns:
            return {
                ch: set(vdb.index[vdb["channel"] == ch])
                for ch in ("syn", "esyn")
            }
        db = self.dataset.mutation_db
        if "variant" not in db.columns:
            return {"syn": set(), "esyn": set()}
        return {
            "syn": set(model_calls(db, "silent")["variant"]),
            "esyn": set(),
        }

    def save_model(self, directory, overwrite=False):
        """Persist this Model's results to disk.

        Saves all model components to the specified directory,
        creating a structured snapshot that can be reloaded with
        :meth:`load_model`.

        Parameters
        ----------
        directory : str or Path
            Directory path where model will be saved.
        overwrite : bool, default False
            If True, overwrite existing model at this location.
            If False, raises FileExistsError if directory exists.

        Directory Structure
        -------------------
        The saved model creates the following structure::

            directory/
            ├── model_manifest.json       # Metadata and file registry
            ├── cov_matrix.parquet        # Covariate matrix
            ├── pca_basis/                # The PCA's loadings,
            │                             # centres, scales, genes
            ├── mu_taus.parquet           # Per-type mutation rates
            │   └── (or mu_taus/*.parquet for multi-signature)
            ├── base_mus.parquet          # Baseline gene rates
            │   └── (or base_mus/*.parquet for multi-signature)
            ├── cov_effects.npy           # Coefficient estimates
            ├── cov_effects_posteriors.nc # MCMC posterior (if available)
            ├── mu_gs.parquet             # Gene rates with covariates
            ├── mu_ms.parquet             # Variant rates with covariates
            └── gammas/                   # Selection coefficients
                ├── gamma_{variant}.nc    # Per-variant posteriors
                └── gamma_{gene_id}.nc    # Per-gene posteriors

        Notes
        -----
        - Gamma results are saved as individual NetCDF files, one per
          variant or gene, in the ``gammas/`` subdirectory
        - File names for gammas use underscores instead of spaces
          (e.g., "BRAF p.V600E" → "gamma_BRAF_p.V600E.nc")
        - The manifest tracks all saved files and their locations
        - Multi-signature models save separate parquet files per
          signature in subdirectories

        See Also
        --------
        load_model : Reload a saved model from disk

        Returns
        -------
        None

        Examples
        --------
        >>> model.save_model("hnsc/model")
        >>> model.save_model("hnsc/model", overwrite=True)  # after new gammas
        """
        from pathlib import Path

        directory = Path(directory)
        manifest_path = directory / "model_manifest.json"

        if manifest_path.exists() and not overwrite:
            raise FileExistsError(
                f"Model directory {directory} already exists. "
                "Pass overwrite=True to replace it."
            )

        directory.mkdir(parents=True, exist_ok=True)

        def _save_dataframe(df, filename):
            path = directory / filename
            if df.attrs:
                df = df.copy()
                df.attrs = {}
            df.to_parquet(path)
            return filename

        def _save_dict_of_dataframes(data, folder):
            folder_path = directory / folder
            folder_path.mkdir(exist_ok=True)
            stored = {}
            for key, df in data.items():
                stored[key] = _save_dataframe(
                    df, f"{folder}/{key}.parquet"
                )
            return stored

        def _save_array(arr, filename):
            path = directory / filename
            np.save(path, arr)
            return filename

        def _json_safe(value):
            """Convert objects to JSON-serializable representations."""
            import numpy as np
            import pandas as pd

            # Handle None, bool, int, float, str - already JSON-safe
            if value is None or isinstance(
                value, (bool, int, float, str)
            ):
                return value

            # Handle numpy types first (most specific)
            if isinstance(value, np.integer):
                return int(value)
            if isinstance(value, np.floating):
                return float(value)
            if isinstance(value, np.ndarray):
                return value.tolist()
            if isinstance(value, np.generic):
                return value.item()

            # Handle pandas types
            if isinstance(value, (pd.Series, pd.Index)):
                return value.tolist()
            if isinstance(value, pd.DataFrame):
                return value.to_dict(orient="list")

            # Handle collections recursively
            if isinstance(value, dict):
                return {
                    _json_safe(k): _json_safe(v)
                    for k, v in value.items()
                }
            if isinstance(value, (list, tuple)):
                return [_json_safe(v) for v in value]
            if isinstance(value, set):
                return [_json_safe(v) for v in value]

            # Try common conversion methods. Each candidate method may
            # exist (hasattr) but still raise for this particular
            # value (e.g. an incompatible dtype); silently falling
            # through to the next candidate -- and ultimately to
            # str(value) below -- is the intended best-effort
            # behavior here, not an error to surface.
            if hasattr(value, "tolist"):
                try:
                    return value.tolist()
                except Exception:  # noqa: BLE001, S110
                    pass
            if hasattr(value, "to_dict"):
                try:
                    return _json_safe(value.to_dict())
                except Exception:  # noqa: BLE001, S110
                    pass
            if hasattr(value, "item"):
                try:
                    return value.item()
                except Exception:  # noqa: BLE001, S110
                    pass

            # Last resort: convert to string
            return str(value)

        files = {}

        if self.cov_matrix is not None:
            files["cov_matrix"] = _save_dataframe(
                self.cov_matrix, "cov_matrix.parquet"
            )
        for key in ("fallback_cov", "fallback_indicators"):
            frame = getattr(self, f"_{key}")
            if frame is not None:
                files[key] = _save_dataframe(frame, f"{key}.parquet")
        basis = self.pca_basis
        pca_basis_meta = None
        if basis is not None:
            (directory / "pca_basis").mkdir(exist_ok=True)
            files["pca_basis"] = {
                key: _save_dataframe(
                    basis[key], f"pca_basis/{key}.parquet"
                )
                for key in ("loadings", "columns", "genes")
            }
            pca_basis_meta = basis["meta"]

        if self._mu_taus is not None:
            if isinstance(self._mu_taus, dict):
                files["mu_taus"] = _save_dict_of_dataframes(
                    self._mu_taus, "mu_taus"
                )
            else:
                files["mu_taus"] = _save_dataframe(
                    self._mu_taus, "mu_taus.parquet"
                )

        if self._base_mus is not None:
            if isinstance(self._base_mus, dict):
                files["base_mus"] = _save_dict_of_dataframes(
                    self._base_mus, "base_mus"
                )
            else:
                files["base_mus"] = _save_dataframe(
                    self._base_mus, "base_mus.parquet"
                )

        if self.cov_effects is not None:
            files["cov_effects"] = _save_array(
                self.cov_effects, "cov_effects.npy"
            )

        if self.cov_effects_posteriors is not None:
            posterior = self.cov_effects_posteriors
            if hasattr(posterior, "to_netcdf"):
                filename = directory / "cov_effects_posteriors.nc"
                # Writing straight to `filename` can collide with a
                # still-open read handle when this posterior was
                # itself just loaded from that same file (e.g.
                # load_model() followed by a save that reuses a
                # cached full-MCMC fit without refitting it) --
                # netCDF4/HDF5 reports that as a confusing
                # PermissionError, not a locking error. Write to a
                # temp file and atomically replace instead.
                tmp_filename = filename.with_name(
                    filename.name + ".tmp"
                )
                posterior.to_netcdf(tmp_filename)
                tmp_filename.replace(filename)
                files["cov_effects_posteriors"] = (
                    "cov_effects_posteriors.nc"
                )

        if self._mu_gs is not None:
            files["mu_gs"] = _save_dataframe(
                self._mu_gs, "mu_gs.parquet"
            )

        if self.mu_ms is not None:
            files["mu_ms"] = _save_dataframe(
                self.mu_ms, "mu_ms.parquet"
            )

        if self.gammas:
            gammas_dir = directory / "gammas"
            gammas_dir.mkdir(exist_ok=True)
            gamma_files = {}

            for key, result in self.gammas.items():
                # Create safe filename by replacing problematic chars
                safe_key = (
                    str(key)
                    .replace(" ", "_")
                    .replace("/", "_")
                    .replace("\\", "_")
                    .replace(":", "_")
                )
                filename = f"gamma_{safe_key}.nc"
                filepath = gammas_dir / filename

                if (
                    filepath.exists()
                    and self._gammas_loaded_from_disk.get(key)
                    is result
                ):
                    # This exact object is the one load_model() read
                    # from this file earlier this session -- content
                    # is guaranteed identical, and re-opening it for
                    # write can collide with a lingering cached read
                    # handle from xarray's file manager and raise a
                    # spurious PermissionError. A file merely
                    # *existing* at this path is not enough: if the
                    # in-memory result was recomputed (e.g. the key
                    # was deleted from self.gammas and re-estimated),
                    # it must overwrite the stale file, not skip it.
                    gamma_files[key] = f"gammas/{filename}"
                    continue

                # Save as NetCDF if possible. Write to a temporary
                # path and rename into place rather than writing
                # `filepath` directly: if this key was previously
                # loaded from this exact path via load_model() and
                # then recomputed, xarray's file manager may still
                # hold a cached read handle open on `filepath`, and
                # writing to it directly can raise a spurious
                # PermissionError (netCDF4/HDF5). Writing a fresh
                # path and swapping it in avoids that collision
                # regardless of any lingering handle.
                if hasattr(result, "to_netcdf"):
                    tmp_filepath = filepath.with_suffix(".nc.tmp")
                    result.to_netcdf(tmp_filepath)
                    tmp_filepath.replace(filepath)
                    gamma_files[key] = f"gammas/{filename}"
                else:
                    logger.warning(
                        f"Gamma result for {key!r} does not have "
                        f"to_netcdf method. Skipping save."
                    )

            files["gamma_files"] = gamma_files

        # The r_g fit is not recoverable from the saved rate
        # matrices: theta, the per-channel intercept and the
        # sufficient statistics all live outside them. Without
        # persisting them a reloaded model silently drops the
        # channel corrections instead of failing, so they are saved
        # whenever a fit is present.
        if (
            self._rg_theta is not None
            or self._rg_statistics is not None
        ):
            if self._base_mus_syn is not None:
                files["base_mus_syn"] = _save_dataframe(
                    self._base_mus_syn, "base_mus_syn.parquet"
                )
            if self._base_mus_nonsyn is not None:
                files["base_mus_nonsyn"] = _save_dataframe(
                    self._base_mus_nonsyn, "base_mus_nonsyn.parquet"
                )
            if self._channel_cov_effects is not None:
                files["channel_cov_effects"] = _save_array(
                    self._channel_cov_effects,
                    "channel_cov_effects.npy",
                )
            for key, stats in (
                ("rg_statistics", self._rg_statistics),
                (
                    "rg_fallback_statistics",
                    self._rg_fallback_statistics,
                ),
            ):
                if stats is None:
                    continue
                frame = pd.DataFrame(
                    {
                        "counts_silent": stats["counts_silent"],
                        "counts_non_silent": stats[
                            "counts_non_silent"
                        ],
                        "baseline_silent": stats["baseline_silent"],
                        "baseline_non_silent": stats[
                            "baseline_non_silent"
                        ],
                    }
                )
                frame["in_non_silent"] = frame.index.isin(
                    stats["in_non_silent"]
                )
                files[key] = _save_dataframe(frame, f"{key}.parquet")

        if self.selection_table is not None:
            files["selection_table"] = _save_dataframe(
                self.selection_table, "selection_table.parquet"
            )

        dataset_snapshot = getattr(
            self.dataset, "dataset_directory", None
        )
        if dataset_snapshot is not None:
            dataset_snapshot = str(Path(dataset_snapshot).resolve())
        else:
            logger.warning(
                "Dataset does not have an associated saved directory. "
                "Model snapshots will be unable to reload the dataset. "
                "Call MutationDataset.save_dataset() and reload it "
                "before saving models."
            )

        manifest = {
            # 2 -> adds the provenance stamp and run_history (see
            # save_dataset's note on what that means on load).
            "version": 2,
            **provenance.package_provenance(),
            "run_history": list(self._run_history),
            "dataset_snapshot": dataset_snapshot,
            "dataset_location": getattr(
                self.dataset, "location_maf_files", None
            ),
            "covariate_names": self.covariate_names,
            "mu_taus_separate": isinstance(self._mu_taus, dict),
            "rg_theta": self._rg_theta,
            "rg_delta_intercept": self._rg_delta_intercept,
            "baseline_germline_mask_af": self._baseline_germline_mask_af,
            "baseline_site_weights": self._baseline_site_weights,
            "baseline_spectrum_shrinkage": (
                self._baseline_spectrum_shrinkage
            ),
            "baseline_calls_masked": self._baseline_calls_masked,
            "covariate_incomplete": self._covariate_incomplete,
            # How the covariate PCA was computed (files.pca_basis
            # holds its loadings, centres and scales, and genes).
            "pca_basis": pca_basis_meta,
            "fallback_shifts": (
                None
                if self._fallback_shifts is None
                else {
                    str(k): float(v)
                    for k, v in self._fallback_shifts.items()
                }
            ),
            "rg_separate_c": self._rg_separate_c,
            "rg_fit_rg": self._rg_fit_rg,
            "rg_use_silent_channel": self._rg_use_silent_channel,
            "gene_tumor_dispersion_trend": self.gene_tumor_dispersion_trend,
            "prob_g_tau_tau_independent": (
                self._prob_g_tau_tau_independent
            ),
            # The prior behind selection_table (gene_selection_table).
            "selection_prior": self.selection_prior,
            "files": files,
        }

        manifest_path.write_text(
            json.dumps(_json_safe(manifest), indent=2)
        )
        self._saved_location = str(directory.resolve())

    @classmethod
    def load_model(cls, directory, dataset_dir=None):
        """Load a Model from a directory created by save_model().

        Parameters
        ----------
        directory : path-like
            The model directory.
        dataset_dir : path-like, optional
            Load the dataset from here instead of the manifest's
            ``dataset_snapshot``. The manifest records an absolute
            path, so a model copied to another machine needs this to
            find its dataset's copy there.

        Returns
        -------
        Model
            With every saved result, and its own copy of the dataset.

        Examples
        --------
        A loaded model reads its own copy of the dataset: hand it the tables
        the selection estimates use, which are kept with the dataset.

        >>> from sigmutsel import Model, MutationDataset
        >>> dataset = MutationDataset.load_dataset("hnsc/HNSC_dataset")
        >>> model = Model.load_model("hnsc/model")
        >>> for table in ("multi_base_db", "homdel_db", "indel_db"):
        ...     setattr(model.dataset, table, getattr(dataset, table))
        """
        from pathlib import Path

        directory = Path(directory)
        manifest_path = directory / "model_manifest.json"

        if not manifest_path.exists():
            raise FileNotFoundError(
                f"Model manifest not found at {manifest_path}."
            )

        manifest = json.loads(manifest_path.read_text())
        provenance.check_provenance(manifest, "model", directory)

        dataset_snapshot = manifest.get("dataset_snapshot")
        if not dataset_snapshot:
            raise ValueError(
                "Model manifest does not include a dataset_snapshot "
                "entry. Recreate the model by loading the appropriate "
                "MutationDataset and re-saving the model snapshot."
            )

        snapshot_path = Path(dataset_dir or dataset_snapshot)
        if not snapshot_path.is_absolute():
            candidate = (directory / snapshot_path).resolve()
            if candidate.exists():
                snapshot_path = candidate

        if not snapshot_path.exists():
            raise FileNotFoundError(
                f"Dataset snapshot not found at {snapshot_path}. "
                "Ensure the dataset directory still exists or "
                "recreate it with MutationDataset.save_dataset()."
            )

        model = cls(
            dataset=MutationDataset.load_dataset(snapshot_path),
            cov_matrix=None,
        )
        # Replaces, not extends: construction above recorded its own
        # auto-configuration calls, but this model's history is the
        # one that was saved.
        model._run_history = list(manifest.get("run_history", []))

        files = manifest.get("files", {})

        def _load_dataframe(filename):
            return pd.read_parquet(directory / filename)

        if "cov_matrix" in files:
            model.cov_matrix = _load_dataframe(files["cov_matrix"])
        for key in ("fallback_cov", "fallback_indicators"):
            if key in files:
                setattr(model, f"_{key}", _load_dataframe(files[key]))

        if "mu_taus" in files:
            mu_info = files["mu_taus"]
            if isinstance(mu_info, dict):
                model._mu_taus = {
                    sig: _load_dataframe(path)
                    for sig, path in mu_info.items()
                }
            else:
                model._mu_taus = _load_dataframe(mu_info)

        if "base_mus" in files:
            base_info = files["base_mus"]
            if isinstance(base_info, dict):
                model._base_mus = {
                    sig: _load_dataframe(path)
                    for sig, path in base_info.items()
                }
            else:
                model._base_mus = _load_dataframe(base_info)

        if "cov_effects" in files:
            model.cov_effects = np.load(
                directory / files["cov_effects"]
            )

        if "cov_effects_posteriors" in files:
            # save_model writes this whenever a full MCMC fit (not
            # MAP) was run -- without restoring it here, a reloaded
            # model silently looks un-fit to anything that needs the
            # posterior (e.g. compute_mu_g_posterior_draws), forcing
            # a full refit every session instead of reusing the
            # saved one.
            import arviz as az

            model.cov_effects_posteriors = az.from_netcdf(
                directory / files["cov_effects_posteriors"]
            )

        if "mu_gs" in files:
            model._mu_gs = _load_dataframe(files["mu_gs"])

        if "mu_ms" in files:
            model.mu_ms = _load_dataframe(files["mu_ms"])

        # Load gamma results (new format: individual .nc files)
        if "gamma_files" in files:
            import arviz as az

            model.gammas = {}
            for key, filepath in files["gamma_files"].items():
                full_path = directory / filepath
                if full_path.exists():
                    try:
                        model.gammas[key] = az.from_netcdf(full_path)
                        model._gammas_loaded_from_disk[key] = (
                            model.gammas[key]
                        )
                    # One corrupt/unreadable gamma file shouldn't
                    # abort loading the rest of the model -- skip it
                    # and warn, same pattern as MAF batch processing.
                    except Exception as e:  # noqa: BLE001
                        logger.warning(
                            f"Failed to load gamma result for {key!r} "
                            f"from {filepath}: {e}"
                        )
                else:
                    logger.warning(
                        f"Gamma file not found: {filepath}"
                    )

        # Backward compatibility: load old JSON format
        elif "gammas" in files:
            path = directory / files["gammas"]
            model.gammas = json.loads(path.read_text())
        elif "gamma_ms" in files or "gamma_gs" in files:
            model.gammas = {}
            if "gamma_ms" in files:
                path = directory / files["gamma_ms"]
                model.gammas.update(json.loads(path.read_text()))
            if "gamma_gs" in files:
                path = directory / files["gamma_gs"]
                model.gammas.update(json.loads(path.read_text()))

        model._rg_theta = manifest.get("rg_theta")
        model._rg_delta_intercept = manifest.get("rg_delta_intercept")
        model._baseline_germline_mask_af = manifest.get(
            "baseline_germline_mask_af"
        )
        model._baseline_site_weights = manifest.get(
            "baseline_site_weights"
        )
        model._baseline_spectrum_shrinkage = manifest.get(
            "baseline_spectrum_shrinkage"
        )
        model._baseline_calls_masked = manifest.get(
            "baseline_calls_masked"
        )
        model._covariate_incomplete = manifest.get(
            "covariate_incomplete", "project"
        )
        if "pca_basis" in files and model.cov_matrix is not None:
            model._restore_pca_attrs(
                files["pca_basis"],
                manifest.get("pca_basis") or {},
                directory,
            )
        shifts = manifest.get("fallback_shifts")
        model._fallback_shifts = (
            None if shifts is None else pd.Series(shifts, dtype=float)
        )
        model._rg_separate_c = manifest.get("rg_separate_c", False)
        model._rg_fit_rg = manifest.get("rg_fit_rg", True)
        model._rg_use_silent_channel = manifest.get(
            "rg_use_silent_channel", True
        )
        model.gene_tumor_dispersion_trend = manifest.get(
            "gene_tumor_dispersion_trend"
        )
        if "base_mus_syn" in files:
            model._base_mus_syn = _load_dataframe(
                files["base_mus_syn"]
            )
        if "base_mus_nonsyn" in files:
            model._base_mus_nonsyn = _load_dataframe(
                files["base_mus_nonsyn"]
            )
        if "channel_cov_effects" in files:
            model._channel_cov_effects = np.load(
                directory / files["channel_cov_effects"]
            )
        for key in ("rg_statistics", "rg_fallback_statistics"):
            if key not in files:
                continue
            frame = _load_dataframe(files[key])
            setattr(
                model,
                f"_{key}",
                {
                    "genes": frame.index,
                    "counts_silent": frame["counts_silent"],
                    "counts_non_silent": frame["counts_non_silent"],
                    "baseline_silent": frame["baseline_silent"],
                    "baseline_non_silent": frame[
                        "baseline_non_silent"
                    ],
                    "in_non_silent": frame.index[
                        frame["in_non_silent"]
                    ],
                },
            )

        model._prob_g_tau_tau_independent = manifest.get(
            "prob_g_tau_tau_independent"
        )
        if "selection_table" in files:
            model.selection_table = _load_dataframe(
                files["selection_table"]
            )
        model.selection_prior = manifest.get("selection_prior")
        model._saved_location = str(directory.resolve())

        return model

    @property
    def run_history(self):
        """Calls that produced this model, oldest first.

        See :attr:`MutationDataset.run_history`; the dataset keeps
        its own, so a model's history starts at its construction.
        """
        return list(self._run_history)

    @property
    def saved_location(self):
        """Directory where the model snapshot is stored."""
        if self._saved_location is None:
            raise ValueError(
                "Model has not been saved yet. "
                "Call save_model() or load_model() first."
            )
        return self._saved_location

    @property
    def mu_gs(self):
        """Per-gene, per-sample mutation rates (lazy loaded)."""
        if self._mu_gs is None:
            raise ValueError(
                "Mutation rates not computed. "
                "Call compute_mu_gs() first."
            )
        return self._mu_gs

    @mu_gs.setter
    def mu_gs(self, value):
        """Set per-gene, per-sample mutation rates.

        Validates that the gene index matches contexts_by_gene
        and cov_matrix (if present).
        """

        # Allow None
        if value is None:
            self._mu_gs = value
            return

        # Check if contexts_by_gene is loaded
        if self.dataset._contexts_by_gene is None:
            logger.warning(
                "Cannot validate mu_gs index: "
                "contexts_by_gene not loaded in dataset. "
                "Call dataset.generate_contexts_by_gene() or "
                "load_dataset() to ensure gene indices match."
            )
            self._mu_gs = value
            return

        # Validate index for DataFrames
        if isinstance(value, pd.DataFrame):
            if not value.index.equals(
                self.dataset.contexts_by_gene.index
            ):
                logger.warning(
                    "mu_gs index does not match "
                    "dataset.contexts_by_gene.index. "
                    "This may cause errors in downstream analysis. "
                    "To fix: reindex mu_gs to match "
                    "contexts_by_gene.index, or recompute mu_gs "
                    "after loading contexts_by_gene."
                )

            # Genes without covariates are expected in mu_gs (they
            # fall back to their baseline); covariate genes missing
            # from it are not.
            if (
                self.cov_matrix is not None
                and not self.cov_matrix.index.isin(value.index).all()
            ):
                logger.warning(
                    "mu_gs is missing genes that are in "
                    "cov_matrix.index. "
                    "This may cause errors in downstream analysis. "
                    "To fix: call model.assign_cov_matrix() again "
                    "to reindex cov_matrix to match "
                    "contexts_by_gene.index, then recompute mu_gs."
                )

        # Validate index for dicts of DataFrames (signature-separated)
        elif isinstance(value, dict):
            for sig_name, df in value.items():
                if isinstance(df, pd.DataFrame):
                    if not df.index.equals(
                        self.dataset.contexts_by_gene.index
                    ):
                        logger.warning(
                            "mu_gs['%s'] index does not match "
                            "dataset.contexts_by_gene.index. "
                            "This may cause errors in downstream "
                            "analysis. To fix: reindex all mu_gs "
                            "DataFrames to match contexts_by_gene.index, "
                            "or recompute mu_gs after loading "
                            "contexts_by_gene.",
                            sig_name,
                        )
                        break  # Only warn once for contexts_by_gene

                    # Also check against cov_matrix if present
                    if (
                        self.cov_matrix is not None
                        and not df.index.equals(self.cov_matrix.index)
                    ):
                        logger.warning(
                            "mu_gs['%s'] index does not "
                            "match cov_matrix.index. "
                            "This may cause errors in downstream "
                            "analysis. To fix: call "
                            "model.assign_cov_matrix() again to "
                            "reindex cov_matrix to match "
                            "contexts_by_gene.index, then recompute "
                            "mu_gs.",
                            sig_name,
                        )
                        break  # Only warn once

        self._mu_gs = value

    def has_mu_taus(self):
        """Check if mutation burdens have been computed."""
        return self._mu_taus is not None

    def copy(self):
        """Create a copy of the model with shared dataset and base results.

        This method creates a new Model instance that shares the dataset
        reference and large computed base results (_base_mus, _mu_taus)
        with the original model, while creating independent copies of
        configuration attributes and resetting model-specific results.

        This is useful for creating multiple models with different
        covariate matrices from a common base model.

        Returns
        -------
        Model
            New Model instance with:
            - Shared: dataset, _base_mus, _mu_taus (memory efficient)
            - Copied: cov_matrix, cov_effects_kwargs
            - Reset: cov_effects, passenger_genes_r2,
              cov_effects_posteriors, mu_gs, mu_ms (model-specific
              results)

        Notes
        -----
        **Memory management:**

        The copy is shallow for large objects that are dataset-dependent
        and can be safely shared:
        - dataset: MutationDataset reference (not copied)
        - _base_mus: Baseline mutation rates (shared, can be very large)
        - _mu_taus: Mutation burdens (shared, can be very large)

        The copy is deep for small configuration objects:
        - cov_matrix: Covariate matrix (copied if not None)
        - cov_effects_kwargs: MAP estimation parameters (deep copied)

        Model-specific results are reset to None since they depend on
        the covariate matrix and need to be recomputed for the new model:
        - cov_effects, passenger_genes_r2, cov_effects_posteriors
        - mus (mu_gs), mu_ms

        **Typical workflow:**

        1. Create and populate a base model with shared computations:
            >>> base_model = Model(dataset)
            >>> base_model.compute_mu_taus()
            >>> base_model.compute_base_mus()

        2. Create copies with different covariate matrices:
            >>> model_mrt = base_model.copy()
            >>> model_mrt.cov_matrix = cov_matrix[['mrt']]
            >>>
            >>> model_gexp = base_model.copy()
            >>> model_gexp.cov_matrix = cov_matrix[['log1p_gexp']]
            >>>
            >>> model_full = base_model.copy()
            >>> model_full.cov_matrix = cov_matrix[['mrt', 'log1p_gexp']]

        3. Each model can then independently estimate covariate effects:
            >>> model_mrt.estimate_cov_effects()
            >>> model_gexp.estimate_cov_effects()
            >>> model_full.estimate_cov_effects()

        Examples
        --------
        >>> # Create base model with shared computations
        >>> dataset = MutationDataset(location_maf_files,
                                      signature_class="SBS")
        >>> dataset.generate_mutation_db()
        >>> dataset.run_signature_decomposition()
        >>> dataset.generate_contexts_by_gene(fastas)
        >>>
        >>> base_model = Model(dataset)
        >>> base_model.compute_mu_taus()
        >>> base_model.compute_base_mus()
        >>>
        >>> # Create multiple models with different covariates
        >>> model1 = base_model.copy()
        >>> model1.cov_matrix = cov_matrix_full[['mrt']]
        >>>
        >>> model2 = base_model.copy()
        >>> model2.cov_matrix = cov_matrix_full[['log1p_gexp', 'log1p_atac']]
        >>>
        >>> # Models share base_mus and mu_taus (memory efficient)
        >>> assert model1._base_mus is base_model._base_mus
        >>> assert model1._mu_taus is base_model._mu_taus
        >>> assert model1.dataset is base_model.dataset
        >>>
        >>> # But have independent covariate matrices
        >>> assert model1.cov_matrix is not model2.cov_matrix

        See Also
        --------
        compute_mu_taus : Compute mutation burdens (shared across copies)
        compute_base_mus : Compute baseline mutation rates (shared)

        """
        import copy as copy_module

        # Create new Model instance with shared dataset
        new_model = Model(
            dataset=self.dataset,
            cov_matrix=(
                self.cov_matrix.copy()
                if self.cov_matrix is not None
                else None
            ),
            cov_effects_kwargs=copy_module.deepcopy(
                self.cov_effects_kwargs
            ),
        )

        # Share large base results (memory efficient)
        new_model._base_mus = self._base_mus  # Share, don't copy
        new_model._mu_taus = self._mu_taus  # Share, don't copy
        # The projection belongs with the covariate matrix; the fitted
        # shifts are a result and are refitted like the rest.
        new_model._fallback_cov = self._fallback_cov
        new_model._fallback_indicators = self._fallback_indicators
        new_model._covariate_incomplete = self._covariate_incomplete
        new_model._prob_g_tau_tau_independent = (
            self._prob_g_tau_tau_independent
        )

        # The copy inherits the calls that produced what it
        # shares (mu_taus, base_mus), then records its own.
        new_model._run_history = list(self._run_history)
        provenance.record_event(new_model, "Model.copy")

        # Model-specific results are left as None (default)
        # These will be recomputed for the new covariate matrix:
        # - cov_effects, passenger_genes_r2, cov_effects_posteriors
        # - mu_gs, mu_ms

        return new_model

    @property
    def mu_taus(self):
        """Mutation burden per tumor (lazy loaded)."""
        if self._mu_taus is None:
            raise ValueError(
                "Mutation burdens not computed. "
                "Call compute_mu_taus() first."
            )
        return self._mu_taus

    @mu_taus.setter
    def mu_taus(self, value):
        """Set mutation burdens per tumor."""
        self._mu_taus = value

    @record_call
    def compute_mu_taus(self, separate_per_sigma=False, **kwargs):
        """Compute mutation burden (total mutations) per tumor.

        This method estimates the baseline mutation rate per tumor
        per mutation type (μ_τ^(j)), incorporating signature
        exposures and mutation burden estimates. It wraps
        :func:`estimate_mus.compute_mu_tau_per_tumor`.

        The mutation burden represents the expected total number
        of mutations of each type in each tumor, without considering
        gene-specific covariate effects.

        The normalized signature matrix is automatically loaded from
        the signature decomposition results.

        Parameters
        ----------
        separate_per_sigma : bool, default False
            Whether to return signature-separated mutation burdens:
            - False: Returns single DataFrame with total mutation
              burden summed across all signatures
            - True: Returns dict mapping each signature to its
              contribution to the mutation burden

            When True, the model will have signature-dependent
            covariate effects (one set of effects per signature).
            When False, covariate effects are signature-independent.
        **kwargs : dict
            Additional arguments passed to
            :func:`estimate_mus.compute_mu_tau_per_tumor`:
            - L_low : float or None, optional (default None)
                Lower burden threshold for correcting low-burden
                samples. None (the default) applies no correction --
                each sample's own raw alpha/burden is used as-is.
            - L_high : float or None, optional (default None)
                Upper burden threshold for intermediate-burden
                correction. No effect if L_low is None.
            - cut_at_L_low : bool, default False
                Whether to hard clip burden estimates at L_low
            - spectrum_shrinkage : SpectrumShrinkage, dict or None
                Defaults to the dataset's
                (:attr:`MutationDataset.spectrum_shrinkage`); pass
                None to switch it off. Not applied with
                ``separate_per_sigma``. Recorded as
                :attr:`baseline_spectrum_shrinkage`.

        Returns
        -------
        pd.DataFrame or dict[str, pd.DataFrame]
            When separate_per_sigma=False:
                DataFrame with tumor samples as index, mutation
                types as columns, and total mutation burden values.

            When separate_per_sigma=True:
                Dictionary mapping signature names to DataFrames.
                Each DataFrame has the same structure (tumors ×
                mutation types) but contains only that signature's
                contribution.

        Raises
        ------
        ValueError
            If mutation database is not loaded in the dataset.
        ValueError
            If signature decomposition has not been run. Call
            dataset.run_signature_decomposition() first.

        Notes
        -----
        **Signature-dependent vs. signature-independent models:**

        The `separate_per_sigma` parameter determines whether
        covariate effects will be estimated separately for each
        signature:

        - separate_per_sigma=False: Signature-independent model
            - Single set of covariate effects for all mutation types
            - Faster computation, fewer parameters
            - Assumes covariate effects are the same across
              signatures

        - separate_per_sigma=True: Signature-dependent model
            - Separate covariate effects for each signature
            - More flexible, can capture signature-specific
              covariate relationships
            - Requires more data and computation time

        The mutation database must be loaded before calling this
        method (e.g., via dataset.generate_mutation_db() or
        dataset.load_dataset()).

        Signature decomposition must also be run (via
        dataset.run_signature_decomposition()), which will load
        both the signature assignments and the normalized signature
        matrix.

        Examples
        --------
        >>> # Signature-independent model
        >>> model.compute_mu_taus(separate_per_sigma=False)
        >>> print(model.mu_taus.shape)  # (n_tumors, n_types)
        >>>
        >>> # Signature-dependent model
        >>> model.compute_mu_taus(separate_per_sigma=True)
        >>> print(type(model.mu_taus))  # dict
        >>> for sig_name, mu_df in model.mu_taus.items():
        ...     print(f"{sig_name}: {mu_df.shape}")
        >>>
        >>> # With burden correction for low-count samples
        >>> model.compute_mu_taus(
        ...     separate_per_sigma=False,
        ...     L_low=50,
        ...     L_high=200)

        See Also
        --------
        estimate_mus.compute_mu_tau_per_tumor : Core computation
        """
        import tempfile
        from pathlib import Path

        from .estimate_mus import compute_mu_tau_per_tumor

        # Ensure mutation_db is loaded
        if self.dataset._mutation_db is None:
            raise ValueError(
                "Mutation database not loaded in dataset. "
                "Call dataset.generate_mutation_db() or "
                "dataset.load_dataset() first."
            )

        # Ensure signature decomposition has been run
        if self.dataset._sig_assignments is None:
            raise ValueError(
                "Signature decomposition not run. "
                "Call dataset.run_signature_decomposition() first."
            )

        if self.dataset._signature_matrix is None:
            raise ValueError(
                "Signature matrix not loaded. "
                "Call dataset.run_signature_decomposition() first."
            )

        # Write signature matrix to temporary file for compute_mu_tau_per_tumor
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".txt", delete=False
        ) as tmp_file:
            self.dataset.signature_matrix.to_csv(
                tmp_file.name, sep="\t"
            )
            tmp_path = tmp_file.name

        try:
            l_low = kwargs.get("L_low")
            l_high = kwargs.get("L_high")

            if "L_low" not in kwargs:
                # The default, and the recommended setting: low-burden
                # tumors are flagged by sample QC and excluded instead
                # (excluded_samples), so this is no warning.
                logger.debug(
                    "L_low was not provided; no low-burden correction "
                    "will be applied (each sample's own raw alpha/"
                    "burden is used as-is)."
                )

            compute_kwargs = kwargs.copy()
            compute_kwargs["L_low"] = l_low
            compute_kwargs["L_high"] = l_high

            # Store L_low and L_high for use by other methods
            self._auto_mu_taus_kwargs["L_low"] = l_low
            self._auto_mu_taus_kwargs["L_high"] = l_high

            # The dataset's per-cohort shrinkage, unless the caller
            # passes one (None to switch it off).
            from .spectrum_shrinkage import SpectrumShrinkage

            if "spectrum_shrinkage" not in compute_kwargs:
                compute_kwargs["spectrum_shrinkage"] = getattr(
                    self.dataset, "spectrum_shrinkage", None
                )
            if (
                separate_per_sigma
                and compute_kwargs["spectrum_shrinkage"] is not None
                and "spectrum_shrinkage" not in kwargs
            ):
                logger.warning(
                    "The dataset's spectrum shrinkage is not applied to "
                    "per-signature mu_taus (separate_per_sigma=True)."
                )
                compute_kwargs["spectrum_shrinkage"] = None
            shrinkage = SpectrumShrinkage.from_dict(
                compute_kwargs["spectrum_shrinkage"]
            )
            self._baseline_spectrum_shrinkage = (
                None if shrinkage is None else shrinkage.to_dict()
            )

            # Compute mutation burdens
            self._mu_taus = compute_mu_tau_per_tumor(
                db=self.dataset.mutation_db,
                location_signature_matrix=tmp_path,
                assignments=self.dataset.sig_assignments,
                separate_per_sigma=separate_per_sigma,
                **compute_kwargs,
            )
        finally:
            # Clean up temporary file
            Path(tmp_path).unlink(missing_ok=True)

        return self._mu_taus

    @record_call
    def compute_base_mus(self, prob_g_tau_tau_independent=False):
        """Compute baseline mutation rates per gene per tumor.

        This method computes the expected mutation rate for each gene
        in each tumor by combining per-tumor mutation burdens (mu_taus)
        with gene-level trinucleotide context opportunities. It wraps
        :func:`estimate_mus.compute_mu_g_per_tumor`.

        The baseline mutation rates represent the expected number of
        mutations per gene per tumor WITHOUT considering covariate
        effects. These rates serve as the starting point for models
        that incorporate gene-level covariates.

        Parameters
        ----------
        prob_g_tau_tau_independent : bool, default False
            Determines how gene probabilities are calculated:

            - False (default): **Type-dependent gene probabilities**
                Uses trinucleotide context-specific opportunities to
                compute p(g | τ) separately for each mutation type τ.
                This accounts for the fact that different genes have
                different trinucleotide compositions, which affects
                their susceptibility to different mutation types.

                For each gene g and tumor j:
                    μ_g^(j) = Σ_τ μ_τ^(j) × p(g | τ)

                where p(g | τ) is the gene's share of opportunities
                for the trinucleotide context underlying mutation
                type τ.

                **Use this when:** You want to model how different
                mutational processes (signatures) affect genes
                differently based on their sequence composition.
                This is the more accurate and commonly used option.

            - True: **Type-independent gene probabilities**
                Uses total gene opportunities to compute a single
                p(g) that applies to all mutation types equally.
                This simplifies the model by assuming that a gene's
                mutation probability doesn't depend on the mutation
                type.

                For each gene g and tumor j:
                    μ_g^(j) = p(g) × Σ_τ μ_τ^(j)

                where p(g) = total_opportunities_g /
                             Σ_g' total_opportunities_g'

                **Use this when:** You want a simpler model or when
                dealing with non-SBS mutation types where
                context-specific opportunities aren't well-defined
                (e.g., indels, structural variants).

        Returns
        -------
        pd.DataFrame or dict[str, pd.DataFrame]
            When mu_taus is a DataFrame (signature-independent):
                Single DataFrame with genes as index, tumors as
                columns, and baseline mutation rates as values.
                Shape: (n_genes, n_tumors)

            When mu_taus is a dict (signature-separated):
                Dictionary mapping signature names to DataFrames.
                Each DataFrame has the same structure (genes × tumors)
                but contains only that signature's contribution to
                the baseline mutation rate.

        Raises
        ------
        ValueError
            If mu_taus have not been computed. Call
            compute_mu_taus() first.
        ValueError
            If contexts_by_gene are not loaded in the dataset. Call
            dataset.generate_contexts_by_gene() or load_dataset() first.

        Notes
        -----
        **Understanding prob_g_tau_tau_independent:**

        The choice of this parameter fundamentally affects how the
        model distributes mutation burden across genes:

        1. **Type-dependent (False, default):**
           - More biologically accurate for SBS mutations
           - Accounts for sequence composition effects
           - Different signatures affect genes differently
           - Example: A gene rich in C>T contexts will have higher
             baseline rates for signatures that predominantly cause
             C>T mutations

        2. **Type-independent (True):**
           - Simpler computation
           - Assumes uniform mutation susceptibility across types
           - May be more appropriate for non-SBS mutations
           - Example: All genes mutate proportionally to their
             total length/opportunity, regardless of mutation type

        **Workflow:**

        This method should be called after computing mu_taus:
            1. model.compute_mu_taus()
            2. model.compute_base_mus(prob_g_tau_tau_independent=False)
            3. Proceed with covariate effect estimation

        The mutation database and contexts_by_gene must be loaded
        in the dataset before calling this method.

        Examples
        --------
        >>> # Standard workflow with type-dependent gene probs
        >>> model = Model(dataset, cov_matrix)
        >>> model.compute_mu_taus()
        >>> model.compute_base_mus(prob_g_tau_tau_independent=False)
        >>> print(model.base_mus.shape)  # (n_genes, n_tumors)
        >>>
        >>> # Type-independent gene probabilities
        >>> model.compute_base_mus(prob_g_tau_tau_independent=True)
        >>>
        >>> # Signature-separated model
        >>> model_sig = Model(dataset, cov_matrix)
        >>> model_sig.compute_mu_taus(separate_per_sigma=True)
        >>> model_sig.compute_base_mus()
        >>> print(type(model_sig.base_mus))  # dict
        >>> for sig_name, mu_df in model_sig.base_mus.items():
        ...     print(f"{sig_name}: {mu_df.shape}")

        See Also
        --------
        estimate_mus.compute_mu_g_per_tumor : Core computation
        compute_mu_taus : Compute mutation burdens first
        """
        from .estimate_mus import compute_mu_g_per_tumor

        # Ensure mu_taus have been computed
        if self._mu_taus is None:
            raise ValueError(
                "Mutation burdens (mu_taus) not computed. "
                "Call compute_mu_taus() first."
            )

        # Ensure contexts_by_gene are loaded
        if self.dataset._contexts_by_gene is None:
            raise ValueError(
                "Trinucleotide contexts by gene not loaded in dataset. "
                "Call dataset.generate_contexts_by_gene() or "
                "load_dataset() first."
            )

        # Compute baseline mutation rates per gene
        # Per assay (each against its own territory), when it has them.
        self._base_mus = self._by_assay(
            lambda: compute_mu_g_per_tumor(
                mu_taus=self._mu_taus,
                contexts_by_gene=self.dataset.contexts_by_gene,
                prob_g_tau_tau_independent=prob_g_tau_tau_independent,
                type_opportunity=getattr(
                    self.dataset, "type_opportunity", None
                ),
            )
        )

        self._prob_g_tau_tau_independent = prob_g_tau_tau_independent
        self._baseline_germline_mask_af = getattr(
            self.dataset, "germline_mask_af", None
        )
        self._baseline_site_weights = (
            getattr(self.dataset, "channel_universe", None) or {}
        ).get("site_weights")
        self._baseline_calls_masked = bool(
            getattr(self.dataset, "calls_masked", False)
        )
        return self._base_mus

    @record_call
    def compute_channel_base_mus(
        self, prob_g_tau_tau_independent=None
    ):
        """Split baseline rates into the two channels, per assay.

        :meth:`_compute_channel_base_mus_single` for each assay's
        tumors against its own territory (:meth:`_by_assay`); without
        assays, exactly that method. Call it after
        :meth:`assign_cov_matrix` and before
        :meth:`estimate_channel_rg_cov_effects`.

        What it needs and is not there yet is computed first, and
        logged at INFO: the per-tumor type rates
        (:meth:`compute_mu_taus`) and the merged baseline
        (:meth:`compute_base_mus`), with ``p_gτ`` tau-dependent
        (``prob_g_tau_tau_independent=False``, the recommended model)
        unless an earlier call or the constructor chose otherwise.

        Parameters
        ----------
        prob_g_tau_tau_independent : bool, optional
            Default: the choice already made on this model (by the
            constructor or :meth:`compute_base_mus`), else False.

        Returns
        -------
        (pandas.DataFrame, pandas.DataFrame)
            The synonymous and non-synonymous baselines, genes x
            tumors, also kept as :attr:`base_mus_syn` and
            :attr:`base_mus_nonsyn`.

        Examples
        --------
        >>> model = Model(dataset)
        >>> model.assign_cov_matrix(design)
        >>> syn, nonsyn = model.compute_channel_base_mus()
        """
        if self._mu_taus is None:
            logger.info(
                "compute_channel_base_mus: computing the per-tumor type "
                "rates first (compute_mu_taus())."
            )
            self.compute_mu_taus()
        if (
            prob_g_tau_tau_independent is None
            and self._prob_g_tau_tau_independent is None
        ):
            logger.info(
                "compute_channel_base_mus: no p_g_tau variant chosen; "
                "using the tau-dependent one and computing the merged "
                "baseline (compute_base_mus(prob_g_tau_tau_independent="
                "False))."
            )
            self.compute_base_mus(prob_g_tau_tau_independent=False)
        elif self._base_mus is None:
            chosen = (
                self._prob_g_tau_tau_independent
                if prob_g_tau_tau_independent is None
                else prob_g_tau_tau_independent
            )
            logger.info(
                "compute_channel_base_mus: computing the merged baseline "
                "first (compute_base_mus(prob_g_tau_tau_independent=%s)).",
                chosen,
            )
            self.compute_base_mus(prob_g_tau_tau_independent=chosen)
        syn, nonsyn = self._by_assay(
            lambda: self._compute_channel_base_mus_single(
                prob_g_tau_tau_independent
            )
        )
        self._base_mus_syn, self._base_mus_nonsyn = syn, nonsyn
        return syn, nonsyn

    # -----------------------------------------------------------------
    # Assays: one territory per group of tumors
    # -----------------------------------------------------------------

    def _assay_groups(self):
        """Assay -> tumors of ``mu_taus``, or None (no assays, or inside one)."""
        ds = getattr(self, "dataset", None)
        if isinstance(ds, AssayView) or not hasattr(
            ds, "assay_groups"
        ):
            return None
        if getattr(self, "_mu_taus", None) is None:
            return None
        frame = (
            next(iter(self._mu_taus.values()))
            if isinstance(self._mu_taus, dict)
            else self._mu_taus
        )
        return ds.assay_groups(frame.index)

    @contextlib.contextmanager
    def _in_assay(self, name, tumors):
        """Temporarily see only assay ``name``: its tables, its tumors."""
        saved = (self.dataset, self._mu_taus)
        parts = self.__dict__.pop("_base_mus_parts", None)
        self.dataset = saved[0].assay_view(name)
        self._mu_taus = _rows_of(saved[1], tumors)
        try:
            yield
        finally:
            self.dataset, self._mu_taus = saved
            self.__dict__.pop("_base_mus_parts", None)
            if parts is not None:
                self.__dict__["_base_mus_parts"] = parts

    def _by_assay(self, compute):
        """``compute()`` once per assay on its tumors; columns joined.

        Without assays (or already inside one) it is ``compute()``.
        Each assay's tumors see its own opportunity tables, per-type
        denominators and route weights (:class:`AssayView`), so a
        tumor's rate is the one its own territory gives; the outputs
        (genes x tumors frames, draws x tumors frames, or dicts and
        tuples of them) are joined back in the tumors' original order.
        """
        groups = self._assay_groups()
        if groups is None:
            return compute()
        frame = (
            next(iter(self._mu_taus.values()))
            if isinstance(self._mu_taus, dict)
            else self._mu_taus
        )
        outs = []
        for name, tumors in groups.items():
            with self._in_assay(name, tumors):
                outs.append(compute())
        return _join_tumor_columns(outs, frame.index)

    def _compute_channel_base_mus_single(
        self, prob_g_tau_tau_independent=None
    ):
        """Split baseline rates into synonymous/non-synonymous channels.

        Computes ``μ̄_g^(syn,j)`` and ``μ̄_g^(nonsyn,j)`` from the
        dataset's consequence-split opportunity tables (see
        :meth:`MutationDataset.generate_consequence_contexts_by_gene`)
        and stores them in ``self.base_mus_syn`` /
        ``self.base_mus_nonsyn``. ``compute_base_mus()``'s merged
        ``base_mus`` is left untouched, and the two channels sum back
        to it exactly.

        Parameters
        ----------
        prob_g_tau_tau_independent : bool or None, default None
            Which ``p_gτ`` variant to use. ``None`` (default) reuses
            whatever :meth:`compute_base_mus` last used, so the
            channels always match the merged baseline; pass an
            explicit value only if you deliberately want them to
            differ. Note that a τ-**independent** merged baseline
            propagates here and flattens the split: the resulting
            syn/non-syn ratio is then the same for every sample
            regardless of its spectrum. Prefer building the merged
            baseline τ-dependently when the channels are the point.

        Returns
        -------
        (pd.DataFrame, pd.DataFrame) or (dict, dict)
            ``(base_mus_syn, base_mus_nonsyn)``, in the same
            signature-independent or signature-separated shape as
            ``base_mus``.

        Raises
        ------
        ValueError
            If ``mu_taus``, the merged ``base_mus`` (when
            *prob_g_tau_tau_independent* is left at None), or the
            dataset's split opportunity tables are missing.
        """
        from .estimate_mus import compute_mu_g_channel_per_tumor

        if self._mu_taus is None:
            raise ValueError(
                "Mutation burdens (mu_taus) not computed. "
                "Call compute_mu_taus() first."
            )

        if not self.dataset.has_consequence_contexts_by_gene():
            raise ValueError(
                "Consequence-split opportunity counts not available "
                "in dataset. Call "
                "dataset.generate_consequence_contexts_by_gene() or "
                "load_dataset() first."
            )

        if prob_g_tau_tau_independent is None:
            if self._prob_g_tau_tau_independent is None:
                raise ValueError(
                    "prob_g_tau_tau_independent is None and no "
                    "merged base_mus has been computed to inherit it "
                    "from. Call compute_base_mus() first, or pass the "
                    "value explicitly."
                )
            prob_g_tau_tau_independent = (
                self._prob_g_tau_tau_independent
            )

        contexts = self.dataset.contexts_by_gene
        channels = {}
        for name, channel_contexts in (
            ("syn", self.dataset.contexts_by_gene_syn),
            ("nonsyn", self.dataset.contexts_by_gene_nonsyn),
        ):
            channels[name] = compute_mu_g_channel_per_tumor(
                mu_taus=self._mu_taus,
                channel_contexts_by_gene=channel_contexts,
                contexts_by_gene=contexts,
                prob_g_tau_tau_independent=prob_g_tau_tau_independent,
                type_opportunity=getattr(
                    self.dataset, "type_opportunity", None
                ),
            )

        self._base_mus_syn = channels["syn"]
        self._base_mus_nonsyn = channels["nonsyn"]
        self._baseline_germline_mask_af = getattr(
            self.dataset, "germline_mask_af", None
        )
        self._baseline_site_weights = (
            getattr(self.dataset, "channel_universe", None) or {}
        ).get("site_weights")
        self._baseline_calls_masked = bool(
            getattr(self.dataset, "calls_masked", False)
        )

        return self._base_mus_syn, self._base_mus_nonsyn

    def compute_channel_mu_gs(self, channel):
        """Covariate-scaled per-gene rates for one consequence channel.

        The channel counterpart of :meth:`compute_mu_gs`: applies the
        same (shared) ``cov_effects`` to that channel's baseline
        rates. Nothing is stored -- the result is returned, since
        these are cheap to recompute and only evaluation code needs
        them.

        After a ``separate_c="intercept"`` fit, the non-synonymous
        channel additionally carries that fit's own intercept
        (``exp(delta)``), which lives outside ``cov_effects``.

        Every gene of the channel's baseline gets a rate: one without
        a complete covariate row falls back to its baseline
        (:attr:`covariate_fallback_genes`), and still takes
        ``exp(delta)`` on the non-synonymous channel.

        Parameters
        ----------
        channel : str
            Which channel's rates to scale: ``"syn"``, ``"nonsyn"``,
            or a part of the non-synonymous channel (``"mis"``,
            ``"plof"``, ``"non"``, ``"spl"``; :data:`GAMMA_CHANNELS`),
            which takes ``exp(delta)`` like the whole.

        Returns
        -------
        pd.DataFrame
            Genes × samples rates for that channel.
        """
        from .estimate_mus import compute_mus_per_gene_per_sample

        base = self._channel_baseline(channel)

        if base is None:
            raise ValueError(
                f"Baseline rates for the {channel!r} channel not "
                "computed. Call compute_channel_base_mus() first."
            )

        rates = compute_mus_per_gene_per_sample(
            db=self.dataset.mutation_db,
            base_mus=base,
            cov_effect=self.cov_effects,
            cov_matrix=self.cov_matrix,
            fallback_log_scale=self._fallback_eta(),
        )

        # A `separate_c="intercept"` fit puts the non-synonymous
        # channel's own intercept in `_rg_delta_intercept` rather than
        # in `cov_effects` (which stays shared and 1-D). Applying it
        # here is not optional: without it the channel rates silently
        # omit the very offset that was fitted, and the offset is
        # large -- 13-18% on real cohorts.
        if (
            channel not in _SILENT_GAMMA_CHANNELS
            and self._rg_delta_intercept is not None
        ):
            rates = rates * np.exp(self._rg_delta_intercept)

        return rates

    def _channel_baseline(self, channel):
        """Baseline rates ``mu-bar`` of one channel (genes x tumors).

        ``syn`` and ``nonsyn`` are :meth:`compute_channel_base_mus`'s;
        a part of the non-synonymous channel is computed the same way
        from its own opportunity table (``contexts_by_gene_mis``,
        ``_non``, ``_spl``; ``plof`` sums the last two), on first use,
        and kept for the session. The parts sum to ``nonsyn``.
        """
        if channel not in GAMMA_CHANNELS:
            raise ValueError(
                f"Unknown channel {channel!r}; expected one of "
                f"{sorted(GAMMA_CHANNELS)}."
            )
        if channel == "syn":
            return self._base_mus_syn
        if channel == "nonsyn":
            return self._base_mus_nonsyn
        cache = self.__dict__.setdefault("_base_mus_parts", {})
        if channel in cache:
            return cache[channel]
        from .estimate_mus import compute_mu_g_channel_per_tumor

        if self._mu_taus is None or self._base_mus_nonsyn is None:
            raise ValueError(
                "Channel baselines need compute_channel_base_mus() first."
            )
        tables = {
            "mis": self.dataset.contexts_by_gene_mis,
            "non": self.dataset.contexts_by_gene_non,
            "spl": self.dataset.contexts_by_gene_spl,
            "esyn": getattr(
                self.dataset, "contexts_by_gene_esyn", None
            ),
        }
        parts = []
        for part in GAMMA_CHANNELS[channel]:
            if tables[part] is None:
                raise ValueError(
                    f"The dataset has no opportunity table for {part!r}."
                )
            if part not in cache:
                cache[part] = self._by_assay(
                    lambda part=part: compute_mu_g_channel_per_tumor(
                        mu_taus=self._mu_taus,
                        channel_contexts_by_gene=getattr(
                            self.dataset, f"contexts_by_gene_{part}"
                        ),
                        contexts_by_gene=self.dataset.contexts_by_gene,
                        prob_g_tau_tau_independent=(
                            self._prob_g_tau_tau_independent
                        ),
                        type_opportunity=getattr(
                            self.dataset, "type_opportunity", None
                        ),
                    )
                )
            parts.append(cache[part])
        total = parts[0]
        for extra in parts[1:]:
            total = total.add(extra, fill_value=0.0)
        cache[channel] = total
        return total

    @record_call
    def compute_mu_gs(self, assign_base_mus_to_rest=True, **kwargs):
        """Compute per-gene, per-sample mutation rates.

        This method computes the expected mutation rate for each gene
        in each sample by scaling the baseline mutation rates
        (base_mus) with covariate effects. It wraps
        :func:`estimate_mus.compute_mus_per_gene_per_sample`.

        The result is stored in `self.mu_gs`.

        If covariate effects have been estimated (cov_effects is not
        None), the baseline rates are scaled by exp(X @ beta) where
        X is the covariate matrix and beta are the covariate effects.
        Otherwise, returns the baseline mutation rates.

        Parameters
        ----------
        assign_base_mus_to_rest : bool, default True
            If True, any gene that did not receive a
            covariate-adjusted rate falls back to its baseline (see
            :attr:`covariate_fallback_genes`), so that ``mu_gs``
            always includes every gene present in ``base_mus``.
        **kwargs : dict
            Additional keyword arguments passed to
            :func:`estimate_mus.compute_mus_per_gene_per_sample`:
            - restrict_to_passenger : bool, default False
                If True, restrict to passenger genes only
            - separate_mus_per_model : bool, default False
                If True and cov_effect is a dict of multiple models,
                return separate results per model

        Returns
        -------
        pd.DataFrame
            DataFrame with genes as index, samples as columns,
            and mutation rates as values. Shape: (n_genes, n_samples).

            Note: Even when base_mus is signature-separated (dict),
            the result is a combined DataFrame with total mutation
            rates per gene per sample.

        Raises
        ------
        ValueError
            If base_mus have not been computed. Call
            compute_base_mus() first.
        ValueError
            If model has a covariate matrix but covariate effects
            have not been estimated yet. Call estimate_cov_effects()
            first.
        ValueError
            If covariate effects are used but cov_matrix is None.

        Notes
        -----
        **With covariate effects:**

        When cov_effects is not None, the mutation rates incorporate
        the impact of covariates:
            μ_g^(j) = base_μ_g^(j) × exp(X_g @ β)

        where:
        - base_μ_g^(j) is the baseline mutation rate from base_mus
        - X_g is the covariate vector for gene g (from cov_matrix)
        - β are the covariate effects (from cov_effects)

        **Without covariate effects:**

        When cov_effects is None, returns the baseline mutation rates
        from base_mus, optionally filtered to passenger genes if
        restrict_to_passenger=True.

        **Workflow:**

        For baseline models (no covariates):
            1. model.compute_mu_taus()
            2. model.compute_base_mus()
            3. model.compute_mu_gs()

        For models with covariates (REQUIRED):
            1. model.compute_mu_taus()
            2. model.compute_base_mus()
            3. model.estimate_cov_effects()  # MUST call this first
            4. model.compute_mu_gs()  # Or automatic via estimate_cov_effects()

        The mutation database and base_mus must be loaded before
        calling this method. For models with covariates,
        estimate_cov_effects() MUST be called before this method.

        Examples
        --------
        >>> # Compute mutation rates without covariate effects
        >>> model = Model(dataset, None)
        >>> model.compute_mu_taus()
        >>> model.compute_base_mus()
        >>> model.compute_mu_gs()
        >>> print(model.mu_gs.shape)  # (n_genes, n_samples)
        >>>
        >>> # Compute mutation rates with covariate effects
        >>> model = Model(dataset)
        >>> model.assign_cov_matrix(cov_matrix)
        >>> model.compute_mu_taus()
        >>> model.compute_base_mus()
        >>> model.estimate_cov_effects()  # Calls compute_mu_gs() automatically
        >>> print(model.mu_gs.shape)  # Already computed
        >>>
        >>> # Or call compute_mu_gs() explicitly after estimate_cov_effects()
        >>> model.compute_mu_gs()  # Can be called after estimate_cov_effects()
        >>> print(model.mu_gs.shape)
        >>>
        >>> # Restrict to passenger genes only
        >>> model.compute_mu_gs(restrict_to_passenger=True)
        >>> mus_passenger = model.mu_gs
        >>>
        >>> # Copy mutation rates to another model
        >>> new_model.mu_gs = model.mu_gs

        See Also
        --------
        estimate_mus.compute_mus_per_gene_per_sample : Core computation
        compute_base_mus : Compute baseline mutation rates first
        """
        from .estimate_mus import compute_mus_per_gene_per_sample

        # Ensure mutation_db is loaded
        if self.dataset._mutation_db is None:
            raise ValueError(
                "Mutation database not loaded in dataset. "
                "Call dataset.generate_mutation_db() or "
                "dataset.load_dataset() first."
            )

        # Ensure base_mus have been computed
        if self._base_mus is None:
            raise ValueError(
                "Baseline mutation rates (base_mus) not computed. "
                "Call compute_base_mus() first."
            )

        # If model has covariates but effects not estimated yet
        if self.cov_matrix is not None and self.cov_effects is None:
            raise ValueError(
                "Model has a covariate matrix but covariate effects "
                "have not been estimated yet. "
                "Call estimate_cov_effects() first to estimate how "
                "covariates affect mutation rates."
            )

        # If using covariate effects, ensure cov_matrix is provided
        if self.cov_effects is not None and self.cov_matrix is None:
            raise ValueError(
                "cov_matrix must be provided when using covariate "
                "effects. This should not happen if the Model was "
                "created properly."
            )

        # Compute per-gene, per-sample mutation rates
        fallback = (
            self._fallback_eta()
            if assign_base_mus_to_rest
            and self.cov_effects is not None
            and not kwargs.get("separate_mus_per_model", False)
            else None
        )
        result = compute_mus_per_gene_per_sample(
            db=self.dataset.mutation_db,
            base_mus=self.base_mus,
            cov_effect=self.cov_effects,
            cov_matrix=self.cov_matrix,
            fallback_log_scale=fallback,
            **kwargs,
        )

        # Set _mu_gs
        if assign_base_mus_to_rest:
            base = self.base_mus
            if isinstance(base, dict):
                base = sum(base.values())
            missing_genes = base.index.difference(result.index)
            if missing_genes.any():
                result = pd.concat([result, base.loc[missing_genes]])
        self._mu_gs = result

        return self._mu_gs

    @record_call
    def estimate_cov_effects(
        self,
        sample="MAP",
        chains=4,
        burn=1000,
        tol=0.05,
        excluded_samples=None,
        train_genes=None,
    ):
        """Estimate covariate effect coefficients via MAP or MCMC.

        This method estimates the effect of covariates on mutation
        rates by fitting a Bernoulli model with per-gene linear
        predictors. The coefficients quantify how each covariate
        scales the baseline mutation rates.

        The estimation can use either MAP (Maximum A Posteriori)
        optimization for a point estimate, or MCMC sampling for the
        full posterior distribution.

        The result is stored in `self.cov_effects` (point estimate),
        and for MCMC the full posterior is stored in
        `self.cov_effects_posteriors`. Mutation rates (`self.mu_gs`)
        are automatically recomputed with the estimated covariate
        effects applied.

        Parameters
        ----------
        sample : {"MAP", "full"} | int, default "MAP"
            Sampling mode:
            - "MAP" (case-insensitive): Run MAP only (draws=1).
              Fast optimization for point estimate.
            - "full": MCMC with 4000 draws total (split across
              chains). Returns full posterior distribution.
            - int N: MCMC with 4000 draws, but randomly subsample N
              passenger genes to keep runtime manageable. Useful for
              quick posterior estimates with many genes.
        chains : int, default 4
            Number of MCMC chains to run in parallel. Only used when
            sample is "full" or an integer.
        burn : int, default 1000
            Number of tuning (warm-up) steps per chain. Only used
            when sample is "full" or an integer.
        tol : float, default 0.05
            Tolerance (in absolute coefficient space) used to warn
            when estimates or HDI bounds fall too close to the
            configured parameter bounds. Increase this if you want
            a looser check.
        excluded_samples : collection of str or None, default None
            Tumor sample barcodes to drop entirely before fitting
            (e.g. samples flagged by
            :func:`sample_qc.combine_sample_flags`). Applied to both
            `base_mus` and `genes_present` before the model sees them.
            Inverse-variance downweighting instead of dropping is not
            implemented -- PyMC's `Bernoulli` likelihood here has no
            native per-observation weight argument; see the L_low
            low-burden-correction plan for why this was deferred.
        train_genes : collection of str or pd.Index or None, default None
            Ensembl gene IDs to restrict fitting to, intersected with
            the usual passenger-genes-with-complete-covariates set.
            Use together with ``genes`` on
            :meth:`estimate_passenger_genes_r2` to score on a
            disjoint held-out gene set for gene-level cross-
            validation (see :func:`cross_validation.
            gene_cv_passenger_r2`). Does not affect which genes
            :meth:`compute_mu_gs`/:meth:`compute_mu_ms` compute rates
            for -- only which genes contribute to the coefficient
            fit -- nor the gene set used by this method's own
            automatic `estimate_passenger_genes_r2()` call (Step 5),
            which remains unrestricted unless you call
            `estimate_passenger_genes_r2(genes=...)` again yourself
            afterward.

        Returns
        -------
        np.ndarray | arviz.InferenceData
            **MAP mode (sample="MAP")**:
                Returns np.ndarray with covariate effect coefficients:
                - (n_covariates + 1,) for signature-independent
                - (n_signatures, n_covariates + 1) for
                  signature-separated

            **MCMC mode (sample="full" or int)**:
                Returns arviz.InferenceData with posterior samples.
                Variable `c` has shape:
                - (chain, draw, n_covariates + 1) for
                  signature-independent
                - (chain, draw, n_signatures, n_covariates + 1) for
                  signature-separated

            The first coefficient (index 0 or [:, :, :, 0]) is the
            intercept, and remaining coefficients correspond to
            covariates in the order they appear in cov_matrix.columns.

        Raises
        ------
        ValueError
            If base_mus have not been computed. Call
            compute_base_mus() first.
        ValueError
            If genes_present has not been computed in the dataset.
            Call dataset.compute_gene_presence() first.
        ValueError
            If cov_matrix is None. This model needs covariates to
            estimate their effects.

        Notes
        -----
        **Model:**

        For each gene g, the baseline mutation rate is scaled by:
            μ_g^(j) = base_μ_g^(j) × exp(η_g)

        where η_g is the linear predictor:
            η_g = c_0 + c_1 × cov_1(g) + ... + c_K × cov_K(g)

        The coefficients c = [c_0, c_1, ..., c_K] are estimated by
        maximizing the likelihood (MAP) or sampling the posterior
        (MCMC) of observed gene presence data under a Bernoulli model:
            P(gene g present in tumor j) = 1 - exp(-μ_g^(j))

        **Interpretation:**

        - c_0 (intercept): Overall scaling of mutation rates
        - c_k > 0: Covariate k increases mutation rates
        - c_k < 0: Covariate k decreases mutation rates
        - c_k = 0: Covariate k has no effect

        **Gene filtering:**

        The estimation uses only passenger genes (not in Cancer Gene
        Census) with complete covariate data:
        1. Passenger genes are identified using Cancer Gene Census
        2. Genes with any NaN values in covariates are excluded
        3. Only genes with complete data are used for estimation

        When `sample` is an integer N, a random subset of N genes
        is drawn from the filtered passenger genes (using
        `constants.random_seed` for reproducibility).

        This filtering ensures unbiased coefficient estimates by:
        - Using neutral selection genes (passengers) to avoid
          confounding from positive/negative selection
        - Excluding genes with missing covariates that would bias
          the likelihood

        The number of genes used is stored in
        `self.n_in_cov_effects_estimation` and can be accessed
        after calling this method.

        **Posterior mean vs MAP:**

        For MCMC modes ("full" or int), this method uses the
        posterior mean (average across MCMC samples) to set
        `self.cov_effects`, rather than the MAP estimate. The
        posterior mean is generally preferred as a point estimate
        from MCMC output, as it:
        - Accounts for posterior uncertainty
        - Is less sensitive to optimization convergence issues
        - Provides a Bayes estimate under squared error loss

        **Complete Process:**

        This method performs the following steps in order:

        1. **Configuration and Validation:**
           - Extract bounds configuration from `cov_effects_kwargs`
           - Validate prerequisites: `base_mus`, `genes_present`,
             `cov_matrix` must be available
           - Determine sampling mode (MAP vs MCMC) based on `sample`
             parameter

        2. **Gene Filtering:**
           - Identify passenger genes using Cancer Gene Census
           - Filter to genes with complete covariate data (no NaN)
           - Optionally subsample N genes if `sample` is an integer
           - Store final gene count in
             `self._n_in_cov_effects_estimation`

        3. **Data Preparation:**
           - Detect signature-dependent mode (if `base_mus` is dict)
           - Filter and transpose `base_mus` to selected passenger
             genes
           - Filter `genes_present` matrix to selected genes
           - Filter `cov_matrix` to selected genes
           - Convert to numpy arrays for estimation

        4. **Estimation:**
           - **MAP mode (sample="MAP"):**
             - Run MAP optimization with draws=1
             - Store point estimate in `self.cov_effects`
             - Check if estimates are near bounds, warn if needed
           - **MCMC mode (sample="full" or int):**
             - Run MCMC sampling with 4000 draws across chains
             - Store full posterior in `self.cov_effects_posteriors`
             - Extract posterior mean and store in `self.cov_effects`
             - Print posterior summary table
             - Check if HDI bounds are near parameter bounds, warn
               if needed

        5. **Automatic Recomputation:**
           - Call `compute_mu_gs()` to recompute gene-level mutation
             rates with the estimated effects applied
           - Call `compute_mu_ms()` to recompute variant-level
             mutation rates with the estimated effects applied
           - Call `estimate_passenger_genes_r2()` to evaluate model
             performance on passenger genes

        6. **Return:**
           - Return `cov_effects_posteriors` (InferenceData) for MCMC
           - Return `cov_effects` (ndarray) for MAP

        After this method completes, the following attributes are
        populated and ready to use:
        - `self.cov_effects` - coefficient estimates
        - `self.cov_effects_posteriors` - full posterior (MCMC only)
        - `self._n_in_cov_effects_estimation` - number of genes used
        - `self._mu_gs` - gene-level rates with covariate effects
        - `self.mu_ms` - variant-level rates with covariate effects
        - `self._passenger_genes_r2` - model performance metric

        You do not need to manually call `compute_mu_gs()`,
        `compute_mu_ms()`, or `estimate_passenger_genes_r2()` after
        this method.

        **Configuration:**

        Additional parameters for the estimation can be passed via
        `cov_effects_kwargs` when creating the Model:
            - lower_bounds_c : float or array, default -1
            - upper_bounds_c : float or array, default 2
            - save_path : str or Path, optional absolute path prefix
              (without extension) where estimation results should be
              saved

        **Typical workflow:**

        1. Compute baseline mutation rates:
            >>> model.compute_mu_taus()
            >>> model.compute_base_mus()

        2. Estimate covariate effects (mu_gs, mu_ms, and R² computed
           automatically):
            >>> # MAP estimation (fast)
            >>> model.estimate_cov_effects(sample="MAP")
            >>> print(f"Used {model.n_in_cov_effects_estimation} "
            ...       f"genes")
            >>> print(f"Passenger genes R²: "
            ...       f"{model.passenger_genes_r2:.4f}")
            >>> print(f"Intercept: {model.cov_effects[0]:.4f}")
            >>>
            >>> # Full posterior (slower)
            >>> posterior = model.estimate_cov_effects(sample="full")
            >>> import arviz as az
            >>> az.summary(posterior, var_names=['c'])

        Examples
        --------
        >>> # MAP estimation (default)
        >>> model = Model(dataset)
        >>> model.assign_cov_matrix(cov_matrix_full[['mrt']])
        >>> model.compute_mu_taus()
        >>> model.compute_base_mus()
        >>> model.estimate_cov_effects()  # sample="MAP" by default
        >>> print(f"Used {model.n_in_cov_effects_estimation} genes")
        >>> print(f"MRT effect: {model.cov_effects[1]:.4f}")
        >>>
        >>> # Full posterior estimation
        >>> posterior = model.estimate_cov_effects(sample="full")
        >>> import arviz as az
        >>> az.plot_posterior(posterior, var_names=['c'])
        >>> # Posterior mean stored in cov_effects
        >>> print(f"Intercept (mean): {model.cov_effects[0]:.4f}")
        >>>
        >>> # Subsampled MCMC (faster, for exploration)
        >>> posterior = model.estimate_cov_effects(
        ...     sample=1000, chains=4, burn=500)
        >>> print(f"Used {model.n_in_cov_effects_estimation} genes "
        ...       f"(subsampled from all passenger genes)")

        See Also
        --------
        estimate_covariates_effect.estimate_covariates_effect : Core
            computation
        compute_base_mus : Must be called first
        compute_mu_gs : Called automatically to compute gene-level
            rates
        compute_mu_ms : Called automatically to compute variant-level
            rates
        estimate_passenger_genes_r2 : Called automatically to
            evaluate model performance
        n_in_cov_effects_estimation : Property showing gene count
            used
        """
        from .constants import random_seed
        from .estimate_covariates_effect import (
            estimate_covariates_effect,
        )
        from .estimate_presence import filter_passenger_genes_ensembl

        # Step 1: Configuration - Extract bounds from kwargs
        cov_effects_kwargs = dict(self.cov_effects_kwargs)
        signature = inspect.signature(estimate_covariates_effect)
        default_lower_bound = signature.parameters[
            "lower_bounds_c"
        ].default
        if default_lower_bound is inspect._empty:
            default_lower_bound = None
        default_upper_bound = signature.parameters[
            "upper_bounds_c"
        ].default
        if default_upper_bound is inspect._empty:
            default_upper_bound = None
        lower_bounds_value = cov_effects_kwargs.get(
            "lower_bounds_c", default_lower_bound
        )
        upper_bounds_value = cov_effects_kwargs.get(
            "upper_bounds_c", default_upper_bound
        )

        # Step 1: Validation - Ensure prerequisites are available
        if self._base_mus is None:
            raise ValueError(
                "Baseline mutation rates (base_mus) not computed. "
                "Call compute_base_mus() first."
            )

        if self.dataset._genes_present is None:
            raise ValueError(
                "Gene presence matrix not computed in dataset. "
                "Call dataset.compute_gene_presence() first."
            )

        if self.cov_matrix is None:
            raise ValueError(
                "Covariate matrix is None. Cannot estimate covariate "
                "effects without covariates. Create model with "
                "cov_matrix or use assign_cov_matrix()."
            )

        # Step 1: Determine draws and sampling mode
        if isinstance(sample, int) or (
            isinstance(sample, str) and sample.lower() == "full"
        ):
            draws = 4000
            is_mcmc = True
        elif isinstance(sample, str) and sample.lower() == "map":
            draws = 1
            is_mcmc = False
        else:
            raise ValueError(
                f"sample must be 'MAP', 'full', or an integer, "
                f"got {sample}"
            )

        # Step 2: Gene Filtering - Identify passenger genes
        passenger_gene_ids = filter_passenger_genes_ensembl(
            self.cov_matrix.index
        )

        # Step 2: Filter to genes with complete covariate data (no NaN)
        passenger_cov = self.cov_matrix.loc[passenger_gene_ids]
        complete_mask = ~passenger_cov.isna().any(axis=1)
        passenger_genes_complete = passenger_gene_ids[complete_mask]

        # Step 2: Optionally restrict to a caller-supplied gene set
        # (gene-level cross-validation train fold; see train_genes
        # above). passenger_genes_complete is a numpy.ndarray here
        # (boolean-masked from filter_passenger_genes_ensembl's
        # ndarray output), not a pd.Index, so wrap before intersecting.
        if train_genes is not None:
            passenger_genes_complete = pd.Index(
                passenger_genes_complete
            ).intersection(pd.Index(train_genes))

        # Step 2: Optionally subsample genes if integer provided
        if draws > 1 and isinstance(sample, int):
            logger.info(
                f"Subsampling {sample} genes from "
                f"{len(passenger_genes_complete)} passenger genes "
                f"with complete covariates"
            )
            passenger_genes_complete = pd.Index(
                passenger_genes_complete.to_series().sample(
                    sample, random_state=random_seed
                )
            )

        # Step 2: Store gene count for later access
        self._n_in_cov_effects_estimation = len(
            passenger_genes_complete
        )

        # Step 3: Data Preparation - Detect signature-dependent mode
        is_signature_dependent = isinstance(self._base_mus, dict)

        # Step 3: Log estimation details
        if is_mcmc:
            logger.info(
                f"Estimating covariate effects posteriors for "
                f"{self._n_in_cov_effects_estimation} passenger genes "
                f"with {self.cov_matrix.shape[1]} covariate(s)"
            )
            logger.info(
                f"MCMC parameters: {draws} draws, {chains} chains, "
                f"{burn} tuning steps"
            )
        else:
            logger.info(
                f"Estimating covariate effects for "
                f"{self._n_in_cov_effects_estimation} passenger genes "
                f"with {self.cov_matrix.shape[1]} covariate(s)"
            )

        if is_signature_dependent:
            n_sigs = len(self._base_mus)
            logger.info(
                f"Using signature-dependent mode "
                f"({n_sigs} signatures)"
            )
        else:
            logger.info("Using signature-independent mode")

        # Step 3: drop excluded samples (tumor axis) before anything
        # gets transposed to a bare numpy array -- past this point
        # there's no longer a labeled axis to filter by barcode.
        genes_present_source = self.dataset.genes_present
        if excluded_samples is not None:
            kept_samples = genes_present_source.columns.difference(
                excluded_samples
            )
            genes_present_source = genes_present_source[kept_samples]
            if isinstance(self._base_mus, dict):
                base_mus_source = {
                    sig: df[kept_samples]
                    for sig, df in self._base_mus.items()
                }
            else:
                base_mus_source = self._base_mus[kept_samples]
        else:
            base_mus_source = self._base_mus

        # Step 3: Filter and transpose base_mus
        if isinstance(base_mus_source, dict):
            # Signature-separated: filter and transpose each DataFrame
            mus_transposed = {
                sig: df.loc[passenger_genes_complete].T.values
                for sig, df in base_mus_source.items()
            }
        else:
            # Signature-independent: filter and transpose DataFrame
            mus_transposed = base_mus_source.loc[
                passenger_genes_complete
            ].T.values

        # Step 3: Filter genes_present matrix. genes_present's
        # crosstab only contains genes observed as mutated in this
        # cohort, so under gene_universe="wes_target",
        # passenger_genes_complete (drawn from cov_matrix's index,
        # which can include genes never mutated here but with real
        # covariate data) may include IDs absent from genes_present --
        # by construction, never-mutated, so 0 in every sample.
        presence_matrix = genes_present_source.reindex(
            passenger_genes_complete, fill_value=0
        ).T.values

        # Step 3: Filter cov_matrix and convert to array
        cov_matrix_array = self.cov_matrix.loc[
            passenger_genes_complete
        ].values

        # Step 4: Estimation - Run MAP or MCMC
        if is_mcmc:
            logger.info("Running MCMC sampling...")
            result = estimate_covariates_effect(
                mus=mus_transposed,
                presence_matrix=presence_matrix,
                cov_matrix=cov_matrix_array,
                draws=draws,
                chains=chains,
                burn=burn,
                **cov_effects_kwargs,
            )

            # Store full posterior
            self.cov_effects_posteriors = result
            logger.info("MCMC sampling completed")

            # Extract posterior mean for use in subsequent
            # calculations
            import arviz as az

            posterior_mean = (
                az.extract(result, var_names=["c"])
                .mean(dim="sample")
                .values
            )
            self.cov_effects = posterior_mean
            logger.info(
                "Extracted posterior mean for subsequent "
                "calculations"
            )

            lower_bounds_arr, upper_bounds_arr = (
                self._resolve_covariate_bounds(
                    self.cov_effects.shape,
                    lower_bounds_value,
                    upper_bounds_value,
                )
            )

            summary = az.summary(result, var_names=["c"])
            logger.info("Posterior summary:\n%s", summary.to_string())

            if {"hdi_3%", "hdi_97%"} <= set(summary.columns):
                hdi_lower = summary["hdi_3%"].to_numpy()
                hdi_upper = summary["hdi_97%"].to_numpy()
                self._warn_if_near_bounds(
                    lower_candidate=hdi_lower,
                    upper_candidate=hdi_upper,
                    lower_bounds=lower_bounds_arr,
                    upper_bounds=upper_bounds_arr,
                    tol=tol,
                    mode_desc="Posterior HDI",
                )
            else:
                logger.warning(
                    "Posterior summary missing HDI columns; "
                    "skipping bounds proximity check for posterior."
                )
        else:
            logger.info("Running MAP estimation...")
            result = estimate_covariates_effect(
                mus=mus_transposed,
                presence_matrix=presence_matrix,
                cov_matrix=cov_matrix_array,
                draws=1,
                **cov_effects_kwargs,
            )

            # Extract MAP estimate from result dict
            self.cov_effects = result["c"]
            logger.info("MAP estimation completed")

            lower_bounds_arr, upper_bounds_arr = (
                self._resolve_covariate_bounds(
                    self.cov_effects.shape,
                    lower_bounds_value,
                    upper_bounds_value,
                )
            )
            self._warn_if_near_bounds(
                lower_candidate=self.cov_effects,
                upper_candidate=self.cov_effects,
                lower_bounds=lower_bounds_arr,
                upper_bounds=upper_bounds_arr,
                tol=tol,
                mode_desc="MAP estimates",
            )

        # Step 5: Automatic Recomputation - gene-level rates
        self.compute_mu_gs()

        # Step 5: Automatic Recomputation - variant-level rates
        self.compute_mu_ms()

        # Step 5: Automatic Recomputation - model performance
        self.estimate_passenger_genes_r2()

        # Step 6: Return results
        if is_mcmc:
            return self.cov_effects_posteriors
        else:
            return self.cov_effects

    @record_call
    def estimate_channel_cov_effects(
        self,
        sample="MAP",
        chains=4,
        burn=1000,
        tol=0.05,
        excluded_samples=None,
        include_drivers=True,
        likelihood="bernoulli",
    ):
        """Fit one shared ``c`` against both consequence channels.

        The channel-split sibling of :meth:`estimate_cov_effects`.
        Where that method fits a single Bernoulli likelihood over
        "gene mutated at all", restricted to passenger genes, this one
        fits **two** Bernoulli likelihoods sharing a single
        coefficient vector:

        * **silent channel** over gene set ``G`` -- all genes with
          complete covariates, *drivers included*, since a synonymous
          mutation is selection-free in any gene;
        * **non-silent channel** over gene set ``P`` -- passenger
          genes only, exactly as today's fit.

        Splitting the two also splits the baseline rate: each channel
        is scored against its own ``μ̄_g^(syn/nonsyn,j)`` from
        :meth:`compute_channel_base_mus`, not against the merged
        ``base_mus``.

        This is **not** a re-parameterisation of the merged fit.
        ``1[silent or non-silent]`` is an OR of two events, and
        observing the pair jointly is strictly more informative than
        the OR alone, so results differ even with
        ``include_drivers=False``. Expect the drivers-off number to
        land *close* to the merged baseline; a large gap there is a
        signal to debug the split, not a result.

        Parameters
        ----------
        sample : {"MAP", "full"} | int, default "MAP"
            As in :meth:`estimate_cov_effects`.
        chains, burn, tol, excluded_samples
            As in :meth:`estimate_cov_effects`.
        include_drivers : bool, default True
            If True, the silent channel runs over every gene with
            complete covariates (``G``). If False, it is restricted to
            the same passenger set as the non-silent channel (``P``),
            isolating the value of the finer-grained observation from
            the value of the driver genes it lets in.
        likelihood : {"bernoulli", "poisson"}, default "bernoulli"
            Observation model. ``"bernoulli"`` fits each channel's
            0/1 presence matrix; ``"poisson"`` fits its mutation
            *counts* (``genes_counts_silent`` /
            ``genes_counts_non_silent`` -- call
            :meth:`MutationDataset.compute_gene_counts_channels`
            first). Counts are the generative quantity; presence
            censors them, and worst exactly where the mutation mass
            is. Score a Poisson fit with
            ``estimate_passenger_genes_r2(target="non_silent_counts")``
            rather than the presence targets.

        Returns
        -------
        np.ndarray | arviz.InferenceData
            As in :meth:`estimate_cov_effects`; ``c`` is a single
            shared vector, not one per channel.

        Raises
        ------
        NotImplementedError
            If ``base_mus`` is signature-separated. The two-channel
            likelihood has no multi-signature mode yet.
        ValueError
            If the channel baselines, either observation matrix for
            the chosen ``likelihood``, or the covariate matrix are
            missing.

        Notes
        -----
        The gene sets are deliberately allowed to differ between
        channels, which is the whole point: a driver's non-silent
        counts are selection-contaminated by construction, but its
        silent counts are not, so it can inform the shared covariate
        effects through the silent channel only.

        As in :meth:`estimate_cov_effects`, ``mu_gs``, ``mu_ms`` and
        the passenger-gene R² are recomputed afterwards, so the merged
        ``mu_gs`` stays consistent with the newly fitted ``c`` (which
        is shared, so it scales both channels and hence their sum).
        """
        from .constants import random_seed
        from .estimate_covariates_effect import (
            estimate_channel_covariates_effect,
        )
        from .estimate_presence import filter_passenger_genes_ensembl

        cov_effects_kwargs = dict(self.cov_effects_kwargs)
        signature = inspect.signature(
            estimate_channel_covariates_effect
        )
        default_lower_bound = signature.parameters[
            "lower_bounds_c"
        ].default
        default_upper_bound = signature.parameters[
            "upper_bounds_c"
        ].default
        lower_bounds_value = cov_effects_kwargs.get(
            "lower_bounds_c", default_lower_bound
        )
        upper_bounds_value = cov_effects_kwargs.get(
            "upper_bounds_c", default_upper_bound
        )

        if not self.has_channel_base_mus():
            raise ValueError(
                "Channel baseline rates not computed. Call "
                "compute_channel_base_mus() first."
            )

        if isinstance(self._base_mus_syn, dict):
            raise NotImplementedError(
                "estimate_channel_cov_effects has no "
                "signature-separated mode; build the model without "
                "cov_effects_per_sigma/signature_selection."
            )

        if likelihood == "bernoulli":
            if self.dataset._genes_present_silent is None:
                raise ValueError(
                    "Silent gene presence matrix not computed in "
                    "dataset. Call "
                    "dataset.compute_gene_presence_silent() first."
                )
            if self.dataset._genes_present_non_silent is None:
                raise ValueError(
                    "Non-silent gene presence matrix not computed "
                    "in dataset. Call "
                    "dataset.compute_gene_presence_non_silent() "
                    "first."
                )
            observed_silent = self.dataset.genes_present_silent
            observed_non_silent = (
                self.dataset.genes_present_non_silent
            )
        elif likelihood == "poisson":
            if not self.dataset.has_channel_counts():
                raise ValueError(
                    "Channel count matrices not computed in "
                    "dataset. Call "
                    "dataset.compute_gene_counts_channels() first."
                )
            observed_silent = self.dataset.genes_counts_silent
            observed_non_silent = self.dataset.genes_counts_non_silent
        else:
            raise ValueError(
                f"Unknown likelihood {likelihood!r}; expected "
                "'bernoulli' or 'poisson'."
            )

        if self.cov_matrix is None:
            raise ValueError(
                "Covariate matrix is None. Cannot estimate covariate "
                "effects without covariates. Create model with "
                "cov_matrix or use assign_cov_matrix()."
            )

        if isinstance(sample, int) or (
            isinstance(sample, str) and sample.lower() == "full"
        ):
            draws = 4000
            is_mcmc = True
        elif isinstance(sample, str) and sample.lower() == "map":
            draws = 1
            is_mcmc = False
        else:
            raise ValueError(
                f"sample must be 'MAP', 'full', or an integer, "
                f"got {sample}"
            )

        # Gene sets: complete covariates for both, passenger-only for
        # the non-silent channel, everything (or the same passenger
        # set) for the silent one.
        complete_genes = self.cov_matrix.index[
            ~self.cov_matrix.isna().any(axis=1)
        ]
        passenger_genes = pd.Index(
            filter_passenger_genes_ensembl(complete_genes)
        )
        silent_genes = (
            complete_genes if include_drivers else passenger_genes
        )

        if draws > 1 and isinstance(sample, int):
            logger.info(
                f"Subsampling {sample} genes per channel from "
                f"{len(silent_genes)} silent / "
                f"{len(passenger_genes)} non-silent genes"
            )
            silent_genes = pd.Index(
                silent_genes.to_series().sample(
                    min(sample, len(silent_genes)),
                    random_state=random_seed,
                )
            )
            passenger_genes = pd.Index(
                passenger_genes.to_series().sample(
                    min(sample, len(passenger_genes)),
                    random_state=random_seed,
                )
            )

        # Reported as the non-silent channel's gene count -- the
        # directly comparable number to estimate_cov_effects's.
        self._n_in_cov_effects_estimation = len(passenger_genes)

        logger.info(
            f"Estimating shared covariate effects ({likelihood}) "
            f"across two channels: {len(silent_genes)} genes in the "
            f"silent channel (drivers "
            f"{'included' if include_drivers else 'excluded'}), "
            f"{len(passenger_genes)} in the non-silent channel, "
            f"{self.cov_matrix.shape[1]} covariate(s)"
        )

        channel_inputs = {}
        for name, genes, base_mus, presence_source in (
            (
                "silent",
                silent_genes,
                self._base_mus_syn,
                observed_silent,
            ),
            (
                "non_silent",
                passenger_genes,
                self._base_mus_nonsyn,
                observed_non_silent,
            ),
        ):
            mus = base_mus.loc[genes]
            if excluded_samples is not None:
                mus = mus[mus.columns.difference(excluded_samples)]
            # Align the observations onto the rate matrix's own
            # sample axis:
            # both come from the same dataset, but they are built by
            # different routes (mu_taus' index vs a crosstab), and
            # past the `.T.values` below there is no labelled axis
            # left to catch a mismatch. Genes or samples absent from
            # the crosstab were never observed mutated in this
            # channel, i.e. 0, not missing.
            presence = presence_source.reindex(
                index=genes, columns=mus.columns, fill_value=0
            )
            channel_inputs[name] = (
                mus.T.values,
                presence.T.values,
                self.cov_matrix.loc[genes].values,
            )

        result = estimate_channel_covariates_effect(
            mus_silent=channel_inputs["silent"][0],
            observed_silent=channel_inputs["silent"][1],
            cov_matrix_silent=channel_inputs["silent"][2],
            mus_non_silent=channel_inputs["non_silent"][0],
            observed_non_silent=channel_inputs["non_silent"][1],
            cov_matrix_non_silent=channel_inputs["non_silent"][2],
            likelihood=likelihood,
            draws=draws,
            chains=chains,
            burn=burn,
            **cov_effects_kwargs,
        )

        if is_mcmc:
            import arviz as az

            from .parallel import numpy_backed

            # NumPy, not NumPyro's JAX arrays: the same values, and
            # readable in a forked worker (parallel.map_ordered).
            self.cov_effects_posteriors = numpy_backed(result)
            self.cov_effects = (
                az.extract(result, var_names=["c"])
                .mean(dim="sample")
                .values
            )
            summary = az.summary(result, var_names=["c"])
            logger.info("Posterior summary:\n%s", summary.to_string())
            candidates = (
                (
                    summary["hdi_3%"].to_numpy(),
                    summary["hdi_97%"].to_numpy(),
                )
                if {"hdi_3%", "hdi_97%"} <= set(summary.columns)
                else None
            )
            mode_desc = "Posterior HDI"
        else:
            self.cov_effects = result["c"]
            candidates = (self.cov_effects, self.cov_effects)
            mode_desc = "MAP estimates"

        lower_bounds_arr, upper_bounds_arr = (
            self._resolve_covariate_bounds(
                self.cov_effects.shape,
                lower_bounds_value,
                upper_bounds_value,
            )
        )
        if candidates is None:
            logger.warning(
                "Posterior summary missing HDI columns; skipping "
                "bounds proximity check for posterior."
            )
        else:
            self._warn_if_near_bounds(
                lower_candidate=candidates[0],
                upper_candidate=candidates[1],
                lower_bounds=lower_bounds_arr,
                upper_bounds=upper_bounds_arr,
                tol=tol,
                mode_desc=mode_desc,
            )

        self.compute_mu_gs()
        # Variant-level rates are not needed by this stage's
        # channel-holdout evaluation, and a dataset can legitimately
        # have none (the split fit only needs gene-level presence),
        # so skip rather than fail -- loudly, since any previously
        # computed mu_ms is now stale with respect to the new `c`.
        if self.dataset.has_variants():
            self.compute_mu_ms()
        elif self.mu_ms is not None:
            logger.warning(
                "No variant database: mu_ms was NOT recomputed and is "
                "now stale with respect to the newly fitted "
                "coefficients."
            )
        self.estimate_passenger_genes_r2()

        if is_mcmc:
            return self.cov_effects_posteriors
        else:
            return self.cov_effects

    def _channel_gene_statistics(
        self,
        include_drivers=True,
        excluded_samples=None,
        train_genes=None,
        gene_pool="complete",
    ):
        """Per-gene sufficient statistics for the ``r_g`` likelihood.

        With ``r_g`` marginalized out (see :mod:`sigmutsel.estimate_rg`),
        each channel's Poisson terms depend on the data only through
        per-gene totals, so the genes × samples matrices collapse to
        four aligned vectors.

        Parameters
        ----------
        train_genes : collection of str or pd.Index or None, default None
            Ensembl gene IDs to restrict the **non-silent** (passenger)
            channel's contribution to, intersected with the usual
            passenger-gene set -- gene-level cross-validation's train
            fold (see :func:`cross_validation.gene_cv_passenger_r2`
            and :meth:`estimate_passenger_genes_r2`'s ``genes``
            for the matching held-out fold). Genes excluded this way
            still appear in ``silent_genes`` with a zero-filled
            non-silent count/baseline -- i.e. they still contribute
            their silent-channel data to the ``r_g``/``theta`` fit
            (same as a driver gene would under ``include_drivers``),
            only their non-silent signal is withheld from fitting.
            Does not affect ``include_drivers``'s own driver-gene
            inclusion in ``silent_genes``.
        gene_pool : {"complete", "fallback"}, default "complete"
            ``"complete"``: the genes with a complete covariate row,
            the only ones that can inform ``c`` and ``theta``.
            ``"fallback"``: the rest (:attr:`covariate_fallback_genes`),
            whose statistics give them an ``r_g`` and their block
            shifts without entering the fit of ``c``.

        Returns
        -------
        dict
            ``genes`` (the silent channel's gene set ``G``, the index
            everything else is aligned to), ``counts_silent``,
            ``counts_non_silent``, ``baseline_silent``,
            ``baseline_non_silent`` (all ``pd.Series`` over ``genes``,
            with zeros for genes outside the non-synonymous set), and
            ``in_non_silent`` (the passenger gene index).
        """
        from .estimate_mus import covariate_complete_genes
        from .estimate_presence import filter_passenger_genes_ensembl

        if gene_pool == "complete":
            pool = covariate_complete_genes(self.cov_matrix)
        elif gene_pool == "fallback":
            pool = self.covariate_fallback_genes
        else:
            raise ValueError(
                "gene_pool must be 'complete' or 'fallback', got "
                f"{gene_pool!r}"
            )
        passenger_genes = pd.Index(
            filter_passenger_genes_ensembl(pool)
        )
        if train_genes is not None:
            passenger_genes = passenger_genes.intersection(
                pd.Index(train_genes)
            )
        silent_genes = pool if include_drivers else passenger_genes

        def _sums(frame, genes):
            frame = frame.reindex(
                index=genes,
                columns=self._base_mus_syn.columns,
                fill_value=0,
            )
            if excluded_samples is not None:
                frame = frame[
                    frame.columns.difference(excluded_samples)
                ]
            return frame.sum(axis=1)

        def _baseline(frame, genes):
            frame = frame.loc[genes]
            if excluded_samples is not None:
                frame = frame[
                    frame.columns.difference(excluded_samples)
                ]
            return frame.sum(axis=1)

        zeros = pd.Series(0.0, index=silent_genes)
        counts_non_silent = zeros.add(
            _sums(
                self.dataset.genes_counts_non_silent, passenger_genes
            ),
            fill_value=0.0,
        ).loc[silent_genes]
        baseline_non_silent = zeros.add(
            _baseline(self._base_mus_nonsyn, passenger_genes),
            fill_value=0.0,
        ).loc[silent_genes]

        return {
            "genes": silent_genes,
            "counts_silent": _sums(
                self.dataset.genes_counts_silent, silent_genes
            ),
            "counts_non_silent": counts_non_silent,
            "baseline_silent": _baseline(
                self._base_mus_syn, silent_genes
            ),
            "baseline_non_silent": baseline_non_silent,
            "in_non_silent": passenger_genes,
        }

    @record_call
    def estimate_channel_rg_cov_effects(
        self,
        sample="MAP",
        chains=4,
        burn=1000,
        tol=0.05,
        excluded_samples=None,
        include_drivers=True,
        separate_c="intercept",
        train_genes=None,
        fit_rg=True,
        fit_intercept=True,
        use_silent_channel=True,
        variant_rates=True,
    ):
        """Fit the full unified model: shared ``c``, ``θ`` and ``r_g``.

        Stage 4 of the channel-split model. Adds a per-gene rate
        correction ``r_g ~ Gamma(θ, 1/θ)``, shared across both
        consequence channels, on top of the two-channel Poisson
        likelihood. ``r_g`` is integrated out analytically, so the fit
        is over ``c`` and ``θ`` only -- see
        :mod:`sigmutsel.estimate_rg` for the closed form and why it
        matters.

        Afterwards, ``self.rg_theta`` holds the fitted θ and the two
        ``r_g`` variants are available through
        :meth:`compute_r_g_production` and
        :meth:`compute_r_g_for_evaluation`. Neither is applied to
        ``mu_gs`` automatically: which one a number was computed with
        is exactly the thing that must never be ambiguous, so applying
        ``r_g`` is always an explicit act at the call site.

        Parameters
        ----------
        sample : {"MAP", "full"} | int, default "MAP"
            ``"MAP"`` for a point estimate, ``"full"`` for 4000
            posterior draws, or an integer for that many draws (at
            least ``chains``). **Unlike**
            :meth:`estimate_channel_cov_effects`, where an integer
            subsamples genes, an integer here is the number of draws
            -- this method has no gene-subsampling mode, and until
            2026-09-19 an integer was silently treated as ``"full"``.
        chains, burn, tol, excluded_samples, include_drivers
            As in :meth:`estimate_channel_cov_effects`. The same
            ``excluded_samples`` must be used here and in any later
            ``r_g`` or R² call, since the per-gene statistics are sums
            over whichever samples were kept.
        separate_c : bool | str, default "intercept"
            ``False`` (shared), ``"intercept"`` (shared slopes, own
            non-synonymous intercept) or ``True`` (own vector per
            channel); ``r_g`` and θ stay shared in all three. The
            intercept absorbs a calibration offset between channels,
            so testing ``True`` against ``False`` conflates that
            with the slopes -- go through ``"intercept"`` to
            separate them. It is the default because a shared
            intercept leaves the channels miscalibrated against each
            other by 13--18% in every cohort measured; see
            :mod:`sigmutsel.estimate_rg` for the numbers and for the
            caveat that correcting it is not a uniform win.
            The result lands in :attr:`channel_cov_effects` with shape
            ``(2, n_coeffs)`` -- row 0 synonymous, row 1
            non-synonymous -- and **not** in ``cov_effects``, because
            a single ``mu_gs`` is no longer defined by one ``c``. For
            the same reason the usual downstream recomputation
            (``mu_gs``/``mu_ms``/R²) is skipped in this mode; use
            :meth:`channel_rg_log_likelihood_at_fit` to compare the
            two models.
        train_genes : collection of str or pd.Index or None, default None
            Forwarded to :meth:`_channel_gene_statistics` -- restricts
            which passenger genes' non-silent-channel data informs the
            fit (gene-level cross-validation's train fold). Pair with
            :meth:`estimate_passenger_genes_r2`'s ``genes`` on the
            held-out complement; see :func:`cross_validation.
            gene_cv_passenger_r2`.
        fit_rg : bool, default True
            ``False`` drops ``r_g``/``θ`` and leaves the plain
            two-channel Poisson -- the same likelihood with the Gamma
            marginalisation removed, not a different one. ``rg_theta``
            and both ``r_g`` variants then raise, which is the point:
            an arm without ``r_g`` must not be scored with one (the
            nested model comparisons' arms without ``r_g``).
        fit_intercept : bool, default True
            ``False`` pins the shared intercept at 0 rather than
            fitting it, which is the only way to reach ladder arm 0
            (``μ = μ̄``, nothing fitted) -- a zero-column
            ``cov_matrix`` still leaves the prepended intercept free
            and so gives arm 1. ``cov_effects`` keeps its full
            ``1 + n_covariates`` length either way, with a 0 in the
            first slot, so ``compute_mu_gs`` and everything else
            downstream need no special case.
        use_silent_channel : bool, default True
            ``False`` fits the **non-synonymous channel alone**, over
            passenger genes only: the silent channel leaves the
            likelihood and the gene set shrinks from ``G`` to ``P``.
            With ``fit_rg=False`` this is a single-channel Poisson GLM
            with offset ``log μ̄^(nonsyn)_g`` -- ladder arms 1p/2ap,
            December's data under a Poisson rather than a Bernoulli.
            ``include_drivers`` has no effect in this mode (there is
            no silent channel for a driver to enter through) and
            ``separate_c`` must be ``False``. Because the data differ,
            the resulting log-likelihood is **not** comparable with a
            two-channel arm's; compare on a common held-out target.
        variant_rates : bool, default True
            Whether to recompute the per-variant rates (``mu_ms``)
            after the fit. A gene-level use of the fit -- each fold of
            a held-out-gene cross-validation, say -- never reads them,
            and they are most of the time of a MAP fit (93% of a
            fold's fit in a small cohort). With ``False`` they are not
            computed and ``mu_ms`` is cleared, so no rates from an
            earlier fit survive next to this fit's coefficients; call
            :meth:`compute_mu_ms` later if they are needed.

        Returns
        -------
        np.ndarray | arviz.InferenceData
            The shared coefficient vector (MAP) or its posterior.

        Raises
        ------
        ValueError
            If the channel baselines, the channel count matrices, or
            the covariate matrix are missing.
        NotImplementedError
            If ``base_mus`` is signature-separated.

        Examples
        --------
        >>> model.assign_cov_matrix(design)
        >>> model.compute_channel_base_mus()
        >>> model.estimate_channel_rg_cov_effects(
        ...     excluded_samples=excluded, include_drivers=True, sample="full")
        >>> model.rg_theta
        """
        from .estimate_rg import estimate_channel_rg_effect

        cov_effects_kwargs = dict(self.cov_effects_kwargs)
        signature = inspect.signature(estimate_channel_rg_effect)
        lower_bounds_value = cov_effects_kwargs.get(
            "lower_bounds_c",
            signature.parameters["lower_bounds_c"].default,
        )
        upper_bounds_value = cov_effects_kwargs.get(
            "upper_bounds_c",
            signature.parameters["upper_bounds_c"].default,
        )

        if not self.has_channel_base_mus():
            raise ValueError(
                "Channel baseline rates not computed. Call "
                "compute_channel_base_mus() first."
            )
        if isinstance(self._base_mus_syn, dict):
            raise NotImplementedError(
                "estimate_channel_rg_cov_effects has no "
                "signature-separated mode."
            )
        if not self.dataset.has_channel_counts():
            raise ValueError(
                "Channel count matrices not computed in dataset. "
                "Call dataset.compute_gene_counts_channels() first."
            )
        if self.cov_matrix is None:
            raise ValueError(
                "Covariate matrix is None. Cannot estimate covariate "
                "effects without covariates."
            )

        if isinstance(sample, str) and sample.lower() == "full":
            draws = 4000
            is_mcmc = True
        elif isinstance(sample, str) and sample.lower() == "map":
            draws = 1
            is_mcmc = False
        elif isinstance(sample, int) and not isinstance(sample, bool):
            # An integer is the number of posterior draws. It used to
            # be silently mapped to 4000 like "full", so a caller
            # asking for fewer got a full-size fit and no indication
            # of it -- `bayesian_gof.py --draws 200` ran exactly the
            # same 4000-draw fit as --draws 1000, which made an ELPD
            # sweep far more expensive than it looked and could not
            # be made cheaper by the one argument that appeared to
            # control it.
            #
            # Note this differs from `estimate_channel_cov_effects`,
            # where an integer `sample` subsamples GENES. That method
            # implements gene subsampling; this one never did, so an
            # integer here meant nothing at all and there is no
            # existing behaviour to preserve.
            if sample < chains:
                raise ValueError(
                    f"sample={sample} is fewer draws than chains="
                    f"{chains}; the sampler would get zero draws per "
                    "chain. Pass 'MAP' for a point estimate."
                )
            draws = sample
            is_mcmc = True
        else:
            raise ValueError(
                f"sample must be 'MAP', 'full', or an integer, "
                f"got {sample}"
            )

        stats = self._channel_gene_statistics(
            include_drivers=include_drivers,
            excluded_samples=excluded_samples,
            train_genes=train_genes,
        )
        if not use_silent_channel:
            # The single-channel arms fit P, not G: a gene outside
            # the non-synonymous set has no data left once the silent
            # channel is gone, and keeping it would only contribute a
            # baseline of 0 to the offset. The silent vectors are
            # zeroed as well so that anything reading `_rg_statistics`
            # later cannot quietly pick up silent counts this fit
            # never saw.
            genes = stats["in_non_silent"]
            stats = {
                "genes": genes,
                "counts_silent": pd.Series(0.0, index=genes),
                "baseline_silent": pd.Series(0.0, index=genes),
                "counts_non_silent": stats["counts_non_silent"].loc[
                    genes
                ],
                "baseline_non_silent": stats[
                    "baseline_non_silent"
                ].loc[genes],
                "in_non_silent": genes,
            }
        self._rg_statistics = stats
        self._n_in_cov_effects_estimation = len(
            stats["in_non_silent"]
        )
        # Covariate-less genes stay out of the fit -- they carry no
        # x_g, and entering them at x_g = 0 would pull the intercept
        # toward their own mean -- but they still get an r_g, which
        # needs only their silent counts, their expected silent rate
        # and theta. Gathered over the same samples as the fit's.
        self._rg_fallback_statistics = None
        if use_silent_channel:
            self.compute_rg_fallback_statistics(
                include_drivers=include_drivers,
                excluded_samples=excluded_samples,
                train_genes=train_genes,
            )

        if use_silent_channel:
            logger.info(
                f"Fitting shared c{' and theta' if fit_rg else ''} "
                f"over {len(stats['genes'])} genes (drivers "
                f"{'included' if include_drivers else 'excluded'}), "
                f"{len(stats['in_non_silent'])} of them in the "
                "non-silent channel"
            )
        else:
            logger.info(
                f"Fitting c{' and theta' if fit_rg else ''} over the "
                f"non-silent channel alone: "
                f"{len(stats['genes'])} passenger genes, no silent "
                "channel (include_drivers is inert here)"
            )

        result = estimate_channel_rg_effect(
            counts_silent=stats["counts_silent"].values,
            baseline_silent=stats["baseline_silent"].values,
            counts_non_silent=stats["counts_non_silent"].values,
            baseline_non_silent=stats["baseline_non_silent"].values,
            cov_matrix=self.cov_matrix.loc[stats["genes"]].values,
            separate_c=separate_c,
            draws=draws,
            chains=chains,
            burn=burn,
            fit_rg=fit_rg,
            fit_intercept=fit_intercept,
            use_silent_channel=use_silent_channel,
            **cov_effects_kwargs,
        )
        self._rg_separate_c = separate_c
        self._rg_fit_rg = fit_rg
        self._rg_use_silent_channel = use_silent_channel
        # With nothing to fit (ladder arm 0) the low-level function
        # returns the fixed c without going near PyMC, whatever
        # `sample` asked for -- there is no posterior over an empty
        # parameter set to sample.
        if isinstance(result, dict):
            is_mcmc = False

        self._rg_delta_intercept = None
        # Cleared unconditionally, for the same reason the posterior
        # is: an MCMC fit following a MAP fit would otherwise leave
        # the optimiser's diagnostics readable and apparently current.
        self._rg_map_diagnostics = None
        if not is_mcmc:
            # A MAP fit must not leave the previous fit's posterior
            # readable. Anything that reaches for
            # cov_effects_posteriors -- bayesian_gof.py's ELPD, the
            # mu-posterior cut -- would otherwise silently score this
            # fit's point estimate against an earlier, different
            # model's draws. It matters most exactly where the arms
            # are swept in one process, which is what the nested
            # ladder does.
            self.cov_effects_posteriors = None
        if is_mcmc:
            import arviz as az

            from .parallel import numpy_backed

            # NumPy, not NumPyro's JAX arrays: the same values, and
            # readable in a forked worker (parallel.map_ordered).
            self.cov_effects_posteriors = numpy_backed(result)
            self.cov_effects = (
                az.extract(result, var_names=["c"])
                .mean(dim="sample")
                .values
            )
            self._rg_theta = (
                float(
                    np.exp(
                        az.extract(result, var_names=["log_theta"])
                        .mean(dim="sample")
                        .values
                    )
                )
                if fit_rg
                else None
            )
            if separate_c == "intercept":
                self._rg_delta_intercept = float(
                    az.extract(result, var_names=["delta_intercept"])
                    .mean(dim="sample")
                    .values
                )
            summary = az.summary(
                result,
                var_names=["c", "log_theta"] if fit_rg else ["c"],
            )
            logger.info("Posterior summary:\n%s", summary.to_string())
            # A convergence gate, because an unconverged fit is not a
            # worse number, it is not a number. On 2026-09-19 the
            # no-r_g covariate arms at nc=100-200 came back with
            # r_hat up to 1.69 and 6 effective draws in 1000, and
            # nothing in the pipeline said so -- the values were
            # written to disk looking exactly like the converged ones.
            if "r_hat" in summary.columns:
                worst = float(summary["r_hat"].max())
                if worst >= 1.05:
                    logger.warning(
                        "CHAINS DID NOT MIX: r_hat max %.3f. These "
                        "draws are not a posterior sample; raise "
                        "`burn` and refit before using them.",
                        worst,
                    )
                elif worst > 1.01:
                    logger.warning(
                        "Marginal convergence: r_hat max %.3f "
                        "(want < 1.01).",
                        worst,
                    )
            candidates = (
                (
                    summary["hdi_3%"].to_numpy()[
                        : len(self.cov_effects)
                    ],
                    summary["hdi_97%"].to_numpy()[
                        : len(self.cov_effects)
                    ],
                )
                if {"hdi_3%", "hdi_97%"} <= set(summary.columns)
                else None
            )
            mode_desc = "Posterior HDI"
        else:
            self.cov_effects = result["c"]
            self._rg_map_diagnostics = {
                k: result[k]
                for k in ("map_grad_norm", "map_success", "map_nit")
                if k in result
            } or None
            self._rg_theta = (
                float(np.exp(result["log_theta"])) if fit_rg else None
            )
            self._rg_delta_intercept = (
                float(result["delta_intercept"])
                if "delta_intercept" in result
                else None
            )
            candidates = (self.cov_effects, self.cov_effects)
            mode_desc = "MAP estimates"

        if fit_rg:
            logger.info(f"Fitted theta = {self._rg_theta:.4g}")
        else:
            logger.info("r_g not fitted (fit_rg=False): no theta")

        lower_bounds_arr, upper_bounds_arr = (
            self._resolve_covariate_bounds(
                self.cov_effects.shape,
                lower_bounds_value,
                upper_bounds_value,
            )
        )
        if candidates is not None:
            self._warn_if_near_bounds(
                lower_candidate=candidates[0],
                upper_candidate=candidates[1],
                lower_bounds=lower_bounds_arr,
                upper_bounds=upper_bounds_arr,
                tol=tol,
                mode_desc=mode_desc,
            )

        # The fallback genes' block shifts, with c, delta and theta
        # now fixed -- before the recomputation below, which uses them.
        if separate_c is not True:
            self.estimate_fallback_shifts()
        else:
            self._fallback_shifts = None

        if separate_c is True:
            # A single mu_gs is not defined by one `c` here, so the
            # usual recomputation would be meaningless. Move the
            # coefficients out of `cov_effects` entirely so nothing
            # downstream can read a (2, n) array as the shared vector.
            self._channel_cov_effects = np.asarray(self.cov_effects)
            self.cov_effects = None
        else:
            self._channel_cov_effects = None
            self.compute_mu_gs()
            if not variant_rates:
                self.mu_ms = None
            elif self.dataset.has_variants():
                self.compute_mu_ms()
            self.estimate_passenger_genes_r2()

        if is_mcmc:
            return self.cov_effects_posteriors
        elif separate_c is True:
            return self._channel_cov_effects
        else:
            return self.cov_effects

    @property
    def channel_cov_effects(self):
        """Per-channel coefficients from a ``separate_c`` fit.

        Shape ``(2, n_coeffs)``: row 0 synonymous, row 1
        non-synonymous. Deliberately separate from
        :attr:`cov_effects`, which always means the shared vector.
        """
        if self._channel_cov_effects is None:
            raise ValueError(
                "No separate-c fit available. Call "
                "estimate_channel_rg_cov_effects(separate_c=True) "
                "first."
            )
        return self._channel_cov_effects

    def channel_rg_log_likelihood_at_fit(self):
        """Marginal log-likelihood at the fitted ``c`` and ``θ``.

        Evaluates the same objective the fit maximised, so a shared
        and a separate fit on identical data can be compared
        directly: the shared model is nested inside the separate one
        at ``c^(syn) = c^(nonsyn)``, so
        ``2 * (ll_separate - ll_shared)`` is a likelihood-ratio
        statistic on ``n_coeffs`` degrees of freedom.

        The constant Poisson term dropped by the likelihood is the
        same for both models, so it cancels in the difference.

        The same holds along the nested ladder: arms that share the
        gene sets and channels of the fit differ only in which
        parameters are free, so their values here are directly
        comparable. The single-channel arms (``use_silent_channel=
        False``) are **not** -- they are fitted to different data and
        drop a different constant.
        """
        from .estimate_rg import channel_rg_log_likelihood

        if self._rg_statistics is None:
            raise ValueError(
                "No r_g fit available. Call "
                "estimate_channel_rg_cov_effects() first."
            )
        if self._rg_fit_rg and self._rg_theta is None:
            raise ValueError(
                "No r_g fit available. Call "
                "estimate_channel_rg_cov_effects() first."
            )

        stats = self._rg_statistics
        cov = self.cov_matrix.loc[stats["genes"]].values
        cov_ext = np.concatenate(
            [np.ones((cov.shape[0], 1)), cov], axis=1
        )

        if self._rg_separate_c is True:
            coeffs = self.channel_cov_effects
            eta_silent = cov_ext @ coeffs[0]
            eta_non_silent = cov_ext @ coeffs[1]
        else:
            eta_silent = cov_ext @ np.asarray(self.cov_effects)
            eta_non_silent = (
                eta_silent + self._rg_delta_intercept
                if self._rg_delta_intercept is not None
                else None
            )

        return float(
            channel_rg_log_likelihood(
                eta_silent=eta_silent,
                eta_non_silent=eta_non_silent,
                theta=self.rg_theta if self._rg_fit_rg else None,
                counts_silent=stats["counts_silent"].values,
                counts_non_silent=stats["counts_non_silent"].values,
                baseline_silent=stats["baseline_silent"].values,
                baseline_non_silent=stats[
                    "baseline_non_silent"
                ].values,
                use_silent=self._rg_use_silent_channel,
            )
        )

    @property
    def map_diagnostics(self):
        """Optimiser diagnostics from the last MAP fit, or ``None``.

        ``map_grad_norm`` and ``map_success`` are the MAP analogue of
        ``r_hat``: they say whether the optimiser reached a mode
        rather than merely stopping. ``None`` after an MCMC fit, or
        after an arm with no free parameters, since neither runs an
        optimiser.
        """
        return self._rg_map_diagnostics

    @property
    def rg_fitted(self):
        """Whether the last channel fit actually fitted ``r_g``.

        ``False`` after a ``fit_rg=False`` fit (ladder arms 0-3),
        where :attr:`rg_theta` and both ``r_g`` variants raise by
        design. Evaluation code that would otherwise scale rates by
        ``compute_r_g_for_evaluation()`` should branch on this rather
        than catching the error.
        """
        return self._rg_fit_rg

    @property
    def rg_theta(self):
        """Fitted Gamma shape θ for ``r_g`` (lazy)."""
        if self._rg_theta is None:
            raise ValueError(
                "theta not fitted. Call "
                "estimate_channel_rg_cov_effects() first -- or, if "
                "it was called with fit_rg=False, this arm has no "
                "r_g by construction and nothing downstream may ask "
                "for one."
            )
        return self._rg_theta

    def compute_rg_fallback_statistics(
        self,
        include_drivers=True,
        excluded_samples=None,
        train_genes=None,
    ):
        """Gather the ``r_g`` statistics of the covariate-less genes.

        :meth:`estimate_channel_rg_cov_effects` calls this itself.
        Call it directly only for a model fitted before these
        statistics existed, with the **same** ``include_drivers`` and
        ``excluded_samples`` as its fit -- they are sums over the
        kept samples, and the saved fit does not record which those
        were.

        Returns
        -------
        dict
            As :meth:`_channel_gene_statistics`, over
            :attr:`covariate_fallback_genes`; also stored.
        """
        self._rg_fallback_statistics = self._channel_gene_statistics(
            include_drivers=include_drivers,
            excluded_samples=excluded_samples,
            train_genes=train_genes,
            gene_pool="fallback",
        )
        return self._rg_fallback_statistics

    def _rg_expectations(self, include_fallback=False):
        """Covariate-scaled per-gene expectations for both channels.

        Over the fit's own genes by default, aligned with
        ``_rg_statistics``. ``include_fallback=True`` appends the
        covariate-less genes, whose expectation is their baseline
        scaled by :meth:`_fallback_eta` instead of ``e^{c.x_g}``.

        The non-silent expectation carries the channel's
        ``e^{delta_intercept}``, as the fitted likelihood does
        (:meth:`channel_rg_log_likelihood_at_fit`), for every gene,
        fallback genes included; the silent one never does. Without
        it the production ``r_g`` was inflated by about ``e^delta``
        wherever a gene had non-silent counts.
        """
        if self._rg_statistics is None or self._rg_theta is None:
            raise ValueError(
                "No r_g fit available. Call "
                "estimate_channel_rg_cov_effects() first."
            )
        stats = self._rg_statistics
        eta = pd.Series(
            self.cov_matrix.loc[stats["genes"]].values
            @ np.asarray(self.cov_effects)[1:]
            + np.asarray(self.cov_effects)[0],
            index=stats["genes"],
        )
        scale = np.exp(eta)
        expected_silent = stats["baseline_silent"] * scale
        expected_non_silent = stats["baseline_non_silent"] * scale
        fallback = self._rg_fallback_statistics
        if include_fallback and fallback is not None:
            eta = self._fallback_eta()
            factor = (
                np.exp(eta.reindex(fallback["genes"]).fillna(0.0))
                if isinstance(eta, pd.Series)
                else float(np.exp(eta))
            )
            expected_silent = pd.concat(
                [
                    expected_silent,
                    fallback["baseline_silent"] * factor,
                ]
            )
            expected_non_silent = pd.concat(
                [
                    expected_non_silent,
                    fallback["baseline_non_silent"] * factor,
                ]
            )
        if self._rg_delta_intercept is not None:
            expected_non_silent = expected_non_silent * np.exp(
                self._rg_delta_intercept
            )
        return expected_silent, expected_non_silent

    def _rg_statistics_with_fallback(self):
        """``_rg_statistics`` with the covariate-less genes appended.

        What every per-gene ``r_g`` is computed from. The fit's own
        statistics stay separate, since the fitted likelihood (e.g.
        :meth:`channel_rg_log_likelihood_at_fit`) is over them alone.
        """
        stats = self._rg_statistics
        fallback = self._rg_fallback_statistics
        if fallback is None:
            return stats
        return {
            key: (
                stats[key].append(fallback[key])
                if isinstance(stats[key], pd.Index)
                else pd.concat([stats[key], fallback[key]])
            )
            for key in stats
        }

    def compute_r_g_production(self):
        """Per-gene ``r_g`` from **both** channels -- the paper number.

        Wraps :func:`estimate_rg.r_g_production`. Use this for
        published rates; never for a reported R², which must use
        :meth:`compute_r_g_for_evaluation` instead.
        """
        from .estimate_rg import r_g_production

        expected_silent, expected_non_silent = self._rg_expectations(
            include_fallback=True
        )
        stats = self._rg_statistics_with_fallback()
        return r_g_production(
            counts_silent=stats["counts_silent"],
            counts_non_silent=stats["counts_non_silent"],
            expected_silent=expected_silent,
            expected_non_silent=expected_non_silent,
            theta=self.rg_theta,
        )

    def compute_r_g_for_evaluation(self):
        """Per-gene ``r_g`` from the **silent channel only**.

        Wraps :func:`estimate_rg.r_g_silent_only_for_evaluation`,
        which has no argument through which non-silent data could
        reach it. Scale ``μ^(nonsyn)`` by this before scoring against
        non-silent counts, and the score is honest by construction.

        Covers the covariate-less genes too (see
        :attr:`covariate_fallback_genes`), with the same ``theta``.

        Returns
        -------
        pandas.Series
            ``r_g`` per gene (Ensembl id): the posterior mean of the
            gene's rate correction given its silent counts. Multiply
            :attr:`mu_gs` (which does not include it) by it.

        Examples
        --------
        >>> r_g = model.compute_r_g_for_evaluation()
        >>> rate = model.mu_gs.loc["ENSG00000141510"] * r_g["ENSG00000141510"]
        """
        from .estimate_rg import r_g_silent_only_for_evaluation

        expected_silent, _ = self._rg_expectations(
            include_fallback=True
        )
        return r_g_silent_only_for_evaluation(
            counts_silent=self._rg_statistics_with_fallback()[
                "counts_silent"
            ],
            expected_silent=expected_silent,
            theta=self.rg_theta,
        )

    def compute_mu_g_posterior_draws(
        self,
        gene,
        r_g_variant="none",
        n_draws=None,
        rng=None,
        channel="nonsyn",
        spectrum_draws=False,
    ):
        """Per-tumor mu posterior draws for one gene's non-silent rate.

        Feeds gamma's mu-posterior cut (see
        :func:`.estimate_gammas.estimate_gamma_from_mus`'s "mu
        posterior cut" note): mask the returned frame's columns into
        present/absent tumor sets and pass each 2-D slice as
        ``mus_yes``/``mus_no``.

        ``mu_g^(nonsyn,j)`` combines two independent sources of
        posterior uncertainty, multiplicatively:

        1. The covariate-scale term ``exp(c . x_g)`` (plus, after a
           ``separate_c="intercept"`` fit, that fit's own
           non-synonymous ``delta_intercept``) -- drawn from
           :attr:`cov_effects_posteriors`, i.e. requires
           ``estimate_channel_rg_cov_effects(sample="full")`` (or an
           integer draw count) to have been run.
        2. ``r_g``, the per-gene rate correction -- drawn directly
           from its own closed-form conjugate posterior (see
           :mod:`.estimate_rg`), independently of the draw above.
           No MCMC needed for this part; it is cheap by construction.

        Treating these two as independent is an approximation (both
        in fact come from the same joint fit), but is the same
        practical simplification the module's r_g machinery already
        makes elsewhere, and keeps this cheap.

        With ``spectrum_draws=True``, a third: each tumor's spectrum
        is drawn from the Dirichlet whose mean is its hybrid spectrum,
        ``Dirichlet(kappa_2 q_j + n_j)`` (:mod:`spectrum_shrinkage`),
        independently per draw and tumor and paired draw by draw with
        the two above, so the cut carries the spectrum's uncertainty
        into gamma. ``r_g`` stays conditional on the point spectrum,
        and the floored spectrum ``q_j`` is taken as known. Off by
        default; with it off the draws are exactly as before.

        Parameters
        ----------
        gene : str
            Gene name or ensembl_gene_id.
        r_g_variant : {"none", "production", "evaluation"}, default "none"
            Which ``r_g`` feeds the mu draws, if any. There is
            deliberately no default other than "none": ``"production"``
            (both channels) partly absorbs selection itself, so using
            it here would bias a downstream gamma estimate **downward**.
            ``"evaluation"`` (silent-channel-only ``r_g``) or
            ``"none"`` are the defensible choices -- same discipline
            as :meth:`compute_r_g_production` vs.
            :meth:`compute_r_g_for_evaluation`.
        n_draws : int or None, default None
            Number of mu draws to return. Defaults to every posterior
            draw ``estimate_channel_rg_cov_effects`` produced; must
            not exceed that count (no resampling with replacement,
            so as not to overstate posterior resolution).
        rng : numpy.random.Generator or None, default None
            Source of randomness for the ``r_g`` draws (ignored when
            ``r_g_variant == "none"``).
        channel : str, default "nonsyn"
            The gene's rate on one channel (:data:`GAMMA_CHANNELS`):
            the same covariate scale and ``r_g`` draws, on that
            channel's baseline; ``"syn"`` without ``delta_intercept``.
        spectrum_draws : bool, default False
            Draw each tumor's spectrum from its hybrid spectrum's
            Dirichlet (above). Needs baselines built on the hybrid
            spectrum; uses ``rng`` (a fresh generator if None).

        Returns
        -------
        pd.DataFrame
            Shape ``(n_draws, n_tumors)``, columns = tumor sample
            barcodes (same columns as ``base_mus_nonsyn``).

        Raises
        ------
        ValueError
            If ``r_g_variant`` is invalid, no covariate-effect
            posterior or baseline rates are available, the gene
            can't be resolved, or (``r_g_variant != "none"``) the
            gene was not part of the ``r_g`` fit's gene set.
        NotImplementedError
            After a ``separate_c=True`` fit (no single covariate
            scale exists to draw from).
        """
        if r_g_variant not in ("none", "production", "evaluation"):
            raise ValueError(
                "r_g_variant must be 'none', 'production', or "
                f"'evaluation' -- got {r_g_variant!r}. There is "
                "deliberately no other default: the production "
                "variant partly absorbs selection and would bias a "
                "downstream gamma estimate downward."
            )
        if self.cov_effects_posteriors is None:
            raise ValueError(
                "No covariate-effect posterior available. Call "
                "estimate_channel_rg_cov_effects(sample='full') (or "
                "an integer draw count) first."
            )
        if self._base_mus_nonsyn is None:
            raise ValueError(
                "Baseline non-silent mutation rates not computed. "
                "Call compute_channel_base_mus() first."
            )
        if self.cov_matrix is None:
            raise ValueError("Covariate matrix is None.")

        if gene in self._base_mus_nonsyn.index:
            gene_id = gene
        else:
            mapping = (
                self.dataset.mutation_db[["gene", "ensembl_gene_id"]]
                .drop_duplicates()
                .set_index("gene")["ensembl_gene_id"]
            )
            if gene not in mapping.index:
                raise ValueError(
                    f"Gene {gene!r} not found in mutation database."
                )
            gene_id = mapping[gene]
        if gene_id not in self._base_mus_nonsyn.index:
            raise ValueError(
                f"Gene ID {gene_id!r} not found in base_mus_nonsyn."
            )

        scale, n_draws = self._covariate_scale_draws(
            gene_id,
            n_draws=n_draws,
            rng=rng,
            include_delta=channel not in _SILENT_GAMMA_CHANNELS,
        )

        baseline = self._channel_baseline(channel).loc[gene_id]
        if spectrum_draws:
            if rng is None:
                rng = np.random.default_rng()
            spectrum_baseline = self._spectrum_baseline_draws(
                self._type_weights(
                    self._channel_opportunity(channel), gene_id
                ),
                n_draws,
                rng,
            )[baseline.index]
            mu_draws = pd.DataFrame(
                scale[:, None] * spectrum_baseline.to_numpy(),
                columns=baseline.index,
            )
        else:
            mu_draws = pd.DataFrame(
                scale[:, None] * baseline.to_numpy()[None, :],
                columns=baseline.index,
            )

        r_g_draws = self._r_g_draws_for_gene(
            gene_id, r_g_variant, n_draws, rng
        )
        if r_g_draws is not None:
            mu_draws = mu_draws.mul(r_g_draws, axis=0)

        return mu_draws

    def gene_selection_likelihoods(
        self,
        genes=None,
        *,
        excluded_samples=None,
        n_draws=200,
        seed=0,
        gene_tumor_dispersion="fitted",
        absence_floor=None,
        hold_out_multi_base=True,
        hold_out_homdel=True,
        hold_out_indel=True,
        r_g_variant="evaluation",
        n_jobs=None,
    ):
        """Each gene's gamma likelihood on the grid, over stage-1 draws.

        The gene gamma's likelihood (non-silent presence, the
        non-synonymous channel's rate, evaluation ``r_g``, the absence
        floor, the hold-outs and the fitted gene-tumor dispersion, as
        :meth:`estimate_gamma` with ``use_mu_posterior=True,
        r_g_variant="evaluation", mu_uncertainty="draws"``), for many
        genes at once: every draw's rate is the draw's covariate scale
        times the gene's ``r_g`` draw times the fixed per-tumor
        baseline, so each gene is tabulated once
        (:class:`.selection.FactoredGeneLikelihood`).

        Parameters
        ----------
        genes : iterable, optional
            ensembl_gene_ids. Default: the genes with complete
            covariates in the ``r_g`` fit.
        excluded_samples : collection of str, optional
            Tumors dropped from both sets, as in :meth:`estimate_gamma`.
        n_draws : int, default 200
            Stage-1 draws used, evenly spaced over the posterior's.
            ``r_g`` takes stratified quantiles of its silent-only
            posterior, one per draw, in an order drawn from ``seed``.
        seed : int, default 0
        gene_tumor_dispersion : None, float or "fitted"
            As in :meth:`estimate_gamma`.
        absence_floor : float, optional
            Default :data:`.estimate_gammas.ABSENCE_FLOOR`.
        hold_out_multi_base, hold_out_homdel, hold_out_indel : bool
            As in :meth:`estimate_gamma`.
        r_g_variant : {"evaluation", "none"}, default "evaluation"
            "none" leaves ``r_g`` out (the draws are then exactly
            :meth:`compute_mu_g_posterior_draws`'s with
            ``r_g_variant="none"``). The production ``r_g`` absorbs
            selection and is refused.
        n_jobs : int, optional
            Processes for the per-gene work
            (:func:`.parallel.map_ordered`); default
            :data:`.constants.n_jobs`, 1. The result does not depend on
            it: the per-gene work is deterministic, and ``r_g``'s draw
            order is taken from ``seed`` in gene order in this process.

        Returns
        -------
        selection.GeneSelectionLikelihoods
        """
        import arviz as az
        from scipy import stats as sps

        from .estimate_gammas import ABSENCE_FLOOR
        from .parallel import map_ordered, numpy_backed
        from .selection import (
            FactoredGeneLikelihood,
            GeneSelectionLikelihoods,
        )

        self.cov_effects_posteriors = numpy_backed(
            self.cov_effects_posteriors
        )

        if self.cov_effects_posteriors is None:
            raise ValueError(
                "No covariate-effect posterior available. Call "
                "estimate_channel_rg_cov_effects(sample='full') first."
            )
        if self._rg_statistics is None or self._rg_theta is None:
            raise ValueError(
                "No r_g fit available. Call "
                "estimate_channel_rg_cov_effects() first."
            )
        if r_g_variant not in ("evaluation", "none"):
            raise ValueError(
                "r_g_variant must be 'evaluation' or 'none'; got "
                f"{r_g_variant!r} (the production r_g absorbs selection)."
            )
        floor = (
            ABSENCE_FLOOR if absence_floor is None else absence_floor
        )
        c_draws = az.extract(
            self.cov_effects_posteriors, var_names=["c"]
        ).values
        if c_draws.ndim != 2:
            raise NotImplementedError(
                "gene_selection_likelihoods needs one covariate scale "
                "(not a separate_c=True fit)."
            )
        available = c_draws.shape[1]
        if n_draws > available:
            raise ValueError(
                f"Requested {n_draws} draws but only {available} are "
                "available."
            )
        idx = (
            np.arange(available)
            if n_draws == available
            else np.linspace(0, available - 1, n_draws).astype(int)
        )
        c_sel = c_draws[:, idx]
        if self._rg_delta_intercept is not None:
            delta = az.extract(
                self.cov_effects_posteriors,
                var_names=["delta_intercept"],
            ).values[idx]
        else:
            delta = np.zeros(len(idx))

        baseline = self._channel_baseline("nonsyn")
        core = pd.Index(self._rg_statistics["genes"])
        genes = core if genes is None else pd.Index(genes)
        genes = genes[genes.isin(baseline.index)]
        stats = self._rg_statistics_with_fallback()
        genes = genes[genes.isin(pd.Index(stats["genes"]))]
        tumors = baseline.columns
        if excluded_samples is not None:
            tumors = tumors[~tumors.isin(list(excluded_samples))]

        x = self.cov_matrix.reindex(genes).to_numpy(float)
        complete = np.isfinite(x).all(axis=1)
        eta = np.zeros((len(genes), len(idx)))
        eta[complete] = c_sel[0][None, :] + x[complete] @ c_sel[1:]
        fallback = genes[~complete]
        if len(fallback) and self._fallback_projection_usable():
            xf = self._fallback_covariates(fallback).to_numpy(float)
            shift = self._fallback_shift_terms(fallback).to_numpy(
                float
            )
            eta[~complete] = (
                c_sel[0][None, :] + xf @ c_sel[1:] + shift[:, None]
            )
        eta = eta + delta[None, :]

        expected_silent, _ = self._rg_expectations(
            include_fallback=True
        )
        theta = float(self._rg_theta)
        quantiles = (np.arange(len(idx)) + 0.5) / len(idx)
        rng = np.random.default_rng(seed)
        presence = self.dataset.genes_present_non_silent
        pres_all = (
            presence.reindex(
                index=genes, columns=tumors, fill_value=0
            )
            .to_numpy()
            .astype(float)
            == 1
        )
        base_all = (
            baseline.reindex(index=genes, columns=tumors)
            .fillna(0.0)
            .to_numpy(float)
        )

        def prepare(i):
            # Everything a gene's likelihood needs but r_g's draws.
            gene_id = genes[i]
            present = pd.Series(pres_all[i], index=tumors)
            absent, held_by = self._gene_hold_outs(
                gene_id,
                ~present,
                multi_base=hold_out_multi_base,
                homdel=hold_out_homdel,
                indel=hold_out_indel,
            )
            fit = (present | absent).to_numpy().copy()
            b = np.where(fit, base_all[i], 0.0)
            # a carrier with no rate cannot be scored; it is left out
            zero_present = fit & present.to_numpy() & (b <= 0)
            fit &= ~zero_present
            total = b[fit].sum()
            row = {
                "gene_id": gene_id,
                "covariate_fallback": not bool(complete[i]),
                "n_tumors_with": int(
                    (present.to_numpy() & fit).sum()
                ),
                "n_tumors_without": int(absent.sum()),
                "n_tumors_held_out": int(sum(held_by.values())),
                "n_present_zero_rate": int(zero_present.sum()),
            }
            if not (total > 0 and np.isfinite(eta[i]).all()):
                row["phi"] = np.nan
                return row, None
            mask = pd.Series(fit, index=tumors)
            phi = self._resolve_gene_tumor_dispersion(
                gene_tumor_dispersion, gene_id, mask
            )
            row["phi"] = np.inf if phi is None else float(phi)
            return row, (
                b[fit] / total,
                total,
                present.to_numpy()[fit],
                phi,
            )

        prepared = map_ordered(
            prepare, range(len(genes)), n_jobs=n_jobs, chunksize=64
        )
        rows = [row for row, _ in prepared]
        # r_g's draws, in gene order from one generator, as always: a
        # gene's draws must not depend on how the genes were split.
        log_scales = {}
        for i, (_, part) in enumerate(prepared):
            if part is None:
                continue
            gene_id = genes[i]
            shape = theta + float(stats["counts_silent"].loc[gene_id])
            rate = theta + float(expected_silent.loc[gene_id])
            log_r = np.log(
                sps.gamma.ppf(quantiles, shape, scale=1.0 / rate)
            )[rng.permutation(len(idx))]
            if r_g_variant == "none":
                log_r = np.zeros(len(idx))
            log_scales[i] = eta[i] + log_r

        def build(i):
            shares, total, present, phi = prepared[i][1]
            return FactoredGeneLikelihood(
                shares,
                total,
                present,
                log_scales[i],
                phi=phi,
                absence_floor=floor,
            )

        built = dict(
            zip(
                log_scales,
                map_ordered(
                    build,
                    list(log_scales),
                    n_jobs=n_jobs,
                    chunksize=64,
                ),
            )
        )
        likelihoods = [built.get(i) for i in range(len(genes))]
        accounting = pd.DataFrame(rows).set_index("gene_id")
        keep = [lik is not None for lik in likelihoods]
        return GeneSelectionLikelihoods(
            genes=genes[keep],
            likelihoods=[
                lik for lik in likelihoods if lik is not None
            ],
            accounting=accounting,
            n_draws=len(idx),
            seed=seed,
        )

    def gene_selection_null_test(
        self,
        genes,
        *,
        excluded_samples=None,
        gene_tumor_dispersion="fitted",
        n_nodes=None,
    ):
        """Upper mid-p of each gene's carrier count at gamma = 1.

        The number of tumors with a non-silent call in the gene,
        against its Poisson-binomial distribution under the point
        non-synonymous rates (:meth:`compute_channel_mu_gs`), with the
        gene-tumor dispersion at the gene's count and ``r_g``
        integrated over its silent-only posterior by quadrature
        (:func:`.selection.r_posterior_nodes`). Every kept tumor
        counts; no hold-out applies (the test asks about the calls,
        and a held-out tumor can only make it conservative).

        Returns
        -------
        pandas.DataFrame
            Indexed by gene: ``n_tumors_with``, ``expected_with`` (at
            gamma = 1, ``r_g`` integrated), ``p_mid``.
        """
        from .gene_tumor_dispersion import phi_for_count
        from .selection import (
            TEST_NODES,
            log_absent_null,
            poisson_binomial_tail,
            r_posterior_nodes,
        )

        n_nodes = TEST_NODES if n_nodes is None else n_nodes
        nu_all = self.compute_channel_mu_gs("nonsyn")
        presence = self.dataset.genes_present_non_silent
        counts = self.dataset.genes_counts_non_silent
        tumors = nu_all.columns.intersection(presence.columns)
        if excluded_samples is not None:
            tumors = tumors[~tumors.isin(list(excluded_samples))]
        genes = pd.Index(genes)
        stats = self._rg_statistics_with_fallback()
        expected_silent, _ = self._rg_expectations(
            include_fallback=True
        )
        theta = float(self._rg_theta)
        trend = self.gene_tumor_dispersion_trend
        if gene_tumor_dispersion == "fitted" and trend is None:
            raise ValueError(
                "gene_tumor_dispersion='fitted' needs a fitted trend -- "
                "call estimate_gene_tumor_dispersion() first."
            )
        nu_arr = nu_all.reindex(index=genes, columns=tumors).to_numpy(
            float
        )
        pres_arr = (
            presence.reindex(
                index=genes, columns=tumors, fill_value=0
            )
            .to_numpy()
            .astype(float)
            == 1
        )
        nmut = (
            counts.reindex(index=genes, columns=tumors, fill_value=0)
            .sum(axis=1)
            .to_numpy(float)
        )
        alloc = (
            self._dispersion_baseline()
            .reindex(index=genes, columns=tumors)
            .to_numpy(float)
        )
        rows = []
        for k, gene_id in enumerate(genes):
            nu = nu_arr[k]
            row = {
                "gene_id": gene_id,
                "n_tumors_with": int(pres_arr[k].sum()),
            }
            if (
                not np.isfinite(nu).all()
                or nu.sum() <= 0
                or not np.isfinite(alloc[k]).all()
                or alloc[k].sum() <= 0
            ):
                rows.append(
                    row | {"expected_with": np.nan, "p_mid": np.nan}
                )
                continue
            if gene_tumor_dispersion == "fitted":
                phi = phi_for_count(trend, nmut[k])
            elif gene_tumor_dispersion is None:
                phi = None
            else:
                phi = float(gene_tumor_dispersion)
            shares = alloc[k] / alloc[k].sum()
            shape = theta + float(stats["counts_silent"].loc[gene_id])
            rate = theta + float(expected_silent.loc[gene_id])
            r, w = r_posterior_nodes(shape, rate, n_nodes)
            la = log_absent_null(
                r[:, None] * nu[None, :], phi, shares[None, :]
            )
            n = row["n_tumors_with"]
            p_lt, p_eq = poisson_binomial_tail(la, n, w)
            rows.append(
                row
                | {
                    "expected_with": float(
                        w @ (-np.expm1(la)).sum(axis=1)
                    ),
                    "p_mid": max(0.0, 1.0 - p_lt - 0.5 * p_eq),
                }
            )
        return pd.DataFrame(rows).set_index("gene_id")

    @record_call
    def gene_selection_table(
        self,
        genes=None,
        *,
        prior=None,
        slab_coef=None,
        guard=True,
        likelihoods=None,
        excluded_samples=None,
        fdr=0.1,
        n_draws=200,
        seed=0,
        gene_tumor_dispersion="fitted",
        threshold=2.0,
        store=True,
        n_jobs=None,
    ):
        """Whether and how strongly each gene is selected, in one table.

        **The call** is the null test (:meth:`gene_selection_null_test`)
        with Benjamini-Hochberg over the genes in the table: ``called``
        when ``q < fdr``. **The strength** is gamma's posterior under
        the empirical-Bayes spike + slab prior (:mod:`.selection`),
        fitted on the same genes (or given), with the guard. The flat
        prior's interval is kept beside it, as an estimate only: read
        across many genes it calls neutral genes above one.

        Parameters
        ----------
        genes : iterable, optional
            Default: every gene with complete covariates in the
            ``r_g`` fit, drivers included.
        prior : selection.SpikeSlabPrior, optional
            Use this prior instead of fitting one.
        slab_coef : array, optional
            A pooled slab (:func:`.selection.fit_pooled_spike_slab`):
            only this cohort's spike is fitted.
        guard : bool, default True
            See :func:`.selection.fit_spike_slab`.
        likelihoods : selection.GeneSelectionLikelihoods, optional
            From :meth:`gene_selection_likelihoods` (computed if None,
            with ``excluded_samples``, ``n_draws``, ``seed`` and
            ``gene_tumor_dispersion``).
        fdr : float, default 0.1
        threshold : float, default 2.0
            ``eb_p_above`` is the posterior P(gamma > threshold).
        store : bool, default True
            Keep the table in :attr:`selection_table` and the prior in
            :attr:`selection_prior` (both saved with the model).
        n_jobs : int, optional
            Processes for the per-gene work (the likelihoods, the
            marginals the prior is fitted on, the posteriors); default
            :data:`.constants.n_jobs`, 1. The table does not depend on
            it.

        Returns
        -------
        pandas.DataFrame
            Indexed by gene_id: ``n_tumors_with``, ``expected_with``,
            ``p_mid``, ``q``, ``called``, ``eb_median``, ``eb_lower``,
            ``eb_upper`` (89%), ``eb_p_above``, ``flat_median``,
            ``flat_lower``, ``flat_upper``, ``upper_bound_only`` (no
            carrier: the flat interval bounds gamma from above only),
            and the fit's accounting (``n_tumors_without``,
            ``n_tumors_held_out``, ``phi``, ``covariate_fallback``).

        Examples
        --------
        >>> model.estimate_gene_tumor_dispersion(excluded_samples=excluded)
        >>> table = model.gene_selection_table(
        ...     excluded_samples=excluded, fdr=0.1, n_jobs=4)
        >>> table[table.called].sort_values("q")[
        ...     ["n_tumors_with", "expected_with", "q", "eb_median"]].head()
        """
        from .parallel import map_ordered
        from .selection import (
            benjamini_hochberg,
            cut_posterior,
            eb_mask,
            fit_spike_slab,
            flat_grid,
            posterior_summary,
        )

        if likelihoods is None:
            likelihoods = self.gene_selection_likelihoods(
                genes,
                excluded_samples=excluded_samples,
                n_draws=n_draws,
                seed=seed,
                gene_tumor_dispersion=gene_tumor_dispersion,
                n_jobs=n_jobs,
            )
        if prior is None:
            prior = fit_spike_slab(
                likelihoods.marginal(n_jobs=n_jobs),
                slab_coef=slab_coef,
                guard=guard,
            )
        grid = flat_grid()
        mask = eb_mask(grid)

        def summaries(lik):
            ll = lik.loglik()
            flat = posterior_summary(cut_posterior(ll, grid), grid)
            eb = posterior_summary(
                cut_posterior(ll[:, mask], prior.log_density),
                prior.grid,
                threshold=threshold,
            )
            return flat, eb

        both = map_ordered(
            summaries,
            likelihoods.likelihoods,
            n_jobs=n_jobs,
            chunksize=64,
        )
        flat_rows = [flat for flat, _ in both]
        eb_rows = [eb for _, eb in both]
        idx = pd.Index(likelihoods.genes, name="gene_id")
        table = pd.DataFrame(
            {
                "eb_median": [r["median"] for r in eb_rows],
                "eb_lower": [r["lower"] for r in eb_rows],
                "eb_upper": [r["upper"] for r in eb_rows],
                "eb_p_above": [r["p_above"] for r in eb_rows],
                "flat_median": [r["median"] for r in flat_rows],
                "flat_lower": [r["lower"] for r in flat_rows],
                "flat_upper": [r["upper"] for r in flat_rows],
            },
            index=idx,
        )
        test = self.gene_selection_null_test(
            idx,
            excluded_samples=excluded_samples,
            gene_tumor_dispersion=gene_tumor_dispersion,
        )
        table = test.join(table, how="left")
        table["q"] = benjamini_hochberg(table["p_mid"].to_numpy())
        table["called"] = table["q"] < fdr
        acc = likelihoods.accounting.reindex(table.index)
        table["upper_bound_only"] = (
            acc["n_tumors_with"].to_numpy() == 0
        )
        for col in (
            "n_tumors_without",
            "n_tumors_held_out",
            "phi",
            "covariate_fallback",
        ):
            table[col] = acc[col].to_numpy()
        table = table[
            [
                "n_tumors_with",
                "expected_with",
                "p_mid",
                "q",
                "called",
                "eb_median",
                "eb_lower",
                "eb_upper",
                "eb_p_above",
                "flat_median",
                "flat_lower",
                "flat_upper",
                "upper_bound_only",
                "n_tumors_without",
                "n_tumors_held_out",
                "phi",
                "covariate_fallback",
            ]
        ]
        if store:
            self.selection_table = table
            self.selection_prior = prior.to_dict() | {
                "fdr": float(fdr),
                "threshold": float(threshold),
                "n_draws": int(likelihoods.n_draws),
                "seed": int(likelihoods.seed),
                "n_genes": len(table),
            }
        return table

    def _covariate_scale_draws(
        self, gene_id, n_draws=None, rng=None, include_delta=True
    ):
        """Per-draw ``exp(c . x_g [+ delta_intercept])`` for one gene.

        Shared by :meth:`compute_mu_g_posterior_draws` and
        :meth:`compute_mu_m_posterior_draws`: the covariate scale is
        per-gene, not per-type, so a variant's draws reuse exactly
        the same scale as its gene's. Assumes the caller has already
        checked ``cov_effects_posteriors``/``cov_matrix`` are set.

        Returns
        -------
        (numpy.ndarray, int)
            ``(scale, n_draws)`` -- ``scale`` has shape
            ``(n_draws,)``; ``n_draws`` is the resolved draw count
            (``n_draws`` echoed back, or every available draw if it
            was None).

        ``include_delta=False`` drops the non-synonymous channel's
        ``delta_intercept``, for a rate on the synonymous channel.

        A gene without a complete covariate row
        (:attr:`covariate_fallback_genes`) has no ``c . x_g`` to draw:
        its term is :meth:`_fallback_eta`'s, with ``c`` drawn and the
        block shifts at their fitted values, and the
        ``delta_intercept`` draws apply to it as to any gene.
        """
        import arviz as az

        c_draws = az.extract(
            self.cov_effects_posteriors, var_names=["c"]
        ).values
        if c_draws.ndim != 2:
            raise NotImplementedError(
                "compute_mu_g_posterior_draws/"
                "compute_mu_m_posterior_draws do not support a "
                "separate_c=True fit -- there is no single "
                "covariate scale to draw mu from."
            )

        available_draws = c_draws.shape[1]
        if n_draws is None:
            n_draws = available_draws
        if n_draws > available_draws:
            raise ValueError(
                f"Requested {n_draws} draws but only "
                f"{available_draws} posterior draws are available "
                "from estimate_channel_rg_cov_effects."
            )
        draw_idx = (
            np.arange(n_draws)
            if n_draws == available_draws
            else (rng or np.random.default_rng()).choice(
                available_draws, size=n_draws, replace=False
            )
        )
        c_sel = c_draws[:, draw_idx]

        cov_row = (
            self.cov_matrix.loc[gene_id].to_numpy(dtype=float)
            if gene_id in self.cov_matrix.index
            else None
        )
        if cov_row is not None and np.isfinite(cov_row).all():
            eta = c_sel[0] + cov_row @ c_sel[1:]
        else:
            if self._fallback_projection_usable():
                x = self._fallback_covariates([gene_id]).to_numpy()[0]
                eta = (
                    c_sel[0]
                    + x @ c_sel[1:]
                    + float(
                        self._fallback_shift_terms([gene_id]).iloc[0]
                    )
                )
            else:
                eta = np.zeros(n_draws)
        if include_delta and self._rg_delta_intercept is not None:
            # See compute_channel_mu_gs's docstring: a
            # separate_c="intercept" fit puts the non-synonymous
            # channel's own intercept here rather than in `c`, and
            # it is large (13-18% on real cohorts) -- omitting it
            # would silently bias every draw.
            delta_draws = az.extract(
                self.cov_effects_posteriors,
                var_names=["delta_intercept"],
            ).values
            eta = eta + delta_draws[draw_idx]
        return np.exp(eta), n_draws

    def _channel_opportunity(self, channel):
        """Opportunity table (genes x 96 types) of one gamma channel.

        The table :meth:`_channel_baseline` builds that channel's
        baseline from: ``syn`` and ``nonsyn`` are the dataset's own,
        the parts are summed as :data:`GAMMA_CHANNELS` lists them.
        """
        if channel not in GAMMA_CHANNELS:
            raise ValueError(
                f"Unknown channel {channel!r}; expected one of "
                f"{sorted(GAMMA_CHANNELS)}."
            )
        if channel == "syn":
            return self.dataset.contexts_by_gene_syn
        if channel == "nonsyn":
            return self.dataset.contexts_by_gene_nonsyn
        total = None
        for part in GAMMA_CHANNELS[channel]:
            table = getattr(
                self.dataset, f"contexts_by_gene_{part}", None
            )
            if table is None:
                raise ValueError(
                    f"The dataset has no opportunity table for {part!r}."
                )
            total = (
                table
                if total is None
                else total.add(table, fill_value=0.0)
            )
        return total

    def _type_weights(self, channel_table, gene_id):
        """Per-type weights ``w_tau`` of one gene on one channel.

        The gene's channel baseline is linear in the type rates,
        ``mu_bar^j_g = sum_tau w_tau mu_bar^j_tau``; the weights are
        read off :func:`estimate_mus.compute_mu_g_channel_per_tumor`
        applied to the identity, so they follow it exactly (the
        denominators, the germline mask's ``type_opportunity``, and
        tau-independence alike).
        """
        from .constants import canonical_types_order
        from .estimate_mus import compute_mu_g_channel_per_tumor

        if self._assay_groups() is not None:
            raise NotImplementedError(
                "Per-type weights (spectrum_draws) are not implemented "
                "with assays: each assay has its own."
            )
        identity = pd.DataFrame(
            np.eye(len(canonical_types_order)),
            index=canonical_types_order,
            columns=canonical_types_order,
        )
        weights = compute_mu_g_channel_per_tumor(
            mu_taus=identity,
            channel_contexts_by_gene=channel_table,
            contexts_by_gene=self.dataset.contexts_by_gene,
            prob_g_tau_tau_independent=self.prob_g_tau_tau_independent,
            type_opportunity=getattr(
                self.dataset, "type_opportunity", None
            ),
        )
        return weights.loc[gene_id]

    def _spectrum_dirichlet(self):
        """Each tumor's burden and hybrid-spectrum Dirichlet parameters.

        The hybrid spectrum (:mod:`spectrum_shrinkage`)
        ``pi_j = (n_j + kappa_2 q_j) / (n_j. + kappa_2)`` is the
        posterior mean of ``Dirichlet(kappa_2 q_j + n_j)``, whose
        parameters are therefore ``a_j = pi_j (n_j. + kappa_2)``:
        ``pi_j`` is read off ``mu_taus`` (rows over their sums, the
        burdens ``ell_j``) and ``n_j.`` recounted from the dataset's
        passenger calls, as the baseline counted them. Since
        ``a_j - n_j = kappa_2 q_j >= 0``, a negative difference
        means the calls changed after the baselines were built, and
        raises.

        Returns ``(ell, dirichlet)``: a Series over tumors and a tumors x
        types frame (NaN rows for a tumor with no rate). Cached for
        the session.
        """
        cache = self.__dict__.get("_spectrum_dirichlet_cache")
        if cache is not None:
            return cache
        from .constants import canonical_types_order
        from .spectrum_shrinkage import (
            SpectrumShrinkage,
            passenger_calls,
            type_counts,
        )

        shrinkage = SpectrumShrinkage.from_dict(
            self._baseline_spectrum_shrinkage
        )
        if shrinkage is None or shrinkage.kappa_2 is None:
            raise ValueError(
                "Spectrum draws need baselines built on the hybrid "
                "spectrum (a kappa_2); this model's are not."
            )
        if self._mu_taus is None or isinstance(self._mu_taus, dict):
            raise ValueError(
                "Spectrum draws need a signature-summed mu_taus."
            )
        mu_taus = self._mu_taus[canonical_types_order].astype(float)
        ell = mu_taus.sum(axis=1)
        pi = mu_taus.div(ell.where(ell > 0), axis=0)
        counts = type_counts(
            passenger_calls(self.dataset.mutation_db),
            mu_taus.index,
            canonical_types_order,
        )
        concentration = counts.sum(axis=1) + shrinkage.kappa_2
        dirichlet = pi.mul(concentration, axis=0)
        prior = (dirichlet - counts).to_numpy()
        tolerance = 1e-6 * (1.0 + counts.to_numpy())
        if (
            prior[ell.to_numpy() > 0] < -tolerance[ell.to_numpy() > 0]
        ).any():
            raise ValueError(
                "A tumor's passenger calls exceed its hybrid "
                "spectrum's pseudo-counts: the calls changed after "
                "the baselines were built. Recompute mu_taus first."
            )
        self.__dict__["_spectrum_dirichlet_cache"] = (ell, dirichlet)
        return ell, dirichlet

    def _spectrum_baseline_draws(self, weights, n_draws, rng):
        """Baseline draws with each tumor's spectrum drawn.

        ``sum_tau w_tau ell_j pi^(d)_jtau`` with ``pi^(d)_j ~
        Dirichlet(a_j)`` (:meth:`_spectrum_dirichlet`), drawn
        independently across tumors and draws. Exact, and cheap for a
        variant: a Dirichlet is normalized Gamma variates, and the
        types with no weight are pooled into one Gamma (the
        Dirichlet's aggregation property), so only the weighted types
        are drawn one by one.

        Returns an ``(n_draws, n_tumors)`` frame, columns the tumors
        of ``mu_taus``; zero for a tumor with no rate.
        """
        ell, dirichlet = self._spectrum_dirichlet()
        w = (
            weights.reindex(dirichlet.columns)
            .fillna(0.0)
            .to_numpy(float)
        )
        used = w != 0
        a = dirichlet.to_numpy(float)
        a_used = a[:, used]
        a_rest = np.where(np.isnan(a), 0.0, a)[:, ~used].sum(axis=1)
        w_used = w[used]
        out = np.zeros((n_draws, len(dirichlet)))
        for j, burden in enumerate(ell.to_numpy(float)):
            if not burden > 0:
                continue
            g = rng.gamma(a_used[j], size=(n_draws, used.sum()))
            rest = (
                rng.gamma(a_rest[j], size=n_draws)
                if a_rest[j] > 0
                else 0.0
            )
            out[:, j] = burden * (g @ w_used) / (g.sum(axis=1) + rest)
        return pd.DataFrame(out, columns=dirichlet.index)

    def _r_g_draws_for_gene(self, gene_id, r_g_variant, n_draws, rng):
        """``r_g`` draws for one gene, or ``None`` for ``"none"``.

        Shared by :meth:`compute_mu_g_posterior_draws` and
        :meth:`compute_mu_m_posterior_draws` -- ``r_g`` is a
        gene-level correction with no type-level granularity, so a
        variant uses exactly the same draws as its gene.
        """
        if r_g_variant == "none":
            return None

        from .estimate_rg import (
            r_g_draws_for_evaluation,
            r_g_draws_production,
        )

        if self._rg_statistics is None or self._rg_theta is None:
            raise ValueError(
                "No r_g fit available. Call "
                "estimate_channel_rg_cov_effects() first."
            )
        stats = self._rg_statistics_with_fallback()
        if gene_id not in stats["genes"]:
            hint = (
                " It has no covariates, and this model has no "
                "fallback r_g statistics -- it was fitted before they "
                "existed; call compute_rg_fallback_statistics() with "
                "the fit's excluded_samples."
                if self._rg_fallback_statistics is None
                and gene_id in self.covariate_fallback_genes
                else ""
            )
            raise ValueError(
                f"Gene ID {gene_id!r} was not part of the r_g "
                f"fit's gene set.{hint}"
            )
        expected_silent, expected_non_silent = self._rg_expectations(
            include_fallback=True
        )
        if r_g_variant == "production":
            r_g_draws = r_g_draws_production(
                counts_silent=stats["counts_silent"].loc[[gene_id]],
                counts_non_silent=stats["counts_non_silent"].loc[
                    [gene_id]
                ],
                expected_silent=expected_silent.loc[[gene_id]],
                expected_non_silent=expected_non_silent.loc[
                    [gene_id]
                ],
                theta=self.rg_theta,
                n_draws=n_draws,
                rng=rng,
            )[gene_id]
        else:
            r_g_draws = r_g_draws_for_evaluation(
                counts_silent=stats["counts_silent"].loc[[gene_id]],
                expected_silent=expected_silent.loc[[gene_id]],
                theta=self.rg_theta,
                n_draws=n_draws,
                rng=rng,
            )[gene_id]
        return r_g_draws.to_numpy()

    def compute_mu_m_posterior_draws(
        self,
        variant,
        r_g_variant="none",
        n_draws=None,
        rng=None,
        spectrum_draws=False,
    ):
        """Per-tumor rate draws of one variant, per assay.

        :meth:`_compute_mu_m_posterior_draws_single` for each assay's
        tumors. A draw is one stage-1 sample shared by every tumor, so
        every assay replays the same random stream (the generator's
        state is reset before each), and the draws join column-wise.
        """
        if self._assay_groups() is None:
            return self._compute_mu_m_posterior_draws_single(
                variant, r_g_variant, n_draws, rng, spectrum_draws
            )
        if spectrum_draws:
            raise NotImplementedError(
                "spectrum_draws is not implemented with assays."
            )
        if rng is None:
            rng = np.random.default_rng()
        state = rng.bit_generator.state

        def one():
            rng.bit_generator.state = state
            return self._compute_mu_m_posterior_draws_single(
                variant, r_g_variant, n_draws, rng, spectrum_draws
            )

        return self._by_assay(one)

    def _compute_mu_m_posterior_draws_single(
        self,
        variant,
        r_g_variant="none",
        n_draws=None,
        rng=None,
        spectrum_draws=False,
    ):
        """Per-tumor mu posterior draws for one variant's rate.

        The variant-level analog of
        :meth:`compute_mu_g_posterior_draws`. ``mu_ms`` is
        ``mu_gs``'s per-type slice (see :meth:`_compute_mu_g_taus`)
        run through a deterministic opportunity-fraction transform
        (:func:`estimate_mus.compute_mu_m_per_tumor`) -- nothing in
        that transform is itself MCMC-fit, so the same per-gene
        covariate-scale draws (and ``r_g`` draws, shared across a
        gene's variants) that drive
        :meth:`compute_mu_g_posterior_draws` drive this too, just
        multiplied by each mutation type's fixed opportunity share
        (``1 / n^{nonsyn}_{g,tau}``, the non-synonymous channel's own
        opportunities; ``1 / n^{syn}_{g,tau}`` and no
        ``delta_intercept`` for a synonymous variant) instead of
        summed into the gene total.

        Only meaningful for a channel-split model: the draws use the
        variant's own consequence channel, which a merged model does
        not have (unlike
        :meth:`compute_mu_g_posterior_draws`, which also works for a
        non-channel model).

        Parameters
        ----------
        variant : str
            Variant identifier (e.g. ``"BRAF p.V600E"``), matching
            ``dataset.variant_db``'s index.
        r_g_variant, n_draws, rng, spectrum_draws
            As in :meth:`compute_mu_g_posterior_draws`; with
            ``spectrum_draws`` the variant's route types are drawn
            jointly from each tumor's Dirichlet.

        Returns
        -------
        pd.DataFrame
            Shape ``(n_draws, n_tumors)``.

        Raises
        ------
        ValueError
            If the variant can't be resolved, the model isn't
            channel-split, or (as in
            :meth:`compute_mu_g_posterior_draws`) no posterior/r_g
            fit is available.
        NotImplementedError
            After a ``separate_c=True`` fit, or for a
            signature-separated ``mu_taus`` (not currently
            exercised by this project's channel_dep pipeline).
        """
        if r_g_variant not in ("none", "production", "evaluation"):
            raise ValueError(
                "r_g_variant must be 'none', 'production', or "
                f"'evaluation' -- got {r_g_variant!r}. There is "
                "deliberately no other default: the production "
                "variant partly absorbs selection and would bias a "
                "downstream gamma estimate downward."
            )
        if self.cov_effects_posteriors is None:
            raise ValueError(
                "No covariate-effect posterior available. Call "
                "estimate_channel_rg_cov_effects(sample='full') (or "
                "an integer draw count) first."
            )
        if not self.has_channel_base_mus():
            raise ValueError(
                "compute_mu_m_posterior_draws requires a "
                "channel-split model (call "
                "compute_channel_base_mus() first) -- the draws use "
                "a variant's own consequence channel, which a merged "
                "model does not have."
            )
        if self.cov_matrix is None:
            raise ValueError("Covariate matrix is None.")
        if isinstance(self._mu_taus, dict):
            raise NotImplementedError(
                "compute_mu_m_posterior_draws does not support a "
                "signature-separated mu_taus."
            )
        if self.dataset._variant_db is None:
            raise ValueError(
                "Variant database not loaded. Call "
                "dataset.generate_variant_db() or load_dataset() "
                "first."
            )
        if variant not in self.dataset.variant_db.index:
            raise ValueError(
                f"Variant {variant!r} not found in the variant "
                "database."
            )

        from .constants import extract_context
        from .estimate_mus import (
            compute_mu_g_channel_per_tumor,
            route_weights_of,
            variant_site_denominators,
        )

        row = self.dataset.variant_db.loc[variant]
        gene_id = row["ensembl_gene_id"]
        mut_types = row["mut_types"]
        # Same route weights as compute_mu_m_per_tumor: under site
        # weights a route's rate is its type's per-unit rate times its
        # site's weight. Leaving them out centres the draws on the
        # unweighted rate, off mu_ms by the weight (up to ~1.9x).
        weights = route_weights_of(
            mut_types, row.get("route_weights")
        )
        if isinstance(mut_types, str):
            mut_types = [mut_types]

        # Same channel as compute_mu_ms: a synonymous variant takes
        # the synonymous channel, with no delta_intercept.
        labels = self._silent_variant_labels()
        if variant in labels["esyn"]:
            silent, channel_table = (
                True,
                self.dataset.contexts_by_gene_esyn,
            )
        elif variant in labels["syn"]:
            silent, channel_table = (
                True,
                self.dataset.contexts_by_gene_syn,
            )
        else:
            silent = False
            channel_table = self.dataset.contexts_by_gene_nonsyn
        scale, n_draws = self._covariate_scale_draws(
            gene_id,
            n_draws=n_draws,
            rng=rng,
            include_delta=not silent,
        )

        contexts_by_gene = self.dataset.contexts_by_gene
        # Same divisor as compute_mu_ms: the channel's own
        # opportunities for each type (tau-independent redistribution
        # included), so these draws stay centred on mu_ms.
        denominators = variant_site_denominators(
            contexts_by_gene,
            opportunity_by_type=channel_table,
            prob_g_tau_tau_independent=self.prob_g_tau_tau_independent,
        )

        # The placement mode multiplies each coding route per tumor,
        # exactly as compute_mu_ms does.
        placement = self._placement_context()
        route_contexts = [16] * len(mut_types)
        if placement is not None:
            if spectrum_draws:
                raise NotImplementedError(
                    "spectrum_draws is not implemented with a "
                    "placement context factor."
                )
            ctx = self._variants_with_route_contexts(
                self.dataset.variant_db.loc[[variant]]
            )["route_contexts"].iat[0]
            if isinstance(ctx, (list, tuple, np.ndarray)) and len(
                ctx
            ) == len(mut_types):
                route_contexts = [int(c) for c in ctx]
            variant_channel = (
                row["channel"] if "channel" in row.index else "mis"
            )

        total = None
        tumor_index = None
        route_coefficients = {}
        for tau, weight, route_context in zip(
            mut_types, weights, route_contexts
        ):
            context = extract_context(tau)
            if (
                gene_id not in contexts_by_gene.index
                or context not in contexts_by_gene.columns
            ):
                continue
            n_context = denominators.at[gene_id, tau]
            if not n_context:
                continue

            baseline_g_tau = compute_mu_g_channel_per_tumor(
                mu_taus=self._mu_taus,
                channel_contexts_by_gene=channel_table,
                contexts_by_gene=self.dataset.contexts_by_gene,
                prob_g_tau_tau_independent=(
                    self.prob_g_tau_tau_independent
                ),
                separate_per_tau=[tau],
                type_opportunity=getattr(
                    self.dataset, "type_opportunity", None
                ),
            )[tau].loc[gene_id]

            route_coefficients[tau] = (
                route_coefficients.get(tau, 0.0) + weight / n_context
            )
            contribution = scale[:, None] * (
                weight
                * baseline_g_tau.to_numpy()[None, :]
                / n_context
            )
            if placement is not None:
                contribution = (
                    contribution
                    * placement.multipliers(
                        [variant_channel],
                        [gene_id],
                        [tau],
                        [route_context],
                        tumors=list(baseline_g_tau.index),
                    )[0][None, :]
                )
            total = (
                contribution
                if total is None
                else total + contribution
            )
            tumor_index = baseline_g_tau.index

        if total is None:
            raise ValueError(
                f"Variant {variant!r}: none of its mutation type(s) "
                "resolved to a valid (gene, context) opportunity -- "
                "cannot compute a rate."
            )

        if spectrum_draws:
            # The same sum, with each tumor's type rates drawn: the
            # route's per-type weight is its gene's channel weight
            # w_tau times the route's own weight over n_context.
            if rng is None:
                rng = np.random.default_rng()
            type_weights = self._type_weights(channel_table, gene_id)
            spectrum_baseline = self._spectrum_baseline_draws(
                pd.Series(
                    {
                        tau: type_weights[tau] * coefficient
                        for tau, coefficient in route_coefficients.items()
                    }
                ),
                n_draws,
                rng,
            )[tumor_index]
            total = scale[:, None] * spectrum_baseline.to_numpy()

        mu_draws = pd.DataFrame(total, columns=tumor_index)

        r_g_draws = self._r_g_draws_for_gene(
            gene_id, r_g_variant, n_draws, rng
        )
        if r_g_draws is not None:
            mu_draws = mu_draws.mul(r_g_draws, axis=0)

        return mu_draws

    def _resolve_covariate_bounds(
        self, coeffs_shape, lower_value, upper_value
    ):
        """Broadcast configured bounds to match coefficient shape."""
        upper_array = None
        if upper_value is not None:
            upper_array = self._broadcast_bounds_value(
                upper_value, coeffs_shape
            )
        else:
            logger.warning(
                "upper_bounds_c was None; skipping bounds proximity "
                "checks."
            )
            return None, None

        if lower_value is None:
            lower_array = (
                -upper_array if upper_array is not None else None
            )
        else:
            lower_array = self._broadcast_bounds_value(
                lower_value, coeffs_shape
            )

        if lower_array is None or upper_array is None:
            logger.warning(
                "Unable to broadcast coefficient bounds to shape %s; "
                "skipping boundary proximity checks.",
                coeffs_shape,
            )
        return lower_array, upper_array

    def _broadcast_bounds_value(self, value, shape):
        """Broadcast a bounds value to the coefficient shape."""
        if isinstance(value, (pd.Series, pd.DataFrame)):
            value = value.to_numpy()
        arr = np.asarray(value, dtype=float)
        try:
            return np.broadcast_to(arr, shape)
        except ValueError:
            logger.warning(
                "Could not broadcast bounds %s to shape %s",
                arr,
                shape,
            )
            return None

    def _warn_if_near_bounds(
        self,
        lower_candidate,
        upper_candidate,
        lower_bounds,
        upper_bounds,
        tol,
        mode_desc,
    ):
        """Warn if coefficients or HDIs are close to parameter bounds."""
        if lower_bounds is None or upper_bounds is None:
            return

        expected_size = int(np.prod(lower_bounds.shape))
        flat_labels = self._coefficient_labels(lower_bounds.shape)

        lower_candidate = np.asarray(lower_candidate, dtype=float)
        upper_candidate = np.asarray(upper_candidate, dtype=float)

        if lower_candidate.size != expected_size:
            logger.warning(
                "Expected %d lower-side values for bounds check but "
                "got %d; skipping.",
                expected_size,
                lower_candidate.size,
            )
            return
        if upper_candidate.size != expected_size:
            logger.warning(
                "Expected %d upper-side values for bounds check but "
                "got %d; skipping.",
                expected_size,
                upper_candidate.size,
            )
            return

        lower_candidate = lower_candidate.reshape(lower_bounds.shape)
        upper_candidate = upper_candidate.reshape(upper_bounds.shape)

        lower_mask = (
            np.isfinite(lower_candidate)
            & np.isfinite(lower_bounds)
            & ((lower_candidate - lower_bounds) <= tol)
        )
        upper_mask = (
            np.isfinite(upper_candidate)
            & np.isfinite(upper_bounds)
            & ((upper_bounds - upper_candidate) <= tol)
        )

        near_lower = np.flatnonzero(lower_mask.ravel())
        near_upper = np.flatnonzero(upper_mask.ravel())

        messages = []
        if near_lower.size:
            labels = ", ".join(flat_labels[i] for i in near_lower)
            messages.append(f"lower bounds ({labels})")
        if near_upper.size:
            labels = ", ".join(flat_labels[i] for i in near_upper)
            messages.append(f"upper bounds ({labels})")

        if messages:
            warn_msg = (
                f"{mode_desc} are within {tol:.3g} of the parameter "
                f"bounds for {', '.join(messages)}. "
                "Consider rerunning estimate_cov_effects() with "
                "adjusted lower_bounds_c/upper_bounds_c."
            )
            log_fn = getattr(logger, "warming", logger.warning)
            log_fn(warn_msg)

    def _coefficient_labels(self, shape):
        """Return human-readable labels for coefficients."""
        covariate_labels = ["intercept"] + list(self.covariate_names)

        if len(shape) == 1:
            labels = []
            for idx in range(shape[0]):
                if idx < len(covariate_labels):
                    labels.append(covariate_labels[idx])
                else:
                    labels.append(f"c[{idx}]")
            return labels

        if len(shape) == 2:
            signature_labels = self._signature_labels(shape[0])
            labels = []
            for sig_idx, sig_label in enumerate(signature_labels):
                for coef_idx in range(shape[1]):
                    if coef_idx < len(covariate_labels):
                        coef_label = covariate_labels[coef_idx]
                    else:
                        coef_label = f"c[{coef_idx}]"
                    labels.append(f"{sig_label}:{coef_label}")
            return labels

        total = int(np.prod(shape))
        return [f"c[{i}]" for i in range(total)]

    def _signature_labels(self, n_signatures):
        """Return signature labels if base_mus are signature-specific."""
        if isinstance(self._base_mus, dict):
            signature_names = list(self._base_mus.keys())
            if len(signature_names) == n_signatures:
                return signature_names
        return [f"signature_{i}" for i in range(n_signatures)]

    @record_call
    def estimate_passenger_genes_r2(
        self,
        sample_weights=None,
        excluded_samples=None,
        target="any",
        gene_scaling=None,
        genes=None,
        return_per_gene=False,
    ):
        """Estimate R² for passenger gene mutation frequency predictions.

        This method evaluates model performance on passenger genes
        by comparing predicted mutation frequency (number of samples
        with mutations per gene) with observed frequency. Passenger
        genes are those not in the Cancer Gene Census, which are
        assumed to be under neutral selection.

        The R² metric quantifies how well the model's predicted
        mutation rates explain the observed mutation frequency across
        passenger genes (gene-level evaluation).

        If `mu_gs` have not been computed yet, this method
        automatically calls `compute_mu_gs()` first. For models
        without covariates, an info message is logged to indicate
        that baseline mutation rates are being used.

        The result is stored in `self.passenger_genes_r2`.

        Parameters
        ----------
        sample_weights : pd.Series or None, default None
            Optional per-sample weight (indexed by
            ``Tumor_Sample_Barcode``, matching `genes_present`'s
            columns), applied to both the observed and expected sums
            before computing R². Default (None) weights every sample
            equally (today's behavior). Intended for samples flagged
            by :mod:`sample_qc` as lower-confidence, rather than
            dropping them outright -- see `excluded_samples` for that.
            Samples missing from `sample_weights` get weight 1.
        excluded_samples : collection of str or None, default None
            Sample barcodes to exclude entirely from both sums before
            computing R² (e.g. samples flagged by
            :func:`sample_qc.combine_sample_flags`, when dropping
            rather than downweighting). Applied before
            `sample_weights`.
        target : {"any", "non_silent", "non_silent_counts"}, default "any"
            Which observation to score against.

            - ``"any"`` (default, today's behavior): "gene mutated at
              all", i.e. `dataset.genes_present`, predicted from the
              merged `mu_gs`.
            - ``"non_silent"``: only non-silent mutations, i.e.
              `dataset.genes_present_non_silent`, predicted from the
              **non-synonymous channel's** rates
              (:meth:`compute_channel_mu_gs`) rather than the merged
              ones -- predicting a non-silent target from a total rate
              would be biased high by construction.

            - ``"non_silent_counts"``: the same channel, but scored
              on mutation *counts* rather than presence --
              `dataset.genes_counts_non_silent` against
              ``Σ_j μ_g^(nonsyn,j)``, with **no** ``1 - exp(-μ)``
              step, since a count target has no censoring. This is
              the headline for a Poisson (count) fit; using the
              presence formula on it would cap every gene's
              prediction at the number of samples and bias exactly
              the high-rate genes the target exists to measure.

            The presence targets are not interchangeable: ≈25% of
            presence events in the "any" target involve a silent
            mutation, which is exactly the part any silent-driven
            per-gene correction can leak into. Report the non-silent
            number whenever the model being scored has seen silent
            counts, and match the target to the likelihood the model
            was fit with.
        gene_scaling : pd.Series or None, default None
            Optional per-gene multiplier applied to the rates before
            scoring -- in practice, a ``r_g``. Genes absent from it
            get 1.0.

            There is deliberately no "use r_g" flag: the caller passes
            the ``r_g`` it means, and the two constructors are named
            so the choice is legible at the call site --
            ``gene_scaling=model.compute_r_g_for_evaluation()`` for a
            reportable R², ``compute_r_g_production()`` for the
            published rates. A scaled result is **not stored** in any
            attribute, only returned, so it can never be mistaken for
            the model's own unscaled R².
        genes : collection of str or pd.Index or None, default None
            Ensembl gene IDs to restrict scoring to, intersected with
            the usual passenger-gene set. Use together with
            ``train_genes`` on :meth:`estimate_cov_effects` (or the
            channel-model equivalent) to fit on a disjoint training
            gene set and score here on the held-out genes, for
            gene-level cross-validation (see :func:`cross_validation.
            gene_cv_passenger_r2`).
        return_per_gene : bool, default False
            If True, also return the per-gene observed/expected pair
            the R² is computed from. Needed to compare two models with
            anything better than a handful of fold-level R² values --
            see the Returns section.

        Returns
        -------
        float
            R² score (coefficient of determination) for passenger
            genes. Values range from -∞ to 1, where:
            - 1.0: Perfect predictions
            - 0.0: Model performs as well as predicting the mean
            - < 0: Model performs worse than predicting the mean
        pandas.DataFrame
            Only when ``return_per_gene`` is True: gene-indexed
            ``observed``/``expected`` columns, the two vectors the R²
            summarises. Use these rather than fold-level R² when
            testing whether one model beats another: k-fold CV gives
            only k numbers, and its folds share training data, so a
            t-test over them is both low-powered and anti-conservative.
            Per-gene residuals give ~10^4 observations instead --
            though genes are *not* independent (this pipeline's
            covariates carry real megabase-scale spatial
            autocorrelation), so resample genomic blocks, not
            individual genes.

        Raises
        ------
        ValueError
            If base_mus have not been computed (needed to compute
            mu_gs if not already available). Call compute_base_mus()
            first.
        ValueError
            If genes_present has not been computed in the dataset.
            Call dataset.compute_gene_presence() first.

        Notes
        -----
        **Method:**

        1. Identify passenger genes using Cancer Gene Census
        2. Restrict mu_gs and genes_present to passenger genes only
        3. For each passenger gene, sum observed presence across all
           samples:
           present_sum_g = Σ_j I[gene g mutated in sample j]
        4. For each passenger gene, compute expected number of samples
           where the gene is mutated:
           expected_g = Σ_j (1 - exp(-μ_g^(j)))
        5. Compute R² between expected_g and present_sum_g across all
           passenger genes

        **Interpretation:**

        High R² (close to 1) indicates the model's predicted
        mutation rates accurately capture the observed mutation
        frequency (number of samples with mutations) for individual
        passenger genes. Low or negative R² suggests poor model fit.

        This gene-level evaluation assesses whether the model
        correctly predicts which genes are mutated more frequently
        across samples. Since passenger genes are assumed to be
        under neutral selection (not positively or negatively
        selected), they provide a clean test set for evaluating the
        mutation rate model without confounding selection effects.

        **Typical workflow:**

        1. Compute baseline mutation rates:
            >>> model.compute_mu_taus()
            >>> model.compute_base_mus()

        2. (Optional) Estimate covariate effects:
            >>> model.estimate_cov_effects()  # Also computes R²

        3. Evaluate model performance (if not done by estimate_cov_effects):
            >>> r2 = model.estimate_passenger_genes_r2()
            >>> print(f"Passenger genes R²: {r2:.4f}")

        Note: You don't need to explicitly call `compute_mu_gs()`
        before this method, as it will be called automatically if
        needed.

        Examples
        --------
        >>> # Evaluate baseline model (no covariates)
        >>> model_no_cov = Model(dataset, None)
        >>> model_no_cov.compute_mu_taus()
        >>> model_no_cov.compute_base_mus()
        >>> # No need to call compute_mu_gs(), it's automatic
        >>> r2_baseline = model_no_cov.estimate_passenger_genes_r2()
        >>> print(f"Baseline R²: {r2_baseline:.4f}")
        >>>
        >>> # Evaluate model with covariates
        >>> model_with_cov = Model(dataset)
        >>> model_with_cov.assign_cov_matrix(cov_matrix)
        >>> model_with_cov.compute_mu_taus()
        >>> model_with_cov.compute_base_mus()
        >>> # estimate_cov_effects() automatically computes R²
        >>> model_with_cov.estimate_cov_effects()
        >>> r2_with_cov = model_with_cov.passenger_genes_r2  # Already set
        >>> print(f"With covariates R²: {r2_with_cov:.4f}")
        >>> print(f"Improvement: {r2_with_cov - r2_baseline:.4f}")
        >>>
        >>> # Compare multiple models
        >>> models = {
        ...     'baseline': model_no_cov,
        ...     'mrt': model_mrt,
        ...     'mrt+gexp': model_mrt_gexp}
        >>> for name, model in models.items():
        ...     r2 = model.estimate_passenger_genes_r2()
        ...     print(f"{name}: R² = {r2:.4f}")

        See Also
        --------
        compute_mu_gs : Must be called first to compute mutation rates
        estimate_presence.filter_passenger_genes_ensembl : Identifies
            passenger genes
        """
        from sklearn.metrics import r2_score

        from .estimate_presence import filter_passenger_genes_ensembl

        if target not in (
            "any",
            "non_silent",
            "non_silent_counts",
        ):
            raise ValueError(
                f"Unknown target {target!r}; expected 'any', "
                "'non_silent' or 'non_silent_counts'."
            )

        # Check if mu_gs need to be computed
        if self._mu_gs is None:
            # Check if this is a model without covariates
            if self.cov_matrix is None:
                logger.info(
                    "Model has no covariate matrix. Computing mu_gs "
                    "with baseline mutation rates only (no covariate "
                    "effects)."
                )

            # Ensure base_mus are available
            if self._base_mus is None:
                raise ValueError(
                    "Baseline mutation rates (base_mus) not computed. "
                    "Call compute_base_mus() first."
                )

            # Compute mu_gs
            self.compute_mu_gs()

        # Ensure the observation matrix this target scores against
        # has been computed
        if target == "any":
            if self.dataset._genes_present is None:
                raise ValueError(
                    "Gene presence matrix not computed in dataset. "
                    "Call dataset.compute_gene_presence() first."
                )
            observed_source = self.dataset.genes_present
            rates = self._mu_gs
        elif target == "non_silent":
            if self.dataset._genes_present_non_silent is None:
                raise ValueError(
                    "Non-silent gene presence matrix not computed in "
                    "dataset. Call "
                    "dataset.compute_gene_presence_non_silent() "
                    "first."
                )
            observed_source = self.dataset.genes_present_non_silent
            # Score the non-silent target against the non-silent
            # channel's own rate, not the merged one.
            rates = self.compute_channel_mu_gs("nonsyn")
        else:  # non_silent_counts
            if self.dataset._genes_counts_non_silent is None:
                raise ValueError(
                    "Non-silent gene count matrix not computed in "
                    "dataset. Call "
                    "dataset.compute_gene_counts_channels() first."
                )
            observed_source = self.dataset.genes_counts_non_silent
            rates = self.compute_channel_mu_gs("nonsyn")

        if gene_scaling is not None:
            rates = rates.mul(
                gene_scaling.reindex(rates.index, fill_value=1.0),
                axis=0,
            )

        # Identify passenger genes
        passenger_gene_ids = filter_passenger_genes_ensembl(
            rates.index
        )

        # Optionally restrict to a caller-supplied gene set
        # (gene-level cross-validation test fold; see genes above).
        # filter_passenger_genes_ensembl returns a numpy.ndarray, not
        # a pd.Index, so wrap before intersecting.
        if genes is not None:
            passenger_gene_ids = pd.Index(
                passenger_gene_ids
            ).intersection(pd.Index(genes))

        # Restrict to passenger genes. genes_present's crosstab is
        # built only from genes that appear at least once in the
        # mutation database, so under gene_universe="wes_target"
        # mu_gs.index can include genes absent from genes_present --
        # by construction, genes never observed as mutated in this
        # cohort (not an unknown/missing state), so their observed
        # presence is 0 in every sample, not a lookup error.
        mu_gs_passenger = rates.loc[passenger_gene_ids]
        genes_present_passenger = observed_source.reindex(
            passenger_gene_ids, fill_value=0
        )

        # A NaN rate is always a bug (most often a cov_matrix with NaN
        # rows for genes that have no covariates, whose exp(η) then
        # poisons mu_gs), and it fails *silently* below: pandas'
        # `.sum()` skips NaN, so such a gene is scored as expecting 0
        # mutations rather than raising. Caught the hard way while
        # reproducing a saved COAD fit locally -- it cost 0.08 of R²
        # with no error anywhere.
        n_nan = int(mu_gs_passenger.isna().values.sum())
        if n_nan:
            n_genes = int(mu_gs_passenger.isna().any(axis=1).sum())
            raise ValueError(
                f"{n_nan} NaN rate(s) across {n_genes} passenger "
                "gene(s) in the matrix being scored. Summing would "
                "silently treat those genes as expecting 0 mutations "
                "and report a too-low R². The usual cause is a "
                "cov_matrix carrying NaN rows for genes without "
                "covariate data -- drop them before fitting."
            )

        if excluded_samples is not None:
            keep = mu_gs_passenger.columns.difference(
                excluded_samples
            )
            mu_gs_passenger = mu_gs_passenger[keep]
            genes_present_passenger = genes_present_passenger[keep]

        if sample_weights is not None:
            weights = sample_weights.reindex(
                mu_gs_passenger.columns, fill_value=1.0
            )
        else:
            weights = pd.Series(1.0, index=mu_gs_passenger.columns)

        # Sum observed across all samples for each gene -- presence
        # events for the presence targets, mutation counts for the
        # counts target.
        present_sum = genes_present_passenger.mul(
            weights, axis=1
        ).sum(
            axis=1
        )  # Sum over genes

        if target == "non_silent_counts":
            # No censoring in a count target, so no 1 - exp(-μ): the
            # expected number of mutations is the rate itself. Using
            # the presence formula here would cap every gene's
            # prediction at the sample count and bias exactly the
            # high-rate genes the count target exists to measure.
            expected = mu_gs_passenger.mul(weights, axis=1).sum(
                axis=1
            )
        else:
            # Convert mutation rates to presence probabilities and sum
            # across all samples for each gene
            expected = (
                (1 - np.exp(-mu_gs_passenger))
                .mul(weights, axis=1)
                .sum(axis=1)
            )

        # Compute R² between expected and observed
        r2 = r2_score(present_sum, expected)

        # Store result. The targets are kept in separate attributes on
        # purpose: `passenger_genes_r2` is the number every existing
        # caller (and every saved model) already means by "the R²",
        # and silently redefining it depending on the last call's
        # `target` is exactly the kind of ambiguity this evaluation is
        # supposed to remove.
        # A gene_scaling'd number is a different quantity (it
        # depends on which r_g the caller chose), so it is returned
        # and never stored -- nothing downstream can then read it as
        # the model's own R².
        if gene_scaling is None:
            if target == "any":
                self._passenger_genes_r2 = r2
            elif target == "non_silent":
                self._passenger_genes_r2_non_silent = r2
            else:
                self._passenger_genes_r2_non_silent_counts = r2

        if return_per_gene:
            # The per-gene observed/expected pair this R² is computed
            # from. Returned rather than stored: a caller comparing
            # two models needs both vectors side by side, and an
            # attribute would be overwritten by the next call.
            #
            # Aggregating ~15k genes into a single R² throws away the
            # only axis with enough n to test on. Fold-level R² gives
            # 5 numbers; these give one residual per gene, which a
            # block bootstrap over genomic windows can resample --
            # necessary here because gene residuals are spatially
            # correlated (this pipeline's own covariates carry real
            # megabase-scale autocorrelation), so genes are not
            # independent draws.
            per_gene = pd.DataFrame(
                {"observed": present_sum, "expected": expected}
            )
            return r2, per_gene

        return r2

    @record_call
    def aggregate_signatures(
        self, signature_selection, include_other=False
    ):
        """Aggregate signature-separated base_mus into chosen signatures.

        This method allows you to combine multiple related signatures
        (e.g., SBS10a, SBS10b, SBS10c) into aggregate signatures
        (e.g., SBS10), and optionally group all remaining signatures
        into an "other" category.

        The aggregated result replaces self._base_mus. Equivalent to
        passing ``signature_selection``/``include_other`` directly to
        :meth:`Model.__init__`, which calls this method automatically
        as part of construction.

        Parameters
        ----------
        signature_selection : list
            List of signatures to keep/aggregate. Each element can be:

            - **Individual signature** (str): Keep as-is if exact match
              exists, e.g., 'SBS1'

            - **Aggregation pattern** (str): Aggregate all signatures
              starting with this prefix, e.g., 'SBS10' will aggregate
              'SBS10a', 'SBS10b', 'SBS10c', etc.

            - **Tuple of signatures** (tuple or list): Aggregate
              multiple specific signatures into one, e.g.,
              ('SBS1', 'SBS5') or ['SBS1', 'SBS5']
              The aggregated signature will be named by joining with
              '+', e.g., 'SBS1+SBS5'

        include_other : bool, default False
            If True, create an 'other' category containing the sum
            of all signatures not included in signature_selection.

        Returns
        -------
        dict[str, pd.DataFrame]
            Dictionary mapping aggregated signature names to
            DataFrames (genes × samples). This is also stored in
            self._base_mus.

        Raises
        ------
        ValueError
            If base_mus is not signature-dependent (not a dict).
        ValueError
            If base_mus have not been computed.

        Notes
        -----
        **Aggregation logic:**

        1. **Exact matches**: If a signature in signature_selection
           exactly matches a key in base_mus, it's kept as-is.

        2. **Prefix matching**: If a signature doesn't have an exact
           match, all signatures starting with that prefix are
           aggregated. For example, 'SBS10' will aggregate 'SBS10a',
           'SBS10b', 'SBS10c', 'SBS10d', etc.

        3. **Explicit grouping**: Tuples/lists in signature_selection
           explicitly specify which signatures to aggregate together.

        4. **Other category**: If include_other=True, all signatures
           not matched by signature_selection are summed into 'other'.

        **Memory management:**

        This operation modifies self._base_mus in place. The original
        signature-separated base_mus are replaced with the aggregated
        version. If you need to preserve the original, use model.copy()
        first.

        Examples
        --------
        >>> # Basic aggregation
        >>> model.aggregate_signatures(['SBS1', 'SBS5', 'SBS10'])
        >>> # This keeps SBS1, SBS5, and aggregates SBS10a+SBS10b+SBS10c->SBS10
        >>>
        >>> # Explicit grouping of signatures
        >>> model.aggregate_signatures([
        ...     'SBS1',
        ...     'SBS10',
        ...     ('SBS5', 'SBS44')])
        >>> # Result: SBS1, SBS10 (agg), SBS5+SBS44 (agg)
        >>>
        >>> # Include all other signatures
        >>> model.aggregate_signatures(
        ...     ['SBS1', 'SBS5', 'SBS10'],
        ...     include_other=True)
        >>> # Result: SBS1, SBS5, SBS10 (agg), other (all remaining)
        >>>
        >>> # Complex example from main.py
        >>> sig_selection = [
        ...     'SBS5', 'SBS1', 'SBS44', 'SBS10a', 'SBS10b', 'SBS15']
        >>> model.aggregate_signatures(sig_selection)
        >>> model.aggregate_signatures(['SBS10'])  # Further aggregate SBS10a+SBS10b
        >>> # Or in one step:
        >>> sig_selection = ['SBS5', 'SBS1', 'SBS44', 'SBS10', 'SBS15']
        >>> model.aggregate_signatures(sig_selection, include_other=True)

        See Also
        --------
        compute_base_mus : Must be called first with separate_per_sigma=True
        copy : Create a copy before aggregating to preserve original
        """
        # Ensure base_mus have been computed
        if self._base_mus is None:
            raise ValueError(
                "Baseline mutation rates (base_mus) not computed. "
                "Call compute_base_mus() first."
            )

        # Ensure base_mus are signature-dependent
        if not isinstance(self._base_mus, dict):
            raise TypeError(
                "base_mus must be signature-dependent (dict) to "
                "aggregate signatures. Current base_mus is a "
                "DataFrame (signature-independent). "
                "To create signature-separated base_mus, use "
                "model.compute_mu_taus(separate_per_sigma=True) "
                "before compute_base_mus()."
            )

        # Replace base_mus with aggregated version
        self._base_mus = _aggregate_signature_dict(
            self._base_mus,
            signature_selection,
            include_other=include_other,
        )

        return self._base_mus
