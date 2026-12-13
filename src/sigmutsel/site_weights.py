"""Site weights: an opportunity that varies along a gene.

The opportunity counts, for gene ``g``, channel ``h`` and type ``tau``,
the (site, alternate base) pairs where a type-``tau`` substitution can
happen: ``n^h_{g tau} = sum_{(s, a)} w_{s,a}``. So far every weight was
0 or 1 -- the capture territory and the germline mask decide which
pairs are observable. This module lets a weight be any positive
number, a product of a few per-cohort factors of the site,

    w_{s,a} = u[distance bin of s] * v[substitution class of (s, a),
                                        strand of s],

fitted once per cohort on passenger calls. ``u`` captures detection
along the exon (calls near exon junctions, and in long exon cores in
some cohorts, sit on less read depth and are called less often);
``v`` captures transcription-strand asymmetry (the 96 types merge a
pyrimidine on the coding strand with one on the template, which
transcription-coupled repair treats differently). ``v`` is normalised
to mean 1 within each substitution class, so it carries asymmetry
only; ``u`` to an expectation-weighted mean of 1.

A site's rate is then ``mu_tau w_{s,a} / D_tau(w)`` with ``D_tau(w)`` the
weighted total, so a variant's rate is multiplied by its routes'
weights, and the per-type denominators renormalise. Nothing else in
the model changes: the weights enter through the opportunity tables
(:func:`channel_universe.compute_channel_opportunity`) and through
per-route weights of each variant (:func:`variant_route_weights`).
"""

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .constants import canonical_types_order

logger = logging.getLogger(__name__)

DIST_EDGES = (3, 10, 20, 40, 70, 120)
DIST_LABELS = (
    "1-3",
    "4-10",
    "11-20",
    "21-40",
    "41-70",
    "71-120",
    ">120",
    "single exon",
)
CLASSES = ("C>A", "C>G", "C>T", "T>A", "T>C", "T>G")
CLASS_OF = np.array(
    [CLASSES.index(t[2:5]) for t in canonical_types_order],
    dtype=np.int64,
)
STRAND_LABELS = tuple(
    f"{c} {s}" for c in CLASSES for s in ("coding", "template")
)
# The elements of the CpG term: C>T with a 3' G (a pyrimidine context,
# so the G of a CpG on either strand).
CPG_CT = np.array(
    [t[2:5] == "C>T" and t[-1] == "G" for t in canonical_types_order]
)


@dataclass
class SiteWeights:
    """Per-cohort factors of the opportunity (see the module docstring).

    ``distance``: one factor per :data:`DIST_LABELS` bin. ``strand``:
    one per class x strand (:data:`STRAND_LABELS`; "coding" = the
    pyrimidine is on the coding strand). ``cpg``: ``(a1, a2)`` of the
    factor ``exp(a1 x + a2 x^2)`` on CpG C>T elements, ``x`` being the
    GC fraction of the site's exon minus 0.5 (CpG C>T depends on
    methylation, which follows the exon's GC); zero (the default) is no
    term at all. ``context``: a ``(96, 16)`` table of pentanucleotide
    factors ``upsilon^ctx(tau, c)``, ``c = 4 * left2 + right2`` the
    outer bases on the pyrimidine strand (:func:`position_context5`),
    the opportunity mode of :mod:`site_context`; None (the default) is
    no term. A site with no readable pentamer takes factor 1.
    """

    distance: np.ndarray = field(default_factory=lambda: np.ones(8))
    strand: np.ndarray = field(default_factory=lambda: np.ones(12))
    pseudo_count: float = 50.0
    n_calls: int = 0
    cpg: np.ndarray = field(default_factory=lambda: np.zeros(2))
    context: np.ndarray | None = None

    def has_cpg(self):
        return bool(np.any(np.asarray(self.cpg) != 0))

    def has_context(self):
        return self.context is not None

    def to_dict(self):
        return {
            "distance": dict(
                zip(DIST_LABELS, map(float, self.distance))
            ),
            "strand": dict(
                zip(STRAND_LABELS, map(float, self.strand))
            ),
            "pseudo_count": float(self.pseudo_count),
            "n_calls": int(self.n_calls),
            "cpg": [float(x) for x in self.cpg],
            "context": (
                None
                if self.context is None
                else np.asarray(self.context, float)
                .round(12)
                .tolist()
            ),
        }

    @classmethod
    def from_dict(cls, d):
        if d is None:
            return None
        return cls(
            distance=np.array(
                [d["distance"][k] for k in DIST_LABELS]
            ),
            strand=np.array([d["strand"][k] for k in STRAND_LABELS]),
            pseudo_count=d.get("pseudo_count", 50.0),
            n_calls=d.get("n_calls", 0),
            cpg=np.array(d.get("cpg", [0.0, 0.0]), dtype=float),
            context=(
                None
                if d.get("context") is None
                else np.array(d["context"], dtype=float)
            ),
        )

    def label(self):
        """Short content hash, for cache paths."""
        import hashlib

        blob = np.concatenate([self.distance, self.strand]).round(6)
        if self.has_cpg():
            blob = np.concatenate(
                [blob, np.asarray(self.cpg).round(6)]
            )
        if self.has_context():
            blob = np.concatenate(
                [blob, np.asarray(self.context).ravel().round(6)]
            )
        return hashlib.sha1(blob.tobytes()).hexdigest()[:10]


def junction_distance(models):
    """Per flat position: distance along the CDS to the nearest junction.

    1 is the base next to an exon-exon junction. Returns ``(dist,
    has_junction)``; positions of genes with one coding exon get a very
    large distance and ``has_junction[gene]`` False.
    """
    gp, g_of = models.gpos, models.gene_of
    n = len(gp)
    pos = np.arange(n)
    junc = (
        (g_of[1:] == g_of[:-1])
        & (gp[1:] >= 0)
        & (gp[:-1] >= 0)
        & (np.abs(gp[1:] - gp[:-1]) != 1)
    )
    big = np.iinfo(np.int64).max
    last = np.full(n, -1, dtype=np.int64)
    last[1:] = np.where(junc, np.arange(n - 1), -1)
    last = np.maximum.accumulate(last)
    d_left = np.where(last >= models.offsets[g_of], pos - last, big)
    nxt = np.full(n, big, dtype=np.int64)
    nxt[:-1] = np.where(junc, np.arange(n - 1), big)
    nxt = np.minimum.accumulate(nxt[::-1])[::-1]
    ok = (nxt < n) & (g_of[np.minimum(nxt, n - 1)] == g_of)
    d_right = np.where(ok, nxt + 1 - pos, big)
    has_junction = np.zeros(len(models.selection), dtype=bool)
    has_junction[g_of[:-1][junc]] = True
    return np.minimum(d_left, d_right), has_junction


def distance_bin(dist, has_junction_of_position):
    """Bin index into :data:`DIST_LABELS`."""
    b = np.searchsorted(DIST_EDGES, dist, side="left")
    b = np.minimum(b, len(DIST_EDGES))
    return np.where(has_junction_of_position, b, len(DIST_LABELS) - 1)


def position_bins(models):
    """Distance bin and strand orientation of every flat position."""
    dist, has_junction = junction_distance(models)
    dbin = distance_bin(dist, has_junction[models.gene_of]).astype(
        np.int8
    )
    orient = np.isin(models.codes, [0, 2]).astype(
        np.int8
    )  # A/G: template
    return dbin, orient


def position_gc(models):
    """Exon GC fraction minus 0.5 at every flat position (0 for padding)."""
    from .capture import exon_gc, exon_index

    exon = exon_index(models)
    gc = exon_gc(models, exon)
    out = np.zeros(len(models.codes))
    coding = exon >= 0
    out[coding] = gc[exon[coding]] - 0.5
    return out


_CONTEXT5_CACHE = {}


def genomic_context5(genome_dir, chrom, gpos, chunk=5_000_000):
    """Outer bases of the pentamers at genomic positions, 0..15 or 16.

    ``4 * left2 + right2`` on the strand of the position's pyrimidine,
    from the genome (``site_rates._genome_bases``); 16 where any base
    is unknown.
    """
    from .site_rates import _genome_bases

    chrom = np.asarray(chrom)
    gpos = np.asarray(gpos, dtype=np.int64)
    out = np.full(len(gpos), 16, dtype=np.int8)
    comp = np.array([3, 2, 1, 0, 4])
    for s0 in range(0, len(gpos), chunk):
        c, g = chrom[s0 : s0 + chunk], gpos[s0 : s0 + chunk]
        lm2, b0, rp2 = (
            _genome_bases(genome_dir, c, g + k).astype(np.int64)
            for k in (-2, 0, 2)
        )
        plus = np.isin(b0, (1, 3))  # C or T on the plus strand
        left = np.where(plus, lm2, comp[np.minimum(rp2, 4)])
        right = np.where(plus, rp2, comp[np.minimum(lm2, 4)])
        ok = (left < 4) & (right < 4) & (b0 < 4)
        out[s0 : s0 + chunk] = np.where(ok, left * 4 + right, 16)
    return out


def splice_context5(models, genome_dir="default"):
    """:func:`genomic_context5` of every ``models.splice`` row (cached)."""
    from .channel_universe import sigprofiler_genome_dir

    if isinstance(genome_dir, str) and genome_dir == "default":
        genome_dir = sigprofiler_genome_dir()
    key = ("splice", id(models), str(genome_dir))
    if key not in _CONTEXT5_CACHE:
        sp = models.splice
        chrom = models.selection["chrom"].to_numpy()[
            sp["gene"].to_numpy()
        ]
        _CONTEXT5_CACHE[key] = genomic_context5(
            genome_dir, chrom, sp["gpos"].to_numpy()
        )
    return _CONTEXT5_CACHE[key]


def position_context5(models, genome_dir="default"):
    """Outer bases of every flat position's pentamer, 0..15 or 16.

    ``4 * left2 + right2`` with ``left2``/``right2`` the bases two to
    the left and right on the strand of the position's pyrimidine (the
    strand a type is written on), read from the genome; 16 where any
    of the five bases is unknown or the position is padding. Cached per
    transcript-model object. ``genome_dir`` "default" is the installed
    genome (:func:`channel_universe.sigprofiler_genome_dir`); without
    one every position is 16, so every context factor is 1.
    """
    from .channel_universe import sigprofiler_genome_dir

    if isinstance(genome_dir, str) and genome_dir == "default":
        genome_dir = sigprofiler_genome_dir()
    key = (id(models), str(genome_dir))
    if key in _CONTEXT5_CACHE:
        return _CONTEXT5_CACHE[key]
    out = np.full(len(models.codes), 16, dtype=np.int8)
    pos = np.flatnonzero(np.asarray(models.gpos) >= 0)
    out[pos] = genomic_context5(
        genome_dir, models.chrom_of[pos], models.gpos[pos]
    )
    _CONTEXT5_CACHE[key] = out
    return out


def weights_at(dbin, orient, types, sw, x=None, c=None):
    """Weights of substitutions: bins/orientations per site, types per alt.

    ``x`` (:func:`position_gc`, per site) is needed when ``sw`` has a
    CpG term, ``c`` (:func:`position_context5`, per site) when it has a
    context table.
    """
    if sw is None:
        return np.ones(np.shape(types))
    cls = CLASS_OF[types]
    w = (
        sw.distance[dbin][..., None]
        * sw.strand[cls * 2 + orient[..., None]]
    )
    if sw.has_cpg():
        if x is None:
            raise ValueError(
                "These site weights have a CpG term: pass x."
            )
        x = np.asarray(x)[..., None]
        term = np.exp(sw.cpg[0] * x + sw.cpg[1] * x**2)
        w = w * np.where(CPG_CT[types], term, 1.0)
    if sw.has_context():
        if c is None:
            raise ValueError(
                "These site weights have a context table: pass c."
            )
        from .site_context import context_table_at

        w = w * context_table_at(
            sw.context, types, np.asarray(c)[..., None]
        )
    return w


def fit_site_weights(
    dbin,
    orient,
    types,
    expected,
    call_rows,
    call_alts,
    pseudo_count=50.0,
    n_iter=30,
    cpg=None,
    cpg_prior=None,
):
    """Fit distance and strand factors by raking two margins.

    Parameters
    ----------
    dbin, orient : (n_sites,) arrays
    types : (n_sites, 3) type indices of the three alternate bases
    expected : (n_sites, 3) expected calls per substitution before the
        weights (rate per type times observability), over the sites the
        fit may use (zero elsewhere, e.g. outside passenger genes)
    call_rows, call_alts : site row and alternate index (0..2) of each
        observed call used for the fit
    pseudo_count : expected calls added to every margin, pulling every
        factor toward 1 where the data are thin
    cpg : (exon, gene, x_of_exon), optional
        Fit the CpG term too: per site its exon and gene index, and per
        exon its ``x`` (GC fraction minus 0.5). It is fitted within
        genes (each gene's calls over its elements), so gene-level
        biology correlated with GC stays out of it, and alternated with
        the raking.
    cpg_prior : (mean, cov), optional
        Gaussian prior on ``(a1, a2)``: per-cohort estimates shrunk
        toward ``mean``, ``cov`` being the between-cohort spread. A
        zero ``cov`` is full pooling (``a = mean``). None is a flat
        prior.

    Returns
    -------
    SiteWeights
    """
    cls_orient = CLASS_OF[types] * 2 + orient[:, None]
    d_rep = np.repeat(dbin, 3)
    O_d = np.bincount(dbin[call_rows], minlength=8).astype(float)
    O_s = np.bincount(
        cls_orient[call_rows, call_alts], minlength=12
    ).astype(float)

    def rake(exp):
        u, v = np.ones(8), np.ones(12)
        for _ in range(n_iter):
            E_d = np.bincount(
                d_rep,
                weights=(exp * v[cls_orient]).ravel(),
                minlength=8,
            )
            u = (O_d + pseudo_count) / (E_d + pseudo_count)
            E_s = np.bincount(
                cls_orient.ravel(),
                weights=(exp * u[dbin][:, None]).ravel(),
                minlength=12,
            )
            v = (O_s + pseudo_count) / (E_s + pseudo_count)
            for k in range(6):
                pair = [2 * k, 2 * k + 1]
                if E_s[pair].sum() > 0:
                    v[pair] /= (E_s[pair] * v[pair]).sum() / E_s[
                        pair
                    ].sum()
        E_d0 = np.bincount(d_rep, weights=exp.ravel(), minlength=8)
        if E_d0.sum() > 0:
            u /= (E_d0 * u).sum() / E_d0.sum()
        return u, v

    a = np.zeros(2)
    if cpg is None:
        u, v = rake(expected)
    else:
        exon, gene, x_of_exon = cpg
        is_ct = CPG_CT[types]
        design = np.column_stack([x_of_exon, x_of_exon**2])

        def with_term(exp, a_):
            # The term multiplies CpG C>T elements; each such type's
            # total is kept, since D_tau renormalises it.
            h = np.exp(design @ a_)[exon][:, None]
            out = exp * np.where(is_ct, h, 1.0)
            before = np.bincount(types.ravel(), exp.ravel(), 96)
            after = np.bincount(types.ravel(), out.ravel(), 96)
            scale = np.divide(
                before, after, out=np.ones(96), where=after > 0
            )
            return out * scale[types], scale

        for _ in range(3):
            u, v = rake(with_term(expected, a)[0])
            a = _fit_cpg_term(
                expected * u[dbin][:, None] * v[cls_orient],
                types,
                exon,
                gene,
                design,
                call_rows,
                call_alts,
                a,
                cpg_prior,
            )
        u, v = rake(with_term(expected, a)[0])
    return SiteWeights(
        distance=u,
        strand=v,
        pseudo_count=pseudo_count,
        n_calls=len(call_rows),
        cpg=a,
    )


def _fit_cpg_term(
    base,
    types,
    exon,
    gene,
    design,
    call_rows,
    call_alts,
    start,
    prior,
):
    """``(a1, a2)``: each gene's calls over its elements, plus the prior."""
    from scipy.optimize import minimize

    if prior is not None and np.allclose(
        np.asarray(prior[1], dtype=float), 0.0, atol=1e-10
    ):
        return np.asarray(prior[0], dtype=float).copy()
    objective = _cpg_objective(
        base, types, exon, gene, design, call_rows, call_alts, prior
    )
    return minimize(
        objective,
        np.asarray(start, float),
        jac=True,
        method="L-BFGS-B",
    ).x


def _cpg_objective(
    base, types, exon, gene, design, call_rows, call_alts, prior=None
):
    """The term's negative log-likelihood and gradient, as a function.

    ``base`` is the expectation without the term, calibrated per type.
    Multiplying a CpG C>T type's elements by the term leaves the type's
    total to its rate, so that rate is profiled out exactly: the scale
    ``s_t(a) = sum_e A_et / sum_e A_et h_e`` is part of the objective.
    """
    if prior is not None:
        mean = np.asarray(prior[0], dtype=float)
        precision = np.linalg.inv(np.asarray(prior[1], dtype=float))
    n_ex = design.shape[0]
    n_g = int(gene.max()) + 1
    ct_of_type = np.full(96, -1)
    ct_types = np.flatnonzero(CPG_CT)
    ct_of_type[ct_types] = np.arange(len(ct_types))
    n_t = len(ct_types)
    ex3 = np.repeat(exon, 3)
    t_idx = ct_of_type[types].ravel()
    is_ct = t_idx >= 0
    A_et = np.zeros((n_ex, n_t))
    for t in range(n_t):
        m = t_idx == t
        A_et[:, t] = np.bincount(ex3[m], base.ravel()[m], n_ex)
    A_ot = np.bincount(ex3[~is_ct], base.ravel()[~is_ct], n_ex)
    call_t = ct_of_type[types[call_rows, call_alts]]
    call_ct = call_t >= 0
    O_e = np.bincount(
        exon[call_rows][call_ct], minlength=n_ex
    ).astype(float)
    O_t = np.bincount(call_t[call_ct], minlength=n_t).astype(float)
    n_gene = np.bincount(gene[call_rows], minlength=n_g).astype(float)
    ex_gene = np.zeros(n_ex, dtype=np.int64)
    ex_gene[exon] = gene
    use = (A_et.sum(axis=1) + A_ot) > 0
    g, X, a_et, a_ot, o_e = (
        ex_gene[use],
        design[use],
        A_et[use],
        A_ot[use],
        O_e[use],
    )
    tot0 = a_et.sum(axis=0)

    def objective(b):
        eta = X @ b
        h = np.exp(eta)
        den = np.maximum((a_et * h[:, None]).sum(axis=0), 1e-300)
        scale = tot0 / den
        # d log s_t / d a_k = -sum_e A_et h_e X_ek / sum_e A_et h_e
        dls = -((a_et * h[:, None]).T @ X) / den[:, None]  # (t, k)
        ct_part = a_et * h[:, None] * scale  # (e, t)
        lam = a_ot + ct_part.sum(axis=1)
        total = np.maximum(np.bincount(g, lam, n_g), 1e-300)
        value = (
            -(o_e * eta).sum()
            - (O_t * np.log(np.maximum(scale, 1e-300))).sum()
            + (n_gene * np.log(total)).sum()
        )
        d_lam = ct_part.sum(axis=1)[:, None] * X + ct_part @ dls
        grad = (
            -(X.T @ o_e)
            - (O_t @ dls)
            + np.array(
                [
                    (
                        n_gene
                        * np.bincount(g, d_lam[:, k], n_g)
                        / total
                    ).sum()
                    for k in range(X.shape[1])
                ]
            )
        )
        if prior is not None:
            d = b - mean
            value += 0.5 * d @ precision @ d
            grad += precision @ d
        return value, grad

    return objective


@dataclass
class WithinGeneFit:
    """Result of :func:`fit_site_weights_within`.

    ``factors``: family name -> fitted factors, one per level,
    normalised (see :func:`fit_site_weights_within`). ``cpg``: ``(a1,
    a2)``. ``log_lik``: the within-gene log-likelihood at the fit (the
    prior excluded); ``hessian``: the penalised objective's Hessian in
    the free parameters, ``expand`` the matrix taking them to every log
    factor (families in order, then the CpG pair; a fixed level is the
    mean of its reference levels), so ``expand @ inv(hessian) @
    expand.T`` is the covariance of the log factors.
    """

    factors: dict
    cpg: np.ndarray
    log_lik: float
    n_calls: int
    hessian: np.ndarray | None = None
    converged: bool = True
    expand: np.ndarray | None = None


class _WithinGene:
    """The within-gene likelihood of site factors, over flat elements.

    Elements (one per site and alternate base, or any aggregate of
    elements sharing every label) carry an expected count ``E`` (the
    type rates alone, observability included), an observed count ``O``,
    a gene, a normalisation group ``k`` (the type, or type x assay: the
    group whose total the rate model keeps, ``D_k``) and a level in each
    factor family. The weight is ``w = exp(sum_f beta_f[level_f] +
    1(CpG C>T) (a1 x + a2 x^2))``, a site's rate ``q = E w / Dn_k(w)``
    with ``Dn_k(w) = sum_{k} E w / sum_{k} E`` over every element given
    (whatever the genes fitted), and the log-likelihood the conditional
    one of each fitted gene's calls over its elements:

        L = sum_{c} O_c log q_c - sum_g O_g log sum_{c in g} q_c,

    so each gene's own rate cancels (a Poisson model with a free rate
    per gene, profiled). This is the likelihood the cross-fit scores.
    """

    def __init__(
        self,
        levels,
        group,
        gene,
        expected,
        observed,
        is_cpg=None,
        x=None,
        fit_genes=None,
    ):
        self.fam = list(levels)
        self.idx = [
            np.asarray(levels[f][0], dtype=np.int64) for f in self.fam
        ]
        self.nlev = [int(levels[f][1]) for f in self.fam]
        self.off = np.concatenate([[0], np.cumsum(self.nlev)])
        self.k = np.asarray(group, dtype=np.int64)
        self.nk = int(self.k.max()) + 1
        self.g = np.asarray(gene, dtype=np.int64)
        self.ng = int(self.g.max()) + 1
        self.E = np.asarray(expected, dtype=float)
        O = np.asarray(observed, dtype=float)
        sel = np.ones(self.ng, dtype=bool)
        if fit_genes is not None:
            sel = np.zeros(self.ng, dtype=bool)
            sel[np.asarray(fit_genes, dtype=np.int64)] = True
        self.fit = sel[self.g]
        self.O = np.where(self.fit, O, 0.0)
        self.O_g = np.bincount(self.g, self.O, self.ng)
        self.O_k = np.bincount(self.k, self.O, self.nk)
        self.E_k = np.bincount(self.k, self.E, self.nk)
        self.has_cpg = is_cpg is not None
        if self.has_cpg:
            ct = np.asarray(is_cpg, dtype=bool)
            xx = np.asarray(x, dtype=float)
            self.Xc = np.column_stack([xx * ct, xx**2 * ct])
        self.n_par = int(self.off[-1]) + (2 if self.has_cpg else 0)

    def log_w(self, theta):
        lw = np.zeros(len(self.E))
        for j, ix in enumerate(self.idx):
            lw += theta[self.off[j] : self.off[j + 1]][ix]
        if self.has_cpg:
            lw += self.Xc @ theta[self.off[-1] :]
        return lw

    def value_grad(self, theta):
        lw = self.log_w(theta)
        ew = self.E * np.exp(lw)
        S_k = np.bincount(self.k, ew, self.nk)
        Dn = np.divide(
            S_k, self.E_k, out=np.ones(self.nk), where=self.E_k > 0
        )
        q = ew / Dn[self.k]
        T_g = np.bincount(self.g, q, self.ng)
        logD = np.log(np.maximum(Dn, 1e-300))
        with np.errstate(divide="ignore"):
            logT = np.where(self.O_g > 0, np.log(T_g), 0.0)
        L = (
            (self.O * lw).sum()
            - (self.O_k * logD).sum()
            - (self.O_g * logT).sum()
        )
        r = np.where(
            self.fit,
            np.divide(
                self.O_g, T_g, out=np.zeros(self.ng), where=T_g > 0
            )[self.g]
            * q,
            0.0,
        )
        a_k = self.O_k - np.bincount(self.k, r, self.nk)
        rho = a_k[self.k] * np.divide(
            ew,
            S_k[self.k],
            out=np.zeros_like(ew),
            where=S_k[self.k] > 0,
        )
        coef = self.O - r - rho
        grad = np.empty(self.n_par)
        for j, ix in enumerate(self.idx):
            grad[self.off[j] : self.off[j + 1]] = np.bincount(
                ix, coef, self.nlev[j]
            )
        if self.has_cpg:
            grad[self.off[-1] :] = coef @ self.Xc
        return L, grad


def within_gene_log_lik(
    levels,
    group,
    gene,
    expected,
    observed,
    factors,
    cpg=None,
    is_cpg=None,
    x=None,
    genes=None,
    per_gene=False,
):
    """Within-gene log-likelihood of given factors (see :class:`_WithinGene`).

    ``factors``: family -> factor per level (not logged), for every
    family of ``levels``. ``genes``: the genes scored (default all).
    With ``per_gene``, the per-gene terms (length: number of genes).
    """
    m = _WithinGene(
        levels,
        group,
        gene,
        expected,
        observed,
        is_cpg=is_cpg if cpg is not None else None,
        x=x,
        fit_genes=genes,
    )
    theta = np.concatenate(
        [np.log(np.asarray(factors[f], dtype=float)) for f in m.fam]
        + ([np.asarray(cpg, dtype=float)] if m.has_cpg else [])
    )
    if not per_gene:
        return m.value_grad(theta)[0]
    lw = m.log_w(theta)
    ew = m.E * np.exp(lw)
    Dn = np.divide(
        np.bincount(m.k, ew, m.nk),
        m.E_k,
        out=np.ones(m.nk),
        where=m.E_k > 0,
    )
    q = ew / Dn[m.k]
    T_g = np.bincount(m.g, q, m.ng)
    with np.errstate(divide="ignore", invalid="ignore"):
        per_call = np.where(m.O > 0, m.O * np.log(q), 0.0)
        lt = np.where(m.O_g > 0, m.O_g * np.log(T_g), 0.0)
    return np.bincount(m.g, per_call, m.ng) - lt


def _centring(n, sets):
    """Matrix taking levels to deviations from a reference mean.

    ``sets``: a list of level sets, or of ``(levels, reference)`` pairs:
    each set's levels minus the mean of its reference levels (default
    the set itself).
    """
    C = np.eye(n)
    for st in sets:
        st, ref = st if isinstance(st, tuple) else (st, st)
        st, ref = np.asarray(st), np.asarray(ref)
        C[np.ix_(st, ref)] -= 1.0 / len(ref)
    return C


def fit_site_weights_within(
    levels,
    group,
    gene,
    expected,
    observed,
    is_cpg=None,
    x=None,
    fit_genes=None,
    priors=None,
    cpg_prior=None,
    centre_sets=None,
    ridge_sd=1.0,
    hessian=False,
    fixed_levels=None,
):
    """Fit site-factor families jointly, within genes.

    One Poisson model with a free rate per gene (profiled out: the
    conditional likelihood of each gene's calls over its elements, see
    :class:`_WithinGene`), so a factor carries only how calls fall
    *within* genes; anything shared by a gene's elements -- its level --
    stays with the covariates and ``r_g``. This replaces raking each
    factor against the type rates across genes
    (:func:`fit_site_weights`), where a factor correlated with gene
    level (the single-exon distance bin) absorbs gene rate differences.

    Parameters
    ----------
    levels : dict
        Family name -> ``(level index per element, number of levels)``,
        e.g. ``{"edge": (ebin, 8), "strand": (class*2+orient, 12)}``.
    group : (n,) int
        Normalisation group of each element (type, or type x assay).
    gene : (n,) int
    expected, observed : (n,) float
        Expected calls before the factors; observed calls.
    is_cpg, x : (n,) bool / float, optional
        CpG C>T elements and their exon GC minus 0.5: adds the CpG term
        ``exp(a1 x + a2 x^2)``.
    fit_genes : array of int, optional
        Genes whose calls are fitted (all by default); every element
        still enters the normalisation ``D_k``.
    priors : dict, optional
        Family -> ``(mean, sd)`` per level, a Gaussian prior on the
        family's log factors after centring (``centre_sets``); a family
        without one gets ``N(0, ridge_sd^2)`` on each log factor.
    cpg_prior : (mean, cov), optional
        Gaussian prior on ``(a1, a2)``; None is flat.
    centre_sets : dict, optional
        Family -> list of level sets within which the factors are only
        identified up to a common scale (the likelihood is invariant to
        it): the prior compares the centred log factors with its mean,
        and each set's factors are reported with an unweighted
        geometric mean of 1. A set may be a ``(levels, reference)``
        pair: the levels' log factors minus the mean over the
        reference levels. Default: the whole family is one set.
    ridge_sd : float
        Prior sd of a family without ``priors`` (keeps a level the data
        cannot identify at 1).
    hessian : bool
        Also return the penalised objective's Hessian (by finite
        differences of the gradient).
    fixed_levels : dict, optional
        Family -> levels held at factor 1 (e.g. a level the within-gene
        likelihood cannot identify, such as the distance bin of genes
        with one coding exon, whose elements all share it).

    Returns
    -------
    WithinGeneFit
    """
    from scipy.optimize import minimize

    m = _WithinGene(
        levels,
        group,
        gene,
        expected,
        observed,
        is_cpg=is_cpg,
        x=x,
        fit_genes=fit_genes,
    )
    priors = priors or {}
    centre_sets = centre_sets or {}
    blocks = []  # (slice, C, mean, precision)
    for j, f in enumerate(m.fam):
        n = m.nlev[j]
        sl = slice(m.off[j], m.off[j + 1])
        if f in priors:
            sets = centre_sets.get(f, [list(range(n))])
            C = _centring(n, sets)
            mean, sd = (np.asarray(v, dtype=float) for v in priors[f])
            prec = np.where(
                np.isfinite(sd) & (sd > 0),
                1.0 / np.maximum(sd, 1e-12) ** 2,
                0.0,
            )
            # A weak ridge on the raw log factors fixes each set's scale.
            blocks.append((sl, C, mean, prec, 1e-6))
        else:
            blocks.append(
                (
                    sl,
                    np.eye(n),
                    np.zeros(n),
                    np.full(n, 1.0 / ridge_sd**2),
                    0.0,
                )
            )
    if m.has_cpg and cpg_prior is not None:
        cmean = np.asarray(cpg_prior[0], dtype=float)
        cprec = np.linalg.inv(np.asarray(cpg_prior[1], dtype=float))
    else:
        cmean = cprec = None
    n_obs = max(m.O.sum(), 1.0)
    # A fixed level is tied to the mean of its family's reference levels
    # (factor 1 after centring): theta = P @ free.
    P = np.eye(m.n_par)
    drop = []
    for j, f in enumerate(m.fam):
        sets = centre_sets.get(f, [list(range(m.nlev[j]))])
        for lv in (fixed_levels or {}).get(f, ()):
            ref = next(
                (
                    r
                    for st, r in (
                        x if isinstance(x, tuple) else (x, x)
                        for x in sets
                    )
                    if lv in st
                ),
                list(range(m.nlev[j])),
            )
            ref = [r for r in ref if r != lv]
            row = np.zeros(m.n_par)
            row[m.off[j] + np.asarray(ref)] = 1.0 / len(ref)
            P[m.off[j] + lv] = row
            drop.append(m.off[j] + lv)
    P = np.delete(P, drop, axis=1)

    def objective_full(theta):
        L, g = m.value_grad(theta)
        val, grad = -L, -g
        for sl, C, mean, prec, eps in blocks:
            b = theta[sl]
            d = C @ b - mean
            val += (
                0.5 * (prec * d * d).sum() + 0.5 * eps * (b * b).sum()
            )
            grad[sl] += C.T @ (prec * d) + eps * b
        if cmean is not None:
            d = theta[m.off[-1] :] - cmean
            val += 0.5 * d @ cprec @ d
            grad[m.off[-1] :] += cprec @ d
        return val / n_obs, grad / n_obs

    def objective(free):
        val, grad = objective_full(P @ free)
        return val, P.T @ grad

    theta0 = np.zeros(m.n_par)
    for sl, C, mean, prec, eps in blocks:
        theta0[sl] = mean
    if cmean is not None:
        theta0[m.off[-1] :] = cmean
    free0 = np.delete(theta0, drop)
    res = minimize(
        objective,
        free0,
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 2000, "gtol": 1e-9, "ftol": 1e-15},
    )
    free = res.x
    theta = P @ free
    H = None
    if hessian:
        h = 1e-5
        nf = len(free)
        H = np.empty((nf, nf))
        for i in range(nf):
            e = np.zeros(nf)
            e[i] = h
            H[:, i] = (
                (objective(free + e)[1] - objective(free - e)[1])
                * n_obs
                / (2 * h)
            )
        H = 0.5 * (H + H.T)
    factors = {}
    for j, f in enumerate(m.fam):
        b = theta[m.off[j] : m.off[j + 1]]
        C = _centring(
            m.nlev[j], centre_sets.get(f, [list(range(m.nlev[j]))])
        )
        factors[f] = np.exp(C @ b)
    cpg = theta[m.off[-1] :] if m.has_cpg else np.zeros(2)
    return WithinGeneFit(
        factors=factors,
        cpg=np.asarray(cpg, dtype=float),
        log_lik=float(m.value_grad(theta)[0]),
        n_calls=int(m.O.sum()),
        hessian=H,
        converged=bool(res.success),
        expand=P,
    )


WITHIN_CENTRE = {
    # The single-exon bin is held at 1 within genes; the family is
    # reported relative to the mean of the multi-exon bins.
    "distance": [(list(range(8)), list(range(7)))],
    "edge": [list(range(8))],
    "strand": [[2 * c, 2 * c + 1] for c in range(6)],
}


def fit_site_weights_within_sites(
    dbin,
    orient,
    types,
    expected,
    call_rows,
    call_alts,
    gene,
    distance="edge",
    ebin=None,
    cpg=None,
    cpg_prior=None,
    priors=None,
    ridge_sd=1.0,
    call_groups=None,
    edge_outside="fit",
    unobservable="raise",
):
    """:func:`fit_site_weights_within` from per-site arrays.

    The arguments of :func:`fit_site_weights` (sites x 3 alternates)
    plus each site's ``gene`` and, for ``distance="edge"``, its
    target-edge bin ``ebin`` (:func:`capture.target_edge_bins`).
    Elements are summed into cells sharing every label the likelihood
    reads, then the families are fitted jointly within genes:
    ``distance`` ("junction": :data:`DIST_LABELS`, the single-exon bin
    held at 1; "edge": the capture-target edge bins; "both": the two
    together; None: none), the
    strand factor and, with ``cpg = (exon, gene, x_of_exon)``, the CpG
    term. ``priors``: family ("distance", "edge", "strand") ->
    ``(mean, sd)`` of its centred log factors (:data:`WITHIN_CENTRE`).

    ``edge_outside``: "fit" fits the edge factor's outside-the-targets
    level within genes like the others; "tied" holds it at the inside
    levels' mean, so the capture's outside sensitivity, fitted between
    tumors, stands. Within genes the outside elements of a captured
    gene are target flanks; a gene far from every target has none of
    those, so a level fitted on flanks overstates it.

    With several assays, ``expected`` may carry a leading axis, one
    slice per group of tumors (groups x sites x 3), and
    ``call_groups`` gives each call's group: each (type, group) is
    then renormalised on its own, as each assay's opportunity is.

    ``unobservable``: what to do with a call on an element whose
    expectation is 0 (its site outside the observable territory, or
    its allele masked), which the likelihood cannot hold. "raise"
    refuses it; "drop" leaves it out of the fit, logging how many, and
    the weights' ``n_calls`` counts only the calls fitted.

    Returns
    -------
    (SiteWeights, WithinGeneFit)
        The weights (distance factor 1 unless ``distance="junction"``)
        and the fit, whose ``factors["edge"]`` is the capture's edge
        factor when ``distance="edge"``.
    """
    cls_orient = CLASS_OF[types] * 2 + np.asarray(orient)[:, None]
    expected = np.asarray(expected, dtype=float)
    if expected.ndim == 2:
        expected = expected[None]
        call_groups = np.zeros(len(call_rows), dtype=np.int64)
    elif call_groups is None:
        raise ValueError("Grouped expectations need call_groups.")
    n_groups = expected.shape[0]
    if unobservable not in ("raise", "drop"):
        raise ValueError(
            f"unobservable: raise or drop, not {unobservable!r}"
        )
    call_rows = np.asarray(call_rows)
    call_alts = np.asarray(call_alts)
    call_groups = np.asarray(call_groups)
    seen = expected[call_groups, call_rows, call_alts] > 0
    if not seen.all():
        if unobservable == "raise":
            raise ValueError(
                f"{int((~seen).sum())} call(s) sit on elements with no "
                'expectation (pass unobservable="drop" to leave them '
                "out)."
            )
        logger.warning(
            "Site weights: %d of %d calls sit on elements with no "
            "expectation (outside the observable territory, or on a "
            "masked allele); left out of the fit.",
            int((~seen).sum()),
            len(seen),
        )
        call_rows = call_rows[seen]
        call_alts = call_alts[seen]
        call_groups = call_groups[seen]
    observed = np.zeros(expected.shape)
    np.add.at(observed, (call_groups, call_rows, call_alts), 1.0)
    keep = expected > 0
    gene = np.asarray(gene, dtype=np.int64)
    if cpg is not None:
        exon, _, x_of_exon = cpg
        exon = np.asarray(exon, dtype=np.int64)
        first = np.full(int(gene.max()) + 1, len(x_of_exon))
        np.minimum.at(first, gene, exon)
        is_ct = CPG_CT[types]
        ex_el = np.where(is_ct, exon[:, None], first[gene][:, None])
    else:
        is_ct = np.zeros(types.shape, dtype=bool)
        # No exons needed: the gene is the key's leading label.
        ex_el = np.broadcast_to(gene[:, None], types.shape)
        x_of_exon = np.zeros(1)
    if distance not in ("junction", "edge", "both", None):
        raise ValueError(
            f"distance: junction, edge, both or None, not {distance!r}"
        )
    if distance in ("edge", "both") and ebin is None:
        raise ValueError(f"distance={distance!r} needs ebin.")
    jb = np.asarray(dbin, dtype=np.int64)
    eb = np.asarray(ebin, dtype=np.int64) if ebin is not None else 0
    site_lev = {
        "junction": jb,
        "edge": eb,
        "both": jb * 8 + eb,
        None: np.zeros(len(jb), dtype=np.int64),
    }[distance]
    lev = np.broadcast_to(np.asarray(site_lev)[:, None], types.shape)
    key2 = (
        (ex_el.astype(np.int64) * 96 + types) * 12 + cls_orient
    ) * 64 + lev
    del ex_el
    key = np.concatenate(
        [key2[keep[k]] * n_groups + k for k in range(n_groups)]
    )
    del key2
    uniq, first_idx, inv = np.unique(
        key, return_index=True, return_inverse=True
    )
    flat_g = np.flatnonzero(keep.ravel())[first_idx]
    grp = flat_g // types.size
    flat = flat_g % types.size
    site = flat // 3
    E = np.bincount(inv, expected[keep], len(uniq))
    O = np.bincount(inv, observed[keep], len(uniq))
    ty = types.ravel()[flat] * n_groups + grp
    levels = {"strand": (cls_orient.ravel()[flat], 12)}
    fixed = None
    lev_c = lev.ravel()[flat]
    if edge_outside not in ("fit", "tied"):
        raise ValueError(
            f"edge_outside: fit or tied, not {edge_outside!r}"
        )
    if distance in ("edge", "both"):
        levels = {"edge": (lev_c % 8, 8), **levels}
        if edge_outside == "tied":
            fixed = {"edge": [7]}
    if distance in ("junction", "both"):
        j_c = lev_c // 8 if distance == "both" else lev_c
        levels = {"distance": (j_c, 8), **levels}
        fixed = {**(fixed or {}), "distance": [7]}
    x_el = (
        np.asarray(x_of_exon)[np.asarray(cpg[0])[site]]
        if cpg is not None
        else np.zeros(len(site))
    )
    fit = fit_site_weights_within(
        levels,
        ty,
        gene[site],
        E,
        O,
        is_cpg=is_ct.ravel()[flat] if cpg is not None else None,
        x=x_el if cpg is not None else None,
        priors=priors,
        cpg_prior=cpg_prior,
        centre_sets={f: WITHIN_CENTRE[f] for f in levels},
        ridge_sd=ridge_sd,
        fixed_levels=fixed,
    )
    sw = SiteWeights(
        distance=(
            fit.factors["distance"]
            if "distance" in fit.factors
            else np.ones(8)
        ),
        strand=fit.factors["strand"],
        pseudo_count=0.0,
        n_calls=len(call_rows),
        cpg=fit.cpg if cpg is not None else np.zeros(2),
    )
    return sw, fit


def _variant_coding_routes(db, models, coding_in):
    """Each coding variant's routes with their sites, in route order.

    Routes are regenerated with their sites
    (:func:`channel_universe._routes`, ``with_sites=True``) from the
    variant's first in-universe coding call, in the order
    :func:`channel_universe.classify_calls` wrote them, so they line up
    with the variant's ``mut_types``. A call whose codon is incomplete
    has one route, its own site. Yields ``(variant, types, sites)``,
    ``sites`` a list of (flat position, coding alt).
    """
    from .channel_universe import (
        _BASES,
        _CODONS,
        _COMPLEMENT_CODE,
        _routes,
    )

    calls = db[
        db["in_universe"].fillna(False).astype(bool)
        & db["channel"].isin(["syn", "esyn", "mis", "non"])
    ].drop_duplicates("variant")
    gene_index = models.gene_index
    coding = np.flatnonzero(models.gpos >= 0)
    keys = (
        models.gene_of[coding].astype(np.int64) * (1 << 32)
        + models.gpos[coding]
    )
    order = np.argsort(keys, kind="stable")
    keys_sorted, coding_sorted = keys[order], coding[order]
    minus_gene = models.selection["strand"].to_numpy() == "-"
    code_of = {"A": 0, "C": 1, "G": 2, "T": 3}
    for row in calls.itertuples(index=False):
        g = gene_index.get(str(row.ensembl_gene_id))
        alt = code_of.get(str(row.Tumor_Seq_Allele2))
        if g is None or alt is None:
            continue
        q = g * (1 << 32) + int(row.Start_Position)
        k = np.searchsorted(keys_sorted, q)
        if k >= len(keys_sorted) or keys_sorted[k] != q:
            continue
        i = coding_sorted[k]
        if minus_gene[g]:
            alt = int(_COMPLEMENT_CODE[alt])
        start = i - (models.local[i] % 3)
        end = models.offsets[g] + models.lengths[g]
        codon = "".join(
            _BASES[c] if c < 4 else "N"
            for c in models.codes[start : min(start + 3, end)]
        )
        if "N" in codon or len(codon) < 3:
            # classify_calls gives such a call one route, its own
            # site and type.
            types = [str(row.type)]
            sites = [(i, alt)]
            if types[0] not in canonical_types_order:
                continue
        else:
            pos = models.local[i] % 3
            mutated = codon[:pos] + _BASES[alt] + codon[pos + 1 :]
            target = (
                None
                if row.channel in ("syn", "esyn")
                else _CODONS.get(mutated)
            )
            types, sites = _routes(
                models,
                start,
                target,
                row.channel,
                coding_in,
                with_sites=True,
            )
        if not types:
            continue
        yield row.variant, types, sites


def variant_route_weights(
    db, models, coding_in, sw, masked_keys=None, capture_w=None
):
    """Per variant, the weight of each of its routes, in route order.

    The routes are :func:`_variant_coding_routes`', so the list lines
    up with the variant's ``mut_types``. A route's weight is its site
    weight (``sw``; 1 without one) times 0 if its allele is in
    ``masked_keys``: the germline mask removes that element from the
    opportunity, so it adds nothing to the rate of an observable call
    (the article's ``upsilon_o``). Splice variants (one site, outside
    the coding table) get weight 1: their only route is the call's
    own allele, which ``model_calls`` keeps only when it is unmasked.
    ``capture_w`` (:func:`capture.capture_weights`) multiplies every
    route by its site's capture observability; a splice variant then
    takes its splice site's.

    Returns
    -------
    pandas.Series
        variant -> list of float
    """
    dbin, orient = position_bins(models)
    x = (
        position_gc(models)
        if sw is not None and sw.has_cpg()
        else None
    )
    c5 = (
        position_context5(models)
        if sw is not None and sw.has_context()
        else None
    )
    minus_gene = models.selection["strand"].to_numpy() == "-"
    if masked_keys is not None:
        masked_keys = np.unique(
            np.asarray(masked_keys, dtype=np.int64)
        )
    out = {}
    for variant, types, sites in _variant_coding_routes(
        db, models, coding_in
    ):
        t_idx = np.array(
            [canonical_types_order.index(t) for t in types],
            dtype=np.int64,
        )
        s_idx = np.array([s for s, _ in sites], dtype=np.int64)
        w = weights_at(
            dbin[s_idx],
            orient[s_idx],
            t_idx[:, None],
            sw,
            x=None if x is None else x[s_idx],
            c=None if c5 is None else c5[s_idx],
        )[:, 0]
        if capture_w is not None:
            w = w * capture_w[0][s_idx]
        if masked_keys is not None:
            w = w * ~_route_alleles_masked(
                models, sites, minus_gene, masked_keys
            )
        out[variant] = [float(x) for x in w]
    if capture_w is not None:
        # A splice variant has one route, its own site.
        gene_index = models.gene_index
        spl = db[
            db["in_universe"].fillna(False).astype(bool)
            & (db["channel"] == "spl")
        ].drop_duplicates("variant")
        sp = models.splice
        sp_key = (
            sp["gene"].to_numpy().astype(np.int64) * (1 << 32)
            + sp["gpos"].to_numpy()
        )
        sp_order = np.argsort(sp_key, kind="stable")
        sp_sorted = sp_key[sp_order]
        for row in spl.itertuples(index=False):
            g = gene_index.get(str(row.ensembl_gene_id))
            if g is None:
                continue
            q = g * (1 << 32) + int(row.Start_Position)
            k = np.searchsorted(sp_sorted, q)
            if k >= len(sp_sorted) or sp_sorted[k] != q:
                continue
            out[row.variant] = [float(capture_w[1][sp_order[k]])]
    return pd.Series(out, dtype=object)


def variant_route_contexts(
    db, models, coding_in, genome_dir="default"
):
    """Per variant, the outer bases of each route's pentamer.

    Aligned with ``mut_types`` as :func:`variant_route_weights` is
    (the same routes), from :func:`position_context5`; 16 where a
    pentamer is unreadable. A splice variant's one route takes its
    splice site's exact context (:func:`splice_context5`).

    Returns
    -------
    pandas.Series
        variant -> list of int
    """
    c5 = position_context5(models, genome_dir)
    out = {
        variant: [int(c5[s]) for s, _ in sites]
        for variant, _types, sites in _variant_coding_routes(
            db, models, coding_in
        )
    }
    spl = db[
        db["in_universe"].fillna(False).astype(bool)
        & (db["channel"] == "spl")
    ].drop_duplicates("variant")
    if len(spl):
        s5 = splice_context5(models, genome_dir)
        sp = models.splice
        sp_key = (
            sp["gene"].to_numpy().astype(np.int64) * (1 << 32)
            + sp["gpos"].to_numpy()
        )
        order = np.argsort(sp_key, kind="stable")
        sorted_ = sp_key[order]
        gene_index = models.gene_index
        for row in spl.itertuples(index=False):
            g = gene_index.get(str(row.ensembl_gene_id))
            if g is None:
                continue
            q = g * (1 << 32) + int(row.Start_Position)
            k = np.searchsorted(sorted_, q)
            if k < len(sorted_) and sorted_[k] == q:
                out[row.variant] = [int(s5[order[k]])]
    return pd.Series(out, dtype=object)


def _route_alleles_masked(models, sites, minus_gene, masked_keys):
    """Whether each route's (site, coding alt) allele is masked."""
    from .germline_mask import allele_keys

    flat = np.array([s for s, _ in sites], dtype=np.int64)
    alt = np.array([a for _, a in sites], dtype=np.int64)
    minus = minus_gene[models.gene_of[flat]]
    genomic_alt = np.where(minus, 3 - alt, alt)
    keys = allele_keys(
        models.chrom_of[flat], models.gpos[flat], genomic_alt
    )
    j = np.minimum(
        np.searchsorted(masked_keys, keys), len(masked_keys) - 1
    )
    return (
        (masked_keys[j] == keys)
        if len(masked_keys)
        else np.zeros(len(keys), dtype=bool)
    )
