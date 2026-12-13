"""Tests for the within-gene site-weight fit and the capture edge factor.

1. The within-gene likelihood's gradient matches finite differences.
2. A gene's own rate cancels: scaling every element of a gene leaves
   the likelihood and the fit unchanged.
3. Planted factors are recovered from simulated calls with a free rate
   per gene, and a family's common scale is not identified (reported
   centred).
4. A level shared by all of a gene's elements (the single-exon bin) is
   held at 1 when fixed, and the fit from per-site arrays equals the
   fit on the cells it sums them into.
5. The capture's edge factor: target-edge distances and bins on a toy
   BED; a territory without it keeps its label; it multiplies the
   capture weights by the site's bin.
"""

import numpy as np
import pytest

from sigmutsel.capture import (
    EDGE_LABELS,
    CaptureTerritory,
    capture_weights,
    edge_bin,
    target_edge_bins,
    target_edge_distance,
)
from sigmutsel.site_weights import (
    CLASS_OF,
    SiteWeights,
    _WithinGene,
    fit_site_weights_within,
    fit_site_weights_within_sites,
    weights_at,
    within_gene_log_lik,
)
from tests import test_channel_universe as _toy

models = _toy.models  # the toy two-gene annotation, as a fixture


def _simulate(seed=0, n=40_000, n_genes=400):
    rng = np.random.default_rng(seed)
    gene = rng.integers(0, n_genes, n)
    group = rng.integers(0, 12, n)
    a = rng.integers(0, 8, n)
    b = rng.integers(0, 6, n)
    beta_a = 0.4 * np.sin(np.arange(8))
    beta_b = np.array([0.3, -0.3, 0.1, -0.1, 0.0, 0.2])
    E = rng.gamma(1.0, 1.0, n) * 0.2
    s_g = rng.gamma(2.0, 1.0, n_genes)
    O = rng.poisson(E * np.exp(beta_a[a] + beta_b[b]) * s_g[gene])
    levels = {"a": (a, 8), "b": (b, 6)}
    return levels, group, gene, E, O, beta_a, beta_b


def test_gradient_matches_finite_differences():
    levels, group, gene, E, O, _, _ = _simulate()
    rng = np.random.default_rng(1)
    ct = rng.random(len(E)) < 0.2
    x = rng.normal(0.0, 0.1, len(E))
    m = _WithinGene(levels, group, gene, E, O, is_cpg=ct, x=x)
    theta = rng.normal(0.0, 0.2, m.n_par)
    _, grad = m.value_grad(theta)
    h = 1e-6
    num = np.array(
        [
            (m.value_grad(theta + e)[0] - m.value_grad(theta - e)[0])
            / (2 * h)
            for e in np.eye(m.n_par) * h
        ]
    )
    np.testing.assert_allclose(grad, num, rtol=1e-5, atol=1e-4)


def test_a_genes_own_rate_cancels():
    # With one normalisation group D is a common scalar, so scaling all
    # of a gene's elements leaves its conditional likelihood exactly.
    levels, _, gene, E, O, _, _ = _simulate(seed=2)
    group = np.zeros(len(E), dtype=np.int64)
    scale = np.random.default_rng(3).gamma(1.0, 1.0, gene.max() + 1)
    theta = np.random.default_rng(4).normal(0.0, 0.3, 14)
    m1 = _WithinGene(levels, group, gene, E, O)
    m2 = _WithinGene(levels, group, gene, E * scale[gene], O)
    l1, g1 = m1.value_grad(theta)
    l2, g2 = m2.value_grad(theta)
    # The per-call log E terms are dropped, so the values agree once
    # the scale's contribution sum_c O_c log s_g is taken out.
    shift = (O * np.log(scale[gene])).sum()
    assert l1 == pytest.approx(l2 + shift, abs=1e-6)
    np.testing.assert_allclose(g1, g2, atol=1e-8)


def test_planted_factors_are_recovered():
    levels, group, gene, E, O, beta_a, beta_b = _simulate(
        seed=4, n=200_000, n_genes=2_000
    )
    fit = fit_site_weights_within(
        levels, group, gene, E, O, ridge_sd=10
    )
    assert fit.converged
    np.testing.assert_allclose(
        np.log(fit.factors["a"]), beta_a - beta_a.mean(), atol=0.05
    )
    np.testing.assert_allclose(
        np.log(fit.factors["b"]), beta_b - beta_b.mean(), atol=0.05
    )
    # The reported factors are centred: geometric mean 1.
    assert abs(np.log(fit.factors["a"]).mean()) < 1e-10
    # The log-likelihood of the reported factors is the fit's.
    ll = within_gene_log_lik(levels, group, gene, E, O, fit.factors)
    assert ll == pytest.approx(fit.log_lik, abs=1e-6)


def test_a_level_shared_by_a_gene_is_held_and_cells_are_exact():
    rng = np.random.default_rng(5)
    n_sites, n_genes = 30_000, 300
    gene = np.sort(rng.integers(0, n_genes, n_sites))
    single = np.zeros(n_genes, dtype=bool)
    single[:30] = True
    dbin = np.where(single[gene], 7, rng.integers(0, 7, n_sites))
    orient = rng.integers(0, 2, n_sites)
    types = rng.integers(0, 96, (n_sites, 3))
    E = rng.gamma(1.0, 1.0, (n_sites, 3)) * 0.05
    u = np.exp(0.2 * np.cos(np.arange(8)))
    u[7] = 3.0  # a gene-level difference: not a within-gene factor
    v = np.exp(rng.normal(0.0, 0.2, 12))
    lam = (
        E
        * u[dbin][:, None]
        * v[CLASS_OF[types] * 2 + orient[:, None]]
        * rng.gamma(2.0, 1.0, n_genes)[gene][:, None]
    )
    counts = rng.poisson(lam)
    r, a = np.nonzero(counts)
    rows = np.repeat(r, counts[r, a])
    alts = np.repeat(a, counts[r, a])
    sw, _ = fit_site_weights_within_sites(
        dbin,
        orient,
        types,
        E,
        rows,
        alts,
        gene,
        distance="junction",
        ridge_sd=10,
    )
    # Held at 1 relative to the multi-exon bins' geometric mean, so the
    # gene-level 3x planted on it does not show.
    log_d = np.log(sw.distance)
    assert log_d[7] == pytest.approx(0.0, abs=1e-12)
    assert log_d[:7].mean() == pytest.approx(0.0, abs=1e-12)
    np.testing.assert_allclose(
        log_d[:7] - log_d[:7].mean(),
        np.log(u[:7]) - np.log(u[:7]).mean(),
        atol=0.08,
    )
    # The same fit on the elements themselves (no summing into cells).
    k = CLASS_OF[types] * 2 + orient[:, None]
    obs = np.zeros(types.shape)
    np.add.at(obs, (rows, alts), 1.0)
    direct = fit_site_weights_within(
        {
            "distance": (np.repeat(dbin, 3), 8),
            "strand": (k.ravel(), 12),
        },
        types.ravel(),
        np.repeat(gene, 3),
        E.ravel(),
        obs.ravel(),
        centre_sets={
            "distance": [(list(range(8)), list(range(7)))],
            "strand": [[2 * c, 2 * c + 1] for c in range(6)],
        },
        ridge_sd=10,
        fixed_levels={"distance": [7]},
    )
    np.testing.assert_allclose(
        sw.distance, direct.factors["distance"], rtol=1e-5
    )
    np.testing.assert_allclose(
        sw.strand, direct.factors["strand"], rtol=1e-5
    )
    assert isinstance(sw, SiteWeights)
    assert np.isfinite(weights_at(dbin, orient, types, sw)).all()


def test_proportional_assay_groups_change_nothing():
    # One group's expectation split 30:70 into two assays, the calls
    # spread over them at random: each (type, assay) is renormalised on
    # its own, which for proportional groups is the ungrouped fit.
    rng = np.random.default_rng(9)
    n_sites, n_genes = 20_000, 200
    gene = np.sort(rng.integers(0, n_genes, n_sites))
    dbin = rng.integers(0, 7, n_sites)
    orient = rng.integers(0, 2, n_sites)
    types = rng.integers(0, 96, (n_sites, 3))
    E = rng.gamma(1.0, 1.0, (n_sites, 3)) * 0.05
    u = np.exp(0.3 * np.sin(np.arange(8)))
    lam = (
        E
        * u[dbin][:, None]
        * rng.gamma(2.0, 1.0, n_genes)[gene][:, None]
    )
    counts = rng.poisson(lam)
    r, a = np.nonzero(counts)
    rows = np.repeat(r, counts[r, a])
    alts = np.repeat(a, counts[r, a])
    args = (dbin, orient, types)
    one, _ = fit_site_weights_within_sites(
        *args, E, rows, alts, gene, distance="junction"
    )
    two, _ = fit_site_weights_within_sites(
        *args,
        np.stack([0.3 * E, 0.7 * E]),
        rows,
        alts,
        gene,
        distance="junction",
        call_groups=rng.integers(0, 2, len(rows)),
    )
    np.testing.assert_allclose(two.distance, one.distance, rtol=1e-4)
    np.testing.assert_allclose(two.strand, one.strand, rtol=1e-4)
    with pytest.raises(ValueError, match="call_groups"):
        fit_site_weights_within_sites(
            *args, np.stack([E, E]), rows, alts, gene
        )


def test_calls_without_expectation_raise_or_are_dropped(caplog):
    # Sites outside the observable territory (expectation 0) that
    # still carry calls: refused by default; with unobservable="drop"
    # the fit is the fit without those calls, which n_calls counts.
    rng = np.random.default_rng(13)
    n_sites, n_genes = 6_000, 60
    gene = np.sort(rng.integers(0, n_genes, n_sites))
    dbin = rng.integers(0, 7, n_sites)
    orient = rng.integers(0, 2, n_sites)
    types = rng.integers(0, 96, (n_sites, 3))
    E = rng.gamma(1.0, 1.0, (n_sites, 3)) * 0.2
    counts = rng.poisson(
        E * rng.gamma(2.0, 1.0, n_genes)[gene][:, None]
    )
    r, a = np.nonzero(counts)
    rows = np.repeat(r, counts[r, a])
    alts = np.repeat(a, counts[r, a])
    dark = np.unique(rows)[:25]
    E[dark] = 0.0
    lost = np.isin(rows, dark)
    args = (dbin, orient, types, E)
    with pytest.raises(ValueError, match="no expectation"):
        fit_site_weights_within_sites(
            *args, rows, alts, gene, distance="junction"
        )
    with caplog.at_level("WARNING", logger="sigmutsel.site_weights"):
        dropped, _ = fit_site_weights_within_sites(
            *args,
            rows,
            alts,
            gene,
            distance="junction",
            unobservable="drop",
        )
    assert f"{int(lost.sum())} of {len(rows)} calls" in caplog.text
    clean, _ = fit_site_weights_within_sites(
        *args, rows[~lost], alts[~lost], gene, distance="junction"
    )
    assert dropped.n_calls == clean.n_calls == int((~lost).sum())
    np.testing.assert_allclose(dropped.distance, clean.distance)
    np.testing.assert_allclose(dropped.strand, clean.strand)
    with pytest.raises(ValueError, match="unobservable"):
        fit_site_weights_within_sites(
            *args, rows, alts, gene, unobservable="ignore"
        )


def test_junction_and_edge_together():
    rng = np.random.default_rng(11)
    n_sites, n_genes = 60_000, 300
    gene = np.sort(rng.integers(0, n_genes, n_sites))
    dbin = rng.integers(0, 7, n_sites)
    ebin = rng.integers(0, 8, n_sites)
    orient = rng.integers(0, 2, n_sites)
    types = rng.integers(0, 96, (n_sites, 3))
    E = rng.gamma(1.0, 1.0, (n_sites, 3)) * 0.05
    u = np.exp(0.25 * np.cos(np.arange(8)))
    t = np.exp(np.linspace(-0.3, 0.2, 8))
    lam = (
        E
        * (u[dbin] * t[ebin])[:, None]
        * rng.gamma(2.0, 1.0, n_genes)[gene][:, None]
    )
    counts = rng.poisson(lam)
    r, a = np.nonzero(counts)
    sw, fit = fit_site_weights_within_sites(
        dbin,
        orient,
        types,
        E,
        np.repeat(r, counts[r, a]),
        np.repeat(a, counts[r, a]),
        gene,
        distance="both",
        ebin=ebin,
        ridge_sd=10,
    )
    np.testing.assert_allclose(sw.distance, fit.factors["distance"])
    d = np.log(sw.distance[:7])
    np.testing.assert_allclose(
        d - d.mean(), np.log(u[:7]) - np.log(u[:7]).mean(), atol=0.08
    )
    e = np.log(fit.factors["edge"])
    np.testing.assert_allclose(
        e - e.mean(), np.log(t) - np.log(t).mean(), atol=0.08
    )
    _, tfit = fit_site_weights_within_sites(
        dbin,
        orient,
        types,
        E,
        np.repeat(r, counts[r, a]),
        np.repeat(a, counts[r, a]),
        gene,
        distance="both",
        ebin=ebin,
        ridge_sd=10,
        edge_outside="tied",
    )
    e = np.log(tfit.factors["edge"])
    assert e[7] == pytest.approx(e[:7].mean(), abs=1e-12)


def test_target_edge_distance_and_bins():
    merged = {"chr1": (np.array([100, 1000]), np.array([110, 1400]))}
    # 1-based positions: 101 is the first base of [100, 110).
    pos = np.array([100, 101, 102, 105, 110, 111, 1001, 1200, 1400])
    d = target_edge_distance(
        merged, np.array(["chr1"] * len(pos)), pos
    )
    np.testing.assert_array_equal(d, [-1, 1, 2, 5, 1, -1, 1, 200, 1])
    np.testing.assert_array_equal(
        edge_bin(np.array([-1, 1, 3, 4, 10, 11, 121])),
        [7, 0, 0, 1, 1, 2, 6],
    )
    d = target_edge_distance(
        merged, np.array(["chr2"]), np.array([5])
    )
    assert d[0] == -1


def test_edge_factor_of_the_capture(models, tmp_path):
    bed = tmp_path / "t.bed"
    bed.write_text("chr1\t100\t109\n")
    base = CaptureTerritory(str(bed), outside=0.25, build="hg38")
    assert "edge" not in base.to_dict()
    edge = tuple(np.linspace(0.5, 1.2, len(EDGE_LABELS)))
    cap = CaptureTerritory.from_dict({**base.to_dict(), "edge": edge})
    assert cap.edge == edge and cap.label() != base.label()
    with pytest.raises(ValueError):
        CaptureTerritory(str(bed), edge=(1.0, 2.0))
    cw0, sw0 = capture_weights(models, base)
    cw, sw = capture_weights(models, cap)
    b_c, b_s = target_edge_bins(models, cap)
    coding = models.gpos >= 0
    np.testing.assert_allclose(
        cw[coding], cw0[coding] * np.asarray(edge)[b_c[coding]]
    )
    np.testing.assert_allclose(sw, sw0 * np.asarray(edge)[b_s])
    # Inside the target some sites are at its edge, outside are bin 7.
    assert (b_c[coding] == 7).any() and (b_c[coding] == 0).any()
