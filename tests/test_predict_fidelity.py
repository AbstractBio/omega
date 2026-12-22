"""Equivalence gate for the vectorized predict_fidelity.

Every public function is checked against the original implementation, which is
reproduced verbatim below under `reference_*` names. The vectorized code is a
pure-function rewrite, so the bar is exact equality, not approximate: if a
value here moves, the optimizer would explore a different trajectory and the
designs would change.

Run with:  pytest tests/ -v
"""

import random
import sys
from itertools import chain
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from Bio.Seq import Seq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

import predict_fidelity as pf

LIGATION_DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "ligation_data"


# ---------------------------------------------------------------------------
# Section 1: the original implementation, verbatim from commit c097315
# ---------------------------------------------------------------------------

def reference_correct_ligations(site, wc_site, data_matrix):
    return data_matrix.loc[site, wc_site]


def reference_total_ligations(site, sites, data_matrix):
    wc_sites = [str(Seq(s).reverse_complement()) for s in sites]

    return data_matrix.loc[site, np.concatenate((sites, wc_sites))].sum()


def reference_site_probability(site, sites, data_matrix):
    wc_site = str(Seq(site).reverse_complement())

    site_correct_ligations = reference_correct_ligations(site=site, wc_site=wc_site, data_matrix=data_matrix)
    wc_correct_ligations = reference_correct_ligations(site=wc_site, wc_site=site, data_matrix=data_matrix)

    correct_total = site_correct_ligations + wc_correct_ligations

    total = reference_total_ligations(site, sites, data_matrix) + reference_total_ligations(wc_site, sites, data_matrix)

    return correct_total / total


def reference_predict_fidelity(sites, data):
    return np.prod([reference_site_probability(site, sites, data) for site in sites])


def reference_predict_minimum_site(sites, data):
    return min(reference_site_probability(site, sites, data) for site in sites)


def reference_geneset_fidelity(gene_sites, data):
    pool_sites = list(chain(*gene_sites))

    return [
        np.prod([reference_site_probability(site, pool_sites, data) for site in sets]) for sets in gene_sites
    ]


def reference_predict_minimum(gene_sites, data):
    return min(reference_geneset_fidelity(gene_sites, data))


def reference_predict_average(gene_sites, data):
    return sum(reference_geneset_fidelity(gene_sites, data)) / len(gene_sites)


# ---------------------------------------------------------------------------
# Section 2: fixtures
# ---------------------------------------------------------------------------

def ligation_data_paths():
    """Every ligation dataset shipped with OMEGA."""

    return sorted(LIGATION_DATA_DIR.glob("*/*.csv"))


def load_ligation_data(path):
    """Load a ligation matrix the way data_classes.define_ligation_data does."""

    data = pd.read_csv(path, index_col=0)
    data.index = [str(i) for i in data.index]
    data.columns = [str(c) for c in data.columns]

    return data


def random_sites(data, n, seed, allow_duplicates=True):
    """Pick n site labels from the matrix."""

    rng = random.Random(seed)
    labels = list(data.columns)
    if allow_duplicates:
        return [rng.choice(labels) for _ in range(n)]

    return rng.sample(labels, n)


@pytest.fixture(params=ligation_data_paths(), ids=lambda p: p.stem)
def ligation_data(request):
    return load_ligation_data(request.param)


# ---------------------------------------------------------------------------
# Section 3: equivalence of each public function
# ---------------------------------------------------------------------------

# njunctions=30 is the production default; 15 and 60 bracket it.
POOL_SIZES = [1, 2, 15, 30, 60]


@pytest.mark.parametrize("n", POOL_SIZES)
def test_predict_fidelity_matches_reference(ligation_data, n):
    sites = random_sites(ligation_data, n, seed=n)

    assert pf.predict_fidelity(sites, ligation_data) == reference_predict_fidelity(sites, ligation_data)


@pytest.mark.parametrize("n", POOL_SIZES)
def test_predict_minimum_site_matches_reference(ligation_data, n):
    sites = random_sites(ligation_data, n, seed=n)

    assert pf.predict_minimum_site(sites, ligation_data) == reference_predict_minimum_site(sites, ligation_data)


@pytest.mark.parametrize("n", POOL_SIZES)
def test_site_probability_matches_reference(ligation_data, n):
    sites = random_sites(ligation_data, n, seed=n)

    for site in sites:
        assert pf.site_probability(site, sites, ligation_data) == reference_site_probability(site, sites, ligation_data)


@pytest.mark.parametrize("n", POOL_SIZES)
def test_total_ligations_matches_reference(ligation_data, n):
    sites = random_sites(ligation_data, n, seed=n)

    for site in sites:
        assert pf.total_ligations(site, sites, ligation_data) == reference_total_ligations(site, sites, ligation_data)


def test_correct_ligations_matches_reference(ligation_data):
    sites = random_sites(ligation_data, 20, seed=7)

    for site in sites:
        wc_site = str(Seq(site).reverse_complement())
        assert pf.correct_ligations(site, wc_site, ligation_data) == reference_correct_ligations(site, wc_site, ligation_data)


@pytest.mark.parametrize("ngenes,nfrags", [(1, 2), (5, 3), (10, 4), (30, 2)])
def test_geneset_fidelity_matches_reference(ligation_data, ngenes, nfrags):
    gene_sites = [
        random_sites(ligation_data, nfrags - 1, seed=(ngenes * 100 + g))
        for g in range(ngenes)
    ]

    assert pf.geneset_fidelity(gene_sites, ligation_data) == reference_geneset_fidelity(gene_sites, ligation_data)


@pytest.mark.parametrize("ngenes,nfrags", [(1, 2), (5, 3), (10, 4), (30, 2)])
def test_predict_minimum_matches_reference(ligation_data, ngenes, nfrags):
    gene_sites = [
        random_sites(ligation_data, nfrags - 1, seed=(ngenes * 100 + g))
        for g in range(ngenes)
    ]

    assert pf.predict_minimum(gene_sites, ligation_data) == reference_predict_minimum(gene_sites, ligation_data)


@pytest.mark.parametrize("ngenes,nfrags", [(1, 2), (5, 3), (10, 4), (30, 2)])
def test_predict_average_matches_reference(ligation_data, ngenes, nfrags):
    gene_sites = [
        random_sites(ligation_data, nfrags - 1, seed=(ngenes * 100 + g))
        for g in range(ngenes)
    ]

    assert pf.predict_average(gene_sites, ligation_data) == reference_predict_average(gene_sites, ligation_data)


# ---------------------------------------------------------------------------
# Section 4: input shapes and edge cases the optimizer actually produces
# ---------------------------------------------------------------------------

def test_accepts_numpy_array_of_sites(ligation_data):
    """SAPool passes a bare np.hstack result; Library passes .tolist()."""

    sites = random_sites(ligation_data, 30, seed=1)

    assert pf.predict_fidelity(np.array(sites), ligation_data) == pf.predict_fidelity(sites, ligation_data)


def test_duplicate_sites_are_counted_once_per_occurrence(ligation_data):
    """A duplicated site must widen the denominator, as .loc duplication did."""

    # Drawn from the matrix: SapI overhangs are 3 nt, the T4 sets are 4 nt.
    first, second = random_sites(ligation_data, 2, seed=11, allow_duplicates=False)
    sites = [first, first, second]

    assert pf.predict_fidelity(sites, ligation_data) == reference_predict_fidelity(sites, ligation_data)
    assert pf.predict_fidelity(sites, ligation_data) != pf.predict_fidelity([first, second], ligation_data)


def test_unique_sites_match_reference(ligation_data):
    """The realistic case: an orthogonal set, no repeats."""

    sites = random_sites(ligation_data, 30, seed=3, allow_duplicates=False)

    assert pf.predict_fidelity(sites, ligation_data) == reference_predict_fidelity(sites, ligation_data)


def test_unknown_site_raises_keyerror(ligation_data):
    with pytest.raises(KeyError):
        pf.predict_fidelity(["NOTASITE"], ligation_data)


def test_matrix_cache_returns_same_view_per_frame(ligation_data):
    assert pf.ligation_matrix(ligation_data) is pf.ligation_matrix(ligation_data)


def test_matrix_cache_rebuilds_for_a_distinct_copy(ligation_data):
    """Each joblib worker unpickles its own frame; it must get its own view."""

    copied = ligation_data.copy()
    sites = random_sites(ligation_data, 2, seed=13, allow_duplicates=False)

    assert pf.ligation_matrix(copied) is not pf.ligation_matrix(ligation_data)
    assert pf.predict_fidelity(sites, copied) == pf.predict_fidelity(sites, ligation_data)


def test_row_and_column_order_differ_in_shipped_data(ligation_data):
    """Guards the reason rows and columns are resolved separately."""

    assert list(ligation_data.index) != list(ligation_data.columns)
