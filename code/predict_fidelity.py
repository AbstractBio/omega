"""Predicted Golden Gate assembly fidelity for sets of overhang (GG) sites.

The public functions take site strings plus a ligation-count DataFrame and
return exactly the values they always have. Internally each call is resolved
against a cached, integer-indexed NumPy view of that DataFrame, so label
lookups and reverse complements happen once per matrix rather than once per
site per call. `predict_fidelity` runs on every simulated-annealing step, so
that difference dominates OMEGA's runtime.

These functions are pure: they consume no randomness, and so leave the
optimizer's sequence of random draws untouched.
"""

from collections.abc import Iterable
from itertools import chain

import numpy as np
import pandas as pd
from Bio.Seq import Seq

# ---------------------------------------------------------------------------
# Section 1: cached integer-indexed view of a ligation matrix
# ---------------------------------------------------------------------------

# OMEGA uses one ligation matrix per process, and joblib hands each worker its
# own unpickled copy. A cache entry keeps a strong reference to the frame it
# describes, which both pins the id against reuse and lets us confirm a hit.
MAX_CACHED_MATRICES = 8

_matrix_cache: dict = {}


class LigationMatrix:
    """Integer-indexed view of a ligation-count DataFrame.

    Rows and columns are resolved separately because the published datasets do
    not list them in the same order: the row labels of the T4 matrices start at
    the reverse complement of the first column label.
    """

    def __init__(self, data: pd.DataFrame) -> None:
        self.counts = data.to_numpy()
        self.row_of = {label: i for i, label in enumerate(data.index)}
        self.column_of = {label: j for j, label in enumerate(data.columns)}
        # Built with Bio.Seq so the complement rules stay identical to the
        # previous per-call `str(Seq(site).reverse_complement())`.
        self.complement_of = {
            label: str(Seq(label).reverse_complement())
            for label in set(data.index) | set(data.columns)
        }

    def locate(self, sites: Iterable[str]) -> tuple[np.ndarray, np.ndarray]:
        """Row and column index arrays for these sites, duplicates preserved."""
        sites = list(sites)
        rows = np.fromiter((self.row_of[s] for s in sites), dtype=np.intp, count=len(sites))
        columns = np.fromiter((self.column_of[s] for s in sites), dtype=np.intp, count=len(sites))

        return rows, columns

    def locate_complements(self, sites: Iterable[str]) -> tuple[np.ndarray, np.ndarray]:
        """Row and column index arrays for these sites' reverse complements."""
        return self.locate(self.complement_of[s] for s in sites)


def ligation_matrix(data: pd.DataFrame) -> LigationMatrix:
    """Return the cached integer-indexed view of `data`, building it if needed."""
    cached = _matrix_cache.get(id(data))
    if cached is not None and cached[0] is data:
        return cached[1]

    if len(_matrix_cache) >= MAX_CACHED_MATRICES:
        _matrix_cache.clear()

    matrix = LigationMatrix(data)
    _matrix_cache[id(data)] = (data, matrix)

    return matrix


# ---------------------------------------------------------------------------
# Section 2: site probabilities
# ---------------------------------------------------------------------------

def site_probabilities(
    sites: Iterable[str], context_sites: Iterable[str], data: pd.DataFrame
) -> np.ndarray:
    """Orthogonality probability of each site against a set of competing sites.

    Returns one probability per entry of `sites`, in order. `context_sites` is
    the set each site competes against; for a whole pool the two are the same.
    """
    matrix = ligation_matrix(data)
    counts = matrix.counts

    site_rows, site_columns = matrix.locate(sites)
    wc_rows, wc_columns = matrix.locate_complements(sites)

    # Every ligation event observed for a site: against the competing sites and
    # against their reverse complements.
    _, context_columns = matrix.locate(context_sites)
    _, context_wc_columns = matrix.locate_complements(context_sites)
    observed_columns = np.concatenate((context_columns, context_wc_columns))

    correct = counts[site_rows, wc_columns] + counts[wc_rows, site_columns]
    total = (
        counts[np.ix_(site_rows, observed_columns)].sum(axis=1)
        + counts[np.ix_(wc_rows, observed_columns)].sum(axis=1)
    )

    return correct / total


def correct_ligations(site: str, wc_site: str, data_matrix: pd.DataFrame) -> int:
    """Retrieves number of correct ligations observed for a GG site."""
    matrix = ligation_matrix(data_matrix)

    return matrix.counts[matrix.row_of[site], matrix.column_of[wc_site]]


def total_ligations(site: str, sites: Iterable[str], data_matrix: pd.DataFrame) -> int:
    """Retrieves total number of ligations observed for a set of GG sites
    in reference to a query golden gate site.
    """
    matrix = ligation_matrix(data_matrix)
    _, columns = matrix.locate(sites)
    _, wc_columns = matrix.locate_complements(sites)

    return matrix.counts[matrix.row_of[site], np.concatenate((columns, wc_columns))].sum()


def site_probability(site: str, sites: Iterable[str], data_matrix: pd.DataFrame) -> float:
    """Calculate probability of site orthogonality in reference to proposed set of sites."""
    return site_probabilities([site], sites, data_matrix)[0]


# ---------------------------------------------------------------------------
# Section 3: fidelity metrics
# ---------------------------------------------------------------------------

def predict_fidelity(sites: Iterable[str], data: pd.DataFrame) -> float:
    """Calculate the predicted fidelity for a set of GG sites."""
    sites = list(sites)

    return np.prod(site_probabilities(sites, sites, data))


def predict_minimum_site(sites: Iterable[list[str]], data: pd.DataFrame) -> float:
    """Get least orthogonal site from set."""
    sites = list(sites)

    return site_probabilities(sites, sites, data).min()


def geneset_fidelity(gene_sites: Iterable[list[str]], data: pd.DataFrame) -> float:
    """Get fidelities for every gene in a set of genes (typically a pool).

    Args:
        gene_sites (Iterable): an iterable containing a list-like container of gene sets.

    Returns
    -------
        A list of fidelities whose index matches the index of the gene.
    """
    gene_sets = [list(sets) for sets in gene_sites]
    pool_sites = list(chain(*gene_sets))

    return [np.prod(site_probabilities(sets, pool_sites, data)) for sets in gene_sets]


def predict_minimum(gene_sites: Iterable[np.ndarray], data: pd.DataFrame) -> float:
    """Return minimum fidelity of things in a pool.

    Args:
        pool_sites (Iterable[np.ndarray]): iterable of ndarray's containing gg sites.
                                           each array corresponds to a gene.

    Returns
    -------
        Lowest fidelity for a gene in a pool.

    """
    return min(geneset_fidelity(gene_sites, data))


def predict_average(gene_sites: Iterable[np.ndarray], data: pd.DataFrame) -> float:
    """Return average fidelity for genes in a pool.

    Args:
        pool_sites (Iterable[np.ndarray]): iterable of ndarray's containing gg sites.
                                           each array corresponds to a gene.

    Returns
    -------
        Average fidelity for a gene in a pool.
    """
    return sum(geneset_fidelity(gene_sites, data)) / len(gene_sites)
