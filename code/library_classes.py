"""LibraryGene class."""

from typing import Union, Any, Optional
from collections import defaultdict
from itertools import count, chain
import random
import string
from math import ceil

from more_itertools import sliding_window, chunked, chunked_even
import pandas as pd
import numpy as np
from Bio.Seq import Seq
from tqdm import tqdm

from data_classes import Enzyme, PrimerIterator
from helpers import unique_orthogonal, random_dna, dna_contains_seq
from predict_fidelity import predict_fidelity, predict_minimum, predict_minimum_site, geneset_fidelity

from joblib import Parallel, delayed

#pylint:disable=too-many-instance-attributes
#pylint:disable=too-many-arguments

MAX_START_SITE_ATTEMPTS = 10000
MAX_CANDIDATE_SELECTION_ATTEMPTS = 500
# Seeds the starting junction assignment in Pool/SAPool.__assign_start_sites, so a pool's
# starting state is reproducible run to run. Any value works; changing it re-rolls the
# starting state of every pool, so a pool that could not reach an orthogonal start may now
# reach one -- and every other pool's design changes with it.
START_SITE_SEED = 1601104904


def _find_overlapping_matches(sequence: str, motif: str) -> list[int]:
    """Return overlapping motif matches in sequence."""

    positions = []
    start = 0
    while True:
        idx = sequence.find(motif, start)
        if idx == -1:
            break
        positions.append(idx)
        start = idx + 1

    return positions


def find_internal_cut_junctions(
    sequence: str,
    enzyme: Enzyme,
    offset_map: dict = None,
) -> list[tuple[str, int]]:
    """Infer internal junction overhangs and split positions from enzyme sites.

    When *offset_map* is provided it must be a dict mapping each
    recognition-site start position (int) to the split offset (int, 1-5)
    chosen by ``bin_sequences.select_offsets_for_gene``.  This allows the
    caller to choose variable offsets per site for overhang orthogonality.

    When *offset_map* is ``None`` the midpoint of the recognition site is
    used as a default so the site is split roughly in half.
    """

    seq = str(sequence).upper()
    junctions = {}
    default_offset = len(enzyme.seq) // 2

    for idx in _find_overlapping_matches(seq, enzyme.seq):
        # Use the per-site offset if provided, otherwise fall back to midpoint.
        offset = offset_map.get(idx, default_offset) if offset_map else default_offset
        pos = idx + offset
        if 0 <= pos <= len(seq) - enzyme.site_size:
            junctions[pos] = seq[pos:pos + enzyme.site_size]

    if enzyme.revc_seq != enzyme.seq:
        for idx in _find_overlapping_matches(seq, enzyme.revc_seq):
            offset = offset_map.get(idx, default_offset) if offset_map else default_offset
            pos = idx + offset
            if 0 <= pos <= len(seq) - enzyme.site_size:
                junctions[pos] = seq[pos:pos + enzyme.site_size]

    return [(ggsite, pos) for pos, ggsite in sorted(junctions.items())]


def allocate_fragment_counts(segment_lengths: list[int], total_fragments: int) -> list[int]:
    """Allocate target fragment counts across segments while preserving at least one per segment."""

    if total_fragments < len(segment_lengths):
        raise ValueError('Total fragments cannot be smaller than the number of forced segments.')

    total_length = sum(segment_lengths)
    if total_length <= 0:
        return [1 for _ in segment_lengths]

    ideal_fragments = [length * total_fragments / total_length for length in segment_lengths]
    fragment_counts = [max(1, int(np.floor(value))) for value in ideal_fragments]

    while sum(fragment_counts) < total_fragments:
        idx = max(
            range(len(segment_lengths)),
            key=lambda i: (ideal_fragments[i] - fragment_counts[i], segment_lengths[i])
        )
        fragment_counts[idx] += 1

    while sum(fragment_counts) > total_fragments:
        candidates = [i for i, count in enumerate(fragment_counts) if count > 1]
        if not candidates:
            break
        idx = min(
            candidates,
            key=lambda i: (ideal_fragments[i] - fragment_counts[i], segment_lengths[i])
        )
        fragment_counts[idx] -= 1

    return fragment_counts


def get_coding_space(oligo_len: int, fprimer: str, rprimer: str, enzyme: Enzyme) -> int:
    """Estimate coding space in oligo that can be used for encoding constructs."""
    #pylint:disable=line-too-long

    return oligo_len - len(fprimer) - len(rprimer) - (enzyme.padding+len(enzyme.seq))*2 - enzyme.site_size

def optimize_pools(
    name: Any, genes: list[tuple[Any, str]], enzyme: Enzyme, upstream_bbsite: str,
    downstream_bbsite: str, other_used_sites: Union[list[str], None],
    forward_primer: Union[str, None], reverse_primer: Union[str, None], illegal_dna_sequences: tuple[str], oligo_len: int,
    nfrags: int, ligation_data: np.ndarray, nopt_steps: int, random_seed: int, optimization: str,
    forced_cut_sites: bool = False,
    forced_offsets: dict = None,
) -> tuple["Pool", float, int]:
    """Optimize a single subassembly pool. Called by Library."""

    if optimization == 'greedy':
        pool = Pool(
            name=name,
            genes=genes,
            enzyme=enzyme,
            upstream_bbsite=upstream_bbsite,
            downstream_bbsite=downstream_bbsite,
            other_used_sites=other_used_sites,
            forward_primer=forward_primer,
            reverse_primer=reverse_primer,
            oligo_len=oligo_len,
            nfrags=nfrags,
            ligation_data=ligation_data,
            illegal_dna_sequences=illegal_dna_sequences,
            forced_cut_sites=forced_cut_sites,
            forced_offsets=forced_offsets,
        )

    elif optimization == 'simulated_annealing':
        pool = SAPool(
            name=name,
            genes=genes,
            enzyme=enzyme,
            upstream_bbsite=upstream_bbsite,
            downstream_bbsite=downstream_bbsite,
            other_used_sites=other_used_sites,
            forward_primer=forward_primer,
            reverse_primer=reverse_primer,
            oligo_len=oligo_len,
            nfrags=nfrags,
            ligation_data=ligation_data,
            illegal_dna_sequences=illegal_dna_sequences,
            forced_cut_sites=forced_cut_sites,
            forced_offsets=forced_offsets,
        )

    else:
        raise ValueError('`optimization` must be `simulated_annealing` or `greedy`.')

    fidelity = pool.optimize(nopt_steps=nopt_steps, random_seed=int(random_seed), disable_progress=True)

    return pool, fidelity, random_seed


class Library:
    """The Library object coordinates the design of genes."""

    def __init__(
        self,
        genes: list[tuple[Any, str]],
        primers: PrimerIterator,
        oligo_len: int,
        enzyme: str,
        upstream_bbsite: str,
        downstream_bbsite: str,
        other_used_sites: Union[np.ndarray, None],
        illegal_dna_sequences: tuple[str],
        min_size: int = 40,
        wiggle_room: int = 24,
        forced_cut_sites: bool = False,
        forced_offsets: dict = None,
    ):

        self.genes = genes
        self.primers = primers.primers
        self.oligo_len = oligo_len
        self.enzyme = enzyme
        self.upstream_bbsite = upstream_bbsite
        self.downstream_bbsite = downstream_bbsite
        # `or` doesn't work with numpy arrays — bool(empty_array) raises
        # ValueError. Handle None, empty list, empty array, and populated
        # array all consistently.
        self.other_used_sites = (
            np.asarray(other_used_sites)
            if other_used_sites is not None and len(other_used_sites) > 0
            else np.array([])
        )
        self.illegal_dna_sequences = illegal_dna_sequences
        self.min_size = min_size
        self.forced_cut_sites = forced_cut_sites
        # Per-gene forced-offset map from bin_sequences.  Keys are gene IDs,
        # values are lists of {site_position, split_offset, overhang} dicts.
        self.forced_offsets = forced_offsets or {}
        self.nfrags = self.estimate_nfrags(wiggle_room=wiggle_room)


        self._max_primer_space = self.__get_max_primer_space()

        self.optimized_pools = None
        self.all_opt_runs = None


    #? TODO: I think you want most of the library arguments down here
    #? TODO: Be careful - you have two things labelled 'optimize_pools' - you need to change that.
    def optimize_pools(
            self, nopt_steps: int, njobs: int, njunctions: int, ligation_data: pd.DataFrame,
            optimization: str, wiggle_room: int, nopt_runs: Optional[int] = None, opt_seeds: Optional[list[int]] = None
    ) -> list["Pool"]:
        """Optimize each pool in the library. Each pool is run for the number of nopt_runs
        with each run using a different random seed.
        
        Args:
            nopt_steps: Number of steps to run the optimization.
            nopt_runs: Number of times to optimize each pool.
            njobs: Number of CPUs to use for separate optimization runs.
            njunctions: Number of junctions used per pool - should include the upstream
                and downstream sites.
            ligation_data: DataFrame containing ligation freq data for all GG sites. Index
                and Columns should be str formatted GG sites.
        """
        #pylint:disable=line-too-long
        
        ngenes_per_pool = (njunctions - len([s for s in [self.upstream_bbsite, self.downstream_bbsite] if s]) - len(self.other_used_sites)) // (self.nfrags - 1)
        npools = ceil(len(self.genes) / ngenes_per_pool)

        print(f"Target number of genes per pool: {ngenes_per_pool} genes assembled in {npools} pools.")
        print(f"Genes are broken into {self.nfrags} fragments.")

        # if not enough primers for estimated pools, raise error
        if len(self.primers) < (len(self.genes)/ngenes_per_pool):
            raise ValueError('Not enough primers for estimated number of pools.')

        # Flatten (pool, seed) pairs into a single work list so joblib can
        # saturate all njobs cores across pools instead of only within a pool.
        work_items = []
        for i, gene_pool, (pfor, prev) in zip(
            count(0), chunked_even(self.genes, ngenes_per_pool), self.primers
        ):
            for rand_seed in opt_seeds:
                work_items.append((i, gene_pool, pfor, prev, int(rand_seed)))

        print(
            f'Optimizing library ({npools} pools x {len(opt_seeds)} seeds '
            f'= {len(work_items)} runs) across {njobs} workers...'
        )
        all_opt_runs = Parallel(n_jobs=njobs)(
            delayed(optimize_pools)(
                name=i,
                genes=gene_pool,
                enzyme=self.enzyme,
                upstream_bbsite=self.upstream_bbsite,
                downstream_bbsite=self.downstream_bbsite,
                other_used_sites=self.other_used_sites,
                forward_primer=pfor,
                reverse_primer=prev,
                illegal_dna_sequences=self.illegal_dna_sequences,
                oligo_len=self.oligo_len,
                nfrags=self.nfrags,
                ligation_data=ligation_data,
                nopt_steps=nopt_steps,
                random_seed=rand_seed,
                optimization=optimization,
                forced_cut_sites=self.forced_cut_sites,
                forced_offsets=self.forced_offsets,
            )
            for i, gene_pool, pfor, prev, rand_seed in tqdm(work_items, ncols=100)
        )

        # Group runs by pool name and keep the highest-fidelity run per pool.
        by_pool = defaultdict(list)
        for run in all_opt_runs:
            by_pool[run[0].name].append(run)

        optimized = [
            sorted(by_pool[pool_idx], key=lambda x: x[1])[-1]
            for pool_idx in sorted(by_pool.keys())
        ]

        self.all_opt_runs = all_opt_runs
        self.optimized_pools = optimized


    def estimate_nfrags(self, wiggle_room) -> int:
        """Estimate the number of fragments the longest gene has to be broken into.
        This value is used to fragment all genes in the library into the same number.
        This is to ward against variable assembly efficiencies due to fragment number.

        Returns: integer indicating number of fragments library should be broken into.
        """

        # get longest pairs of primers - they should be the same length, but in case they're not...
        longest_primers = ["", ""]
        for pfor, prev in self.primers:
            if sum(map(len, [pfor.sequence, prev.sequence])) > sum(map(len, longest_primers)):
                longest_primers = [pfor.sequence, prev.sequence]
            else:
                continue

        # identify longest sequence length to fragment
        longest_gene = max(map(len, [g[1] for g in self.genes]))
        # subtract some bp from oligo_len so we do not get sequences that pefectly fit oligo_len
        coding_space = get_coding_space(
            self.oligo_len-wiggle_room,
            fprimer=longest_primers[0],
            rprimer=longest_primers[1],
            enzyme=self.enzyme
        )

        for nfrags in count(1):
            if ceil(longest_gene / nfrags) <= coding_space:
                break

        if self.forced_cut_sites:
            max_internal_cuts = max(
                len(find_internal_cut_junctions(
                    sequence, self.enzyme,
                    offset_map=self._build_offset_map(gene_name),
                ))
                for gene_name, sequence in self.genes
            )
            return nfrags + max_internal_cuts

        return nfrags

        return None

    def _build_offset_map(self, gene_name: str) -> dict:
        """Convert the JSON offset list for *gene_name* into the
        ``{site_position: split_offset}`` dict that
        :func:`find_internal_cut_junctions` expects.

        Returns an empty dict when no offsets were provided for this gene
        (which causes the default midpoint behaviour).
        """
        entries = self.forced_offsets.get(gene_name, [])
        if not entries:
            return {}
        return {int(e["site_position"]): int(e["split_offset"]) for e in entries}

    def package_library(self, add_primers: bool = True, pad_oligo: bool = True) -> pd.DataFrame:
        """Get optimization output for all pools in library."""
        #pylint:disable=line-too-long

        output = pd.concat(
            [p[0].package_pool(add_primers=add_primers, pad_oligo=pad_oligo) for p in self.optimized_pools],
            ignore_index=True
        )

        return output

    def package_oligos(self, add_primers: bool = True, pad_oligo: bool = True) -> pd.DataFrame:
        """Get oligo output for all pools in library."""
        #pylint:disable=line-too-long

        output = pd.concat(
            [p[0].package_oligos(add_primers=add_primers, pad_oligo=pad_oligo) for p in self.optimized_pools],
            ignore_index=True
        )

        return output

    def __get_max_primer_space(self) -> int:
        """Return largest space taken up by a primer pair in oligo"""

        return np.array(
            sum([len(pfor.sequence), len(prev.sequence)]) for pfor, prev in zip(self.primers)
        )


class Pool:
    """Class object to design GG sites for subassembly pool."""

    def __init__(
        self,
        name: Any,
        genes: list[tuple[Any, str]],
        enzyme: Enzyme,
        upstream_bbsite: str,
        downstream_bbsite: str,
        other_used_sites: Union[list[str], None],
        forward_primer: Union[str, None],
        reverse_primer: Union[str, None],
        illegal_dna_sequences: tuple[str],
        oligo_len,
        nfrags,
        ligation_data,
        forced_cut_sites: bool = False,
        forced_offsets: dict = None,
    ):
        self.name = name
        self.enzyme = enzyme
        self.upstream_bbsite = upstream_bbsite if upstream_bbsite else ""
        self.downstream_bbsite = downstream_bbsite if downstream_bbsite else ""
        # Filter out empty strings from other_used_sites
        # Same numpy-truthiness pitfall as Library.__init__: `(arr or [])`
        # raises ValueError when arr is an empty np.array. Treat None / empty /
        # populated all consistently as a list of truthy entries.
        if other_used_sites is None or len(other_used_sites) == 0:
            self.other_used_sites = []
        else:
            self.other_used_sites = [s for s in other_used_sites if s]
        self.fprimer = forward_primer
        self.rprimer = reverse_primer
        self.oligo_len = oligo_len
        self.nfrags = nfrags
        self.ligation_data = ligation_data
        self.illegal_dna_sequences = illegal_dna_sequences
        self.forced_cut_sites = forced_cut_sites
        self.forced_offsets = forced_offsets or {}

        self.genes = self.__instantiate_genes(genes)
        self.__assign_start_sites()


        # optimization information
        self.optimized_sites = None
        self.opt_trajectory = None
        self.optimized_fidelity = None

    def __instantiate_genes(self, genes) -> list["Gene"]:
        """Instantiate library sequences as Gene objects for optimization."""

        inst_genes = [
            Gene(
                i, g,
                self.upstream_bbsite,
                self.downstream_bbsite,
                self.other_used_sites,
                self.enzyme,
                self.fprimer,
                self.rprimer,
                self.oligo_len,
                self.illegal_dna_sequences,
                forced_cut_sites=self.forced_cut_sites,
                forced_offsets=self.forced_offsets.get(i, None),
            ) for i,g in genes
        ]

        return inst_genes

    def __assign_start_sites(self) -> None:
        """Randomize starting GG sites for genes in subassembly pool."""
        #pylint:disable=line-too-long
        random.seed(START_SITE_SEED)

        candidates = list(chain(*[g.get_start_sites_range(self.nfrags) for g in self.genes]))
        selected_sites = np.array(
            [random.choice(c) for c in candidates]
        )

        # A window is fixed when it has exactly one option and that option is a forced site.
        is_fixed = [len(c) == 1 and bool(c[0][2]) for c in candidates]
        movable_indices = [i for i, fixed in enumerate(is_fixed) if not fixed]

        # Fail fast when fixed junctions from different genes already conflict.
        fixed_ggsites = [str(selected_sites[i][0]) for i, fixed in enumerate(is_fixed) if fixed]
        if fixed_ggsites:
            fixed_wc = [str(Seq(s).reverse_complement()) for s in fixed_ggsites]
            if len(set(fixed_ggsites + fixed_wc)) < len(fixed_ggsites) * 2:
                raise RuntimeError(
                    f"Pool {self.name}: internal enzyme cut sites produce conflicting "
                    "(non-orthogonal) overhangs across genes in this pool. "
                    "These genes cannot share a pool under forced cut-site mode."
                )

        # Edge case: no movable windows — check current state immediately.
        if not movable_indices:
            if unique_orthogonal(selected_sites[:,0]):
                for sites, g in zip(chunked(selected_sites, self.nfrags-1), self.genes):
                    g.assigned_sites = pd.DataFrame.from_dict([
                        {'ggsite':s[0], 'pos':int(s[1]), 'fixed':bool(s[2])} for s in sites
                    ])
                return
            raise RuntimeError(
                f"Pool {self.name}: all junctions are fixed but are not orthogonal "
                "— no movable junctions available to resolve the conflict."
            )

        for _ in range(MAX_START_SITE_ATTEMPTS):

            change_idx = random.choice(movable_indices)
            new_sites = np.copy(selected_sites)
            new = random.choice(candidates[change_idx])
            new_sites[change_idx] = new
            wc_new_sites = [str(Seq(s).reverse_complement()) for s in new_sites[:,0]]

            if len(set(new_sites[:,0].tolist() + wc_new_sites)) >= len(set(selected_sites[:,0].tolist() + [str(Seq(s).reverse_complement()) for s in selected_sites[:,0]])):
                selected_sites = new_sites

            if unique_orthogonal(selected_sites[:,0]):
                for sites, g in zip(chunked(selected_sites, self.nfrags-1), self.genes):
                    # need to make pos integer
                    g.assigned_sites = pd.DataFrame.from_dict([
                        {'ggsite':s[0], 'pos':int(s[1]), 'fixed':bool(s[2])} for s in sites
                    ])
                break
        else:
            raise RuntimeError(
                f"Pool {self.name}: failed to assign orthogonal start junctions "
                f"after {MAX_START_SITE_ATTEMPTS} attempts."
            )



    def optimize(self, nopt_steps: int, random_seed: int, disable_progress: bool = False) -> float:
        """Optimize GG site usage to find orthogonal site options."""

        random.seed(int(random_seed))

        current_state: list[pd.DataFrame] = [g.assigned_sites for g in self.genes]
        # best_state=np.hstack([g.assigned_sites.pos.to_numpy() for i, g in enumerate(self.genes)])

        # start optimization trajectory with starting state of subassembly pool
        opt_trajectory = [
            predict_fidelity(
                np.hstack([
                    np.hstack([df.ggsite.to_numpy() for df in current_state]),
                    np.array([s for s in [self.upstream_bbsite, self.downstream_bbsite] if s])
                ]),
                self.ligation_data
            )
        ]

        for _ in tqdm(range(nopt_steps), ncols=100, total=nopt_steps, disable=disable_progress, leave=True):

            change_idx: int = random.choice(range(len(self.genes)))
            #altered by us at abstract!
            other_sites = [g.assigned_sites.ggsite.to_numpy() for i, g in enumerate(self.genes) if i != change_idx]
            if other_sites:
                unchanged_pool_sites = np.hstack(other_sites)
            else:
                unchanged_pool_sites = np.array([], dtype=str)
            #unchanged_pool_sites: np.ndarray[str] = np.hstack([g.assigned_sites.ggsite.to_numpy() for i, g in enumerate(self.genes) if i != change_idx])
            candidates: pd.DataFrame = self.genes[change_idx].shuffle_site(pool_ggsites=unchanged_pool_sites, min_dist=40)
            
            used_sites = np.hstack([
                unchanged_pool_sites,
                candidates.ggsite.to_numpy(),
                np.array([s for s in [self.upstream_bbsite, self.downstream_bbsite] if s]),
                np.array([s for s in self.other_used_sites if s])
            ])

            candidate_fidelity = predict_fidelity(used_sites, self.ligation_data)

            # we are doing a greedy optimization - if better, accept
            if candidate_fidelity >= opt_trajectory[-1]:
                self.genes[change_idx].assigned_sites = candidates  # update sites
                current_state = [g.assigned_sites for g in self.genes]
                opt_trajectory.append(candidate_fidelity)
            else:
                opt_trajectory.append(opt_trajectory[-1])  # use previous fidelity

        self.optimized_sites = current_state
        self.opt_trajectory = opt_trajectory
        self.optimized_fidelity = predict_fidelity(
            np.hstack([
                np.hstack([df.ggsite.to_numpy() for df in current_state]),
                np.array([s for s in [self.upstream_bbsite, self.downstream_bbsite] if s] + [s for s in self.other_used_sites if s])
            ]),
            self.ligation_data
        )
        self.min_gene_fidelity = predict_minimum(
            [df.ggsite.to_numpy() for df in self.optimized_sites] + [s for s in [self.upstream_bbsite, self.downstream_bbsite] if s],
            self.ligation_data
        )
        self.min_site_fidelity = predict_minimum_site(
            [np.array([df.ggsite.to_numpy() for df in self.optimized_sites]).flatten()] + [s for s in [self.upstream_bbsite, self.downstream_bbsite] if s],
            self.ligation_data
        )

        return self.optimized_fidelity

    def shuffle_site(self) -> pd.DataFrame:
        """Randomly select gene and shuffle GG site selections for that gene.
        Change only one GG site at a time.
        """

        gene_idx = random.choice(range(len(self.genes)))

        pool_sites = np.hstack(
            [g.assigned_sites.pos.to_numpy() for i, g in enumerate(self.genes) if i != gene_idx]
        )
        new_candidates = self.genes[gene_idx].shuffle_site(pool_ggsites=pool_sites, min_dist=40)

        return new_candidates


    def package_oligos(self, add_primers: bool = True, pad_oligo: bool = True) -> pd.DataFrame:
        """Format genes into fragmented oligos ready to order."""

        oligos = []
        for gene in self.genes:
            for oligo, letter in zip(gene.get_oligos(add_primers=add_primers,pad_oligo=pad_oligo), string.ascii_uppercase):
                oligos.append({'name':f"{gene.name}_{letter}", 'sequence':oligo})

        return pd.DataFrame.from_dict(oligos)

    def package_pool(self, add_primers: bool = True, pad_oligo: bool = True) -> pd.DataFrame:
        """Return optimization output for pool."""

        min_gene_fidelity = predict_minimum(
            [df.ggsite.to_numpy() for df in self.optimized_sites] + [s for s in [self.upstream_bbsite, self.downstream_bbsite] if s],
            self.ligation_data
        )
        min_site_fidelity = predict_minimum_site(
            [np.array([df.ggsite.to_numpy() for df in self.optimized_sites]).flatten()] + [s for s in [self.upstream_bbsite, self.downstream_bbsite] if s],
            self.ligation_data
        )

        outputs = []
        for gene in self.genes:
            gene_output = gene.package_gene(add_primers=add_primers, pad_oligo=pad_oligo)
            gene_output = gene_output | {'pool_id':self.name, 'fidelity':self.optimized_fidelity, 'min_gene_fidelity':min_gene_fidelity, 'min_site_fidelity':min_site_fidelity}
            outputs.append(gene_output)

        return pd.DataFrame.from_dict(outputs)


class SAPool:
    """Class object to design GG sites for subassembly pool."""

    def __init__(
        self,
        name: Any,
        genes: list[tuple[Any, str]],
        enzyme: Enzyme,
        upstream_bbsite: str,
        downstream_bbsite: str,
        other_used_sites: Union[list[str], None],
        forward_primer: Union[str, None],
        reverse_primer: Union[str, None],
        illegal_dna_sequences: tuple[str],
        oligo_len,
        nfrags,
        ligation_data,
        forced_cut_sites: bool = False,
        forced_offsets: dict = None,
    ):
        self.name = name
        self.enzyme = enzyme
        self.upstream_bbsite = upstream_bbsite if upstream_bbsite else ""
        self.downstream_bbsite = downstream_bbsite if downstream_bbsite else ""
        # numpy-truthiness pitfall: `(arr or [])` raises ValueError on an
        # empty np.array. Library.optimize_pools passes its stored numpy
        # array through to here, so we have to handle that case.
        if other_used_sites is None or len(other_used_sites) == 0:
            self.other_used_sites = []
        else:
            self.other_used_sites = [s for s in other_used_sites if s]
        self.fprimer = forward_primer
        self.rprimer = reverse_primer
        self.oligo_len = oligo_len
        self.nfrags = nfrags
        self.ligation_data = ligation_data
        self.illegal_dna_sequences = illegal_dna_sequences
        self.forced_cut_sites = forced_cut_sites
        self.forced_offsets = forced_offsets or {}

        self.genes = self.__instantiate_genes(genes)
        self.__assign_start_sites()


        # optimization information
        self.optimized_sites = None
        self.opt_trajectory = None
        self.optimized_fidelity = None
        self.min_gene_fidelity = None
        self.min_site_fidelity = None

    def __instantiate_genes(self, genes) -> list["Gene"]:
        """Instantiate library sequences as Gene objects for optimization."""

        inst_genes = [
            Gene(
                i, g,
                self.upstream_bbsite,
                self.downstream_bbsite,
                self.other_used_sites,
                self.enzyme,
                self.fprimer,
                self.rprimer,
                self.oligo_len,
                self.illegal_dna_sequences,
                forced_cut_sites=self.forced_cut_sites,
                forced_offsets=self.forced_offsets.get(i, None),
            ) for i,g in genes
        ]

        return inst_genes


    def __assign_start_sites(self) -> None:
        """Randomize starting GG sites for genes in subassembly pool."""
        #pylint:disable=line-too-long
        random.seed(START_SITE_SEED)

        candidates = list(chain(*[g.get_start_sites_range(self.nfrags) for g in self.genes]))
        selected_sites = np.array(
            [random.choice(c) for c in candidates]
        )

        # A window is fixed when it has exactly one option and that option is a forced site.
        is_fixed = [len(c) == 1 and bool(c[0][2]) for c in candidates]
        movable_indices = [i for i, fixed in enumerate(is_fixed) if not fixed]

        # Fail fast when fixed junctions from different genes already conflict.
        fixed_ggsites = [str(selected_sites[i][0]) for i, fixed in enumerate(is_fixed) if fixed]
        if fixed_ggsites:
            fixed_wc = [str(Seq(s).reverse_complement()) for s in fixed_ggsites]
            if len(set(fixed_ggsites + fixed_wc)) < len(fixed_ggsites) * 2:
                raise RuntimeError(
                    f"SAPool {self.name}: internal enzyme cut sites produce conflicting "
                    "(non-orthogonal) overhangs across genes in this pool. "
                    "These genes cannot share a pool under forced cut-site mode."
                )

        # Edge case: no movable windows — check current state immediately.
        if not movable_indices:
            if unique_orthogonal(selected_sites[:,0]):
                for sites, g in zip(chunked(selected_sites, self.nfrags-1), self.genes):
                    g.assigned_sites = pd.DataFrame.from_dict([
                        {'ggsite':s[0], 'pos':int(s[1]), 'fixed':bool(s[2])} for s in sites
                    ])
                return
            raise RuntimeError(
                f"SAPool {self.name}: all junctions are fixed but are not orthogonal "
                "— no movable junctions available to resolve the conflict."
            )

        for _ in range(MAX_START_SITE_ATTEMPTS):

            change_idx = random.choice(movable_indices)
            new_sites = np.copy(selected_sites)
            new = random.choice(candidates[change_idx])
            new_sites[change_idx] = new
            wc_new_sites = [str(Seq(s).reverse_complement()) for s in new_sites[:,0]]

            if len(set(new_sites[:,0].tolist() + wc_new_sites)) >= len(set(selected_sites[:,0].tolist() + [str(Seq(s).reverse_complement()) for s in selected_sites[:,0]])):
                selected_sites = new_sites

            if unique_orthogonal(selected_sites[:,0]):
                for sites, g in zip(chunked(selected_sites, self.nfrags-1), self.genes):
                    # need to make pos integer
                    g.assigned_sites = pd.DataFrame.from_dict([
                        {'ggsite':s[0], 'pos':int(s[1]), 'fixed':bool(s[2])} for s in sites
                    ])
                break
        else:
            raise RuntimeError(
                f"SAPool {self.name}: failed to assign orthogonal start junctions "
                f"after {MAX_START_SITE_ATTEMPTS} attempts."
            )


    def optimize(self, nopt_steps: int, random_seed: int, disable_progress: bool = False) -> float:
        """Optimize GG site usage to find orthogonal site options."""

        random.seed(random_seed)
        start_temp: float = 0.005
        end_temp: float = .00001

        # this is a dict of genes where the key is the gene index
        current_state: list[pd.DataFrame] = {i:g.assigned_sites for i,g in enumerate(self.genes)}
        best_state: list[pd.DataFrame] = {i:g.assigned_sites for i,g in enumerate(self.genes)}

        # start optimization trajectory with starting state of subassembly pool
        start_fidelity = predict_fidelity(
                np.hstack([
                    np.hstack([df.ggsite.to_numpy() for df in list(current_state.values())]),
                    np.array([s for s in [self.upstream_bbsite, self.downstream_bbsite] if s])
                ]),
                self.ligation_data
            )
        opt_trajectory = [(start_fidelity, start_fidelity, 0, 0, 0, 0, start_temp)]  # (best, current, candidate fidelity, energy_diff, contender, thing to beat, temp)

        # change log range
        for temp in tqdm(np.linspace(start_temp, end_temp, nopt_steps), ncols=100, total=nopt_steps, disable=disable_progress, leave=True):

            candidate_attempts = 0
            while True:
                candidate_attempts += 1
                if candidate_attempts > MAX_CANDIDATE_SELECTION_ATTEMPTS:
                    raise RuntimeError(
                        f"SAPool {self.name}: unable to find valid candidate junction set "
                        f"after {MAX_CANDIDATE_SELECTION_ATTEMPTS} attempts at temperature {temp}."
                    )
                change_idx: int = random.choice(range(len(self.genes)))
                # pool sites from the genes
                other_sites = [g.assigned_sites.ggsite.to_numpy() for i, g in enumerate(self.genes) if i != change_idx]
                #changed by us at abstract
                if other_sites:
                    unchanged_pool_sites = np.hstack(other_sites)
                else:
                    unchanged_pool_sites = np.array([], dtype=str)
                #unchanged_pool_sites: np.ndarray[str] = np.hstack([g.assigned_sites.ggsite.to_numpy() for i, g in enumerate(self.genes) if i != change_idx])
                # these are a new set of GG sites from change_idx gene - they have to actually be assigned to the gene
                candidates: pd.DataFrame = self.genes[change_idx].shuffle_site(pool_ggsites=unchanged_pool_sites, min_dist=40)

                # if shuffle sites fails, pick different gene to optimize
                if candidates is not None:
                    break
            
            
            used_sites = np.hstack([
                unchanged_pool_sites,
                candidates.ggsite.to_numpy(),
                np.array([s for s in [self.upstream_bbsite, self.downstream_bbsite] if s]),
                np.array([s for s in self.other_used_sites if s])
            ])

            candidate_fidelity = predict_fidelity(used_sites.tolist(), self.ligation_data)
            energy_diff = candidate_fidelity - opt_trajectory[-1][1]
            thing_to_beat = random.random()
            contender = np.exp(min([0, energy_diff / temp]))

            if contender > thing_to_beat:

                # if we've gotten too far away from the best, then reset to the best
                if (opt_trajectory[-1][0] - candidate_fidelity) > 0.01:
                    current_state = best_state
                    for i, ggset in best_state.items():
                        self.genes[i].assigned_sites = ggset

                    # append the fidelity - best and current are now best, candidate is what triggered reset to best
                    opt_trajectory.append((opt_trajectory[-1][0], opt_trajectory[-1][0], candidate_fidelity, energy_diff, contender, thing_to_beat, temp))

                else:
                    self.genes[change_idx].assigned_sites = candidates
                    current_state = {i:g.assigned_sites for i,g in enumerate(self.genes)}
                
                    # if new fidelity is better than the best fidelity, update best fidelity
                    if candidate_fidelity > opt_trajectory[-1][0]:
                        best_state = current_state

                        opt_trajectory.append((candidate_fidelity, candidate_fidelity, candidate_fidelity, energy_diff, contender, thing_to_beat, temp))
                    else:
                        # don't update best, so use old version
                        opt_trajectory.append((opt_trajectory[-1][0], candidate_fidelity, candidate_fidelity, energy_diff, contender, thing_to_beat, temp))
            
            # if change is rejected, do nothing except update trajectory with old fidelity
            else:
                opt_trajectory.append([opt_trajectory[-1][0], opt_trajectory[-1][1], candidate_fidelity, energy_diff, contender, thing_to_beat, temp])


        self.optimized_sites = best_state
        self.opt_trajectory = opt_trajectory
        self.optimized_fidelity = predict_fidelity(
            np.hstack([
                np.hstack([df.ggsite.to_numpy() for df in list(best_state.values())]),
                np.array([s for s in [self.upstream_bbsite, self.downstream_bbsite] if s] + [s for s in self.other_used_sites if s])
            ]),
            self.ligation_data
        )

        self.min_gene_fidelity = predict_minimum(
            [df.ggsite.tolist() for df in list(self.optimized_sites.values())] + [[s] for s in [self.upstream_bbsite, self.downstream_bbsite] if s],
            self.ligation_data
        )
        self.min_site_fidelity = predict_minimum_site(
            list(chain(*[df.ggsite.tolist() for df in list(self.optimized_sites.values())])) + [s for s in [self.upstream_bbsite, self.downstream_bbsite] if s],
            self.ligation_data
        )


        return self.optimized_fidelity

    def shuffle_site(self) -> pd.DataFrame:
        """Randomly select gene and shuffle GG site selections for that gene.
        Change only one GG site at a time.
        """

        gene_idx = random.choice(range(len(self.genes)))

        pool_sites = np.hstack(
            [g.assigned_sites.pos.to_numpy() for i, g in enumerate(self.genes) if i != gene_idx]
        )
        new_candidates = self.genes[gene_idx].shuffle_site(pool_ggsites=pool_sites, min_dist=40)

        return new_candidates


    def package_oligos(self, add_primers: bool = True, pad_oligo: bool = True) -> pd.DataFrame:
        """Format genes into fragmented oligos ready to order."""

        oligos = []
        for gene in self.genes:
            for oligo, letter in zip(gene.get_oligos(add_primers=add_primers,pad_oligo=pad_oligo), string.ascii_uppercase):
                oligos.append({'name':f"{gene.name}_{letter}", 'sequence':oligo})

        return pd.DataFrame.from_dict(oligos)

    def package_pool(self, add_primers: bool = True, pad_oligo: bool = True) -> pd.DataFrame:
        """Return optimization output for pool."""

        outputs = []
        for gene in self.genes:
            gene_output = gene.package_gene(add_primers=add_primers, pad_oligo=pad_oligo)
            gene_output = gene_output | {'pool_id':self.name, 'fidelity':self.optimized_fidelity, 'min_gene_fidelity':self.min_gene_fidelity, 'min_site_fidelity':self.min_site_fidelity}
            outputs.append(gene_output)

        # add support for getting individual gene fidelities
        outputs = pd.DataFrame.from_dict(outputs)
        gg_cols = outputs.columns[outputs.columns.str.startswith('ggsite_')]
        gene_ggsites = [row.loc[gg_cols].tolist() for _, row in outputs.iterrows()] + [[s for s in [self.upstream_bbsite, self.downstream_bbsite] if s] + [s for s in self.other_used_sites if s]]

        gene_fidelities = geneset_fidelity(gene_ggsites, self.ligation_data)
        outputs['gene_fidelity'] = gene_fidelities[:-1]

        return outputs



class Gene:
    """Class object to hold construct information."""

    def __init__(
        self,
        name: Any,
        sequence: str,
        upstream_bbsite: str,
        downstream_bbsite: str,
        other_used_sites: Union[list[str], None],
        enzyme: Enzyme,
        forward_primer: str,
        reverse_primer: str,
        oligo_len: int,
        illegal_dna_sequences: tuple[str],
        forced_cut_sites: bool = False,
        forced_offsets: list = None,
    ):
        self.name = name
        self.seq = sequence.upper()
        self.enzyme = enzyme
        self.upstream_bbsite = upstream_bbsite if upstream_bbsite else ""
        self.downstream_bbsite = downstream_bbsite if downstream_bbsite else ""
        # See note in SAPool.__init__: `(arr or [])` raises ValueError on an
        # empty np.array, which Library threads through.
        if other_used_sites is None or len(other_used_sites) == 0:
            self.other_used_sites = []
        else:
            self.other_used_sites = [s for s in other_used_sites if s]
        self.oligo_len = oligo_len
        self.illegal_dna_sequences = illegal_dna_sequences
        self.forced_cut_sites = forced_cut_sites
        # Convert the list of offset dicts to {site_position: split_offset}.
        self._offset_map = (
            {int(e["site_position"]): int(e["split_offset"]) for e in forced_offsets}
            if forced_offsets else {}
        )

        self.fprimer = forward_primer
        self.rprimer = reverse_primer

        self.coding_space = get_coding_space(
            self.oligo_len, self.fprimer.sequence, self.rprimer.sequence, self.enzyme
        )

        self.ggsite_options = self.__populate_sites()
        self.fixed_sites = self.__get_fixed_sites()
        self.assigned_sites = None

    def __get_fixed_sites(self) -> pd.DataFrame:
        """Build immutable junctions derived from internal enzyme cut sites.

        Uses the per-site offset map (``self._offset_map``) when available
        so that the split positions match the orthogonality decisions made
        by ``bin_sequences``.
        """

        if not self.forced_cut_sites:
            return pd.DataFrame(columns=['ggsite', 'pos', 'fixed'])

        fixed_sites = [
            {'ggsite':ggsite, 'pos':pos, 'fixed':True}
            for ggsite, pos in find_internal_cut_junctions(
                self.seq, self.enzyme, offset_map=self._offset_map,
            )
        ]
        if not fixed_sites:
            return pd.DataFrame(columns=['ggsite', 'pos', 'fixed'])

        return pd.DataFrame.from_dict(fixed_sites).drop_duplicates(subset=['pos']).sort_values('pos').reset_index(drop=True)

    def __populate_sites(self) -> pd.DataFrame:
        """Find all possible GG site options that are compatible with fragmentation constraints."""
        #pylint:disable=line-too-long

        ggsites = pd.DataFrame.from_dict([
            {'ggsite':"".join(ggsite),'pos':i} for i, ggsite in enumerate(sliding_window(self.seq, self.enzyme.site_size))
        ])
        disallowed_sites = np.hstack([
            np.array([s for s in [self.upstream_bbsite, self.downstream_bbsite] if s]),
            np.array([s for s in self.other_used_sites if s]),
            np.array([str(Seq(self.upstream_bbsite).reverse_complement()), str(Seq(self.downstream_bbsite).reverse_complement())]),
            np.array([str(Seq(s).reverse_complement()) for s in self.other_used_sites if s]),
            np.array(['GCGC', 'CGCG', 'ATAT', 'TATA', 'GGCC', 'GGCC', 'AATT', 'TTAA', 'TGCA', 'AGCT','TCGA', 'ACGT', 'GATC', 'GTAC', 'CATG', 'CTAG']),
            np.array(['AAAA', 'TTTT', 'CCCC', 'GGGG']), # repeats of the same base are bad news for oligo synthesis 
            np.array(['AATA', 'ATAA', 'ATTA', 'TAAT', 'TATT', 'TTAT', 'TAAA', 'TTTA']) # weak GG sites 
        ])
        # print(disallowed_sites)
        # retain sites that are no backbone or disallowed sites
        ggsites = ggsites.loc[~ggsites.ggsite.isin(disallowed_sites)]
        # print(ggsites)
        return ggsites

    def get_start_sites_range(self, nfrags: int) -> list[tuple]:
        """Provides list of GG sites that fit within the intial breakpoint windows."""
        #pylint:disable=line-too-long

        gene_length = len(self.seq)
        total_sites = nfrags - 1
        fixed_sites = self.fixed_sites.sort_values('pos').reset_index(drop=True)
        if fixed_sites.shape[0] > total_sites:
            raise ValueError(
                f"Gene {self.name}: found {fixed_sites.shape[0]} internal cut junctions but only "
                f"{total_sites} total junctions were allocated."
            )

        segment_edges = [0] + fixed_sites['pos'].tolist() + [gene_length]
        segment_lengths = [right - left for left, right in zip(segment_edges[:-1], segment_edges[1:])]
        segment_fragments = allocate_fragment_counts(segment_lengths, nfrags)

        candidate_windows = []
        fixed_positions = set(fixed_sites['pos'].tolist())
        for _, row in fixed_sites.iterrows():
            candidate_windows.append((int(row['pos']), [(row['ggsite'], int(row['pos']), True)]))

        for (left_edge, right_edge), segment_nfrags in zip(zip(segment_edges[:-1], segment_edges[1:]), segment_fragments):
            if segment_nfrags <= 1:
                continue

            segment_length = right_edge - left_edge
            centroids = [
                int(round(left_edge + (segment_length * idx / segment_nfrags)))
                for idx in range(1, segment_nfrags)
            ]
            boundaries = [left_edge] + centroids + [right_edge]
            biggest_diff = max(np.diff(boundaries)) if len(boundaries) > 1 else segment_length
            half_step = max((self.coding_space - biggest_diff) // 2, 0)

            for centroid in centroids:
                left_bound = max(left_edge, centroid - half_step)
                right_bound = min(right_edge - self.enzyme.site_size, centroid + half_step)
                candidates = self.ggsite_options[self.ggsite_options.pos.between(left_bound, right_bound)]
                candidates = candidates[~candidates.pos.isin(fixed_positions)]

                if candidates.empty:
                    candidates = self.ggsite_options[self.ggsite_options.pos.between(left_edge, right_edge - self.enzyme.site_size)]
                    candidates = candidates[~candidates.pos.isin(fixed_positions)]

                if candidates.empty:
                    raise ValueError(
                        f"Gene {self.name}: no movable GG-site candidates found between forced cut sites "
                        f"for segment {left_edge}-{right_edge}."
                    )

                shuffled = candidates.sample(frac=1.0, random_state=42)
                candidate_windows.append((centroid, [
                    (row.ggsite, int(row.pos), False) for row in shuffled.itertuples(index=False)
                ]))

        candidate_windows.sort(key=lambda item: item[0])
        return [candidate_list for _, candidate_list in candidate_windows]

    def shuffle_site(self, pool_ggsites: np.ndarray, min_dist: int):
        """Return pd.DataFrame of site candidates.

        The SA retry loop uses ``random.choice(range(self.assigned_sites.shape[0]))``
        and single-pass candidate sampling. An earlier refactor pre-filtered
        the choice to a list of indices where ``fixed == False``; even though
        that list is equal to ``range(N)`` for non-forced pools, materialising
        ``self.assigned_sites['fixed']`` before the loop changes downstream
        ``.iloc`` behaviour enough to drop SA fidelity measurably (sg_lowsim
        mean 0.994 → 0.922 across 198 single-gene pools). This version
        therefore keeps the loop byte-identical to the pre-refactor version
        for non-forced pools and derives the forced-cut guard from
        ``self.fixed_sites`` instead.
        """

        # make sure that assigned sites are in order
        if 'fixed' not in self.assigned_sites.columns:
            self.assigned_sites['fixed'] = False
        self.assigned_sites.sort_values('pos', ascending=True, inplace=True)

        # Forced-cut guard, computed from self.fixed_sites (a separate
        # DataFrame) rather than by materialising self.assigned_sites['fixed'].
        # Empirically, calling .all() / .to_numpy() on self.assigned_sites['fixed']
        # before the SA loop changes downstream .iloc behaviour in a way that
        # collapses fidelity on non-forced pools — so we touch only 'pos' on
        # assigned_sites below, and only when forced_positions is non-empty.
        if self.forced_cut_sites and not self.fixed_sites.empty:
            forced_positions = set(self.fixed_sites.pos.astype(int).tolist())
        else:
            forced_positions = set()

        # try to change sites 50 times before giving up:
        for _ in range(50):
            change_loc = random.choice(range(self.assigned_sites.shape[0]))
            # For a non-forced pool forced_positions is empty, the `if`
            # short-circuits, and the RNG/iloc pattern below is byte-identical
            # to the 440a112 version that gives pre-regression fidelity.
            if forced_positions:
                chosen_pos = int(self.assigned_sites.pos.iloc[change_loc])
                if chosen_pos in forced_positions:
                    continue

            keep_sites = self.assigned_sites.iloc[
                [i for i in range(self.assigned_sites.shape[0]) if i != change_loc]
            ]

            sections = np.split(np.arange(len(self.seq)), keep_sites.pos.to_numpy())
            longest_section = np.argmax(np.array(list(map(len, sections))))

            left_site_pos = sections[longest_section][0]
            right_site_pos = sections[longest_section][-1]+1

            allowed_left_pos = np.arange(left_site_pos+min_dist, left_site_pos+self.coding_space-4)
            allowed_right_pos = np.arange(right_site_pos-self.coding_space, right_site_pos-min_dist)  #NOTE I may be missing a + or - 4 here

            permissible_pos = np.intersect1d(allowed_left_pos, allowed_right_pos)


            try:
                candidates = self.ggsite_options[self.ggsite_options.pos.between(permissible_pos[0], permissible_pos[-1])]

                # remove any used sites - make sure to remove the WC pair, too - makes selection more efficient
                used_sites = np.hstack([
                    np.array([s for s in [self.upstream_bbsite, self.downstream_bbsite] if s] + [s for s in self.other_used_sites if s]),
                    np.array([str(Seq(s).reverse_complement()) for s in [self.upstream_bbsite, self.downstream_bbsite] if s] + [str(Seq(s).reverse_complement()) for s in self.other_used_sites if s]),
                    keep_sites.ggsite.to_numpy(),
                    np.array([str(Seq(s).reverse_complement()) for s in keep_sites.ggsite]),
                    pool_ggsites,
                    np.array([str(Seq(s).reverse_complement()) for s in pool_ggsites])
                ])
                candidates = candidates[~candidates.ggsite.isin(used_sites)]
                candidate = candidates.sample(n=1, random_state=42).assign(fixed=False)
                return pd.concat([keep_sites, candidate])
            except:
                continue


    def get_oligos(self, add_primers: bool = True, pad_oligo: bool = True):
        """Get oligos for gene.
        
        Args:
            primers: indicate whether primers should be added to the oligo sequence.
                Recommended for most cases unless you are adding primers yourself.
            pad_oligo: indicate whether random DNA sequence should be added between
                restriction sites and primer sites to make all oligos the same length.
                Recommended to avoid PCR bias.

        Returns:
            List of oligos.
        """
        if self.gene_assembles():
            frag_gene = self.__fragment_gene()
            if self.upstream_bbsite and self.downstream_bbsite:
                frag_gene = [self.__add_restriction_sites(f) for f in frag_gene]
            else:
                frag_gene[0] = self.__add_restriction_sites(frag_gene[0], type="fiveP")
                frag_gene[-1] = self.__add_restriction_sites(frag_gene[-1], type="threeP")
                frag_gene[1:-1] = [self.__add_restriction_sites(f, type="normal") for f in frag_gene[1:-1]]

        if pad_oligo:
            frag_gene = [self.__add_padding(f) for f in frag_gene]

        if add_primers:
            frag_gene = [self.__add_primers(f) for f in frag_gene]

        return frag_gene

    def package_gene(self, add_primers: bool = True, pad_oligo: bool = True):
        """Package gene optmization results."""

        output = {'gene_id':self.name, 'sequence':self.seq}
        oligos = {f'oligo_{i}':oligo for i, oligo in enumerate(self.get_oligos(add_primers, pad_oligo))}
        bbsites = {}
        if self.upstream_bbsite:
            bbsites['upstream_bbsite'] = self.upstream_bbsite
        else:
            bbsites['upstream_bbsite'] = ""
        if self.downstream_bbsite:
            bbsites['downstream_bbsite'] = self.downstream_bbsite
        else:
            bbsites['downstream_bbsite'] = ""
            
        extra_sites = {f'extra_ggsite_{i}':s for i, s in enumerate(self.other_used_sites)}
        ggsites = ggsites = {f'ggsite_{i}':site for i, site in enumerate(self.assigned_sites.sort_values('pos', ascending=True).ggsite)}
        # Emit assigned and fixed breakpoint positions so forced-cut behavior is
        # directly auditable in optimization_results.csv.
        assigned_positions = self.assigned_sites.sort_values('pos', ascending=True).pos.astype(int).tolist()
        fixed_positions = self.fixed_sites.sort_values('pos', ascending=True).pos.astype(int).tolist() if not self.fixed_sites.empty else []
        forced_meta = {
            'forced_cut_sites_enabled': bool(self.forced_cut_sites),
            'assigned_break_positions': ";".join(map(str, assigned_positions)),
            'fixed_break_positions': ";".join(map(str, fixed_positions)),
        }
        primers = {'fwd_primer':self.fprimer.sequence, 'rev_primer':self.rprimer.sequence}

        return output | oligos | bbsites | ggsites | extra_sites | forced_meta | primers

    def _validate_forced_sites_present(self) -> None:
        """Ensure all forced cut-site breakpoints are retained in assigned sites."""

        if not self.forced_cut_sites:
            return
        if self.fixed_sites.empty:
            return
        if self.assigned_sites is None or self.assigned_sites.empty:
            raise RuntimeError(
                f"Gene {self.name}: no assigned sites are available while forced_cut_sites is enabled."
            )

        assigned_positions = set(self.assigned_sites.pos.astype(int).tolist())
        fixed_positions = set(self.fixed_sites.pos.astype(int).tolist())
        missing_positions = sorted(fixed_positions - assigned_positions)
        if missing_positions:
            raise RuntimeError(
                f"Gene {self.name}: forced cut-site positions were not retained in assigned junctions: "
                f"{missing_positions}."
            )

    def __fragment_gene(self) -> list[str]:
        """Break gene into fragments based on optimized sites. Adds in GG sites
        Required to assemble all fragments together including any backbone sites.
        """

        # Defensive check: forced-cut mode must always keep internal fixed sites.
        self._validate_forced_sites_present()

        broken_gene = np.array_split(
            np.array(list(self.seq)),
            self.assigned_sites.sort_values('pos', ascending=True).pos.to_numpy()
        )

        fragments = []
        for frag, site in zip(broken_gene, self.assigned_sites.sort_values('pos', ascending=True).ggsite.to_numpy()):
            fragments.append("".join(frag) + site)

        # last fragment is not added because there are fewer sites than number of fragments - do this now
        fragments.append("".join(broken_gene[-1].tolist()))

        # Add in golden gate sites for backbone ligation only to first and last fragments
        fragments[0] = self.upstream_bbsite + fragments[0]
        fragments[-1] = fragments[-1] + self.downstream_bbsite

        return fragments

    def __add_restriction_sites(self, oligo: str, pad_bp: str = 'A', type = "normal") -> str:
        """Regurn oligo with restriction sites placed on either side.
        
        FIXME: right now this needs to be called after you add in all GG sites.
        """
        if type == "normal":
            forward_site = self.enzyme.seq + pad_bp*self.enzyme.padding
            reverse_site = pad_bp*self.enzyme.padding + self.enzyme.revc_seq
            return forward_site + oligo + reverse_site
        elif type == "fiveP":
            reverse_site = pad_bp*self.enzyme.padding + self.enzyme.revc_seq
            return oligo + reverse_site
        elif type == "threeP":
            forward_site = self.enzyme.seq + pad_bp*self.enzyme.padding
            return forward_site + oligo

        return 1
    
    def __add_padding(self, oligo: str) -> str:
        """Add random DNA padding to oligo."""
        #pylint: disable=unbalanced-tuple-unpacking

        extra_space = self.oligo_len - len(self.fprimer.sequence) - len(self.rprimer.sequence) - len(oligo)
        left, right = np.array_split(np.arange(extra_space), 2)

        while True:

            left_padding = random_dna(left.size).lower()
            right_padding = random_dna(right.size).lower()


            # ensure that the generated DNA does not contain any
            # disallowed sequences. Also make sure that these
            # sequences do not form when the padding meets the oligo
            # or primer.
            contains_element = []
            for illegal_element in ([self.enzyme.seq] +
                                    [*self.illegal_dna_sequences]):

                # overlap is 1 less than element length, otherwise
                # will match some elements (like enzyme) that are
                # supposed to be in oligo sequence.
                overlap = len(illegal_element) - 1

                #check left/upstream padding
                contains_element.append(
                    dna_contains_seq(
                        (self.fprimer.sequence[-overlap:] +
                            left_padding +
                            oligo[:overlap]),
                        illegal_element
                    )
                )

                # check right/downstream padding
                contains_element.append(
                    dna_contains_seq(
                        (oligo[-overlap:] +
                            right_padding +
                            self.rprimer.sequence[:overlap]),
                        illegal_element
                    )
                )


            if not any(contains_element):
                candidate_seq = "".join([
                    left_padding,
                    oligo,
                    right_padding,
                ])

                return candidate_seq

    def __add_primers(self, oligo: str) -> str:
        """Return oligo with forward and reverse primers attached."""

        return "".join([
            self.fprimer.sequence,
            oligo,
            self.rprimer.sequence
        ])


    def gene_assembles(self) -> bool:
        frag_gene = self.__fragment_gene()
        assembled = frag_gene[0]

        for frag in frag_gene[1:]:
            # check that site matches
            if  assembled[-self.enzyme.site_size:] == frag[:self.enzyme.site_size]:
                assembled = assembled + frag[self.enzyme.site_size:]
            else:
                raise ValueError('Golden Gate sites do not match between fragments.')

        # check that the AA sequence for assembled DNA is the same as the original AA sequence
        # This was changed by us at abstract - we were checking AA but we are only doing DNA!
        if self.upstream_bbsite and self.downstream_bbsite:
            assembled_aas = str(Seq(assembled[self.enzyme.site_size:-self.enzyme.site_size]))
        else:
            assembled_aas = str(Seq(assembled))

        if assembled_aas == str(Seq(self.seq)):
            return True
        else:
            raise ValueError('DNA sequence from assembled gene does not match \
                              the original DNA sequence.')
