import re
import shutil
import subprocess
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory

import MDAnalysis as mda
import numpy as np
from Bio.Data.IUPACData import protein_letters_3to1
from biobb_analysis.gromacs.gmx_cluster import gmx_cluster

import antibody_wf.utils as utils

# IMGT unique numbering of the V-DOMAIN:
# https://www.imgt.org/IMGTScientificChart/Nomenclature/IMGT-FRCDRdefinition.html
CDR_RANGES = [(27, 38), (56, 65), (105, 117)]
FRAMEWORK_RANGES = [(1, 26), (39, 55), (66, 104), (118, 129)]

_AA3TO1 = {k.upper(): v for k, v in protein_letters_3to1.items()}


def _seq(residues):
    """Return the one-letter sequence of a list of residues, using 'X' for unknown residues."""
    return ''.join(_AA3TO1.get(r.resname.upper(), 'X') for r in residues)


def imgt_region_ri(target_structure, anarcii_pdb, regions):
    """1-based residue indices of `regions` (IMGT ranges) in `target_structure`.

    The antibody of the target system may carry a different numbering and a different chain order
    than the ANARCII file, so the two are matched by sequence instead of by residue number. Raises
    if no chain order reproduces the target sequence exactly. Indices may repeat when a GRO file
    merges insertion-coded residues under one GROMACS residue index.
    """
    imgt = mda.Universe(str(anarcii_pdb))
    chains = {c: imgt.select_atoms(f'segid {c}').residues
              for c in dict.fromkeys(imgt.select_atoms('protein').atoms.segids)}
    # One C-alpha represents one GROMACS residue. Using Residue objects is
    # unsafe for GRO files because insertion codes are lost and MDAnalysis
    # merges adjacent residues with the same residue number and name.
    target_ca = mda.Universe(str(target_structure)).select_atoms('protein and name CA')
    n_antibody_ca = sum(len(v) for v in chains.values())
    # Keep the exact sequence check while avoiding MDAnalysis merging repeated GRO residues.
    target_seq = _seq(target_ca[:n_antibody_ca])

    order = next((p for p in permutations(chains)
                  if ''.join(_seq(chains[c]) for c in p) == target_seq), None)
    if order is None:
        raise RuntimeError(f'cannot match {Path(anarcii_pdb).name} onto '
                           f'{Path(target_structure).name} by sequence')

    ordered = [r for c in order for r in chains[c]]
    # Convert physical C-alpha positions to the residue indices understood by GROMACS.
    target_ri = target_ca[:n_antibody_ca].resindices + 1
    hit = lambda n: any(lo <= n <= hi for lo, hi in regions)
    region_ri = [int(target_ri[i]) for i, r in enumerate(ordered) if hit(r.resid)]
    return region_ri, order, int(target_ri[-1])


def _runs(indices):
    """[1,2,3,7,8] -> ['1-3', '7-8']"""
    # Repeated GRO residues share an index; make_ndx only needs it once.
    indices, runs, start = sorted(set(indices)), [], None
    for i, n in enumerate(indices):
        if start is None:
            start = n
        if i + 1 == len(indices) or indices[i + 1] != n + 1:
            runs.append(f'{start}-{n}')
            start = None
    return runs


def ri_selection(indices):
    """[1,2,3,7,8] -> 'ri 1-3 | ri 7-8'  ('ri' takes a single range per make_ndx command)."""
    return ' | '.join(f'ri {r}' for r in _runs(indices))


def _cluster_sizes(log_path):
    """Cluster sizes from a gmx cluster log, in the order the representatives are written.

    Only the first line of each cluster starts with its number; long member lists continue on
    lines that start with '|', so they are skipped.
    """
    return [int(m.group(1)) for line in Path(log_path).read_text().splitlines()
            if (m := re.match(r'\s*\d+\s*\|\s*(\d+)', line))]


def _rmsd_matrix(structure_path, traj_path, index_path, group):
    """Pairwise RMSD (nm) between the frames of `traj_path`, on the atoms of an index group.

    No fit, as gmx cluster does with 'nofit': the trajectory is already superposed on the
    framework. Every atom weighs the same, which is what gmx's mass weighting amounts to on a
    C-alpha group. float32, like gmx, so 10k frames take 400 MB.
    """
    atoms = mda.Universe(str(structure_path), str(traj_path)).atoms[
        np.array(utils.read_ndx(index_path)[group]) - 1]
    x = np.array([atoms.positions for _ in atoms.universe.trajectory], dtype=np.float64) / 10
    n, n_atoms = x.shape[:2]
    x = x.reshape(n, -1)
    sq = (x * x).sum(axis=1)
    rmsd = np.empty((n, n), dtype=np.float32)
    for start in range(0, n, 2000):
        block = sq[start:start + 2000, None] + sq[None, :] - 2 * x[start:start + 2000] @ x.T
        rmsd[start:start + 2000] = np.sqrt(np.maximum(block, 0) / n_atoms)
    np.fill_diagonal(rmsd, 0)
    return rmsd


def _gromos_count(rmsd, cutoff):
    """Number of clusters the gromos method of gmx cluster finds at `cutoff`.

    A port of gmx's loop: the frame with the most still-unclustered neighbours (itself included)
    becomes a centre, those neighbours its cluster, and the counts are updated. As in gmx, a frame
    already in a cluster can still be the next centre. gmx breaks ties in the neighbour count with
    an unstable sort and computes the RMSD with its own float rounding, so on 10k frames the count
    can differ from gmx by one or two clusters; cluster_loops confirms the result with gmx.
    """
    neighbours = rmsd < cutoff
    counts = neighbours.sum(axis=1, dtype=np.int64)
    free = np.ones(len(rmsd), dtype=bool)
    n_clusters = 0
    while counts.max() > 0:
        members = np.flatnonzero(neighbours[np.argmax(counts)] & free)
        free[members] = False
        counts -= neighbours[:, members].sum(axis=1, dtype=np.int64)
        n_clusters += 1
    return n_clusters


def _weighted_gromos(rmsd, cutoff, weights):
    """Members of every cluster of the gromos method with weighted frames, in the order found.

    The loop of _gromos_count with every frame counting as its weight instead of as one: the next
    centre is the frame with the most still-unclustered weight within `cutoff`. With all weights
    equal it finds the same clusters. Every weight has to be positive, so that a frame that is
    still free always counts itself and the loop ends.
    """
    neighbours = rmsd < cutoff
    # In blocks, as the bool matrix is cast to float for the product
    counts = np.concatenate([neighbours[start:start + 2000] @ weights
                             for start in range(0, len(rmsd), 2000)])
    free = np.ones(len(rmsd), dtype=bool)
    clusters = []
    while free.any():
        centre = np.argmax(counts)
        members = np.flatnonzero(neighbours[centre] & free)
        if not len(members):
            # A rounding residue on a frame with nothing free around it
            counts[centre] = 0
            continue
        free[members] = False
        counts -= neighbours[:, members] @ weights[members]
        clusters.append(members)
    return clusters


def _pdb_models(pdb_path):
    """Split a gmx cluster PDB into one block of lines per representative.

    gmx writes TITLE/REMARK/CRYST1 before each MODEL, so a block ends at ENDMDL. A single cluster
    is written with no MODEL record at all, and is wrapped in one here so pdb_splitmodel finds it.
    """
    blocks, current = [], []
    for line in Path(pdb_path).read_text().splitlines(keepends=True):
        if line.startswith('END') and not line.startswith('ENDMDL'):
            continue
        current.append(line)
        if line.startswith('ENDMDL'):
            blocks.append(current)
            current = []
    if not blocks and any(line.startswith('ATOM') for line in current):
        body = [line for line in current if line[:6] not in ('TITLE ', 'REMARK', 'CRYST1')]
        blocks = [['MODEL        1\n', *body, 'ENDMDL\n']]
    return blocks


def cluster_loops(input_structure_path, input_traj_path, input_index_path, output_pdb_path,
                  properties, min_clusters=20, tolerance=0.001, weights=None, log=print):
    """Cluster the loop conformations with the largest cutoff that yields `min_clusters` clusters.

    The 'cutoff' of `properties` is where the search starts: if it gives enough clusters it is
    raised, up to the largest pairwise RMSD of the trajectory, otherwise it is lowered, down to
    `tolerance`, bisecting in either direction to a resolution of `tolerance` nm. The search runs
    on an RMSD matrix computed once, with a port of the gromos method of gmx cluster, so it takes
    seconds where a gmx run per trial took ~13 min on 10k frames. gmx_cluster then clusters for
    real at the cutoff found, stepping down by `tolerance` in the rare case it finds fewer
    clusters than the port did; its runs are kept under 'cutoff_search/' next to the output.

    The output holds the `min_clusters` most populated representatives (gromos writes them by
    decreasing size), plus the log of the gmx run used as <output>.log. A trajectory that cannot
    reach `min_clusters` (too few distinct frames) keeps every cluster of the smallest cutoff.

    With `weights`, one per frame of the trajectory, the frames of a biased run count as the
    unbiased ensemble they stand for: the clustering is the weighted port of gromos, as gmx
    cluster takes no weights, the clusters are ranked by the weight they hold instead of their
    number of frames, and frames of weight 0 are left out. See _write_weighted_clusters.

    Returns the cutoff used and the sizes of the clusters kept (their weights, with `weights`).
    """
    if properties.get('method') != 'gromos' or not properties.get('nofit') or properties.get('dista'):
        raise ValueError("The cutoff search reproduces gmx cluster with method 'gromos', 'nofit' "
                         "and no 'dista' only")
    output_pdb_path = Path(output_pdb_path)
    rmsd = _rmsd_matrix(input_structure_path, input_traj_path, input_index_path,
                        properties['fit_selection'])
    log(f'  RMSD matrix of {len(rmsd)} frames, {rmsd.max():.4f} nm at most')
    if weights is not None:
        weights = np.asarray(weights, dtype=np.float64)
        if weights.shape != (len(rmsd),) or (weights < 0).any() or not weights.sum():
            raise ValueError(f'{len(weights)} weights for {len(rmsd)} frames, or some negative')
        frames = np.flatnonzero(weights)
        rmsd, weights = rmsd[np.ix_(frames, frames)], weights[frames] / weights[frames].sum()
        log(f'  {len(frames)} frames of non-zero weight, {_effective_frames(weights):.1f} '
            'effective')

    def count(cutoff):
        n_clusters = (_gromos_count(rmsd, cutoff) if weights is None
                      else len(_weighted_gromos(rmsd, cutoff, weights)))
        log(f'  cutoff {cutoff:.4f} nm -> {n_clusters} clusters')
        return n_clusters

    start = properties['cutoff']
    if count(start) >= min_clusters:
        # Enough clusters already: search upwards. Past the largest pairwise RMSD of the
        # trajectory every frame is a neighbour of every other one, so it bounds the search
        lo, hi = start, float(rmsd.max()) + tolerance
    else:
        lo, hi = tolerance, start
        if count(lo) < min_clusters:
            hi = lo
    # The number of gromos clusters grows as the cutoff shrinks, so this converges on the
    # largest cutoff that still splits the loops into enough clusters
    while hi - lo > tolerance:
        mid = (lo + hi) / 2
        if count(mid) >= min_clusters:
            lo = mid
        else:
            hi = mid

    if weights is not None:
        return lo, _write_weighted_clusters(
            rmsd, weights, frames, lo, min_clusters, input_structure_path, input_traj_path,
            input_index_path, properties, output_pdb_path, log)

    def run(cutoff):
        run_dir = output_pdb_path.parent / 'cutoff_search' / f'{cutoff:.4f}'
        run_dir.mkdir(parents=True, exist_ok=True)
        pdb, cluster_log = run_dir / output_pdb_path.name, run_dir / 'cluster.log'
        gmx_cluster(input_structure_path=str(input_structure_path),
                    input_traj_path=str(input_traj_path),
                    input_index_path=str(input_index_path),
                    output_pdb_path=str(pdb), output_cluster_log_path=str(cluster_log),
                    properties=dict(properties, cutoff=cutoff))
        sizes = _cluster_sizes(cluster_log)
        log(f'  gmx cluster at {cutoff:.4f} nm -> {len(sizes)} clusters')
        return pdb, cluster_log, sizes

    best = lo
    pdb, cluster_log, sizes = run(best)
    while len(sizes) < min_clusters and best - tolerance >= tolerance:
        best -= tolerance
        pdb, cluster_log, sizes = run(best)
    if len(sizes) < min_clusters:
        log(f'  WARNING: {len(sizes)} clusters at most, fewer than the {min_clusters} requested; '
            'the trajectory has too few distinct frames. Keeping all of them')

    blocks = _pdb_models(pdb)
    if len(blocks) != len(sizes):
        raise ValueError(f'{pdb} holds {len(blocks)} models but {cluster_log} lists '
                         f'{len(sizes)} clusters')
    output_pdb_path.write_text(''.join(line for block in blocks[:min_clusters] for line in block)
                               + 'END\n')
    shutil.copy2(cluster_log, output_pdb_path.with_suffix('.log'))
    kept = sizes[:min_clusters]
    log(f'  cutoff {best:.4f} nm: {len(sizes)} clusters, keeping the {len(kept)} most populated '
        f'({sum(kept)}/{sum(sizes)} frames, sizes {kept})')
    return best, kept


def _effective_frames(weights):
    """Kish effective sample size: how many equally weighted frames the weights are worth"""
    return weights.sum() ** 2 / (weights ** 2).sum()


def _write_weighted_clusters(rmsd, weights, frames, cutoff, min_clusters, structure_path,
                             traj_path, index_path, properties, output_pdb_path, log):
    """Weighted gromos clusters at `cutoff`: write the `min_clusters` heaviest representatives.

    `rmsd` and `weights` cover the frames of the trajectory listed in `frames`. The representative
    of a cluster is its weighted medoid, the member with the smallest weighted mean RMSD to the
    others, which is how gmx cluster picks the middle structure it writes, with the weights added.
    The structures are written by gmx trjconv from a trajectory of the representatives alone, so
    the PDB file has the same layout as the one of gmx cluster, and <output>.log lists every
    cluster with its weight, number of frames and representative frame (0-based in the input).

    Returns the weights of the clusters kept.
    """
    clusters = sorted(_weighted_gromos(rmsd, cutoff, weights),
                      key=lambda members: weights[members].sum(), reverse=True)
    populations = [float(weights[members].sum()) for members in clusters]
    medoids = [members[np.argmin(rmsd[np.ix_(members, members)] @ weights[members])]
               for members in clusters]
    if len(clusters) < min_clusters:
        log(f'  WARNING: {len(clusters)} clusters at most, fewer than the {min_clusters} '
            'requested; the trajectory has too few distinct frames. Keeping all of them')

    representatives = [int(frames[i]) for i in medoids[:min_clusters]]
    universe = mda.Universe(str(structure_path), str(traj_path))
    binary = shutil.which(properties.get('binary_path', 'gmx')) or 'gmx'
    with TemporaryDirectory() as tmp:
        tmp_xtc, tmp_pdb = Path(tmp) / 'representatives.xtc', Path(tmp) / 'representatives.pdb'
        with mda.Writer(str(tmp_xtc), universe.atoms.n_atoms) as writer:
            for frame in representatives:
                universe.trajectory[frame]
                writer.write(universe.atoms)
        result = subprocess.run([binary, 'trjconv', '-s', str(structure_path), '-f', str(tmp_xtc),
                                 '-n', str(index_path), '-o', str(tmp_pdb)],
                                input=f"{properties['output_selection']}\n", text=True,
                                capture_output=True)
        if result.returncode != 0:
            raise RuntimeError(f'trjconv could not write the representatives:\n{result.stderr}')
        blocks = _pdb_models(tmp_pdb)
    if len(blocks) != len(representatives):
        raise ValueError(f'trjconv wrote {len(blocks)} models for {len(representatives)} '
                         'representatives')
    output_pdb_path.parent.mkdir(parents=True, exist_ok=True)
    output_pdb_path.write_text(''.join(line for block in blocks for line in block) + 'END\n')
    lines = [f'# Weighted gromos clustering, cutoff {cutoff:.4f} nm, {len(clusters)} clusters',
             '# cluster  weight  frames  representative_frame']
    lines += [f'{i + 1:8d}  {population:.4f}  {len(members):6d}  {frames[medoid]:d}'
              for i, (population, members, medoid) in enumerate(zip(populations, clusters, medoids))]
    output_pdb_path.with_suffix('.log').write_text('\n'.join(lines) + '\n')

    kept = populations[:min_clusters]
    log(f'  cutoff {cutoff:.4f} nm: {len(clusters)} weighted clusters, keeping the {len(kept)} '
        f'heaviest ({sum(kept):.3f} of the weight, '
        f'{sum(len(m) for m in clusters[:min_clusters])}/{len(frames)} frames, '
        f'weights {[round(p, 3) for p in kept]})')
    return kept


# ---------------------------------------------------------------------------------------------
# Kept for reference: clustering the loops with `cpptraj cluster` instead of `gmx cluster`.
#
# Its advantage is `algorithm: 'hieragglo'` with `clusters: N`, which sets the size of the
# ensemble directly instead of tuning an RMSD cutoff. Two things to know if it is picked up again:
# the wrapper runs a hardcoded `rms first` on all heavy atoms before clustering, which partly
# undoes the framework superposition (framework Ca RMSD median 0.65->0.69 A on the free MD,
# 0.78->0.91 A on the AWH complex), and `mask` is applied as a `strip`, so the representatives it
# writes only contain the atoms the metric was computed on unless a separate metric mask is used.
# ---------------------------------------------------------------------------------------------

def cpptraj_mask(indices, atoms='@CA'):
    """[1,2,3,7,8] -> '(:1-3,7-8@CA)'

    Cpptraj numbers residues sequentially from 1, so the mask is written from the same residue
    indices used for the GROMACS groups. The parentheses matter: the biobb wrapper turns a strip
    mask into its negation, and '!:1-3@CA' would not negate the whole expression.
    """
    return f"(:{','.join(_runs(indices))}{atoms})"
