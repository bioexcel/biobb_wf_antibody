"""_weighted_gromos is the gromos port of cdr.py with weighted frames: equal weights give the same
clusters, and a weight moves the centre to where the weight is."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from antibody_wf.cdr import _gromos_count, _weighted_gromos


def rmsd_matrix(points):
    points = np.asarray(points, dtype=np.float64).reshape(len(points), -1)
    return np.sqrt(((points[:, None] - points[None]) ** 2).sum(-1)).astype(np.float32)


def test_equal_weights_reproduce_the_unweighted_count():
    rmsd = rmsd_matrix(np.random.default_rng(0).normal(size=(400, 3)))
    for cutoff in np.linspace(0.2, 2.5, 12):
        clusters = _weighted_gromos(rmsd, cutoff, np.ones(len(rmsd)))
        assert len(clusters) == _gromos_count(rmsd, cutoff)


def test_every_frame_lands_in_one_cluster():
    rmsd = rmsd_matrix(np.random.default_rng(1).normal(size=(300, 3)))
    weights = np.random.default_rng(2).random(300)
    members = np.concatenate(_weighted_gromos(rmsd, 0.8, weights))
    assert sorted(members) == list(range(300))


def test_weight_moves_the_centre():
    # Four frames in a row 1 apart, cutoff 1.5: unweighted, the two middle ones tie at three
    # neighbours and the first of them takes frames 0-2. Weighting the last frame heavily
    # makes the other middle one the centre, and it takes frames 1-3 instead
    rmsd = rmsd_matrix([[0.0], [1.0], [2.0], [3.0]])
    assert [list(c) for c in _weighted_gromos(rmsd, 1.5, np.ones(4))] == [[0, 1, 2], [3]]
    assert ([list(c) for c in _weighted_gromos(rmsd, 1.5, np.array([1, 1, 1, 10.0]))]
            == [[1, 2, 3], [0]])
