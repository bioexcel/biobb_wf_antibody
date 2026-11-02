"""renumber_residues numbers residues as pdb_reres does, without fusing the neighbours that lost
their insertion codes in the GROMACS-written cluster structures."""
import sys
from pathlib import Path

from pdbtools import pdb_reres

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from antibody_wf.utils import renumber_residues

BACKBONE = ('N', 'CA', 'C', 'O')


def residue(name, number, chain='A'):
    return [f'ATOM  {i:5d}  {atom:<3s} {name} {chain}{number:4d}      {i:8.3f}   1.000   1.000  1.00  0.00'
            f'           {atom[0]}' for i, atom in enumerate(BACKBONE, 1)]


def numbers(text):
    return [int(line[22:26]) for line in text.splitlines() if line.startswith('ATOM')]


def test_same_type_neighbours_sharing_a_number_stay_apart():
    """PHE 100 and PHE 100A of the entry, written as two PHE 100 by GROMACS."""
    text = '\n'.join(residue('GLY', 99) + residue('PHE', 100) + residue('PHE', 100) + residue('ALA', 101))
    assert numbers(renumber_residues(text)) == [1] * 4 + [2] * 4 + [3] * 4 + [4] * 4
    # pdb_reres fuses the two PHE and shifts the ALA after them
    assert numbers(''.join(pdb_reres.run(text.splitlines(True), 1))) == [1] * 4 + [2] * 8 + [3] * 4


def test_same_as_pdb_reres_otherwise():
    """Every MODEL from 1, the TER records and a residue of another chain, as pdb_reres numbers them."""
    model = residue('GLY', 5) + residue('SER', 6) + ['TER'] + residue('LYS', 1, 'B')
    text = '\n'.join(['MODEL        1'] + model + ['ENDMDL', 'MODEL        2'] + model + ['ENDMDL', 'END'])
    ours = renumber_residues(text).splitlines()
    theirs = ''.join(pdb_reres.run(text.splitlines(True), 1)).splitlines()   # padded to 80 columns
    assert [line.rstrip() for line in ours] == [line.rstrip() for line in theirs]
