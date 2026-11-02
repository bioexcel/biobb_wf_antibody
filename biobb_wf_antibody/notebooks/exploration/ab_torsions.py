"""Helpers of ab_torsions.ipynb: how the antibody's torsion angles change on binding.

The companion of ab_rmsds.py, in internal coordinates, on the same structures and the same residue
pairs: the workflow's prepared unbound antibody (step1_0, chain A) against the antibody of the
reference complex (step1_6, chain A), paired, split into regions and flagged for the 10 A interface by
ab_rmsds.antibody_rmsds. The angle definitions are ab_common's, the ones ab_ensemble.py featurises MD
frames with.

The unbound antibody went through the Modeller repair, which builds missing residues and side-chain
atoms. An angle counts only when all four of its atoms are in the downloaded entry, on both sides.
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import MDAnalysis as mda
import numpy as np
import pandas as pd
from scipy import stats

import ab_rmsds as ar
from ab_common import ALL_ANGLES, CHI_ANGLES, CHI_PERIOD, CHI_SWAP, PEPTIDE_BOND_MAX, chi_quads, dihedral, wrap

OUT = ar.ROOT / 'output' / 'exploration' / 'torsions'
RES = OUT / 'results'
FIG = OUT / 'figures'

CDRS = ar.CDRS
EXTENTS = ar.EXTENTS
ANGLE_SETS = {'bb': ('phi', 'psi'), 'bb_om': ('phi', 'psi', 'omega'),
              'chi': ('chi1', 'chi2'), 'chi1': ('chi1',), 'all': ALL_ANGLES}
# A backbone rotation past this has almost certainly left its Ramachandran basin (basin_change counts
# that directly)
FLIP_DEG = 60.0
# Below this many angles a summary statistic is not reported
MIN_ANGLES = 4
# A peptide flip: psi(i) and phi(i+1) both rotate past FLIP_MIN and cancel to within CANCEL_MAX
FLIP_MIN = 120.0
CANCEL_MAX = 60.0
# An IMGT position is profiled only when this many cases have it; below, the mean is one structure's
MIN_CASES = 8


def setup_figures():
    ar.setup_figures()
    for d in (RES, FIG):
        d.mkdir(parents=True, exist_ok=True)


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=150, bbox_inches='tight')
    plt.show()


# ============================================================================
# Cases
# ============================================================================

def load_cases(indices=None):
    """The cases of ab_rmsds, paired and split into regions as there.

    Returns (files, cases, df, dfres, ab): ab_rmsds.load_cases' files and cases, its long Ca RMSD table
    and per-residue table (not written again), and antibody_rmsds per case.
    """
    files, _bench, modelled, cases = ar.load_cases(indices)
    records, residue_records, ab = [], [], {}
    for idx, f in files.items():
        ab[idx] = ar.antibody_rmsds(f, ar.chain_types(idx), modelled[idx]['A'])
        records += [{'case_idx': idx, **row} for row in ab[idx]['rows']]
        residue_records += [{'case_idx': idx, 'ref_code': cases.ref_code[idx], **row} for row in ab[idx]['residues']]
    return files, cases, pd.DataFrame(records), pd.DataFrame(residue_records), ab


# ============================================================================
# Torsions of one structure
# ============================================================================

def read_chain(pdb_path, chain='A'):
    """{resid: (residue name, {heavy atom: coordinates})} of one chain of a prepared file."""
    out = {}
    for line in Path(pdb_path).read_text().splitlines():
        if not line.startswith('ATOM') or line[21] != chain:
            continue
        atom = line[12:16].strip()
        if atom.lstrip('0123456789').startswith('H'):
            continue
        resid = int(line[22:26])
        out.setdefault(resid, (line[17:20].strip(), {}))[1][atom] = np.array(
            [float(line[30:38]), float(line[38:46]), float(line[46:54])])
    return out


def observed_atoms(entry_pdb):
    """Coordinates of every atom of a downloaded entry, any model, rounded as modelled_residues rounds them."""
    return {tuple(np.round([float(line[30:38]), float(line[38:46]), float(line[46:54])], 2))
            for line in Path(entry_pdb).read_text().splitlines() if line.startswith(('ATOM', 'HETATM'))}


def bonded(a, b):
    """True if residue `a` is joined to residue `b` by a peptide bond (geometry, not numbering).

    The fused chain A runs on from one antibody chain to the next and the bound structures keep their
    unmodelled gaps, so consecutive resids say nothing about a bond.
    """
    return 'C' in a[1] and 'N' in b[1] and float(np.linalg.norm(a[1]['C'] - b[1]['N'])) < PEPTIDE_BOND_MAX


def quads(residues, resid):
    """{angle: [(resid, atom name)] * 4} of one residue; swapped chi namings under '<angle>_alt'."""
    res, prev, nxt = residues[resid], residues.get(resid - 1), residues.get(resid + 1)
    out = {}
    if prev is not None and bonded(prev, res):
        out['phi'] = [(resid - 1, 'C'), (resid, 'N'), (resid, 'CA'), (resid, 'C')]
        out['omega'] = [(resid - 1, 'CA'), (resid - 1, 'C'), (resid, 'N'), (resid, 'CA')]
    if nxt is not None and bonded(res, nxt):
        out['psi'] = [(resid, 'N'), (resid, 'CA'), (resid, 'C'), (resid + 1, 'N')]
    for alt in (False, True):
        for angle, names in chi_quads(res[0], alt=alt).items():
            out[angle + ('_alt' if alt else '')] = [(resid, n) for n in names]
    return out


def structure_torsions(residues, observed=None):
    """{resid: {angle: degrees}} of a read_chain structure, and how many angles were dropped.

    With `observed` (observed_atoms of its entry), an angle with an atom the repair built is dropped.
    """
    out, built = {}, 0
    for resid in residues:
        angles = {}
        for angle, spec in quads(residues, resid).items():
            if any(n not in residues[r][1] for r, n in spec):
                continue
            xyz = [residues[r][1][n] for r, n in spec]
            if observed is not None and any(tuple(np.round(p, 2)) not in observed for p in xyz):
                built += not angle.endswith('_alt')
                continue
            angles[angle] = dihedral(*xyz)
        out[resid] = angles
    return out, built


# ============================================================================
# Bound vs unbound
# ============================================================================

def imgt_number(imgt):
    """The number of an IMGT label ('111A' -> 111), NaN outside the Fv."""
    m = re.match(r'\d+', str(imgt))
    return int(m.group()) if m else np.nan


def torsion_contexts(files, ab):
    """Per case: both structures (read_chain), their torsions and the pairs {unbound resid: bound resid}."""
    ctx = {}
    for idx, f in files.items():
        bound, unbound = read_chain(f['reference']), read_chain(f['antibody'])
        tor_b, built_b = structure_torsions(bound, observed_atoms(f['reference_entry']))
        tor_u, built_u = structure_torsions(unbound, observed_atoms(f['antibody_entry']))
        ctx[idx] = {'bound': bound, 'unbound': unbound, 'tor_b': tor_b, 'tor_u': tor_u,
                    'built_b': built_b, 'built_u': built_u, 'pairs': ab[idx]['pairs']}
    return ctx


def pair_deltas(c, labels, pairs=None):
    """One row per paired residue and angle defined on both sides: both values and the wrapped difference.

    `labels` is the case's rows of the per-residue table, indexed by unbound resid. Chi angles across a
    mutation are skipped. A period-180 chi is wrapped on its own period, and a CHI_SWAP chi takes the
    naming of the unbound atoms that gives the smaller difference ('sym_resolved').
    """
    rows = []
    for u, r in (pairs or c['pairs']).items():
        tb, tu = c['tor_b'].get(r, {}), c['tor_u'].get(u, {})
        lab = labels.loc[u]
        name_b, name_u = c['bound'][r][0], c['unbound'][u][0]
        base = {'resid_unbound': u, 'resid_bound': r, 'chain_type': lab.chain_type, 'imgt': lab.imgt,
                'imgt_num': imgt_number(lab.imgt), 'region': lab.region, 'in_interface': lab.in_interface,
                'resname': name_b, 'mutated': name_b != name_u}
        for angle in ALL_ANGLES:
            if angle not in tb or angle not in tu or (angle in CHI_ANGLES and name_b != name_u):
                continue
            period = CHI_PERIOD.get((name_b, angle), 360.0)
            d = d_raw = float(wrap(tb[angle] - tu[angle], period))
            swapped = False
            if (name_b, angle) in CHI_SWAP and f'{angle}_alt' in tu:
                d_alt = float(wrap(tb[angle] - tu[f'{angle}_alt'], period))
                if abs(d_alt) < abs(d_raw):
                    d, swapped = d_alt, True
            rows.append({**base, 'angle': angle, 'val_bound': tb[angle], 'val_unbound': tu[angle],
                         'delta': d, 'delta_raw': d_raw, 'abs_delta': abs(d), 'period': period,
                         'sym_resolved': swapped})
    return rows


def delta_table(ctx, dfres, cases):
    """pair_deltas of every case (saved once the flips are marked, by flip_table)."""
    rows = []
    for idx, c in ctx.items():
        labels = dfres[dfres.case_idx == idx].set_index('resid_unbound')
        rows += [{'case_idx': idx, 'ref_code': cases.ref_code[idx], **row} for row in pair_deltas(c, labels)]
    return pd.DataFrame(rows)


def report_coverage(ctx, dfd):
    n_pairs = sum(len(c['pairs']) for c in ctx.values())
    print(f'{n_pairs} paired residues, {len(dfd)} angle differences:',
          ', '.join(f'{a} {n}' for a, n in dfd.angle.value_counts()[list(ALL_ANGLES)].items()))
    print('angles dropped for an atom the repair built: unbound',
          {idx: c['built_u'] for idx, c in ctx.items() if c['built_u']},
          '| bound', sum(c['built_b'] for c in ctx.values()))
    chi = dfd.angle.isin(CHI_ANGLES)
    print(f'chi differences resolved by the equivalent-atom swap: {int(dfd.sym_resolved.sum())} of {int(chi.sum())}; '
          f'on a 180-degree period: {int((dfd.period == 180).sum())}')
    print('mutated paired residues (backbone kept, chi not):',
          {idx: int(n) for idx, n in dfd[dfd.mutated].groupby('case_idx').resid_unbound.nunique().items()})
    gaps = sum(1 for c in ctx.values() for res in (c['bound'], c['unbound'])
               for r in res if r + 1 in res and not bonded(res[r], res[r + 1]))
    print(f'consecutive resids that are not bonded (chain junctions and gaps): {gaps}')
    return dfd.groupby('angle')['abs_delta'].describe().loc[list(ALL_ANGLES)].round(2)


# ============================================================================
# Summaries
# ============================================================================

def summarise(d, angles):
    """Circular summary of one group of angle differences."""
    sel = d[d.angle.isin(angles)]
    if sel.empty:
        return {'n_angles': 0, 'n_res': 0, 'status': 'no_angles'}
    delta = sel.delta.to_numpy()
    absd = np.abs(delta)
    rad = np.radians(delta * (360.0 / sel.period.to_numpy()))   # a period-180 angle spans the full circle
    bb = sel[sel.angle.isin(('phi', 'psi'))]
    return {'n_angles': len(sel), 'n_res': sel.resid_unbound.nunique(),
            'rms_deg': float(np.sqrt(np.mean(delta ** 2))), 'median_deg': float(np.median(absd)),
            'p90_deg': float(np.percentile(absd, 90)), 'max_deg': float(absd.max()),
            'chord': float(np.sqrt(np.mean(2 * (1 - np.cos(rad))))),
            'n_flip60': int((bb.abs_delta > FLIP_DEG).sum()),
            'status': 'ok' if len(sel) >= MIN_ANGLES else 'too_few_angles'}


def summary_long(dfd, ab, cases):
    """summarise per case x extent x angle set (saved)."""
    rows = []
    for idx, d in dfd.groupby('case_idx'):
        meta = cases.loc[idx, ['ref_code', 'unb_code', 'difficulty', 'benchmark_irmsd']].to_dict()
        for extent in EXTENTS:
            sub = d[d.resid_unbound.isin(ab[idx]['extents'][extent])]
            for aset, angles in ANGLE_SETS.items():
                rows.append({'case_idx': idx, **meta, 'extent': extent, 'angle_set': aset, **summarise(sub, angles)})
    dft = pd.DataFrame(rows)
    dft.to_csv(RES / 'ab_torsions_long.csv', index=False)
    return dft


def pick(dft, extent, angle_set='bb', stat='rms_deg'):
    sel = dft[(dft.extent == extent) & (dft.angle_set == angle_set)]
    return sel.set_index('case_idx')[stat]


# ============================================================================
# Conformational states
# ============================================================================

def rama_basin(phi, psi):
    """Coarse (phi, psi) basin: 'alphaR' | 'beta' | 'alphaL' | 'other'; '' if either is undefined."""
    if phi is None or psi is None:
        return ''
    if phi < 0:
        return 'alphaR' if -120.0 < psi <= 50.0 else 'beta'
    return 'alphaL' if -50.0 < psi <= 100.0 else 'other'


def rotamer_bin(chi1):
    """chi1 rotamer bin: 'g+' (0-120) | 't' (120-240) | 'g-' (240-360); '' if undefined."""
    if chi1 is None:
        return ''
    x = chi1 % 360.0
    return 'g+' if x < 120.0 else ('t' if x < 240.0 else 'g-')


def state_table(ctx, dfres):
    """Per paired residue: Ramachandran basin and chi1 rotamer, bound and unbound, and whether they differ (saved)."""
    rows = []
    for idx, c in ctx.items():
        labels = dfres[dfres.case_idx == idx].set_index('resid_unbound')
        for u, r in c['pairs'].items():
            tb, tu = c['tor_b'].get(r, {}), c['tor_u'].get(u, {})
            same = c['bound'][r][0] == c['unbound'][u][0]
            rb, ru = rama_basin(tb.get('phi'), tb.get('psi')), rama_basin(tu.get('phi'), tu.get('psi'))
            ob = rotamer_bin(tb.get('chi1')) if same else ''
            ou = rotamer_bin(tu.get('chi1')) if same else ''
            lab = labels.loc[u]
            rows.append({'case_idx': idx, 'ref_code': lab.ref_code, 'resid_unbound': u, 'chain_type': lab.chain_type,
                         'imgt': lab.imgt, 'region': lab.region, 'in_interface': lab.in_interface,
                         'resname': c['bound'][r][0], 'basin_bound': rb, 'basin_unbound': ru,
                         'basin_comparable': bool(rb and ru), 'basin_change': bool(rb and ru and rb != ru),
                         'rot_bound': ob, 'rot_unbound': ou,
                         'rot_comparable': bool(ob and ou), 'rot_change': bool(ob and ou and ob != ou)})
    dfs = pd.DataFrame(rows)
    dfs.to_csv(RES / 'ab_torsions_states.csv', index=False)
    return dfs


def report_states(dfs):
    """Basin and rotamer changes, overall, in the interface and per region group."""
    def pct(d, what):
        return 100 * d[f'{what}_change'].sum() / d[f'{what}_comparable'].sum()

    for label, d in (('all paired residues', dfs), ('Fv', dfs[dfs.region != 'const']),
                     ('10 A interface', dfs[dfs.in_interface])):
        print(f'{label:20s}: basin change {pct(d, "basin"):4.1f}% of {int(d.basin_comparable.sum())}, '
              f'chi1 rotamer change {pct(d, "rot"):4.1f}% of {int(d.rot_comparable.sum())}')
    group = dfs.region.where(dfs.region.isin(('framework', 'const')), 'CDR')
    out = dfs.groupby(group).agg(n=('resid_unbound', 'size'), basin_comparable=('basin_comparable', 'sum'),
                                 basin_changes=('basin_change', 'sum'), rot_comparable=('rot_comparable', 'sum'),
                                 rot_changes=('rot_change', 'sum'))
    out['basin_pct'] = 100 * out.basin_changes / out.basin_comparable
    out['rot_pct'] = 100 * out.rot_changes / out.rot_comparable
    return out.round(1)


# ============================================================================
# Peptide flips
# ============================================================================

def peptide_flips(c):
    """Candidate psi(i)/phi(i+1) pairs: residue i and its bonded successor paired on both sides."""
    rows = []
    for u, r in c['pairs'].items():
        if c['pairs'].get(u + 1) != r + 1:
            continue
        tb, tu = c['tor_b'].get(r, {}), c['tor_u'].get(u, {})
        tb2, tu2 = c['tor_b'].get(r + 1, {}), c['tor_u'].get(u + 1, {})
        if 'psi' not in tb or 'psi' not in tu or 'phi' not in tb2 or 'phi' not in tu2:
            continue
        d_psi, d_phi = float(wrap(tb['psi'] - tu['psi'])), float(wrap(tb2['phi'] - tu2['phi']))
        cancel = float(wrap(d_psi + d_phi))
        rows.append({'resid_unbound': u, 'd_psi': d_psi, 'd_phi_next': d_phi, 'cancel': cancel,
                     'is_flip': min(abs(d_psi), abs(d_phi)) > FLIP_MIN and abs(cancel) < CANCEL_MAX})
    return rows


def flip_table(ctx, dfd, dfres):
    """Every candidate pair with its verdict (saved); marks dfd's angles that belong to a flip, 'in_flip'."""
    rows = [{'case_idx': idx, **row} for idx, c in ctx.items() for row in peptide_flips(c)]
    dff = pd.DataFrame(rows).merge(dfres[['case_idx', 'resid_unbound', 'ref_code', 'chain_type', 'imgt', 'region',
                                          'resname']], on=['case_idx', 'resid_unbound'])
    dff.to_csv(RES / 'ab_torsions_flips.csv', index=False)
    flips = dff[dff.is_flip]
    psi = set(zip(flips.case_idx, flips.resid_unbound))
    phi = set(zip(flips.case_idx, flips.resid_unbound + 1))
    dfd['in_flip'] = [(a == 'psi' and (c, u) in psi) or (a == 'phi' and (c, u) in phi)
                      for c, u, a in zip(dfd.case_idx, dfd.resid_unbound, dfd.angle)]
    dfd.to_csv(RES / 'ab_torsions_residues.csv', index=False)
    return dff


def report_flips(dff, dfd):
    flips = dff[dff.is_flip]
    big = dfd[dfd.angle.isin(('phi', 'psi')) & (dfd.abs_delta > FLIP_MIN)]
    print(f'peptide flips: {len(flips)}, {int((~flips.region.isin(("framework", "const"))).sum())} in a CDR, '
          f'{int((flips.region == "const").sum())} in the constant domains')
    print(f'backbone rotations past {FLIP_MIN:.0f} deg: {len(big)}, of which {int(big.in_flip.sum())} belong to a flip')
    print('flips per case:', {k: int(v) for k, v in flips.groupby('ref_code').size().sort_values(ascending=False).items()})
    return (flips[['case_idx', 'ref_code', 'chain_type', 'imgt', 'region', 'resname', 'd_psi', 'd_phi_next', 'cancel']]
            .round(1).set_index(['case_idx', 'ref_code']))


# ============================================================================
# Checks
# ============================================================================

def check_identity(ctx, dfres):
    """1. The bound antibody against itself: every difference must be zero."""
    worst, n = 0.0, 0
    for idx, c in ctx.items():
        # pair_deltas reads the labels by the second structure's resid, here the bound one
        labels = dfres[dfres.case_idx == idx].set_index('resid_bound')
        same = dict(c, unbound=c['bound'], tor_u=c['tor_b'])
        rows = pair_deltas(same, labels, {r: r for r in c['pairs'].values()})
        n += len(rows)
        worst = max([worst] + [abs(r['delta']) for r in rows])
    assert worst < 1e-9, worst
    print(f'1. identity: {n} angles of the bound antibody against themselves, worst |delta| = {worst:.1e} deg')


MDA_ANGLES = {'phi': 'phi_selection', 'psi': 'psi_selection', 'chi1': 'chi1_selection'}


def check_mdanalysis(files, ctx):
    """2. Our phi, psi and chi1 against MDAnalysis', on every prepared structure.

    MDAnalysis picks the atoms by residue number and computes the angle with its own code. Shared angles
    must agree to rounding; where it finds an angle and we do not, the residues are not bonded (a gap or
    the junction of the fused chains), and we must never find one it does not.
    """
    rows = []
    for idx, f in files.items():
        for which, path in (('bound', f['reference']), ('unbound', f['antibody'])):
            ours, _ = structure_torsions(ctx[idx][which])
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                residues = mda.Universe(path).select_atoms('chainID A').residues
            for angle, method in MDA_ANGLES.items():
                theirs = {}
                for res in residues:
                    sel = getattr(res, method)()
                    if sel is not None and len(sel) == 4:
                        theirs[int(res.resid)] = float(sel.dihedral.value())
                mine = {r: a[angle] for r, a in ours.items() if angle in a}
                common = set(mine) & set(theirs)
                rows.append({'case_idx': idx, 'which': which, 'angle': angle, 'n_ours': len(mine),
                             'n_mdanalysis': len(theirs), 'only_ours': len(set(mine) - set(theirs)),
                             'only_mdanalysis': len(set(theirs) - set(mine)),
                             'max_diff': max((abs(float(wrap(mine[r] - theirs[r]))) for r in common), default=0.0)})
    chk = pd.DataFrame(rows).groupby('angle').agg(
        n_ours=('n_ours', 'sum'), n_mdanalysis=('n_mdanalysis', 'sum'), only_ours=('only_ours', 'sum'),
        only_mdanalysis=('only_mdanalysis', 'sum'), max_diff=('max_diff', 'max'))
    assert chk.max_diff.max() < 0.01, chk
    assert chk.only_ours.sum() == 0, chk
    assert chk.loc['chi1', 'only_mdanalysis'] == 0, chk
    print(f'2. MDAnalysis: worst disagreement on a shared angle {chk.max_diff.max():.1e} deg; '
          f'{int(chk.only_mdanalysis.sum())} backbone angles only MDAnalysis finds (across a gap or a junction)')
    return chk


def check_periodicity(ctx, dfres, seed=0):
    """3. Adding whole turns to the unbound angles changes no difference and no summary."""
    rng = np.random.default_rng(seed)
    worst = {'delta': 0.0, 'rms': 0.0, 'chord': 0.0, 'flips': 0}
    for idx, c in ctx.items():
        labels = dfres[dfres.case_idx == idx].set_index('resid_unbound')
        shifted = dict(c, tor_u={k: {a: v + 360.0 * rng.integers(-2, 3) for a, v in angles.items()}
                                 for k, angles in c['tor_u'].items()})
        base, pert = pd.DataFrame(pair_deltas(c, labels)), pd.DataFrame(pair_deltas(shifted, labels))
        sb, sp = (summarise(d[~d.region.isin(('framework', 'const'))], ANGLE_SETS['bb']) for d in (base, pert))
        worst['delta'] = max(worst['delta'], np.abs(base.delta - pert.delta).max())
        worst['rms'] = max(worst['rms'], abs(sb['rms_deg'] - sp['rms_deg']))
        worst['chord'] = max(worst['chord'], abs(sb['chord'] - sp['chord']))
        worst['flips'] = max(worst['flips'], abs(sb['n_flip60'] - sp['n_flip60']))
    assert worst['delta'] < 1e-9 and worst['flips'] == 0, worst
    print(f"3. periodicity: under random whole-turn shifts the worst change is {worst['delta']:.1e} deg per angle, "
          f"{worst['rms']:.1e} deg in the CDR rms, {worst['chord']:.1e} in the chord, {worst['flips']} flips")


def check_against_rmsds(dft, df):
    """4. A segment whose backbone torsions did not change cannot have changed shape: per CDR and the
    framework, the torsion rms must rank the cases as ab_rmsds' Ca self RMSD does."""
    rows = []
    for extent in (*CDRS, 'framework'):
        tor, car = pick(dft, extent), ar.pick(df, extent, 'self')
        rows += [{'extent': extent, 'case_idx': i, 'torsion_rms': tor[i], 'ca_self_rmsd': car[i]}
                 for i in tor.index if np.isfinite(tor[i]) and np.isfinite(car.get(i, np.nan))]
    cmp = pd.DataFrame(rows)
    r = stats.spearmanr(cmp.torsion_rms, cmp.ca_self_rmsd)
    quiet = cmp[cmp.torsion_rms < 5.0]
    assert r.statistic > 0.6, r
    print(f'4. against ab_rmsds: Spearman(backbone torsion rms, Ca self RMSD) = {r.statistic:.2f} (p = {r.pvalue:.0e}) '
          f'over {len(cmp)} segments; the {len(quiet)} with torsion rms < 5 deg are within '
          f'{quiet.ca_self_rmsd.max():.2f} A')
    return cmp


# ============================================================================
# Where the change sits
# ============================================================================

def imgt_profile(dfd):
    """Mean and largest |delta| of phi and psi per chain and IMGT position, flips left out."""
    bb = dfd[dfd.angle.isin(('phi', 'psi')) & ~dfd.in_flip & dfd.imgt_num.notna()]
    return (bb.groupby(['chain_type', 'imgt_num'])
            .agg(mean_abs=('abs_delta', 'mean'), max_abs=('abs_delta', 'max'), n_cases=('case_idx', 'nunique'),
                 region=('region', 'first')))


def plot_profile(prof):
    """Figure 1: backbone torsion change by IMGT position, heavy and light chain."""
    fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
    for ax, chain in zip(axes, 'HL'):
        p = prof.loc[chain]
        p = p[p.n_cases >= MIN_CASES]
        ax.fill_between(p.index, 0, p.max_abs, color='#d9d8d4', step='mid', label='largest over the cases')
        ax.plot(p.index, p.mean_abs, color=ar.SERIES[0], lw=1.4, label='mean |Δ| (φ, ψ)')
        top = max(p.max_abs.max(), 1)
        for i, (lo, hi) in enumerate(ar.cdr.CDR_RANGES, 1):
            ax.axvspan(lo, hi, color=ar.SERIES[1], alpha=0.12, lw=0)
            ax.text((lo + hi) / 2, 0.93 * top, f'{chain}{i}', ha='center', fontsize=9, color=ar.SERIES[1])
        ax.set(ylabel=f'{chain} chain\n|Δ| (°)', xlim=(1, ar.IMGT_LAST), ylim=(0, 1.05 * top))
    axes[0].legend(loc='upper left', fontsize=9)
    axes[1].set_xlabel(f'IMGT position (seen in at least {MIN_CASES} cases; peptide flips left out)')
    fig.suptitle('Backbone torsion change on binding, by IMGT position')
    _save(fig, 'fig1_profile_imgt.png')


# ============================================================================
# Per case
# ============================================================================

SUMMARY = {
    'fv_bb_rms': ('fv', 'bb', 'rms_deg'),
    'fw_bb_rms': ('framework', 'bb', 'rms_deg'),
    'cdr_bb_rms': ('cdr_all', 'bb', 'rms_deg'),
    'cdr_bb_max': ('cdr_all', 'bb', 'max_deg'),
    'cdr_bb_chord': ('cdr_all', 'bb', 'chord'),
    'cdr_flip60': ('cdr_all', 'bb', 'n_flip60'),
    'H3_bb_rms': ('H3', 'bb', 'rms_deg'),
    'H3_bb_max': ('H3', 'bb', 'max_deg'),
    'if_bb_rms': ('interface', 'bb', 'rms_deg'),
    'if_chi_rms': ('interface', 'chi', 'rms_deg'),
}
# Measures ranked against the published I-RMSD and the antibody side of the workflow's
PREDICTORS = ('if_rot_changes', 'if_chi_rms', 'if_bb_rms', 'cdr_bb_rms', 'cdr_bb_max', 'H3_bb_max')


def summary_table(cases, dft, dfs, df):
    """One row per case: the SUMMARY torsion measures, the interface rotamer changes and ab_rmsds' Ca RMSDs (saved)."""
    summary = cases[['ref_code', 'unb_code', 'difficulty', 'benchmark_irmsd']].copy()
    for name, key in SUMMARY.items():
        summary[name] = pick(dft, *key)
    summary['if_rot_changes'] = dfs[dfs.in_interface].groupby('case_idx').rot_change.sum()
    # the antibody side of the I-RMSD (ab_rmsds check 4), and the displacements in the framework frame
    summary['irmsd_ab'] = ar.pick(df, 'interface', 'self')
    summary['cdr_fw'] = ar.pick(df, 'cdr_all', 'fv_fw')
    summary['H3_fw'] = ar.pick(df, 'H3', 'fv_fw')
    summary = summary.sort_values('benchmark_irmsd')
    summary.to_csv(RES / 'ab_torsions_summary.csv')
    return summary


def predictor_table(summary):
    """Spearman of every PREDICTORS measure with the published I-RMSD and with its antibody side."""
    rows = []
    for name in PREDICTORS:
        row = {'measure': name}
        for target in ('benchmark_irmsd', 'irmsd_ab'):
            r = stats.spearmanr(summary[target], summary[name])
            row[f'rho_{target}'], row[f'p_{target}'] = r.statistic, r.pvalue
        rows.append(row)
    return pd.DataFrame(rows).set_index('measure').sort_values('rho_irmsd_ab', ascending=False)


def _annotate(ax, x, y, loc=(0.04, 0.96)):
    ok = np.isfinite(x) & np.isfinite(y)
    r = stats.spearmanr(x[ok], y[ok])
    ax.text(*loc, f'ρ = {r.statistic:+.2f} (p = {r.pvalue:.1g})\nn = {ok.sum()}', transform=ax.transAxes,
            va='top' if loc[1] > 0.5 else 'bottom', ha='left' if loc[0] < 0.5 else 'right', fontsize=9,
            bbox=dict(fc='white', ec='#d9d8d4'))


def _scatter(ax, data, x, y, xlabel, ylabel, title, loc=(0.04, 0.96)):
    for diff, grp in data.groupby('difficulty'):
        ax.scatter(grp[x], grp[y], s=60, color=ar.DIFF_COLOR[diff], edgecolor='white', linewidth=1.2,
                   label=diff, zorder=3)
    ar.label_points(ax, data[x], data[y], data.ref_code, tol=0.03, same_units=False)
    _annotate(ax, data[x].to_numpy(float), data[y].to_numpy(float), loc)
    ax.set(xlabel=xlabel, ylabel=ylabel, title=title)


def plot_vs_rmsd(summary):
    """Figure 2: interface rotamer changes against the antibody side of the I-RMSD, and the CDR
    displacement against the total and the largest CDR backbone rotation."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    _scatter(axes[0], summary, 'irmsd_ab', 'if_rot_changes', 'I-RMSD, antibody side (Å)',
             'χ1 rotamer changes in the interface', 'interface: side chains vs Cα')
    _scatter(axes[1], summary, 'cdr_fw', 'cdr_bb_rms', 'CDR Cα RMSD, framework frame (Å)',
             'CDR φ/ψ rms (°)', 'displacement vs total torsion change')
    _scatter(axes[2], summary, 'cdr_fw', 'cdr_bb_max', 'CDR Cα RMSD, framework frame (Å)',
             'largest CDR |Δφ/ψ| (°)', 'displacement vs the largest rotation', loc=(0.96, 0.04))
    axes[0].legend(loc='lower right', fontsize=8)
    _save(fig, 'fig2_torsions_vs_rmsd.png')


# ============================================================================
# Hinges
# ============================================================================

def hinge_tables(dfd, summary):
    """The three largest CDR backbone rotations per case (flips left out), and how concentrated the CDR
    change is: the share of its summed squared differences carried by the largest 1, 3 and 5 angles."""
    hinge = dfd[dfd.angle.isin(('phi', 'psi')) & dfd.region.isin(CDRS) & ~dfd.in_flip]
    worst = (hinge.sort_values('abs_delta', ascending=False).groupby('case_idx').head(3)
             .sort_values(['case_idx', 'abs_delta'], ascending=[True, False])
             [['case_idx', 'ref_code', 'region', 'imgt', 'resname', 'angle', 'val_bound', 'val_unbound', 'abs_delta']]
             .round(1).set_index(['case_idx', 'ref_code']))
    rows = []
    for idx, d in hinge.groupby('case_idx'):
        sq = np.sort(d.abs_delta.to_numpy() ** 2)[::-1]
        rows.append({'case_idx': idx, 'ref_code': summary.ref_code[idx], 'n_angles': len(sq),
                     **{f'top{k}': sq[:k].sum() / sq.sum() for k in (1, 3, 5)}, 'cdr_fw': summary.cdr_fw[idx]})
    return worst, pd.DataFrame(rows).set_index('case_idx')


def report_hinges(dfd, conc, summary):
    cdr = dfd[dfd.angle.isin(('phi', 'psi')) & dfd.region.isin(CDRS) & ~dfd.in_flip]
    big = cdr[cdr.abs_delta > FLIP_DEG]
    print(f'CDR backbone rotations past {FLIP_DEG:.0f} deg, flips left out: {len(big)} of {len(cdr)}, in '
          f'{big.case_idx.nunique()} of {dfd.case_idx.nunique()} cases:',
          {k: int(v) for k, v in big.groupby('ref_code').size().sort_values(ascending=False).items()})
    tot = stats.spearmanr(summary.cdr_fw, summary.cdr_bb_rms)
    top = stats.spearmanr(summary.cdr_fw, summary.cdr_bb_max)
    loc = stats.spearmanr(conc.cdr_fw, conc.top3)
    print(f'share of the CDR backbone change in the largest angle: median {100 * conc.top1.median():.0f}%, '
          f'largest three {100 * conc.top3.median():.0f}%')
    print(f'CDR displacement vs total CDR torsion change rho = {tot.statistic:+.2f}, vs the largest angle '
          f'rho = {top.statistic:+.2f}, vs the top-3 share rho = {loc.statistic:+.2f} (p = {loc.pvalue:.2f})')


def plot_concentration(conc):
    """Figure 3: is a larger CDR displacement carried by fewer torsions?"""
    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    ax.scatter(conc.cdr_fw, 100 * conc.top3, s=60, color=ar.SERIES[4], edgecolor='white', linewidth=1.2, zorder=3)
    ar.label_points(ax, conc.cdr_fw, 100 * conc.top3, conc.ref_code, tol=0.03, same_units=False)
    _annotate(ax, conc.cdr_fw.to_numpy(float), (100 * conc.top3).to_numpy(float))
    ax.set(xlabel='CDR Cα RMSD, framework frame (Å)', ylabel='share of the CDR torsion change\nin its largest three angles (%)',
           title='Is the loop movement carried by a few torsions?')
    _save(fig, 'fig3_concentration.png')
