# Cluster instructions
``` shell
# Set the remote path to the cluster: user@<cluster>:/path/to/biobb_wf_antibody/
HPC_PATH=mn5t:/gpfs/projects/irb93/ruben/ab_wf
# Create the portable environment
cd ../../env
pixi lock
./build_haddock3_wheel.sh           # see "haddock3" below; only when its version changes
# Biopython from the PDBIO TER fix (https://github.com/biopython/biopython/pull/5391):
# released PDBIO writes 81-column TER records, pdb_mkensemble then drops the next atom
git -C /home/rchaves/repo/biopython switch pdbio-ter-record
python -m pip wheel --no-deps --no-build-isolation -w wheels/ /home/rchaves/repo/biopython
python -m pip wheel --no-deps --no-build-isolation -w wheels/ /home/rchaves/repo/biobb/biobb_wf_antibody/src
# TEMPORARY, until the pdb_selaltloc fix is released in pdb-tools (> 2.7.0): the
# conda pdb-tools drops residues that only exist as altlocs before a 99 -> 100
# style numbering boundary (case 5 lost ARG 99). Build it from the fixed checkout.
# Drop these two lines once https://github.com/haddocking/pdb-tools/pull/188 is released.
git -C /home/rchaves/repo/pdb-tools switch fix-selaltloc-resnum
python -m pip wheel --no-deps --no-build-isolation -w wheels/ /home/rchaves/repo/pdb-tools
pixi-pack --create-executable --inject haddock3-*.whl --inject wheels/*.whl
scp environment.sh $HPC_PATH/

# Sync the workflow code. Only transfers files that changed (size/mtime)
cd ..
rsync -avz biobb_wf_antibody src $HPC_PATH/  --exclude __pycache__ --exclude output --exclude log

# Dowload and sync the PDB starting structures and force-field
for ID in $(seq 0 15); do
    python array/launch_wf.py --index $ID --out-dir ../../output/hpc -d
done

mkdir -p output/ff
curl  -o output/ff/charmm36-jul2017.ff.tgz https://mackerell.umaryland.edu/download.php?filename=CHARMM_ff_params_files/charmm36-jul2017.ff.tgz
tar -xvzf output/ff/charmm36-jul2017.ff.tgz -C output/ff/  

rsync -avz output/hpc/  $HPC_PATH/output/
rsync -avz output/ff/   $HPC_PATH/biobb_wf_antibody/ff/

# On cluster, run:
# Unpacks into ./env/, writes ./activate.sh
./environment.sh
# Activate; no conda/pixi needed on the host    
source activate.sh
# Write the MODELLER license into the env. The conda package installs the placeholder
# 'XXXX'; with it check_structure leaves the gaps unrepaired. Repeat after every unpack.
sed -i "s/^license = r'.*'/license = r'$(cat biobb_wf_antibody/config/modeller_key.txt)'/" \
    env/lib/modeller-*/modlib/modeller/config.py
python -c "import modeller"   # fails here if the key is wrong
# The env holds a copy of antibody_wf from when environment.sh was packed, the
# rsync of src/ does not update it. Reinstall after every code sync; no network
# on MN5, so build with the env's setuptools and never contact PyPI.
python -m pip install --no-deps --no-build-isolation --no-index --force-reinstall ./src
# No output = the env runs the synced code
diff -r -x __pycache__ src/antibody_wf "$(python -c 'import antibody_wf; print(antibody_wf.__path__[0])')"
# Test BioBBs and haddock3 are available
gmx_image --help
haddock3 --version
# Submit the job array
sbatch biobb_wf_antibody/array/job_array.sh
```

## haddock3

The bioconda `haddock_biobb` package ships **no files** — only a post-link script that
runs `pip install haddock3`. conda/mamba run post-link scripts, pixi deliberately does
not, so a packed env has the `biobb_haddock` wrappers but no `haddock3` binary.
`build_haddock3_wheel.sh` builds that wheel locally (PyPI has sdist only) and
`--inject` embeds it in `environment.sh`; nothing is needed on the cluster side.

Rebuild the wheel when the haddock3 version changes, or if `pixi.lock` moves to a
python other than 3.12 (the wheel is tagged `cp312`). It targets glibc 2.14 via the
conda-forge toolchain, and `-march=x86-64-v3` — override with
`HADDOCK_MARCH=x86-64-v4` for AVX-512 on MN5, at the cost of running nowhere older.
