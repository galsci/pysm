#!/bin/bash
#SBATCH --partition=gen
#SBATCH --time=2:00:00
#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --cpus-per-task=48
#SBATCH --error=validate_synch_low_freq_s8_%j.err
#SBATCH --output=validate_synch_low_freq_s8_%j.out

# Validate the s8 low-frequency synchrotron model (issue #274) against the
# s1 and s5 models on the Flatiron Popeye CPU cluster, with a current
# software stack, with all the validation checks of G. Puglisi's companion
# notebook. The delivered s8 templates and the s1/s5 inputs are read from a
# local PYSM_LOCAL_DATA folder (pre-populated on the login node, so the
# compute nodes need no network access).
# The executed copy of the notebook is written to a separate output file,
# the source notebook in the repository is never modified.

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export HDF5_USE_FILE_LOCKING=FALSE

source /etc/profile.d/modules.sh
module load python/3.13.2

S8=$HOME/pysm_s8
REPO=$S8/pysm
VENV=$S8/.venv
RUN=$SLURM_SUBMIT_DIR
cd "$RUN"

# Local mirror of the PySM data tree: synch_lowfreq/ (the delivered s8
# templates), pysm_2/ (s1) and synch/ (s5).
export PYSM_LOCAL_DATA=$S8/pysm-data

mkdir -p "$RUN/data"

srun "$VENV/bin/python" -m papermill \
    "$REPO/notebooks/preprocess-templates/validate_synch_low_freq_s8.ipynb" \
    "$RUN/validate_synch_low_freq_s8_executed.$SLURM_JOB_ID.ipynb"
