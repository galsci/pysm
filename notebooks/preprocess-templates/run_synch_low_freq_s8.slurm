#!/bin/bash
#SBATCH --partition=gen
#SBATCH --time=1:00:00
#SBATCH --nodes=1
#SBATCH --tasks-per-node=1
#SBATCH --cpus-per-task=48
#SBATCH --error=synch_low_freq_s8_%j.err
#SBATCH --output=synch_low_freq_s8_%j.out

# Build the s8 low-frequency synchrotron templates at 1 degree (issue #274)
# on the Flatiron Popeye CPU cluster, with a current software stack.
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

# The notebook reads the immutable manifest relative to its working
# directory (section 8).
cp -r "$REPO/notebooks/preprocess-templates/synch_lowfreq_manifest" "$RUN/"

# Write the templates to a scratch folder: the delivered template files have
# immutable date-stamped filenames (see synch_lowfreq_manifest/) and must
# never be overwritten in place. Delivering a regenerated set is a separate,
# deliberate step: bump the date stamp in the notebook output filenames,
# copy the new files to the PySM data folder
# /global/cfs/cdirs/cmb/www/pysm-data/synch_lowfreq/ (served at
# https://portal.nersc.gov/project/cmb/pysm-data/synch_lowfreq/), and record
# their SHA-256 and size in a NEW manifest under synch_lowfreq_manifest/.
OUTPUT_FOLDER=$RUN/data/synch_lowfreq_out
DOWNLOAD_FOLDER=$RUN/data

mkdir -p "$OUTPUT_FOLDER" "$DOWNLOAD_FOLDER"

srun "$VENV/bin/python" -m papermill \
    "$REPO/notebooks/preprocess-templates/synchrotron_low_freq_s8.ipynb" \
    "$RUN/synchrotron_low_freq_s8_executed.$SLURM_JOB_ID.ipynb" \
    -p output_folder "$OUTPUT_FOLDER" \
    -p download_folder "$DOWNLOAD_FOLDER"
