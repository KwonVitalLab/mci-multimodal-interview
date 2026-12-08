#!/bin/bash

#SBATCH -J zoom_video
# USER CONFIGURATION: set the partition for your Slurm cluster.
#SBATCH --partition=YOUR_PARTITION
# Optional: uncomment and set this only when a specific node is required.
##SBATCH --nodelist=YOUR_NODE
#SBATCH -o log_%A.out
#SBATCH -e log_%A.err

#SBATCH -t 3-00:00:00
#SBATCH --mem 32G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1

# USER CONFIGURATION
CONDA_SETUP_SCRIPT="/path/to/miniconda3/etc/profile.d/conda.sh"
CONDA_ENV_NAME="YOUR_CONDA_ENV_NAME"

# Repository paths
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_SRC_DIR="$REPO_ROOT/src"

source "$CONDA_SETUP_SCRIPT"
conda activate "$CONDA_ENV_NAME"

cd "$REPO_SRC_DIR"
python switch.py
