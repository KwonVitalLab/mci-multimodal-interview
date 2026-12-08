#!/bin/bash

#SBATCH -J big_face
# USER CONFIGURATION: set the partition for your Slurm cluster.
#SBATCH --partition=YOUR_GPU_PARTITION
# Optional: uncomment and set this only when a specific node is required.
##SBATCH --nodelist=YOUR_NODE
#SBATCH -o log_%A_%a.out
#SBATCH -e log_%A_%a.err

#SBATCH -t 8-00:00:00
#SBATCH --mem 32G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
# USER CONFIGURATION: set the final index to the number of masked-video paths minus one.
#SBATCH --array=0-YOUR_LAST_INDEX

# USER CONFIGURATION
CONDA_SETUP_SCRIPT="/path/to/miniconda3/etc/profile.d/conda.sh"
CONDA_ENV_NAME="YOUR_PYVHR_CONDA_ENV_NAME"

# Repository paths
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_SRC_DIR="$REPO_ROOT/src"
ADDRESS_FILE="$REPO_ROOT/video_lists/rppg_video_address.txt"
UNFILTERED_RPPG_BASE="$REPO_ROOT/rppg/unfiltered"

source "$CONDA_SETUP_SCRIPT"
conda activate "$CONDA_ENV_NAME"

cd "$REPO_SRC_DIR"

# Get the video path corresponding to the current array task ID
video_path=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$ADDRESS_FILE")

# Extract patient ID from the video path (assuming the ID is in the path)
D2=$(dirname "$video_path")
# Define the output path
output_dir="$UNFILTERED_RPPG_BASE/$(basename "$D2")"
outpath="$output_dir/rppg_medians.npy"

mkdir -p "$output_dir"

python extract_rppg.py --video_path "$video_path" --output_path "$outpath"
