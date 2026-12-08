#!/bin/bash

#SBATCH -J audio_features
# USER CONFIGURATION: set the partition for your Slurm cluster.
#SBATCH --partition=YOUR_GPU_PARTITION
# Optional: uncomment and set this only when a specific node is required.
##SBATCH --nodelist=YOUR_NODE
#SBATCH -o log_%A.out
#SBATCH -e log_%A.err

#SBATCH -t 8-00:00:00
#SBATCH --mem 32G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4

# USER CONFIGURATION
CONDA_SETUP_SCRIPT="/path/to/miniconda3/etc/profile.d/conda.sh"
CONDA_ENV_NAME="YOUR_AUDIO_CONDA_ENV_NAME"

# Repository paths
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_SRC_DIR="$REPO_ROOT/src"
AUDIO_PATH_LIST="$REPO_ROOT/audio_lists/week01_audio_address.txt"
WAVLM_OUTPUT_BASE="$REPO_ROOT/audio_features/wavlm"
ACOUSTIC_OUTPUT_BASE="$REPO_ROOT/audio_features/acoustic"

source "$CONDA_SETUP_SCRIPT"
conda activate "$CONDA_ENV_NAME"

mkdir -p "$WAVLM_OUTPUT_BASE" "$ACOUSTIC_OUTPUT_BASE"
cd "$REPO_SRC_DIR"

while IFS= read -r audio_path || [[ -n "$audio_path" ]]; do
    audio_path="${audio_path%$'\r'}"
    [[ -z "$audio_path" ]] && continue

    audio_filename="$(basename "$audio_path")"
    subject_id="${audio_filename%%_*}"
    wavlm_output_path="$WAVLM_OUTPUT_BASE/${subject_id}_wavlm.npy"
    acoustic_output_path="$ACOUSTIC_OUTPUT_BASE/${subject_id}_acoustic_100ms.npy"

    echo "Processing $subject_id: $audio_path"
    python extract_audio_features.py \
        --audio_path "$audio_path" \
        --wavlm_output_path "$wavlm_output_path" \
        --acoustic_output_path "$acoustic_output_path"
done < "$AUDIO_PATH_LIST"

echo "All audio files processed."
