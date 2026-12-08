#!/bin/bash

#SBATCH -J zoom_video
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

# USER CONFIGURATION
CONDA_SETUP_SCRIPT="/path/to/miniconda3/etc/profile.d/conda.sh"
CONDA_ENV_NAME="YOUR_CONDA_ENV_NAME"

# Repository paths
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_SRC_DIR="$REPO_ROOT/src"
FACE_DETECTION_BASE="$REPO_ROOT/all_face_detect"
UNFILTERED_FEATURES_BASE="$REPO_ROOT/facial_features/not_filtered"

source "$CONDA_SETUP_SCRIPT"
conda activate "$CONDA_ENV_NAME"

cd "$REPO_SRC_DIR"

for video_dir in "$FACE_DETECTION_BASE"/*/; do
    [ -d "$video_dir" ] || continue

    video_name=$(basename "$video_dir")
    dets_path="${video_dir}/face_detection.h5"
    output_dir="${UNFILTERED_FEATURES_BASE}/${video_name}"
    output_path="${output_dir}/dinov2.csv"

    mkdir -p "$output_dir"
    echo "Processing $video_name"
    python extract_dinov2_feature.py \
        --dets_path "$dets_path" \
        --output_path "$output_path"
done

echo "All videos processed."
