#!/bin/bash

#SBATCH -J zoom_video
# USER CONFIGURATION: set the partition for your Slurm cluster.
#SBATCH --partition=YOUR_GPU_PARTITION
# Optional: uncomment and set this only when a specific node is required.
##SBATCH --nodelist=YOUR_NODE
#SBATCH -o log_%A.out
#SBATCH -e log_%A.err

#SBATCH -t 8-00:00:00
#SBATCH --mem 220G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6

# USER CONFIGURATION
CONDA_SETUP_SCRIPT="/path/to/miniconda3/etc/profile.d/conda.sh"
CONDA_ENV_NAME="YOUR_CONDA_ENV_NAME"

# Repository paths
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_SRC_DIR="$REPO_ROOT/src"
EMOTION_MODEL_PATH="$REPO_ROOT/weights/Affectnet_test_model.v1_128_lr0-01"
FACE_DETECTION_BASE="$REPO_ROOT/all_face_detect"
UNFILTERED_FEATURES_BASE="$REPO_ROOT/facial_features/not_filtered"

source "$CONDA_SETUP_SCRIPT"
conda activate "$CONDA_ENV_NAME"

cd "$REPO_SRC_DIR"

# Number of parallel processes
NUM_PARALLEL=3

# Process each Stage 2 face-detection file in parallel
for video_dir in "$FACE_DETECTION_BASE"/*/; do
    [ -d "$video_dir" ] || continue

    H5_FILE="${video_dir}/face_detection.h5"
    [ -f "$H5_FILE" ] || continue

    video_name=$(basename "$video_dir")
    OUTPUT_DIR="${UNFILTERED_FEATURES_BASE}/${video_name}"
    OUTPUT_FILE="${OUTPUT_DIR}/emotion.csv"

    mkdir -p "$OUTPUT_DIR"

    # Run the Python command in the background
    python classify_emotion.py \
        --model_path "$EMOTION_MODEL_PATH" \
        --dets_path "$H5_FILE" \
        -outpath "$OUTPUT_FILE" &

    # Limit the number of concurrent background jobs
    if [[ $(jobs -r -p | wc -l) -ge $NUM_PARALLEL ]]; then
        wait -n
    fi
done

# Wait for all background jobs to finish
wait

echo "All videos processed."
