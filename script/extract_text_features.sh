#!/bin/bash

#SBATCH -J text_features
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
CONDA_ENV_NAME="YOUR_TEXT_CONDA_ENV_NAME"

# Repository paths
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_SRC_DIR="$REPO_ROOT/src"
TRANSCRIPT_PATH_LIST="$REPO_ROOT/text_lists/week01_day1_transcript_paths.txt"
OUTPUT_BASE="$REPO_ROOT/text_features/emotion_sentiment"

source "$CONDA_SETUP_SCRIPT"
conda activate "$CONDA_ENV_NAME"

mkdir -p "$OUTPUT_BASE"
cd "$REPO_SRC_DIR"

while IFS=$'\t' read -r subject_id transcript_path || \
        [[ -n "$subject_id" || -n "$transcript_path" ]]; do
    transcript_path="${transcript_path%$'\r'}"
    [[ -z "$subject_id" || -z "$transcript_path" ]] && continue

    sentiment_output_path="$OUTPUT_BASE/${subject_id}_sentiment.csv"
    emotion_output_path="$OUTPUT_BASE/${subject_id}_emotion.csv"

    echo "Processing $subject_id: $transcript_path"
    python extract_text_features.py \
        --transcript_path "$transcript_path" \
        --sentiment_output_path "$sentiment_output_path" \
        --emotion_output_path "$emotion_output_path"
done < "$TRANSCRIPT_PATH_LIST"

echo "All transcripts processed."
