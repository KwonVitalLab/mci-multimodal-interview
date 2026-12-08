#!/bin/bash

#SBATCH -J llama65B
# USER CONFIGURATION: set the partition for your Slurm cluster.
#SBATCH --partition=YOUR_GPU_PARTITION
# Optional: uncomment and set this only when a specific node is required.
##SBATCH --nodelist=YOUR_NODE
#SBATCH -o log_%A.out
#SBATCH -e log_%A.err

#SBATCH -t 1-00:00:00
#SBATCH --mem 256G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:6
#SBATCH --cpus-per-task=32

# USER CONFIGURATION
CONDA_SETUP_SCRIPT="/path/to/miniconda3/etc/profile.d/conda.sh"
CONDA_ENV_NAME="YOUR_LLAMA_CONDA_ENV_NAME"

# Repository paths
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
TRANSCRIPT_PATH_LIST="$REPO_ROOT/text_lists/week01_day1_transcript_paths.txt"
OUTPUT_BASE="$REPO_ROOT/text_features/llama65B"
LLAMA_CODE_PATH="$REPO_ROOT/vanilla-llama-embed"
LLAMA_WEIGHTS_PATH="$REPO_ROOT/LLAMA_weights_torch_state"

source "$CONDA_SETUP_SCRIPT"
conda activate "$CONDA_ENV_NAME"

mkdir -p "$OUTPUT_BASE"

python "$REPO_ROOT/src/extract_llama_embedding.py" \
    --transcript_list_path "$TRANSCRIPT_PATH_LIST" \
    --result_path "$OUTPUT_BASE" \
    --llama_code_path "$LLAMA_CODE_PATH" \
    --llama_path "$LLAMA_WEIGHTS_PATH"

echo "All LLaMA-65B transcript embeddings processed."
