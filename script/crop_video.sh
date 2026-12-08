#!/bin/bash

#SBATCH -J zoom_video
# USER CONFIGURATION: set the partition for your Slurm cluster.
#SBATCH --partition=YOUR_PARTITION
# Optional: uncomment and set this only when a specific node is required.
##SBATCH --nodelist=YOUR_NODE
#SBATCH -o log_%A_%a.out
#SBATCH -e log_%A_%a.err

#SBATCH -t 8-00:00:00
#SBATCH --mem 32G
#SBATCH --nodes=1
#SBATCH --ntasks=1
# USER CONFIGURATION: set the final index to the number of video paths minus one.
#SBATCH --array=0-YOUR_LAST_INDEX

# USER CONFIGURATION
CONDA_SETUP_SCRIPT="/path/to/miniconda3/etc/profile.d/conda.sh"
CONDA_ENV_NAME="YOUR_CONDA_ENV_NAME"

# Repository paths
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_SRC_DIR="$REPO_ROOT/src"
ADDRESS_FILE="$REPO_ROOT/video_lists/week01_video_address.txt"
CROPPED_VIDEO_BASE="$REPO_ROOT/cropped_videos"

source "$CONDA_SETUP_SCRIPT"
conda activate "$CONDA_ENV_NAME"

cd "$REPO_SRC_DIR"

# Get the video path corresponding to the current array task ID
video_path=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$ADDRESS_FILE")

# Extract patient ID from the video path (assuming the ID is in the path)
D2=$(dirname "$video_path")
# Define the output path
output_dir="$CROPPED_VIDEO_BASE/$(basename "$D2")"
outpath="$output_dir/masked.avi"
masked_mp4="$output_dir/masked.mp4"

# Create the output directory if it doesn't exist
mkdir -p "$(dirname "$outpath")"

python crop_video.py --video_path "$video_path" --output_path "$outpath"
ffmpeg -i "$outpath" -c:v libx264 -pix_fmt yuv420p -movflags +faststart -profile:v high -level 4.0 -preset slow -crf 23 "$masked_mp4"
