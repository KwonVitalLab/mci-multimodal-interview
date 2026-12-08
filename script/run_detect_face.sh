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
CSV_PATH="$REPO_ROOT/full_df.csv"
OUTPUT_BASE="$REPO_ROOT/all_face_detect"

source "$CONDA_SETUP_SCRIPT"
conda activate "$CONDA_ENV_NAME"

cd "$REPO_SRC_DIR"

#Column number where video paths are located (video_VC_week1_day1 is the 56th column)
COLUMN=56

#Read the CSV, skip rows with 'NA' in the video path column, and execute the Python script on each video path
awk -F, -v col=$COLUMN 'NR > 1 && $col != "NA" && $col != "" {print $col}' "$CSV_PATH" | while read video_path
do
    echo "Processing video: $video_path"
    video_name=$(basename "$video_path")

    #Create the output directory if it doesn't exist
    output_dir="$OUTPUT_BASE/$video_name"
    mkdir -p "$output_dir"

    #Define the output file path
    output_file="$output_dir/face_detection.h5"

    #Execute the Python script with dynamic input and output paths
    python detect_face.py -path "$video_path" -outpath "$output_file" -t video

    echo "Output saved to: $output_file"
done

echo "All videos processed."
