#!/bin/bash

#SBATCH -J zoom_video
#SBATCH -p gpu
#SBATCH -o log_%A_%a.out
#SBATCH -e log_%A_%a.err

#SBATCH -t 8-00:00:00
#SBATCH --mem 220G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=3

# Repository paths
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
BASE_DIR="$REPO_ROOT/I-CONECT Intervention Data/I-CONECT Main Trial Intervention Data/Video Recordings"
OUT_DIR="$REPO_ROOT/video_lists"

# Create the output directory if it does not exist
mkdir -p "$OUT_DIR"

# Output file where the paths will be stored
OUTPUT_FILE="${OUT_DIR}/week01_video_address.txt"

# Ensure the output file is empty
> "$OUTPUT_FILE"

# Print the starting message
echo "Starting the search for files..."

# Loop over directories starting with 'C' followed by four digits
for dir in "${BASE_DIR}"/C[0-9][0-9][0-9][0-9]; do
    echo "Checking directory: $dir"  # Debug: Show which directory is being checked
    # Loop over files matching the pattern in the directory
    for file in "${dir}"/*_VC_Wk01_Day1_*.mp4; do
        if [ -f "$file" ]; then
            echo "Found file: $file"  # Debug: Confirm which files are found
            echo "$file" >> "$OUTPUT_FILE"
        else
            echo "No matching files in $dir"  # Debug: Indicate no files found in the directory
        fi
    done
done

echo "Search complete. Check $OUTPUT_FILE for results."
