#!/bin/bash

#SBATCH -J zoom_video
#SBATCH -p gpu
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
base_dir="$REPO_ROOT/rppg/unfiltered"
range_base_dir="$REPO_ROOT/switch_frames"
output_base_dir="$REPO_ROOT/rppg/participant_only"

source "$CONDA_SETUP_SCRIPT"
conda activate "$CONDA_ENV_NAME"

cd "$REPO_SRC_DIR"

script_path="$REPO_SRC_DIR/rppg_window_filter.py"

echo "Starting the processing of folders in $base_dir"

for patient_folder in "$base_dir"/*; do
    dir_name=$(basename "$patient_folder")

    #Skip unwanted directories
    if [[ "$dir_name" == "logs" || "$dir_name" == "test" ]]; then
        echo "Skipping directory: $dir_name"
        continue
    fi

    if [ -d "$patient_folder" ]; then
        echo "Processing patient directory: $dir_name"

        #Extract the patient ID from the directory name
        patient_id="$dir_name"

        #Setting range file pattern
        week_day_pattern="w1d1"

        
        rppg_file="$patient_folder/rppg_medians.npy"
        range_file="$range_base_dir/$patient_id/${patient_id}_${week_day_pattern}_speaker_frames.csv"
        output_folder="$output_base_dir/$dir_name"

        if [ -f "$rppg_file" ]; then
            echo "Found rPPG file: $rppg_file"
        else
            echo "rPPG file missing: $rppg_file"
            continue
        fi

        if [ -f "$range_file" ]; then
            echo "Found range file: $range_file"
            #Ensure output directory exists
            mkdir -p "$output_folder"
            
            #Run the python script
            echo "Running script for: $rppg_file with range file: $range_file"
            python "$script_path" \
                -data_path "$rppg_file" \
                -ranges_path "$range_file" \
                -output_path "$output_folder/rppg_medians.npy"
        else
            echo "Range file not found for $range_file"
        fi
    else
        echo "Expected patient directory, found something else: $dir_name"
    fi
done

echo "All processing completed."
