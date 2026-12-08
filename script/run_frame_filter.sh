#!/bin/bash

# USER CONFIGURATION
CONDA_SETUP_SCRIPT="/path/to/miniconda3/etc/profile.d/conda.sh"
CONDA_ENV_NAME="YOUR_CONDA_ENV_NAME"

# Repository paths
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_SRC_DIR="$REPO_ROOT/src"
SWITCH_FRAMES_BASE="$REPO_ROOT/switch_frames"
UNFILTERED_FEATURES_BASE="$REPO_ROOT/facial_features/not_filtered"
PARTICIPANT_FEATURES_BASE="$REPO_ROOT/facial_features/participant_only"

source "$CONDA_SETUP_SCRIPT"
conda activate "$CONDA_ENV_NAME"

script_path="$REPO_SRC_DIR/frame_filter.py"

echo "Starting the processing of folders in $UNFILTERED_FEATURES_BASE"

for video_folder in "$UNFILTERED_FEATURES_BASE"/*; do
    video_name=$(basename "$video_folder")

    if [ ! -d "$video_folder" ]; then
        continue
    fi

    echo "Processing video directory: $video_name"

    # Extract CXXX from CXXX_VC_Wk01_Day1_....mp4.
    patient_id=$(echo "$video_name" | awk -F'_' '{print $1}')

    if [[ "$video_name" =~ _Wk0*([0-9]+)_Day0*([0-9]+)_ ]]; then
        week_day_pattern="w${BASH_REMATCH[1]}d${BASH_REMATCH[2]}"
    else
        echo "Could not determine week/day from $video_name"
        continue
    fi

    range_file="$SWITCH_FRAMES_BASE/$patient_id/${patient_id}_${week_day_pattern}_speaker_frames.csv"
    output_folder="$PARTICIPANT_FEATURES_BASE/$video_name"

    if [ ! -f "$range_file" ]; then
        echo "Range file not found: $range_file"
        continue
    fi

    mkdir -p "$output_folder"

    for feature_file in dinov2.csv emotion.csv AU_and_land.csv; do
        input_file="$video_folder/$feature_file"

        if [ -f "$input_file" ]; then
            echo "Filtering $input_file with $range_file"
            python "$script_path" \
                -data_path "$input_file" \
                -ranges_path "$range_file" \
                -output_path "$output_folder/$feature_file"
        else
            echo "Feature file missing: $input_file"
        fi
    done
done

echo "All processing completed."

