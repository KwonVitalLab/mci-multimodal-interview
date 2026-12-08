# Multimodal remote-interview analysis for cognitive and psychological health

This repository accompanies [*Feasibility of detecting cognitive impairment and psychological well-being among older adults using facial, acoustic, linguistic, and cardiovascular patterns derived from remote conversations*](https://iopscience.iop.org/article/10.1088/3049-477X/ae250c) (Mu et al., 2026). The study used first-week remote interviews from 39 I-CONECT participants to evaluate whether multimodal conversational features could classify cognitive and psychological outcomes.

![Overview of the multimodal interview-analysis pipeline](pipeline.PNG)

The pipeline extracts participant-only facial, rPPG, acoustic, and language features for unimodal and multimodal classification. SHAP analysis is used to interpret the multimodal models.

## Table of contents

- [I-CONECT Dataset](#i-conect-dataset)
- [Feature extraction](#feature-extraction)
  - [Stage 1: OCR participant-speaking intervals](#stage-1-ocr-participant-speaking-intervals)
  - [Stage 2: Face detection](#stage-2-face-detection)
  - [Stage 3: Facial features extraction](#stage-3-facial-features-extraction)
  - [Stage 4: Participant-only rPPG](#stage-4-participant-only-rppg)
  - [Stage 5: Audio feature extraction](#stage-5-audio-feature-extraction)
  - [Stage 6: Language features](#stage-6-language-features)
  - [Feature output directory structure](#feature-output-directory-structure)
- [Classification and Modelling](#classification-and-modelling)
  - [Modelling Environment](#modelling-environment)
- [SHAP Interpretability analysis](#shap-analysis)
- [Fairness analysis](#fairness-analysis)

## I-CONECT Dataset

### Obtain and place the raw I-CONECT videos

The data used in the paper came from the Internet-Based Conversational Engagement Clinical Trial ([I-CONECT, NCT02871921](https://clinicaltrials.gov/study/NCT02871921)). I-CONECT recruited socially isolated adults older than 75 years with normal cognition or mild cognitive impairment at sites in Portland, Oregon, and Detroit, Michigan. Participants in the intervention group completed 30-minute, semi-structured video conversations four times per week. The paper used the first week of interviews to represent baseline status and analyzed the 39 intervention participants who had the required video, transcript, personality, emotional-battery, and in-person MoCA data. See the paper's [participants and interview protocol](https://pmc.ncbi.nlm.nih.gov/articles/PMC12820936/#sec2-2) for the complete cohort and eligibility description.

The videos contain identifiable participant data and are not distributed in this repository. Obtain authorized access through the [I-CONECT data request](https://www.i-conect.org/request-data) and comply with the applicable Data Use Agreement and IRB requirements.

After receiving the data, place it inside the repository using the hierarchy expected by `script/get_all_vid_paths.sh`:

```text
mci_multimodal_interview/
├── I-CONECT Intervention Data/
│   └── I-CONECT Main Trial Intervention Data/
│       └── Video Recordings/
│           └── SUBJECT_ID/
│               ├── SUBJECT_ID_VC_Wk01_Day1_<date>.mp4
│               ├── SUBJECT_ID_VC_Wk01_Day2_<date>.mp4
│               └── SUBJECT_ID_VC_Wk##_Day#_<date>.mp4
```

The launcher resolves the raw-video directory and `video_lists` output directory relative to the repository root. Generate the text file containing one absolute Week 1 Day 1 video path per line:

```bash
bash script/get_all_vid_paths.sh
```

## Feature extraction

The launchers below determine the repository root from their own location. Paths to repository scripts, weights, intermediate files, and extracted features are configured relative to that root. Users may change the corresponding path variables in an individual launcher if they want to store an input or output elsewhere. Conda locations, environment names, Slurm partitions/nodes, and array limits remain user-configurable.

### Facial-feature extraction Conda environment (Stages 1–3)

Stages 1–3 can use one shared conda environment. Create and activate it with:

```bash
conda create -n mci-facial-features python=3.10 pip -y
conda activate mci-facial-features

conda install -y -c conda-forge \
    "numpy<2" \
    "pandas<2" \
    scipy \
    pillow \
    scikit-image \
    matplotlib \
    tqdm \
    h5py \
    pytables \
    joblib \
    git
```

Install a CUDA-enabled PyTorch build and the matching `torchvision` build. Select the command that matches the CUDA driver on the system from the [official PyTorch installation page](https://pytorch.org/get-started/locally/). For example, for the CUDA 11.8 wheels:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

Then install the remaining packages:

```bash
pip install easyocr opencv-python-headless
```

Run the following check on a GPU compute node:

```bash
python -c "import cv2, easyocr, h5py, joblib, matplotlib, numpy, pandas, scipy, skimage, tables, torch, torchvision, tqdm; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

### Stage 1: OCR participant-speaking intervals

Some of the video data contains multiple people's faces (moderator and patient). We chose to only analyze the patient's face when it appears in the center of the screen as the bigger face. 

Stage 1 uses EasyOCR to detect the frames (on a 1 frame per second rate) that have patient ID appears on the video (which means the patient face is most likely to be the bigger face on the screen). It saves the time intervals in which the participant is the detected speaker.

Stage 1 requires `full_df.csv`, the master participant and file-location table. The file has one row per participant and must retain the supplied header and column order.

Stage 1 uses `subject_id` and the following contiguous block of video-path columns from that header:

```text
subject_id
video_VC_week1_day1, video_VC_week1_day2, video_VC_week1_day3, video_VC_week1_day4
video_VC_week2_day1, video_VC_week2_day2, video_VC_week2_day3, video_VC_week2_day4
video_VC_week23_day1, video_VC_week23_day2, video_VC_week23_day3, video_VC_week23_day4
video_VC_week24_day1, video_VC_week24_day2, video_VC_week24_day3, video_VC_week24_day4
video_VC_week25_day1, video_VC_week25_day2
video_VC_week47_day1, video_VC_week47_day2
video_VC_week48_day1, video_VC_week48_day2
```

- `subject_id` contains the participant identifier.
- Each video cell contains the absolute path to that participant's corresponding MP4, or is empty/`NaN` when the recording is unavailable.

The complete `full_df.csv` also contains the supplied demographic and longitudinal clinical fields, audio paths, automatic/manual/ASR transcript paths, cognitive and psychosocial assessments, derived outcome fields, and converted MoCA scores. Some of the columns in the file are:

```text
subject_id, sex, race, age, .., video_VC_week1_day1,
MoCA_baseline, MoCA_baseline_converted, GDS_baseline,
LSNS_baseline, CDR_baseline, Cogstat_baseline, Normcog_baseline,
Neuro_baseline, negaff_baseline, socsat_baseline, psycwel_baseline
```

`video_VC_week1_day1` is used as the week-1 recording-availability field.

To run Stage 1:

1. Open `src/switch.py` and set the two values in its `USER CONFIGURATION` section:

   ```python
   FULL_DF_PATH = "/path/to/full_df.csv"
   OUTPUT_PATH = "/path/to/switch_frames"
   ```

2. Open `script/run_switch.sh` and set its Conda environment and the Slurm settings for your cluster. The launcher finds `src/switch.py` relative to the repository root.

   ```bash
   CONDA_SETUP_SCRIPT="/path/to/miniconda3/etc/profile.d/conda.sh"
   CONDA_ENV_NAME="YOUR_CONDA_ENV_NAME"
   ```

3. From the repository root, submit Stage 1:

   ```bash
   sbatch script/run_switch.sh
   ```

The script can process every populated video-path column from `video_VC_week1_day1` through `video_VC_week48_day2` and writes:

```text
switch_frames/SUBJECT_ID/SUBJECT_ID_w<week>d<day>_speaker_frames.csv
```

The paper uses only the Week 1 Day 1 output:

```text
switch_frames/SUBJECT_ID/SUBJECT_ID_w1d1_speaker_frames.csv
```

The CSV contains `start_frame` and `end_frame` values in seconds.

### Stage 2: Face detection

Stage 2 runs the [`biubug6/Pytorch_Retinaface`](https://github.com/biubug6/Pytorch_Retinaface) implementation over the complete video at 1 Hz. The project-compatible RetinaFace implementation is included in this repository under `RetinaFace/`. It stores all detected face bounding boxes in an HDF5 file. Participant intervals and largest-face selection are applied to the extracted feature CSVs in Stage 3.

Download the upstream **ResNet-50 trained model** from the [official pretrained-model download](https://drive.google.com/open?id=1oZRSG0ZegbVkVwUd8wUIQx8W7yfZ_ki1). From the downloaded models, use `Resnet50_Final.pth` and place it at:

```text
weights/Resnet50_Final.pth
```

The resulting repository layout should look like:

```text
mci_multimodal_interview/
|-- RetinaFace/
|-- weights/
|   `-- Resnet50_Final.pth
|-- src/
|   `-- detect_face.py
`-- script/
    `-- run_detect_face.sh
```

For one video, run the following from the repository root and replace the placeholders:

```bash
python src/detect_face.py \
    -path "I-CONECT Intervention Data/I-CONECT Main Trial Intervention Data/Video Recordings/SUBJECT_ID/VIDEO_NAME.mp4" \
    -t video \
    -outpath "all_face_detect/VIDEO_NAME.mp4/face_detection.h5" \
    --fs 1
```

For all Week 1 Day 1 videos, set the Slurm partition and optional node, Conda setup script, and environment name in `script/run_detect_face.sh`. By default, it reads `full_df.csv` from the repository root and writes to `all_face_detect/`.

From the repository root, run:

```bash
sbatch script/run_detect_face.sh
```

The expected Week 1 Day 1 output is:

```text
all_face_detect/
└── SUBJECT_ID_VC_Wk01_Day1_<date>.mp4/
    └── face_detection.h5
```

### Stage 3: Facial features extraction

#### DINOv2 facial embeddings

This step uses the DINOv2 ViT-L/14 backbone to compute a 1,024-dimensional embedding for every face in the Stage 2 detections. The initial output contains all detected faces; participant-only filtering is performed afterward using the Stage 1 intervals.

For a single video, run the following from the repository root, replacing `VIDEO_NAME`:

```bash
mkdir -p "facial_features/not_filtered/VIDEO_NAME"

python src/extract_dinov2_feature.py \
    --dets_path "all_face_detect/VIDEO_NAME/face_detection.h5" \
    --output_path "facial_features/not_filtered/VIDEO_NAME/dinov2.csv"
```

For all videos, set the Conda environment and Slurm settings in `script/run_dinov2.sh`. It automatically reads `all_face_detect/` and writes to `facial_features/not_filtered/` relative to the repository root.

```bash
CONDA_SETUP_SCRIPT="/path/to/miniconda3/etc/profile.d/conda.sh"
CONDA_ENV_NAME="YOUR_CONDA_ENV_NAME"
```

Submit the extraction job from the repository root:

```bash
sbatch script/run_dinov2.sh
```

Each row represents one detected face and contains `loc`, `frame`, `id`, and `dino_0` through `dino_1023`.

#### Facial-emotion probabilities

This step uses each Stage 2 `face_detection.h5` file to calculate seven facial-emotion probabilities for every detected face. The initial output contains all detected faces; participant-only filtering is performed afterward using the Stage 1 intervals.

For a single video, first create its output directory and run the following command from the repository root:

```bash
mkdir -p "facial_features/not_filtered/VIDEO_NAME"

python src/classify_emotion.py \
    --model_path "weights/Affectnet_test_model.v1_128_lr0-01" \
    --dets_path "all_face_detect/VIDEO_NAME/face_detection.h5" \
    --output_path "facial_features/not_filtered/VIDEO_NAME/emotion.csv"
```

For all videos, set the Conda environment and Slurm settings in `script/extract_all_emotion.sh`. The model, face-detection, and output paths are resolved relative to the repository root.

```bash
CONDA_SETUP_SCRIPT="/path/to/miniconda3/etc/profile.d/conda.sh"
CONDA_ENV_NAME="YOUR_CONDA_ENV_NAME"
```

Submit the extraction job from the repository root:

```bash
sbatch script/extract_all_emotion.sh
```

Each row contains the detected face location, frame, face ID, and a seven-value `emotions` probability vector.

#### Facial action units and landmarks

This step uses JAA-Net to extract 12 facial-action-unit probabilities and 49 two-dimensional facial landmarks for every detected face.

For a single video, first create its output directory and run the following command from the repository root:

```bash
mkdir -p "facial_features/not_filtered/VIDEO_NAME"

python src/detect_AU.py \
    --model_path "weights/JAAv2" \
    --dets_path "all_face_detect/VIDEO_NAME/face_detection.h5" \
    --output_path "facial_features/not_filtered/VIDEO_NAME/AU_and_land.csv"
```

For all videos, set the Conda environment and Slurm settings in `script/extract_AU_landmark.sh`. The JAA model, face-detection, and output paths are resolved relative to the repository root.

```bash
CONDA_SETUP_SCRIPT="/path/to/miniconda3/etc/profile.d/conda.sh"
CONDA_ENV_NAME="YOUR_CONDA_ENV_NAME"
```

Submit the extraction job from the repository root:

```bash
sbatch script/extract_AU_landmark.sh
```

The three Stage 3 launchers write the unfiltered outputs into the same video folder:

```text
facial_features/
`-- not_filtered/
    `-- VIDEO_NAME/
        |-- dinov2.csv
        |-- emotion.csv
        `-- AU_and_land.csv
```

#### Participant-only frame filtering

After all three unfiltered feature files have been created, use the Stage 1 participant-speaking intervals to retain the participant frames. The original `src/frame_filter.py` is applied separately to DINOv2, emotion, and AU/landmark features.

Set the Conda environment in `script/run_frame_filter.sh`. It automatically reads `switch_frames/` and `facial_features/not_filtered/`, then writes to `facial_features/participant_only/`.

```bash
CONDA_SETUP_SCRIPT="/path/to/miniconda3/etc/profile.d/conda.sh"
CONDA_ENV_NAME="YOUR_CONDA_ENV_NAME"
```

Run the filtering launcher from the repository root:

```bash
bash script/run_frame_filter.sh
```

For each video, the launcher finds the corresponding Stage 1 file under `switch_frames/<SUBJECT_ID>/`, applies `frame_filter.py` to all three feature files, and writes:

```text
facial_features/
`-- participant_only/
    `-- VIDEO_NAME/
        |-- dinov2.csv
        |-- emotion.csv
        `-- AU_and_land.csv
```

### Stage 4: Participant-only rPPG

#### rPPG Conda environment

The rPPG extraction uses the GPU-enabled pyVHR 2.0 environment. The [official pyVHR installation instructions](https://github.com/phuselab/pyVHR#installation) provide an environment with Python 3.9 and CUDA Toolkit 11.3:

```bash
conda env create --file https://raw.githubusercontent.com/phuselab/pyVHR/master/pyVHR_env.yml
conda activate pyvhr
pip install pyvhr
conda install -y -c conda-forge pandas ffmpeg
```

Verify the environment on a GPU compute node:

```bash
python -c "import cupy, cv2, numpy, pandas, pyVHR; print('rPPG imports successful')"
ffmpeg -version
```

Set `CONDA_ENV_NAME="pyvhr"` in the Stage 4 launchers, or replace it with the name of an equivalent tested environment. The filtering step uses only NumPy and pandas, but it may use the same environment.

#### Step 1: Mask the smaller Zoom thumbnail

The rPPG pipeline first masks the smaller Zoom thumbnail so that pyVHR processes the larger participant face. 

The input `video_lists/week01_video_address.txt` is the video-list output created earlier. Set the Conda environment and Slurm settings in `script/crop_video.sh`. The input list, masking script, and `cropped_videos/` output are resolved relative to the repository root.

```bash
CONDA_SETUP_SCRIPT="/path/to/miniconda3/etc/profile.d/conda.sh"
CONDA_ENV_NAME="YOUR_CONDA_ENV_NAME"
```

Also replace `YOUR_LAST_INDEX` with the number of video paths in the input file minus one. From the repository root, submit the masking launcher:

```bash
sbatch script/crop_video.sh
```

For each video in the input list, the launcher runs `src/crop_video.py` (masks a bottom-center region with a height of one-seventh of the video frame). It then uses FFmpeg to convert the intermediate `masked.avi` file to `masked.mp4`:

```text
cropped_videos/
`-- SUBJECT_ID/
    |-- masked.avi
    `-- masked.mp4
```

Use `src/crop_video2.py` manually instead when the taller mask (one-sixth of the video frame) is needed for the recorded Zoom layout.

After all `crop_video.sh` array tasks have finished, create the masked-video list required by Step 2:

```bash
find "$PWD/cropped_videos" \
    -mindepth 2 -maxdepth 2 \
    -type f -name "masked.mp4" \
    | sort \
    > "video_lists/rppg_video_address.txt"
```

The resulting file contains one absolute `masked.mp4` path per line.

#### Step 2: Extract rPPG from the masked videos

The input `video_lists/rppg_video_address.txt` is the masked-video list created at the end of Step 1. Set the pyVHR Conda environment and Slurm settings in `script/big_face_rppg.sh`. The input list, extraction script, and `rppg/unfiltered/` output are resolved relative to the repository root.

```bash
CONDA_SETUP_SCRIPT="/path/to/miniconda3/etc/profile.d/conda.sh"
CONDA_ENV_NAME="YOUR_PYVHR_CONDA_ENV_NAME"
```

Replace `YOUR_LAST_INDEX` with the number of masked-video paths in the input file minus one. From the repository root, submit the extraction launcher:

```bash
sbatch script/big_face_rppg.sh
```

This writes:

```text
rppg/
`-- unfiltered/
    `-- SUBJECT_ID/
        `-- rppg_medians.npy
```

Each `rppg_medians.npy` is a saved dictionary containing `bvps`, `timesES`, and `bpmES`. These results still cover the full masked video; participant-speaking intervals are applied in the next step.

#### Step 3: Filter rPPG to participant-speaking intervals

This step uses the Stage 1 files under `switch_frames/` to retain only six-second rPPG windows that fall completely within participant-speaking intervals. Set the Conda environment in `script/rppg_filter.sh`; the filtering script, input features, speaking intervals, and output directory are resolved relative to the repository root.

```bash
CONDA_SETUP_SCRIPT="/path/to/miniconda3/etc/profile.d/conda.sh"
CONDA_ENV_NAME="YOUR_CONDA_ENV_NAME"
```

From the repository root, submit the filtering job:

```bash
sbatch script/rppg_filter.sh
```

This reads:

```text
rppg/unfiltered/SUBJECT_ID/rppg_medians.npy
switch_frames/SUBJECT_ID/SUBJECT_ID_w1d1_speaker_frames.csv
```

and writes:

```text
rppg/participant_only/SUBJECT_ID/rppg_medians.npy
```

### Stage 5: Audio feature extraction

#### Audio-feature Conda environment

WavLM and the handcrafted acoustic features can use one shared environment.
Create and activate it with:

```bash
conda create -n mci-audio-features python=3.10 pip -y
conda activate mci-audio-features

conda install -y -c conda-forge \
    "numpy<2" \
    scipy \
    scikit-learn \
    libsndfile

pip install pyAudioAnalysis soundfile
```

Install matching CUDA-enabled builds of PyTorch and torchaudio. Select the
command matching the CUDA driver on your system from the [official PyTorch
installation page](https://pytorch.org/get-started/locally/). For example, for
the CUDA 11.8 wheels:

```bash
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu118
```

Verify the environment on a GPU compute node:

```bash
python -c "import numpy, torch, torchaudio; from pyAudioAnalysis import ShortTermFeatures; print('PyTorch:', torch.__version__); print('torchaudio:', torchaudio.__version__); print('CUDA available:', torch.cuda.is_available()); print('WavLM sample rate:', torchaudio.pipelines.WAVLM_LARGE.sample_rate)"
```

#### WavLM/Acoustic Features
Stage 5 uses the participant-only Week 1 WAV paths supplied in the
`audio_VC_week1_day1` column of `full_df.csv`. Generate the audio path list .txt file from the
repository root:

Before generating the list, verify that every populated path in
`audio_VC_week1_day1` points to the **PptOnly (participant-only)** WAV file for
that interview, such as `SUBJECT_ID_XXX_PptOnly_Wk01_Day1_XXX.wav`.

```bash
python src/get_audio_paths.py \
    --full_df_path full_df.csv \
    --output_path audio_lists/week01_audio_address.txt
```

The resulting text file contains one participant-only WAV path per line. Set
the Conda environment and Slurm settings in `script/extract_audio_features.sh`.
The input list, extraction script, and feature output directories are resolved
relative to the repository root.

```bash
CONDA_SETUP_SCRIPT="/path/to/miniconda3/etc/profile.d/conda.sh"
CONDA_ENV_NAME="YOUR_AUDIO_CONDA_ENV_NAME"
```

Then submit the launcher from the repository root:

```bash
sbatch script/extract_audio_features.sh
```

The launcher derives `SUBJECT_ID` from each `SUBJECT_ID_...wav` filename and
writes:

```text
audio_features/wavlm/SUBJECT_ID_wavlm.npy
audio_features/acoustic/SUBJECT_ID_acoustic_100ms.npy
```

### Stage 6: Language features

Stage 6 uses the Week 1 Day 1 participant ASR transcripts referenced by
`full_df.csv`. Paths to repository scripts, the transcript manifest, and the
feature output directories are resolved relative to the repository root.

#### Step 1: RoBERTa sentiment and emotion probabilities

This step applies the following two pretrained models:

- `j-hartmann/emotion-english-distilroberta-base` for seven emotion
  probabilities.
- `siebert/sentiment-roberta-large-english` for positive and negative
  sentiment probabilities.

Create and activate the environment:

```bash
conda create -n mci-language-features python=3.10 pip -y
conda activate mci-language-features

pip install pandas transformers
```

Install a CUDA-enabled PyTorch build matching the system's CUDA driver. Select
the appropriate command from the [official PyTorch installation
page](https://pytorch.org/get-started/locally/). For example, for CUDA 11.8:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu118
```

Verify the environment on a GPU compute node:

```bash
python -c "import pandas, torch, transformers; print('PyTorch:', torch.__version__); print('Transformers:', transformers.__version__); print('CUDA available:', torch.cuda.is_available())"
```

Generate the transcript manifest from the repository root:

```bash
python src/get_transcript_paths.py \
    --full_df_path full_df.csv \
    --output_path text_lists/week01_day1_transcript_paths.txt
```

The manifest includes subjects for whom all three of the following
`full_df.csv` fields are populated:

```text
video_VC_week1_day1
audio_VC_week1_day1
asr_trans_VC_week1_day1
```

Each `asr_trans_VC_week1_day1` value must point to an ASR transcript CSV with
at least these columns:

```text
role, asr
```

Only rows whose `role` is exactly `Participant` and whose `asr` value contains
text are processed. The generated manifest contains one tab-separated
`SUBJECT_ID` and transcript path per line.

Set the Conda environment and Slurm settings in
`script/extract_text_features.sh`:

```bash
CONDA_SETUP_SCRIPT="/path/to/miniconda3/etc/profile.d/conda.sh"
CONDA_ENV_NAME="mci-language-features"
```

Then submit the launcher from the repository root:

```bash
sbatch script/extract_text_features.sh
```

For each participant utterance, the extractor saves the model probabilities
and original text. It writes:

```text
text_features/emotion_sentiment/SUBJECT_ID_emotion.csv
text_features/emotion_sentiment/SUBJECT_ID_sentiment.csv
```

#### Step 2: LLaMA-65B transcript embedding

This step uses the **LLaMA-65B** model. It uses
the `vanilla-llama-embed/` `LLaMAInference` pipeline. For each subject, participant utterances are concatenated
in transcript order and encoded.

The embedding implementation is included in this repository under
`vanilla-llama-embed/`.

Request an
authorized copy of the **LLaMA-65B** checkpoint and tokenizer through
Meta's [original LLaMA access form](https://forms.gle/jk851eBVbX1m5TAv5),
which is linked from the official
[`llama_v1` instructions](https://github.com/meta-llama/llama/blob/llama_v1/README.md).
After approval, follow Meta's
[`download.sh` instructions](https://github.com/meta-llama/llama/blob/llama_v1/download.sh)
to download both the original `tokenizer.model` and the 65B checkpoint files.
Select `65B` in Meta's download script. Before conversion, the downloaded
files must have this layout:

```text
/path/to/original_llama_weights/
├── tokenizer.model
└── 65B/
    ├── consolidated.00.pth
    ├── consolidated.01.pth
    ├── ...
    ├── consolidated.07.pth
    └── params.json
```

Use
the `tokenizer.model` supplied with the original LLaMA release; the converter
checks for it and copies it into the converted-weight directory automatically.

After obtaining the original checkpoint and tokenizer, convert them with the vanilla-llama-embed converter:

```bash
python vanilla-llama-embed/convert.py \
    --llama-path /path/to/original_llama_weights \
    --model 65B \
    --output-path LLAMA_weights_torch_state
```

The resulting local layout must be:

```text
LLAMA_weights_torch_state/
├── tokenizer.model
└── 65B/
    ├── params.json
    └── state_dict.pth
```

Use a separate environment for this step:

```bash
conda create -n mci-llama65b python=3.10 pip -y
conda activate mci-llama65b

pip install "numpy<2" pandas tqdm sentencepiece accelerate
```

Install a CUDA-enabled PyTorch build that is compatible.

The .sh launcher uses the same manifest generated in Step 1. The implementation
and converted-weight paths default to their locations under the repository
root. Set the Conda and Slurm settings in
`script/extract_llama_embedding.sh`; change the repository-relative paths only
if those directories are stored elsewhere:

```bash
CONDA_SETUP_SCRIPT="/path/to/miniconda3/etc/profile.d/conda.sh"
CONDA_ENV_NAME="mci-llama65b"
LLAMA_CODE_PATH="$REPO_ROOT/vanilla-llama-embed"
LLAMA_WEIGHTS_PATH="$REPO_ROOT/LLAMA_weights_torch_state"
```

Then submit the launcher from the repository root:

```bash
sbatch script/extract_llama_embedding.sh
```

This writes one 8,192-dimensional whole-transcript embedding per subject:

```text
text_features/llama65B/SUBJECT_ID_llama65Bembedding_s.npy
```

### Feature output directory structure

The extracted facial, rPPG, audio, and text features use the following directory structure:

```text
mci_multimodal_interview/
├── facial_features/
│   ├── not_filtered/
│   │   └── VIDEO_NAME/
│   │       ├── dinov2.csv
│   │       ├── emotion.csv
│   │       └── AU_and_land.csv
│   └── participant_only/
│       └── VIDEO_NAME/
│           ├── dinov2.csv
│           ├── emotion.csv
│           └── AU_and_land.csv
│
├── rppg/
│   ├── unfiltered/
│   │   └── SUBJECT_ID/
│   │       └── rppg_medians.npy
│   └── participant_only/
│       └── SUBJECT_ID/
│           └── rppg_medians.npy
│
├── audio_features/
│   ├── wavlm/
│   │   └── SUBJECT_ID_wavlm.npy
│   └── acoustic/
│       └── SUBJECT_ID_acoustic_100ms.npy
│
└── text_features/
    ├── llama65B/
    │   └── SUBJECT_ID_llama65Bembedding_s.npy
    └── emotion_sentiment/
        ├── SUBJECT_ID_emotion.csv
        └── SUBJECT_ID_sentiment.csv
```

## Classification and Modelling

The task folders under `models/` contain three experiment types:

- The main task notebook (for example, `models/CDR/cdr.ipynb`) runs the classical unimodal and multimodal experiments using logistic regression/GBDT, SVM, and random forest.
- The `*-age.ipynb` notebook runs the age-only baseline.
- The `*-deep.ipynb` notebook runs the deep-learning experiments.

The available outcome folders are CDR, MoCA, Normcog, LSNS, Neuro, Negative Affect, Psychological Well-being, and Social Satisfaction. `models/dl_fusion.ipynb` contains the separate deep-fusion experiment. `dl_fusion.ipynb` must run only after the required `*-deep.ipynb` notebooks have generated their experiment outputs.

The retained task notebooks are stored in:

```text
models/CDR/
models/LSNS/
models/MoCA/
models/Negative Affect/
models/Neuro/
models/Normcog/
models/Psych_Well/
models/Social satisfaction/
```

### Modelling Environment

```bash
conda create -n mci-mgh python=3.10
conda activate mci-mgh

# Confirm that the environment's Python is active (`Get-Command python` on PowerShell).
which python

pip install numpy cython
pip install git+https://github.com/lindermanlab/ssm.git
conda install -y matplotlib seaborn scikit-learn scipy tqdm
conda install -c conda-forge lightgbm
pip install ipykernel
# GPU installation used by the deep-learning notebooks (CUDA 11.8)
pip install torch --index-url https://download.pytorch.org/whl/cu118

# For a CPU-only machine, use this instead:
# pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m ipykernel install --user --name mci-mgh --display-name "Python (mci-mgh)"

pip install shap
pip install tqdm-joblib

pip install pandas joblib fairlearn jupyterlab
```

Launch Jupyter from the repository root and select the `Python (mci-mgh)` kernel.


### How to run an experiment

1. Create and activate the [modelling environment](#modelling-environment).
2. Place `full_df.csv` at the repository root and place the extracted features in the [standardized feature hierarchy](#feature-output-directory-structure).
3. Open a terminal at the repository root and start Jupyter:

   ```bash
   jupyter lab
   ```

4. Open the required task notebook and review its `USER CONFIGURATION` cell before running it from top to bottom.

Rerunning the same task, model, modality, trial, and fold does overwrite that fold's previous artifacts.

### HMM saving

Where a notebook uses HMM-derived features, the HMM models and their matching metadata are stored under:

```text
models/HMM/TASK/
├── HMM_emotion.pkl
├── HMM_emotion_metadata.pkl
├── HMM_rppg.pkl
├── HMM_rppg_metadata.pkl
├── HMM_text.pkl
├── HMM_text_metadata.pkl
├── HMM_acoustic.pkl
└── HMM_acoustic_metadata.pkl
```

The four HMM training flags are set to `True` in the main task notebooks, so the models and metadata are trained and saved before being used. Set a flag to `False` only when the corresponding model and metadata files already exist and should be loaded. The `models/HMM/` directory is ignored by Git.

### Experiment outputs

`models/experiment_outputs/` contains reproducibility artifacts for every saved cross-validation fold. The path records the task, model family, modality, trial, and fold:

```text
models/experiment_outputs/
└── cdr/
    ├── LR_GBDT/
    │   └── emotion/
    │       └── iteration_000/
    │           └── fold_0/
    │               ├── model.pkl
    │               ├── X_train.npy
    │               ├── y_train.npy
    │               ├── X_val.npy
    │               ├── y_val.npy
    │               ├── X_test.npy
    │               ├── y_test.npy
    │               ├── y_pred.npy
    │               └── y_score.npy
    ├── SVM/
    ├── RandomForest/
    ├── LSTM_MLP/
    └── Transformer_MLP/
```

Classical models are saved as `model.pkl`; deep model weights are saved as `model.pt`. The NumPy files preserve the fold inputs, labels, predictions, and scores. The age baseline is stored under the `demographics_age` modality. This directory can be large because each trial contains multiple folds and modalities, and it is ignored by Git.

Where summary-CSV saving is implemented, the files are written beside the task notebook. For example, for CDR these are `models/CDR/lr_cdr.csv`, `models/CDR/svm_cdr.csv`, and `models/CDR/rf_cdr.csv`.

The modelling notebooks report repeated-cross-validation results as mean ± standard deviation. A 95% confidence interval can be calculated from the reported results.

## SHAP analysis

The relevant main classification notebook must be run before its SHAP analysis. SHAP reads the trained classical-model fold artifacts (`model.pkl`, fold feature arrays, and fold labels) generated by the classification pipeline under:

```text
models/experiment_outputs/TASK/MODEL/MODALITY/iteration_NNN/fold_N/
```

Launch Jupyter from the repository root so that `Path.cwd()` in the `USER CONFIGURATION` cell resolves to the repository root:

```bash
conda activate mci-mgh
jupyter lab
```

Run the SHAP analysis in this order:

1. Run the relevant main task notebook under `models/` to generate its classical-model fold artifacts.
2. Run `post_hoc_analysis/shap/shap.ipynb`. This notebook loads the saved fold models and released feature-name mappings from `post_hoc_analysis/shap/feature_names/`, then computes feature-level SHAP values and plots.
3. Run `post_hoc_analysis/shap/shap_plotting.ipynb` to create the final modality-level SHAP plots from the saved SHAP artifacts. These final figures are saved under `plots/shap/`.

The task, model family, modality combination, and fusion strategy used by the SHAP and plotting cells are hardcoded to the models used for the paper.

SHAP results are written beneath the corresponding task in `models/experiment_outputs/`:

```text
models/experiment_outputs/
└── TASK/
    └── MODEL__MODALITIES__FUSION_shap/
        ├── iteration_NNN/
        │   └── fold_N/
        │       ├── shap_values.npy
        │       ├── Xtest_for_shap.npy
        │       ├── expected_value.npy
        │       ├── feature_names.csv
        │       └── per_fold_mean_abs_shap.csv
        ├── shap_values_all.npy
        ├── global_mean_abs_shap.csv
        ├── global_mean_abs_shap_perfold_mean_std.csv
        ├── global_shap_barh.png
        ├── summary_beeswarm.png
        ├── summary_bar_topk.png
        └── glbl_modality_plots/
```

## Fairness analysis

The relevant main classification notebooks must be run before the fairness analysis. Fairness reads the trained model fold artifacts from:

```text
models/experiment_outputs/TASK/MODEL/MODALITY/iteration_NNN/fold_N/
```

Launch Jupyter from the repository root so that `Path.cwd()` in each `USER CONFIGURATION` cell resolves to the repository root:

```bash
conda activate mci-mgh
jupyter lab
```

Run the fairness analysis in this order:

1. Run the relevant main task notebooks under `models/` to generate the model fold artifacts.
2. Run `post_hoc_analysis/fairness/dp_preprocessing.ipynb`. It uses `full_df.csv` to create the matching demographic (age, gender,...) train, validation, and test CSVs under `models/experiment_outputs/demographics_patients/` for each iteration/fold.
3. Run `post_hoc_analysis/fairness/demographic_parity.ipynb`. It loads the model artifacts and demographic splits, applies the fairness analysis, and saves the per-fold, per-group, per-iteration, and summary results.
4. Run `post_hoc_analysis/fairness/plotting_dp.ipynb` to create the final fairness plots under `plots/fairness/`.

The task, model family, modality combination, and fusion strategy used by the fairness notebooks are hardcoded to the models used for the paper.

Fairness results are written beneath the corresponding task in `models/experiment_outputs/`:

```text
models/experiment_outputs/
└── TASK/
    └── dp/
        └── EXPERIMENT/
            ├── dp__eo_fold_metrics.csv
            ├── dp__eo_group_rates.csv
            ├── dp__eo_iter_group_metrics.csv
            ├── dp__eo_iter_overall_metrics.csv
            ├── dp__eo_summary.csv
            └── sngl_plts/
```

## Third-party software and models

This repository uses or adapts the following third-party projects:

- Face detection: [`biubug6/Pytorch_Retinaface`](https://github.com/biubug6/Pytorch_Retinaface).
- Facial action units and landmarks: [`ZhiwenShao/PyTorch-JAANet`](https://github.com/ZhiwenShao/PyTorch-JAANet).
- Facial embeddings: [`facebookresearch/dinov2`](https://github.com/facebookresearch/dinov2).
- Participant-speaker OCR: [`JaidedAI/EasyOCR`](https://github.com/JaidedAI/EasyOCR).
- rPPG extraction: [`phuselab/pyVHR`](https://github.com/phuselab/pyVHR).
- Acoustic features: [`tyiannak/pyAudioAnalysis`](https://github.com/tyiannak/pyAudioAnalysis), with WavLM provided through [TorchAudio](https://github.com/pytorch/audio).
- LLaMA embedding code: [`galatolofederico/vanilla-llama`](https://github.com/galatolofederico/vanilla-llama), retained under its included license; LLaMA weights remain subject to Meta's terms.
- Transcript emotion and sentiment models: [`j-hartmann/emotion-english-distilroberta-base`](https://huggingface.co/j-hartmann/emotion-english-distilroberta-base) and [`siebert/sentiment-roberta-large-english`](https://huggingface.co/siebert/sentiment-roberta-large-english).
- HMM modelling: [`lindermanlab/ssm`](https://github.com/lindermanlab/ssm).

The repository's MIT license applies only to original project code. Third-party code, pretrained models, and weights remain governed by their respective licenses and usage terms.

## Citation

If you use this repository, please cite the paper:

```bibtex
@article{mu2026feasibility,
  author  = {Mu, Xiaofan and Bibars, Merna and Seyedi, Salman and Zheng, Iris and Jiang, Zifan and Chen, Liu and Omofojoye, Bolaji and Hershenberg, Rachel and Levey, Allan I. and Clifford, Gari D. and Dodge, Hiroko H. and Kwon, Hyeokhyen},
  title   = {Feasibility of detecting cognitive impairment and psychological well-being among older adults using facial, acoustic, linguistic, and cardiovascular patterns derived from remote conversations},
  journal = {Machine Learning: Health},
  year    = {2026},
  volume  = {2},
  number  = {1},
  pages   = {015005},
  doi     = {10.1088/3049-477X/ae250c},
  url     = {https://iopscience.iop.org/article/10.1088/3049-477X/ae250c}
}
```
