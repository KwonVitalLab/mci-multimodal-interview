"""Create the Week 1 Day 1 participant transcript manifest from full_df.csv."""

import argparse
import os

import pandas as pd


parser = argparse.ArgumentParser(description='Create a transcript path manifest')
parser.add_argument('--full_df_path', default='full_df.csv',
                    help='path to full_df.csv')
parser.add_argument('--output_path',
                    default='text_lists/week01_day1_transcript_paths.txt',
                    help='path to the output text file')
args = parser.parse_args()


df = pd.read_csv(args.full_df_path)
required_columns = [
    'subject_id',
    'video_VC_week1_day1',
    'audio_VC_week1_day1',
    'asr_trans_VC_week1_day1',
]
missing_columns = [column for column in required_columns if column not in df.columns]
if missing_columns:
    raise ValueError(
        f'Required columns missing from {args.full_df_path}: {missing_columns}'
    )

output_dir = os.path.dirname(os.path.abspath(args.output_path))
os.makedirs(output_dir, exist_ok=True)

count = 0
with open(args.output_path, 'w', encoding='utf-8', newline='\n') as output_file:
    for index, row in df.iterrows():
        if (not pd.isna(row['video_VC_week1_day1'])) and \
                (not pd.isna(row['audio_VC_week1_day1'])) and \
                (not pd.isna(row['asr_trans_VC_week1_day1'])):
            output_file.write(
                f"{row['subject_id']}\t{row['asr_trans_VC_week1_day1']}\n"
            )
            count += 1

print(f'Saved {count} transcript paths to {args.output_path}')
