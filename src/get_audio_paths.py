"""Create the Week 1 participant-only audio path list from full_df.csv."""

import argparse
import csv
import os


parser = argparse.ArgumentParser(description='Create an audio path list')
parser.add_argument('--full_df_path', default='full_df.csv',
                    help='path to full_df.csv')
parser.add_argument('--output_path',
                    default='audio_lists/week01_audio_address.txt',
                    help='path to the output text file')
parser.add_argument('--audio_column', default='audio_VC_week1_day1',
                    help='full_df.csv column containing the WAV paths')
args = parser.parse_args()


audio_paths = []
with open(args.full_df_path, newline='', encoding='utf-8-sig') as csv_file:
    reader = csv.DictReader(csv_file)
    if args.audio_column not in (reader.fieldnames or []):
        raise ValueError(
            f'Column {args.audio_column!r} was not found in {args.full_df_path}'
        )

    for row in reader:
        audio_path = (row.get(args.audio_column) or '').strip()
        if audio_path and audio_path.lower() not in {'na', 'nan'}:
            audio_paths.append(audio_path)

output_dir = os.path.dirname(os.path.abspath(args.output_path))
os.makedirs(output_dir, exist_ok=True)

with open(args.output_path, 'w', encoding='utf-8', newline='\n') as output_file:
    for audio_path in audio_paths:
        output_file.write(f'{audio_path}\n')

print(f'Saved {len(audio_paths)} audio paths to {args.output_path}')
