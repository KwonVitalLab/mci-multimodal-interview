"""Extract one LLaMA-65B embedding from each participant ASR transcript."""

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
from tqdm import tqdm


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='LLaMA-65B text embedding')
    parser.add_argument('--transcript_list_path', required=True,
                        help='tab-separated SUBJECT_ID and transcript path list')
    parser.add_argument('--result_path', required=True,
                        help='directory for the output embeddings')
    parser.add_argument('--llama_code_path', required=True,
                        help='path to the vanilla-llama-embed repository')
    parser.add_argument('--llama_path', required=True,
                        help='path to the converted LLaMA state dictionaries')
    args = parser.parse_args()

    sys.path.append(args.llama_code_path)
    from inference import LLaMAInference

    model_name = '65B'
    start_loading = time.time()
    llama = LLaMAInference(args.llama_path, model_name, max_batch_size=2)
    print(f"Loaded model {model_name} in {time.time() - start_loading:.2f} seconds")
    os.system('nvidia-smi')

    os.makedirs(args.result_path, exist_ok=True)

    transcript_entries = []
    with open(args.transcript_list_path, encoding='utf-8') as transcript_file:
        for line in transcript_file:
            line = line.rstrip('\r\n')
            if not line:
                continue
            subject_id, transcript_path = line.split('\t', 1)
            transcript_entries.append((subject_id, transcript_path))

    for subject_id, transcript_path in tqdm(transcript_entries):
        print(subject_id)
        transcript_df = pd.read_csv(transcript_path)

        semi_text_sections = []
        for index, row in transcript_df.iterrows():
            if row.role == 'Participant':
                if isinstance(row.asr, str):
                    semi_text_sections.append(row.asr)

        start_encoding = time.time()
        semi_text = ''
        for sentence in semi_text_sections:
            semi_text += sentence
        embedding_all, _ = llama.encode(
            [semi_text], max_length=2048, truncate=True
        )
        embedding_all = embedding_all.cpu().numpy()
        output_path = os.path.join(
            args.result_path,
            f'{subject_id}_llama65Bembedding_s.npy'
        )
        np.save(output_path, embedding_all)
        print(f"Inference took {time.time() - start_encoding:.2f} seconds")
