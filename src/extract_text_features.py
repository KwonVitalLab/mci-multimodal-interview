"""Extract RoBERTa emotion and sentiment scores from one ASR transcript."""

import argparse
from typing import Dict

import pandas as pd
from transformers import pipeline


parser = argparse.ArgumentParser(description='Text feature extraction')
parser.add_argument('--transcript_path', required=True,
                    help='path to one ASR transcript CSV')
parser.add_argument('--sentiment_output_path', required=True,
                    help='path to the output sentiment CSV')
parser.add_argument('--emotion_output_path', required=True,
                    help='path to the output emotion CSV')
args = parser.parse_args()


emotion_classifier = pipeline(
    'text-classification',
    model='j-hartmann/emotion-english-distilroberta-base',
    device=0,
    top_k=None
)
sentiment_classifier = pipeline(
    'sentiment-analysis',
    model='siebert/sentiment-roberta-large-english',
    device=0,
    top_k=None
)


def get_scores(string: str, classifier) -> Dict:
    score_dict = {}
    scores = classifier(string)[0]
    for score in scores:
        score_dict[score['label']] = score['score']
    return score_dict


TXTcsv = pd.read_csv(args.transcript_path)
txttest, sentiment_list, emotion_list = [], [], []
for tindex, trow in TXTcsv.iterrows():
    if trow.role == 'Participant':
        if isinstance(trow.asr, str):
            sentence = trow.asr
            txttest.append(sentence)
            emotion_list.append(get_scores(sentence, emotion_classifier))
            sentiment_list.append(get_scores(sentence, sentiment_classifier))

sentiment_df = pd.DataFrame(sentiment_list)
sentiment_df['text'] = txttest
emotion_df = pd.DataFrame(emotion_list)
emotion_df['text'] = txttest
sentiment_df.to_csv(args.sentiment_output_path)
emotion_df.to_csv(args.emotion_output_path)
