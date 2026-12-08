"""
Extract WavLM and handcrafted acoustic features from one participant-only WAV.

Example:
python extract_audio_features.py \
    --audio_path "/path/to/SUBJECT_ID_VC_Wk01_Day1.wav" \
    --wavlm_output_path "/path/to/audio_features/wavlm/SUBJECT_ID_wavlm.npy" \
    --acoustic_output_path "/path/to/audio_features/acoustic/SUBJECT_ID_acoustic_100ms.npy"
"""

import argparse
import numpy as np
import torch
import torchaudio


parser = argparse.ArgumentParser(description='Audio feature extraction')
parser.add_argument('-path', '--audio_path', type=str, required=True,
                    help='path to one participant-only WAV file')
parser.add_argument('--wavlm_output_path', type=str,
                    help='path to the output WavLM NumPy file')
parser.add_argument('--acoustic_output_path', type=str,
                    help='path to the output acoustic NumPy file')
parser.add_argument('--mode', choices=['both', 'wavlm', 'acoustic'], default='both',
                    help='feature group to extract')
args = parser.parse_args()
parser.print_usage()


def extract_wavlm(model, waveform, device):
    # Encode each 20 ms segment in chunks of 5000 segments
    features_cpu = []
    num_iter = int(waveform.shape[1] / 320 / 5000) + 1

    with torch.inference_mode():
        for i in range(num_iter):
            short_wav = waveform[:,
                                 i * 320 * 5000:
                                 np.min([(i + 1) * 320 * 5000 + 320,
                                         waveform.shape[1]])].to(device)
            if short_wav.shape[1] <= 640:
                continue

            features, _ = model.extract_features(short_wav, num_layers=None)
            features_cpu.append(features[-1].detach().cpu().numpy())
            del short_wav
            del features

    if not features_cpu:
        raise ValueError('Audio is too short to extract WavLM features.')

    # Keep the leading channel/batch dimension:
    # (channels, time, 1024).
    return np.concatenate(features_cpu, axis=1)


def extract_acoustic(waveform, sample_rate):
    from pyAudioAnalysis import ShortTermFeatures

    waveform_mono = torch.mean(waveform, dim=0, keepdim=True)
    wav_pyaudio = waveform_mono.cpu().numpy().transpose().squeeze()
    st_features, f_names = ShortTermFeatures.feature_extraction(
        wav_pyaudio,
        sample_rate,
        0.1 * sample_rate,
        0.05 * sample_rate,
        deltas=False
    )
    return st_features.transpose()


# Load the participant-only audio file.
waveform, sample_rate = torchaudio.load(args.audio_path)

if args.mode in ['both', 'wavlm']:
    if not args.wavlm_output_path:
        parser.error('--wavlm_output_path is required for WavLM extraction')

    bundle = torchaudio.pipelines.WAVLM_LARGE
    model = bundle.get_model()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model.eval()

    wavlm_waveform = waveform
    if sample_rate != bundle.sample_rate:
        wavlm_waveform = torchaudio.functional.resample(
            wavlm_waveform, sample_rate, bundle.sample_rate
        )

    wavlm_features = extract_wavlm(model, wavlm_waveform, device)
    np.save(args.wavlm_output_path, wavlm_features)
    print('WavLM features saved to', args.wavlm_output_path)

if args.mode in ['both', 'acoustic']:
    if not args.acoustic_output_path:
        parser.error('--acoustic_output_path is required for acoustic extraction')

    acoustic_features = extract_acoustic(waveform, sample_rate)
    np.save(args.acoustic_output_path, acoustic_features)
    print('Acoustic features saved to', args.acoustic_output_path)
