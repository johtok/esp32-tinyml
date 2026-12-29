#!/usr/bin/env python3
"""Run original DASS-Medium weights on a host CPU (not ESP32 firmware)."""
import argparse
from pathlib import Path
from time import perf_counter
import wave
import numpy as np
import torch
from safetensors.torch import load_file
from dass.checkpoint.configuration_dass import DASSConfig
from dass.checkpoint.feature_extraction_dass import DASSFeatureExtractor
from dass.checkpoint.modeling_dass import DASSForAudioClassification


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('wav', nargs='?', type=Path, help='16 kHz, mono, signed 16-bit WAV. Default: generated noise test.')
    p.add_argument('--threads', type=int, default=6)
    args = p.parse_args()
    root = Path(__file__).parent / 'dass' / 'checkpoint'
    torch.set_num_threads(args.threads)
    cfg = DASSConfig.from_pretrained(root, local_files_only=True)
    # Direct strict loading avoids the current Transformers meta-initialization
    # incompatibility with upstream DASS's custom Parameter attributes.
    model = DASSForAudioClassification(cfg).eval()
    model.load_state_dict(load_file(root / 'model.safetensors'), strict=True)
    extractor = DASSFeatureExtractor.from_pretrained(root, local_files_only=True)
    if args.wav:
        with wave.open(str(args.wav), 'rb') as wav:
            if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (16000, 1, 2):
                p.error('expected 16 kHz mono 16-bit WAV')
            x = np.frombuffer(wav.readframes(164080), '<i2').astype(np.float32) / 32768
        if len(x) < 400:
            p.error('WAV must contain at least 400 samples')
    else:
        x = np.random.default_rng(42).normal(0, .1, 160000).astype(np.float32)
    print(f'DASS-Medium parameters={sum(t.numel() for t in model.parameters()):,}', flush=True)
    start = perf_counter()
    batch = extractor(x, sampling_rate=16000, return_tensors='pt')
    with torch.inference_mode():
        scores = model(input_values=batch['input_values']).logits.sigmoid()[0]
    assert scores.numel() == 527 and torch.isfinite(scores).all()
    print(f'{scores.numel()} scores in {perf_counter() - start:.2f} s (CPU)', flush=True)
    for score, idx in zip(*scores.topk(5)):
        print(f'{float(score):.4f}  {cfg.id2label[int(idx)]}')


if __name__ == '__main__':
    main()
