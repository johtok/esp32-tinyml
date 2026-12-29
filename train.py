#!/usr/bin/env python3
"""Train a synthetic chirp/noise CRNN and export flash-ready weights + golden fixtures."""
from pathlib import Path
import struct
import numpy as np
import torch
from torch import nn

N, F, C, H = 8, 16, 32, 936
S = 127
ROOT = Path(__file__).resolve().parent / 'crates' / 'crnn-inference'


def features(pcm):
    frames = np.asarray(pcm, np.float32).reshape(-1, N, 256) / 32768
    spec = np.abs(np.fft.rfft(frames * np.hanning(256), axis=-1))[..., 1:129]
    bands = spec.reshape(-1, N, F, 8).max(axis=-1)
    bands = np.log1p(2 * bands)
    return np.rint(S * bands / np.maximum(bands.max(axis=(1, 2), keepdims=True), 1)).astype(np.int8)


def dataset(count, seed):
    rng = np.random.default_rng(seed)
    labels = rng.permutation(np.arange(count) % 3)
    t = np.arange(N * 256) / 16000
    shape = (count, len(t))
    amp = rng.uniform(.25, .75, (count, 1))
    start = rng.uniform(350, 1050, (count, 1))
    stop = rng.uniform(3700, 6200, (count, 1))
    lo = np.where(labels[:, None] == 1, stop, start)
    hi = np.where(labels[:, None] == 1, start, stop)
    phase = 2*np.pi*(lo*t + (hi-lo)/(2*t[-1])*t*t) + rng.uniform(0, 2*np.pi, (count, 1))
    waves = amp*np.sin(phase) + rng.normal(0, .04, shape)
    waves[labels == 2] = rng.normal(0, .24, (sum(labels == 2), len(t)))
    pcm = np.rint(np.clip(waves, -1, 32767/32768)*32768).astype('<i2')
    return features(pcm), labels, pcm


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(1, C, 4, stride=4)
        self.rnn = nn.RNN(C*4, H, batch_first=True, nonlinearity='relu')
        self.head = nn.Linear(H, 3)

    def forward(self, x):
        y = self.conv(x.reshape(-1, 1, F)).clamp(0, 1).reshape(-1, N, C*4)
        h = x.new_zeros((x.shape[0], H))
        for row in y.unbind(1):
            h = (nn.functional.linear(row, self.rnn.weight_ih_l0, self.rnn.bias_ih_l0) +
                 nn.functional.linear(h, self.rnn.weight_hh_l0, self.rnn.bias_hh_l0)).clamp(0, 1)
        return self.head(h)


def export(model):
    def quant(w):
        w = w.detach().numpy().reshape(w.shape[0], -1)
        scale = np.float32(np.max(np.abs(w)) / S)
        return np.rint(w / scale).clip(-S, S).astype(np.int8), scale

    cv, sc = quant(model.conv.weight)
    ri, si = quant(model.rnn.weight_ih_l0)
    rh, sh = quant(model.rnn.weight_hh_l0)
    hd, so = quant(model.head.weight)
    bc = model.conv.bias.detach().numpy()
    br = (model.rnn.bias_hh_l0 + model.rnn.bias_ih_l0).detach().numpy()
    bo = model.head.bias.detach().numpy()
    out = ROOT / 'model'
    out.mkdir(exist_ok=True)
    # Pad recurrent and head rows for the S3's aligned 16-lane vector loads.
    pad = (-H) % 16
    packed = (cv, ri, np.pad(rh, ((0, 0), (0, pad))), np.pad(hd, ((0, 0), (0, pad))))
    (out / 'weights.bin').write_bytes(b''.join(a.tobytes() for a in packed))
    (out / 'scales.bin').write_bytes(struct.pack('<4f', sc, si, sh, so) +
        np.concatenate((bc*S, br*S, bo*1000)).astype('<f4').tobytes())

    cv, ri, rh, hd = [a.astype(np.int32) for a in (cv, ri, rh, hd)]
    def infer(x):
        h = np.zeros((len(x), H), np.int32)
        for frame in x.transpose(1, 0, 2):
            c = ((frame.reshape(-1, 4, 4) @ cv.T).astype(np.float32)*sc + bc*S)
            c = np.floor(c.clip(0, S)+.5).astype(np.int32).transpose(0, 2, 1).reshape(-1, C*4)
            h = (c @ ri.T).astype(np.float32)*si + (h @ rh.T).astype(np.float32)*sh + br*S
            h = np.floor(h.clip(0, S)+.5).astype(np.int32)
        logits = ((h @ hd.T).astype(np.float32)*so + bo*S) * np.float32(1000/S)
        return np.trunc(logits).astype('<i4')
    return infer


def main():
    torch.manual_seed(8692)
    torch.set_num_threads(8)
    model = Model()
    train, labels, _ = dataset(1536, 432)
    test, test_labels, pcm = dataset(192, 861)
    test_x = torch.from_numpy(test).float()/S
    x, y = torch.from_numpy(train).float()/S, torch.from_numpy(labels)
    opt = torch.optim.AdamW(model.parameters(), lr=.0012)
    for epoch in range(10):
        for idx in torch.randperm(len(x)).split(64):
            loss = nn.functional.cross_entropy(model(x[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1)
            opt.step()
        with torch.no_grad():
            accuracy = np.mean(model(test_x).argmax(1).numpy() == test_labels)
        print(f'epoch={epoch+1} float_accuracy={accuracy:.3f}', flush=True)
        if accuracy > .98 and epoch >= 3:
            break
    infer = export(model)
    logits = infer(test)
    accuracy = np.mean(logits.argmax(1) == test_labels)
    print(f'params={sum(p.numel() for p in model.parameters())} int8_accuracy={accuracy:.3f}', flush=True)
    assert accuracy > .95
    ids = np.concatenate([np.flatnonzero(test_labels == l)[:4] for l in range(3)])
    out = ROOT / 'model'
    np.savez(out / 'fixtures.npz', pcm=pcm[ids], features=test[ids], labels=test_labels[ids], logits=logits[ids])
    (out / 'pcm.bin').write_bytes(pcm[ids].tobytes())
    (out / 'features.bin').write_bytes(test[ids].tobytes())
    (out / 'logits.bin').write_bytes(logits[ids].tobytes())


if __name__ == '__main__':
    main()
