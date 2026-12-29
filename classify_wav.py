#!/usr/bin/env python3
"""Send 16-kHz mono 16-bit WAV to the CRNN firmware over USB serial."""
import argparse
from pathlib import Path
import time
import wave
import serial

LABELS = ('rising chirp', 'falling chirp', 'noise')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('port')
    p.add_argument('wav', type=Path)
    args = p.parse_args()
    with wave.open(str(args.wav), 'rb') as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (16000, 1, 2):
            p.error('expected 16 kHz mono 16-bit WAV')
        with serial.Serial(args.port, 115200, timeout=4, write_timeout=4, exclusive=True) as conn:
            time.sleep(.6)
            with_timeout = conn.timeout
            conn.timeout = .25
            conn.read(4096)
            conn.timeout = with_timeout
            for i in range(wav.getnframes() // 2048):
                raw = wav.readframes(2048)
                conn.write(b'CRNP' + raw)
                conn.flush()
                reply = conn.readline().decode().split()
                if len(reply) != 8 or reply[0] != 'CRNN':
                    raise RuntimeError(f'No valid board response for window {i}: {reply!r}')
                _, chip, _, label, *logits, us = reply
                print(f'{.128*i:.3f}s {chip}: {LABELS[int(label)]} logits={logits} {int(us)/1000:.1f} ms')
            if wav.getnframes() < 2048:
                p.error('WAV must contain at least one full 128 ms window')


if __name__ == '__main__':
    main()
