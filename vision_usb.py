#!/usr/bin/env python3
"""Send 160×160 RGB to the ESP32-S3. Optionally compare to the bundled LiteRT fixtures."""
import argparse
from pathlib import Path
import struct
import time
import serial

SIZE = 160 * 160 * 3


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('port')
    p.add_argument('image', nargs='?', type=Path, help='160×160 interleaved unsigned RGB raw file')
    p.add_argument('--fixtures', type=Path,
                   default=Path(__file__).parent / 'crates' / 'mcunet-inference' / 'model')
    args = p.parse_args()
    if args.image:
        raw = args.image.read_bytes()
        if len(raw) != SIZE:
            p.error(f'raw RGB input must be {SIZE} bytes')
        tests = [(raw, None)]
    else:
        raw = (args.fixtures / 'test-input.bin').read_bytes()
        expected = (args.fixtures / 'test-output.bin').read_bytes()
        assert len(raw) == 2 * SIZE and len(expected) == 2 * 1000
        flip_sign = bytes(i ^ 128 for i in range(256))
        tests = [(raw[i*SIZE:(i+1)*SIZE].translate(flip_sign), expected[i*1000:(i+1)*1000]) for i in range(2)]
    with serial.Serial(args.port, 115200, timeout=.5, write_timeout=20, exclusive=True) as conn:
        time.sleep(1)
        conn.read(4096)
        for i, (image, expected) in enumerate(tests):
            for _ in range(2 if i == 0 else 1):
                conn.write(b'MCU4' + image)
                conn.flush()
                response = bytearray()
                deadline = time.monotonic() + 30
                while time.monotonic() < deadline:
                    response.extend(conn.read(conn.in_waiting or 1))
                    off = response.find(b'MCU4')
                    if off >= 0 and len(response) >= off + 1008:
                        break
                else:
                    continue
                break
            else:
                raise TimeoutError('no complete MCU4 response')
            elapsed, scores = struct.unpack_from('<I1000s', response, off+4)
            if expected is not None:
                assert scores == expected, f'fixture {i}: logit mismatch'
            logits = struct.unpack('<1000b', scores)
            top = sorted(range(1000), key=lambda k: logits[k], reverse=True)[:5]
            print(f'image {i}: {elapsed / 1000:.1f} ms; top 5 indices/logits ' +
                  ', '.join(f'{k}/{logits[k]}' for k in top) +
                  ('; exact LiteRT match' if expected is not None else ''), flush=True)


if __name__ == '__main__':
    main()
