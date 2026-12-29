#!/usr/bin/env python3
import argparse
from pathlib import Path
from statistics import median
from struct import iter_unpack
from time import monotonic, sleep
import serial

parser = argparse.ArgumentParser(description='Verify real ESP32 inference over native USB.')
parser.add_argument('port')
parser.add_argument('--chip', choices=('c3-rtic', 's3-hal'), required=True)
local = Path(__file__).parent
workspace_model = local / 'crates' / 'crnn-inference' / 'model'
parser.add_argument('--model', type=Path, default=workspace_model if workspace_model.is_dir() else local / 'model')
parser.add_argument('--flash', action='store_true', help='Force flash-backed weights on the S3')
parser.add_argument('--pcm', action='store_true', help='Send PCM and run the FFT on the board')
args = parser.parse_args()
if args.pcm and args.flash:
    parser.error('--pcm and --flash select different packet types')
magic, file, size = (b'CRNP', 'pcm.bin', 4096) if args.pcm else (b'CRNF' if args.flash else b'CRNN', 'features.bin', 128)
features = (args.model / file).read_bytes()
assert len(features) == 12 * size
ref = list(iter_unpack('<iii', (args.model / 'logits.bin').read_bytes()))
latencies = []
with serial.Serial(args.port, 115200, timeout=.25, write_timeout=2, exclusive=True) as conn:
    sleep(.6)
    conn.read(4096)
    for i, want in enumerate(ref):
        response = None
        for _ in range(2 if i == 0 else 1):
            conn.write(magic + features[i*size:(i+1)*size])
            conn.flush()
            buf = bytearray()
            deadline = monotonic() + 4
            while monotonic() < deadline:
                buf += conn.read(conn.in_waiting or 1)
                while b'\n' in buf:
                    line, _, rest = buf.partition(b'\n')
                    buf = bytearray(rest)
                    if line.startswith(b'CRNN '):
                        response = line
                        break
                if response:
                    break
            if response:
                break
        if response is None:
            raise TimeoutError(f'No inference reply from {args.port}, fixture {i}')
        line = response
        _, chip, params, label, a, b, c, us = line.decode().split()
        got = tuple(map(int, (a, b, c)))
        assert chip == args.chip and int(params) == 1000747 and int(label) == i // 4, line
        assert max(abs(x - y) for x, y in zip(got, want)) <= 1, (i, got, want)
        latencies.append(int(us) / 1000)
        print(f'{chip} fixture={i:02} label={label} logits={got} {latencies[-1]:.3f} ms', flush=True)
print(f'{chip}: {len(latencies)}/{len(ref)} matched, median={median(latencies):.3f} ms, max={max(latencies):.3f} ms')
