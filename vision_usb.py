#!/usr/bin/env python3
"""Send a square RGB input to the ESP32-S3 and optionally compare to LiteRT."""
import argparse
from collections import Counter
from pathlib import Path
import struct
from statistics import median
import time
import serial

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('port')
    p.add_argument('image', nargs='?', type=Path, help='interleaved unsigned RGB raw file')
    p.add_argument('--side', type=int, choices=(32, 48, 64, 160), default=160,
                   help='input side matching the flashed firmware')
    p.add_argument('--fixtures', type=Path)
    modes = {'scalar': b'S', 'flash': b'F', 'dual': b'D', 'vendor': b'V', 'vendor-dual': b'B',
             'clang-add': b'H', 'polygeist-add': b'L',
             'rustc-add': b'R', 'rust-llvm-add': b'E', 'rust-mlir-add': b'M',
             'rust-o0-llvm-add': b'U', 'rust-o0-mlir-add': b'W', 'rust-o0-promote-add': b'T'}
    p.add_argument('--profile', action='store_true', help='Request per-operator timings')
    p.add_argument('--bench', choices=tuple(modes))
    p.add_argument('--repeat', type=int, default=1)
    p.add_argument('--info', action='store_true', help='Read CPU/cache/PSRAM info and cold streaming read timings')
    args = p.parse_args()
    if args.repeat < 1:
        p.error('--repeat must be positive')
    profile = args.profile or args.bench
    magic = b'MCU' + (modes[args.bench] if args.bench else b'P' if profile else b'4')
    profile_end = 1008 + (81 * 5 if profile else 0)
    expected_size = profile_end + (24 if args.bench else 0)
    size = args.side * args.side * 3
    fixtures = args.fixtures
    if fixtures is None:
        fixtures = Path(__file__).parent / 'crates' / 'mcunet-inference' / 'model'
        if args.side != 160:
            fixtures /= str(args.side)
    samples = []
    end_to_end = []
    parity = True
    if args.info:
        with serial.Serial(args.port, 115200, timeout=.25, write_timeout=4, exclusive=True) as conn:
            time.sleep(1)
            conn.read(4096)
            conn.write(b'MCUI')
            conn.flush()
            reply = bytearray()
            deadline = time.monotonic() + 4
            while time.monotonic() < deadline:
                reply.extend(conn.read(conn.in_waiting or 1))
                pos = reply.find(b'MCUI')
                if pos >= 0 and len(reply) >= pos+28:
                    break
            else:
                raise RuntimeError(f'no complete hardware info reply: {reply!r}')
        mhz, psram, cache, line, psram_us, flash_us = struct.unpack_from('<6I', reply, pos+4)
        print(f'CPU ~{mhz} MHz; PSRAM {psram} bytes; D-cache {cache} bytes / {line}-byte line')
        print(f'packed-weight streaming reads into internal RAM: PSRAM {psram_us/1000:.2f} ms, flash {flash_us/1000:.2f} ms')
        return
    if args.image:
        raw = args.image.read_bytes()
        if len(raw) != size:
            p.error(f'raw RGB input must be {size} bytes for {args.side}×{args.side}')
        tests = [(raw, None)]
    else:
        raw = (fixtures / 'test-input.bin').read_bytes()
        expected = (fixtures / 'test-output.bin').read_bytes()
        n, remainder = divmod(len(raw), size)
        assert n and not remainder and len(expected) == n * 1000
        flip_sign = bytes(i ^ 128 for i in range(256))
        tests = [(raw[i*size:(i+1)*size].translate(flip_sign), expected[i*1000:(i+1)*1000]) for i in range(n)]
    with serial.Serial(args.port, 115200, timeout=.5, write_timeout=20, exclusive=True) as conn:
        time.sleep(1)
        conn.read(4096)
        for i, (image, expected) in enumerate(tests * args.repeat):
            for _ in range(2 if i == 0 else 1):
                send_time = time.monotonic()
                conn.write(magic + image)
                conn.flush()
                response = bytearray()
                deadline = time.monotonic() + 30
                while time.monotonic() < deadline:
                    response.extend(conn.read(conn.in_waiting or 1))
                    off = response.find(magic)
                    if off >= 0 and len(response) >= off + expected_size:
                        break
                else:
                    continue
                break
            else:
                raise TimeoutError('no complete MCU4 response')
            end_to_end.append(1000 * (time.monotonic() - send_time))
            elapsed, scores = struct.unpack_from('<I1000s', response, off+4)
            delta = []
            if expected is not None:
                delta = [abs(a - b) for a, b in zip(struct.unpack('<1000b', scores), struct.unpack('<1000b', expected)) if a != b]
                parity = parity and not delta
            samples.append(elapsed / 1000)
            logits = struct.unpack('<1000b', scores)
            top = sorted(range(1000), key=lambda k: logits[k], reverse=True)[:5]
            print(f'image {i}: {elapsed / 1000:.1f} ms; top 5 indices/logits ' +
                  ', '.join(f'{k}/{logits[k]}' for k in top) +
                  (f'; {len(delta)} differing logits, max delta {max(delta)}' if delta else
                   '; exact LiteRT match' if expected is not None else ''), flush=True)
            if profile:
                names = ('pad', 'pointwise', 'depthwise', 'spatial', 'add', 'average')
                times = list(struct.iter_unpack('<BI', response[off+1008:off+profile_end]))
                groups = Counter()
                for kind, us in times:
                    groups[names[kind]] += us
                print('  breakdown: ' + ', '.join(f'{name}={us/1000:.1f} ms' for name, us in groups.most_common()))
                print('  slowest operators: ' + ', '.join(f'#{i} {names[k]}={us/1000:.1f} ms'
                      for i, (k, us) in sorted(enumerate(times), key=lambda x: -x[1][1])[:5]))
            if args.bench:
                c0, c1, pw, dw, split, rgb = struct.unpack_from('<6I', response, off+profile_end)
                backend = modes[args.bench]
                if backend in (b'V', b'B', b'H', b'L', b'R', b'E', b'M', b'U', b'W', b'T') and not (pw and dw):
                    raise RuntimeError('vendor kernels did not run; flash a vendor-enabled image')
                if backend in (b'D', b'B', b'H', b'L', b'R', b'E', b'M', b'U', b'W', b'T') and not (split and c1):
                    raise RuntimeError('second core did not execute a convolution')
                if backend not in (b'S', b'F'):
                    print(f'  conv core0={c0/1000:.1f} ms core1={c1/1000:.1f} ms; split={split}; '
                          f'vendor pointwise jobs={pw}, depthwise jobs={dw}, RGB stem jobs={rgb}', flush=True)
    print(f'{args.bench or ("Rust SIMD profile" if args.profile else "default firmware")}: n={len(samples)}, median={median(samples):.2f} ms, '
          f'min={min(samples):.2f} ms, max={max(samples):.2f} ms; '
          f'USB round-trip median={median(end_to_end):.2f} ms')
    if not parity:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
