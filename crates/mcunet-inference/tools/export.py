#!/usr/bin/env python3
"""Compile the official mcunet-in4 TFLite graph and export LiteRT reference fixtures."""
import argparse
import math
from pathlib import Path
import struct
import numpy as np
import tflite as tf
from ai_edge_litert.interpreter import Interpreter, OpResolverType


def quant_multiplier(scale):
    q, exp = math.frexp(scale)
    q = int(q * (1 << 31) + .5)
    if q == (1 << 31):
        q //= 2
        exp += 1
    if exp < -31:
        return 0, 0
    assert exp <= 30
    return q, exp


def options(op, cls):
    x = cls(); o = op.BuiltinOptions(); x.Init(o.Bytes, o.Pos)
    return x


def interpreted_graph(path, side):
    source = bytearray(path.read_bytes())
    m = tf.Model.GetRootAsModel(source)
    g = m.Subgraphs(0)
    if side != 160:
        pools = [g.Operators(i) for i in range(g.OperatorsLength())
                 if m.OperatorCodes(g.Operators(i).OpcodeIndex()).BuiltinCode() == tf.BuiltinOperator.AVERAGE_POOL_2D]
        assert len(pools) == 1
        opts = options(pools[0], tf.Pool2DOptions)
        assert opts.FilterWidth() == opts.FilterHeight() == 5
        # This specific TFLite has a fixed 5x5 global average. Update only its
        # two existing int32 fields before asking LiteRT to propagate shapes.
        for field in (10, 12):  # Pool2DOptions.FilterWidth / FilterHeight vtable slots
            offset = opts._tab.Offset(field)
            assert offset and struct.unpack_from('<i', source, opts._tab.Pos + offset) == (5,)
            struct.pack_into('<i', source, opts._tab.Pos + offset, (side + 31) // 32)
    model = Interpreter(model_content=bytes(source), experimental_op_resolver_type=OpResolverType.BUILTIN_REF)
    if side != 160:
        model.resize_tensor_input(g.Inputs(0), (1, side, side, 3))
    model.allocate_tensors()
    return m, g, model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('--stress-dir', type=Path, help='Also export ten deterministic stress fixtures here')
    parser.add_argument('--side', type=int, choices=(32, 48, 64, 160), default=160,
                        help='Input side; smaller profiles retain weights and quantization, but change global pooling geometry')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    m, g, model = interpreted_graph(args.model, args.side)
    names = {v: k for k, v in vars(tf.BuiltinOperator).items() if isinstance(v, int)}
    ts = [g.Tensors(i) for i in range(g.TensorsLength())]
    details = {row['index']: row['shape'] for row in model.get_tensor_details()}
    shape = [tuple(map(int, details[i])) for i in range(len(ts))]
    remap, ops, last = {}, [], {}
    def data(i, dtype):
        return np.frombuffer(m.Buffers(ts[i].Buffer()).DataAsNumpy(), dtype)
    for i in range(g.OperatorsLength()):
        op = g.Operators(i)
        n = names[m.OperatorCodes(op.OpcodeIndex()).BuiltinCode()]
        inputs = [remap.get(int(j), int(j)) for j in op.InputsAsNumpy()]
        out = int(op.Outputs(0))
        if n == 'RESHAPE' or (n == 'PAD' and not data(inputs[1], '<i4').any()):
            remap[out] = inputs[0]
            continue
        for j in inputs:
            last[j] = len(ops)
        ops.append((op, n, inputs, out))
    input_id = g.Inputs(0)
    output_id = remap.get(g.Outputs(0), g.Outputs(0))
    last[output_id] = len(ops)

    cursor, allocated = 0, {}
    def reserve(i, step):
        nonlocal cursor
        size = (math.prod(shape[i]) + 15) // 16 * 16
        candidates = sorted((offset, n) for j, (offset, n) in allocated.items() if last[j] >= step)
        start = 0
        for off, n in candidates:
            if start + size <= off:
                break
            start = off + n
        cursor = max(cursor, start + size)
        allocated[i] = start, size
    reserve(input_id, 0)
    for step, (_, _, _, out) in enumerate(ops):
        reserve(out, step)

    weights = bytearray()
    def block(b):
        weights.extend(b'\0' * (-len(weights) % 16))
        off = len(weights)
        weights.extend(b)
        return off
    def tensor(i):
        _, h, w, c = shape[i]
        return f'T({allocated[i][0]}, {h}, {w}, {c})'
    def scale(i): return float(ts[i].Quantization().Scale(0))
    def zero(i): return int(ts[i].Quantization().ZeroPoint(0))
    lines = []
    params = 0
    macs = 0
    for op, name, ins, out in ops:
        a = ins[0]
        inp, dst = tensor(a), tensor(out)
        if name == 'PAD':
            pad = data(ins[1], '<i4').reshape(4, 2)
            assert not pad[0].any() and not pad[3].any() and zero(a) == zero(out)
            line = f'Op::Pad({inp}, {dst}, {pad[1, 0]}, {pad[2, 0]}, {zero(a)})'
        elif name in ('CONV_2D', 'DEPTHWISE_CONV_2D'):
            dw = name.startswith('DEPTH')
            x = options(op, tf.DepthwiseConv2DOptions if dw else tf.Conv2DOptions)
            assert x.Padding() == tf.Padding.VALID and x.DilationHFactor() == x.DilationWFactor() == 1
            assert not dw or x.DepthMultiplier() == 1
            f, b = ins[1:]
            f_w, f_h = shape[f][2], shape[f][1]
            w = data(f, 'i1')
            bias = data(b, '<i4').astype(np.int64)
            assert not ts[f].Quantization().ZeroPointAsNumpy().any()
            row_sum = w.reshape(-1, shape[out][-1]).sum(0) if dw else w.reshape(shape[out][-1], -1).sum(1)
            params += w.size + bias.size  # exclude layout padding from the learned count
            macs += shape[out][1] * shape[out][2] * w.size
            if not dw:
                rows = w.reshape(shape[out][-1], -1)
                w = np.pad(rows, ((0, 0), (0, -rows.shape[1] % 16)))
            w_off = block(w.tobytes())
            corrected = bias - zero(a) * row_sum
            q = b''.join(struct.pack('<iii', v, *quant_multiplier(scale(a) * float(s) / scale(out)))
                         for v, s in zip(corrected, ts[f].Quantization().ScaleAsNumpy(), strict=True))
            q_off = block(q)
            act = x.FusedActivationFunction()
            assert act in (tf.ActivationFunctionType.NONE, tf.ActivationFunctionType.RELU6)
            lo = max(-128, zero(out)) if act else -128
            hi = min(127, int(6 / scale(out) + .5) + zero(out)) if act else 127
            line = f'Op::Conv({inp}, {dst}, Conv {{ depthwise: {str(dw).lower()}, kh: {f_h}, kw: {f_w}, sy: {x.StrideH()}, sx: {x.StrideW()}, w: {w_off}, q: {q_off}, zero: {zero(out)}, lo: {lo}, hi: {hi} }})'
        elif name == 'ADD':
            b = ins[1]
            assert shape[a] == shape[b] == shape[out]
            assert options(op, tf.AddOptions).FusedActivationFunction() == 0
            s = 2 * max(scale(a), scale(b))
            ma, sa = quant_multiplier(scale(a) / s)
            mb, sb = quant_multiplier(scale(b) / s)
            mo, so = quant_multiplier(s / (1 << 20) / scale(out))
            line = f'Op::Add({inp}, {tensor(b)}, {dst}, Add {{ a: ({ma}, {sa}, {zero(a)}), b: ({mb}, {sb}, {zero(b)}), out: ({mo}, {so}, {zero(out)}) }})'
        elif name == 'AVERAGE_POOL_2D':
            x = options(op, tf.Pool2DOptions)
            assert scale(a) == scale(out) and zero(a) == zero(out)
            assert x.FilterHeight() == shape[a][1] and x.FilterWidth() == shape[a][2] and shape[out][1:3] == (1, 1)
            line = f'Op::Average({inp}, {dst})'
        else:
            raise ValueError(name)
        lines.append(line)
    graph_file = 'graph.rs' if args.side == 160 else f'graph{args.side}.rs'
    (root / 'src' / graph_file).write_text('// Generated by tools/export.py.\nuse super::{Add, Conv, Op, T};\n' +
        f'pub const ARENA_BYTES: usize = {cursor};\npub const WEIGHT_BYTES: usize = {len(weights)};\n' +
        f'pub const PARAMETERS: usize = {params};\npub const INPUT_T: T = {tensor(input_id)};\npub const OUTPUT_T: T = {tensor(output_id)};\n' +
        f'pub const OUTPUT_SCALE: f32 = {scale(output_id)};\npub const OUTPUT_ZERO_POINT: i32 = {zero(output_id)};\n' +
        f'#[rustfmt::skip]\npub const OPS: [Op; {len(lines)}] = [\n    ' + ',\n    '.join(lines) + ',\n];\n')
    weights_file = root / 'model/weights.bin'
    if args.side == 160:
        weights_file.write_bytes(weights)
    else:
        assert weights_file.read_bytes() == weights, 'weights must match the original graph byte-for-byte'
    side = args.side
    image = np.random.default_rng(42).integers(-128, 128, size=(1, side, side, 3), dtype=np.int8)
    def fixtures(images, directory):
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / 'test-input.bin').open('wb') as inputs, (directory / 'test-output.bin').open('wb') as outputs:
            for img in images:
                model.set_tensor(model.get_input_details()[0]['index'], img)
                model.invoke()
                inputs.write(img.tobytes())
                outputs.write(model.get_tensor(model.get_output_details()[0]['index']).tobytes())

    ramp = np.repeat(np.linspace(-100, 100, side, dtype=np.int8)[None, None, :, None], side, 1).repeat(3, -1)
    directory = root / 'model' if side == 160 else root / 'model' / str(side)
    fixtures([image, ramp], directory)
    if args.stress_dir:
        shape = image.shape
        stress = list(np.random.default_rng(411).integers(-128, 128, (6, *shape), dtype=np.int8))
        stress.extend(np.full(shape, c, dtype=np.int8) for c in (-128, 126, 0))
        checker = (np.indices((side, side)).sum(0) % 2 * 255 - 128).astype(np.int8)
        stress.append(np.broadcast_to(checker[None, :, :, None], shape).copy())
        fixtures(stress, args.stress_dir)
    print(f'{side}x{side}: {params:,} learned coefficients, {macs:,} MACs, {cursor:,} bytes arena, {len(weights):,} bytes packed model')


if __name__ == '__main__':
    main()
