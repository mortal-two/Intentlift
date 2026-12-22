"""Binary64 constants and logarithm built from formal scalar operations."""
import struct


def literal(value):
    bits = struct.unpack('q', struct.pack('d', value))[0]
    return f'I.bitcast(I.cast({bits}, I.i64), I.f64)'


def logarithm(value, lines, indent, prefix):
    # Positive finite arguments are normalized exactly by powers of two.
    # At completion 1 <= m < 2, so |(m-1)/(m+1)| <= 1/3.
    # 32 terms of 2*atanh(z) leave absolute truncation error < 4e-33.
    def put(text): lines.append(indent + text)
    m, e, z, p, s = [prefix + t for t in ('m', 'e', 'z', 'p', 's')]
    put(f'{m} = {value}')
    original = prefix + 'x'
    put(f'{original} = {m}')
    put(f'{e} = {literal(0.0)}')
    # Raise subnormals first; each multiplication is exact and bounded.
    for power in (512, 512, 256, 128, 64, 32, 16, 8, 4, 2, 1):
        flag = prefix + 'low' + str(len(lines))
        put(f'{flag} = {m} < {literal(1.0)}')
        put(f'{m} = ({m} * {literal(2.0**power)} if {flag} else {m})')
        put(f'{e} = ({e} - {literal(float(power))} if {flag} else {e})')
    for power in (512, 256, 128, 64, 32, 16, 8, 4, 2, 1):
        flag = prefix + 'high' + str(len(lines))
        put(f'{flag} = {m} >= {literal(2.0**power)}')
        put(f'{m} = ({m} * {literal(2.0**(-power))} if {flag} else {m})')
        put(f'{e} = ({e} + {literal(float(power))} if {flag} else {e})')
    put(f'{z} = ({m} - {literal(1.0)}) / ({m} + {literal(1.0)})')
    put(f'{p} = {z}')
    put(f'{s} = {z}')
    for k in range(1, 32):
        put(f'{p} = {p} * ({z} * {z})')
        put(f'{s} = {s} + {p} / {literal(float(2*k+1))}')
    result = prefix + 'result'
    finite = f'({literal(2.0)} * {s} + {e} * {literal(0.6931471805599453)})'
    # IEEE log exceptional values. A NaN input propagates through arithmetic.
    put(f'{result} = ({finite} if {original} < {literal(float("inf"))} else {original})')
    put(f'{result} = ({result} if {original} > {literal(0.0)} else ({literal(float("-inf"))} if {original} == {literal(0.0)} else {literal(float("nan"))}))')
    return result
