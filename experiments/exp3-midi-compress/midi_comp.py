# Lossless MIDI structural compression experiment.
# SMF -> canonical event table -> column streams -> Brotli. Verify: event-exact round trip.
import struct, sys, brotli
from collections import defaultdict

def vlq_read(d, p):
    v = 0
    while True:
        b = d[p]; p += 1; v = (v << 7) | (b & 0x7f)
        if not (b & 0x80): return v, p
def _vlq(v):
    parts = [v & 0x7f]; v >>= 7
    while v: parts.append(v & 0x7f); v >>= 7
    parts.reverse()
    return bytes([b | 0x80 for b in parts[:-1]] + [parts[-1]])
def zz(n): return (n << 1) ^ (n >> 63) if n >= 0 else ((-n << 1) - 1)
def unzz(v): return (v >> 1) ^ -(v & 1)

# Event: (track, tick, seq, kind, ch, p1, p2, data)
# kind: 0x80,0x90,0xA0,0xB0,0xC0,0xD0,0xE0 channel kinds; 0xFF meta (p1=type, data=payload); 0xF0/0xF7 sysex (data=payload)
def parse(path):
    d = open(path, 'rb').read()
    assert d[:4] == b'MThd'
    fmt, ntrk, div = struct.unpack('>HHH', d[8:14])
    pos = 8 + struct.unpack('>I', d[4:8])[0]
    events = []
    seq = 0
    for ti in range(ntrk):
        assert d[pos:pos+4] == b'MTrk', (path, ti)
        ln = struct.unpack('>I', d[pos+4:pos+8])[0]
        p = pos + 8; end = p + ln; tick = 0; running = None
        while p < end:
            dt, p = vlq_read(d, p); tick += dt
            b = d[p]
            if b & 0x80: running = b; p += 1
            st = running; hi = st & 0xf0; ch = st & 0x0f
            if st == 0xff:
                mt = d[p]; p += 1; ml, p = vlq_read(d, p)
                events.append((ti, tick, seq, 0xff, 0, mt, 0, d[p:p+ml])); seq += 1; p += ml; running = None
            elif st in (0xf0, 0xf7):
                ml, p = vlq_read(d, p)
                events.append((ti, tick, seq, st, 0, 0, 0, d[p:p+ml])); seq += 1; p += ml; running = None
            elif hi in (0xc0, 0xd0):
                events.append((ti, tick, seq, hi, ch, d[p], 0, b'')); seq += 1; p += 1
            elif hi == 0xe0:
                events.append((ti, tick, seq, hi, ch, d[p], d[p+1], b'')); seq += 1; p += 2
            else:
                events.append((ti, tick, seq, hi, ch, d[p], d[p+1], b'')); seq += 1; p += 2
        pos = end
    return fmt, ntrk, div, events

def emit(fmt, ntrk, div, events):
    out = bytearray(b'MThd' + struct.pack('>IHHH', 6, fmt, ntrk, div))
    by_track = defaultdict(list)
    for e in events: by_track[e[0]].append(e)
    for ti in range(ntrk):
        evs = sorted(by_track[ti], key=lambda e: (e[1], e[2]))
        body = bytearray(); last = 0
        for (_, tick, _, kind, ch, p1, p2, data) in evs:
            body += _vlq(tick - last); last = tick
            if kind == 0xff:
                body += b'\xff' + bytes([p1]) + _vlq(len(data)) + data
            elif kind in (0xf0, 0xf7):
                body += bytes([kind]) + _vlq(len(data)) + data
            elif kind in (0xc0, 0xd0):
                body += bytes([kind | ch, p1])
            else:
                body += bytes([kind | ch, p1, p2])
        out += b'MTrk' + struct.pack('>I', len(body)) + body
    return bytes(out)

# ---- transform v1: merged-stream columns with stateful delta coding ----
def transform(events):
    evs = sorted(events, key=lambda e: (e[1], e[2]))
    s_dt, s_kind, s_p1, s_p2, s_len, s_blob = bytearray(), bytearray(), bytearray(), bytearray(), bytearray(), bytearray()
    last_tick = 0
    last_pitch = {}; last_bend = {}; last_cc = {}
    for (_, tick, _, kind, ch, p1, p2, data) in evs:
        s_dt += _vlq(tick - last_tick); last_tick = tick
        if kind == 0xff:
            s_kind.append(0xf0); s_p1.append(p1); s_len += _vlq(len(data)); s_blob += data
        elif kind in (0xf0, 0xf7):
            s_kind.append(0xf1 if kind == 0xf0 else 0xf2); s_len += _vlq(len(data)); s_blob += data
        else:
            s_kind.append(kind | ch)
            if kind in (0x80, 0x90, 0xa0):
                key = (ch, kind)
                s_p1 += _vlq(zz(p1 - last_pitch.get(key, 0))); last_pitch[key] = p1
                s_p2.append(p2)
            elif kind == 0xb0:
                s_p1.append(p1)
                key = (ch, p1)
                s_p2 += _vlq(zz(p2 - last_cc.get(key, 0))); last_cc[key] = p2
            elif kind == 0xe0:
                val = p1 | (p2 << 7)
                s_p1 += _vlq(zz(val - last_bend.get(ch, 8192))); last_bend[ch] = val
            elif kind in (0xc0, 0xd0):
                s_p1.append(p1)
    return [bytes(s) for s in (s_dt, s_kind, s_p1, s_p2, s_len, s_blob)]

def untransform(streams, fmt, ntrk, div, count):
    idx = [0, 0, 0, 0, 0, 0]
    def read_vlq(i):
        v = 0; buf = streams[i]
        while True:
            b = buf[idx[i]]; idx[i] += 1; v = (v << 7) | (b & 0x7f)
            if not (b & 0x80): return v
    def read_byte(i):
        b = streams[i][idx[i]]; idx[i] += 1; return b
    events = []; tick = 0
    last_pitch = {}; last_bend = {}; last_cc = {}
    for seq in range(count):
        tick += read_vlq(0)
        kb = read_byte(1)
        if kb == 0xf0:
            mt = read_byte(2); ln = read_vlq(4)
            data = bytes(streams[5][idx[5]:idx[5]+ln]); idx[5] += ln
            events.append((0, tick, seq, 0xff, 0, mt, 0, data))
        elif kb in (0xf1, 0xf2):
            ln = read_vlq(4)
            data = bytes(streams[5][idx[5]:idx[5]+ln]); idx[5] += ln
            events.append((0, tick, seq, 0xf0 if kb == 0xf1 else 0xf7, 0, 0, 0, data))
        else:
            kind = kb & 0xf0; ch = kb & 0x0f
            if kind in (0x80, 0x90, 0xa0):
                key = (ch, kind)
                pitch = last_pitch.get(key, 0) + unzz(read_vlq(2)); last_pitch[key] = pitch
                events.append((0, tick, seq, kind, ch, pitch, read_byte(3), b''))
            elif kind == 0xb0:
                ctl = read_byte(2); key = (ch, ctl)
                val = last_cc.get(key, 0) + unzz(read_vlq(3)); last_cc[key] = val
                events.append((0, tick, seq, kind, ch, ctl, val, b''))
            elif kind == 0xe0:
                val = last_bend.get(ch, 8192) + unzz(read_vlq(2)); last_bend[ch] = val
                events.append((0, tick, seq, kind, ch, val & 0x7f, (val >> 7) & 0x7f, b''))
            else:
                events.append((0, tick, seq, kind, ch, read_byte(2), 0, b''))
    return events

def run(path):
    fmt, ntrk, div, events = parse(path)
    streams = transform(events)
    comp_each = [brotli.compress(s, quality=11) for s in streams]
    total_each = sum(len(c) for c in comp_each) + 6 * 4
    blob_all = b''.join(streams)
    total_joint = len(brotli.compress(blob_all, quality=11))
    # round trip via joint streams: split by original lengths
    dec = brotli.decompress(brotli.compress(blob_all, quality=11))
    parts = []; off = 0
    for s in streams: parts.append(dec[off:off+len(s)]); off += len(s)
    back = untransform(parts, fmt, ntrk, div, len(events))
    orig_sorted = sorted(events, key=lambda e: (e[1], e[2]))
    strip = lambda evs: [(t, k, c, a, b, d) for (_, t, _, k, c, a, b, d) in evs]
    ok = strip(back) == strip(orig_sorted)
    raw = len(open(path, 'rb').read())
    print(f"{path.split('/')[-1]}: events={len(events)} raw={raw} joint={total_joint} ({raw/total_joint:.1f}x) per-stream={total_each} ({raw/total_each:.1f}x) roundtrip_event_exact={ok}")
    print('   stream sizes raw->brotli:', [(len(s), len(c)) for s, c in zip(streams, comp_each)])
    return ok

if __name__ == '__main__':
    import os, sys
    here = os.path.dirname(os.path.abspath(__file__))
    targets = [os.path.join(here, 'promenade.mid')] + sys.argv[1:]
    oks = [run(t) for t in targets]
    print('ALL OK' if all(oks) else 'MISMATCH!')
