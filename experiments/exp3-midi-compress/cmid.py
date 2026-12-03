# CMID v1 — compressed MIDI format (Tanec experiment exp3).
# Layout: header | brotli(concatenated column streams).
# Header: 'CMID' u8 ver=1, u8 smf_format, u16be division,
#         varint channel_count, per channel: u8 ch, varint record_count,
#         varint global_count, varint stream_count, per stream: varint length.
# Streams (fixed order): dt tag pitch vel dur offvel ccn ccv prog bend cp pp
#                         g_dt g_tag g_type g_len g_blob
# Encoding per channel (records in tick order): note on/off paired into
# (onset, pitch-delta zigzag varint, velocity, duration+1 varint [0=unpaired],
# off-velocity); CC values delta per (channel, controller); bend delta per
# channel; delta times varint. All integers big-endian-free LEB128 varints.
import struct, brotli
from collections import defaultdict, deque
from midi_comp import parse, emit, _vlq, vlq_read
from midi_comp2 import zz, unzz, TAG_NOTE, TAG_CC, TAG_PROG, TAG_BEND, TAG_CP, TAG_PP, TAG_OFF

STREAM_ORDER = ('dt', 'tag', 'pitch', 'vel', 'dur', 'offvel', 'ccn', 'ccv', 'prog', 'bend', 'cp', 'pp',
                'g_dt', 'g_tag', 'g_type', 'g_len', 'g_blob')

def encode_events(fmt, div, events):
    chans = defaultdict(list); globals_ = []
    for e in events:
        (globals_ if e[3] in (0xff, 0xf0, 0xf7) else chans[e[4]]).append(e)
    cols = {k: bytearray() for k in STREAM_ORDER}
    chan_meta = []
    for ch in sorted(chans):
        evs = sorted(chans[ch], key=lambda e: (e[1], e[2]))
        open_notes = defaultdict(deque); records = []
        for (_, tick, _, kind, _, p1, p2, _) in evs:
            if kind == 0x90 and p2 > 0:
                rec = [tick, TAG_NOTE, p1, p2, None, 64]
                open_notes[p1].append(rec); records.append(rec)
            elif kind == 0x80 or (kind == 0x90 and p2 == 0):
                if open_notes[p1]:
                    rec = open_notes[p1].popleft(); rec[4] = tick - rec[0]; rec[5] = p2
                else:
                    records.append([tick, TAG_OFF, p1, p2])
            elif kind == 0xb0: records.append([tick, TAG_CC, p1, p2])
            elif kind == 0xc0: records.append([tick, TAG_PROG, p1])
            elif kind == 0xe0: records.append([tick, TAG_BEND, p1 | (p2 << 7)])
            elif kind == 0xd0: records.append([tick, TAG_CP, p1])
            elif kind == 0xa0: records.append([tick, TAG_PP, p1, p2])
        chan_meta.append((ch, len(records)))
        last_tick = 0; last_pitch = 0; last_cc = {}; last_bend = 8192
        for rec in records:
            tick, tag = rec[0], rec[1]
            cols['dt'] += _vlq(tick - last_tick); last_tick = tick
            cols['tag'].append(tag)
            if tag == TAG_NOTE:
                cols['pitch'] += _vlq(zz(rec[2] - last_pitch)); last_pitch = rec[2]
                cols['vel'].append(rec[3])
                cols['dur'] += _vlq(0 if rec[4] is None else rec[4] + 1)
                cols['offvel'].append(rec[5])
            elif tag == TAG_OFF:
                cols['pitch'] += _vlq(zz(rec[2] - last_pitch)); last_pitch = rec[2]
                cols['vel'].append(rec[3])
            elif tag == TAG_CC:
                cols['ccn'].append(rec[2])
                cols['ccv'] += _vlq(zz(rec[3] - last_cc.get(rec[2], 0))); last_cc[rec[2]] = rec[3]
            elif tag == TAG_PROG: cols['prog'].append(rec[2])
            elif tag == TAG_BEND:
                cols['bend'] += _vlq(zz(rec[2] - last_bend)); last_bend = rec[2]
            elif tag == TAG_CP: cols['cp'].append(rec[2])
            elif tag == TAG_PP: cols['pp'] += bytes([rec[2], rec[3]])
    globals_ = sorted(globals_, key=lambda e: (e[1], e[2]))
    last_tick = 0
    for (_, tick, _, kind, _, p1, _, data) in globals_:
        cols['g_dt'] += _vlq(tick - last_tick); last_tick = tick
        if kind == 0xff: cols['g_tag'].append(0); cols['g_type'].append(p1)
        else: cols['g_tag'].append(1 if kind == 0xf0 else 2)
        cols['g_len'] += _vlq(len(data)); cols['g_blob'] += data
    streams = [bytes(cols[k]) for k in STREAM_ORDER]
    hdr = bytearray(b'CMID' + bytes([1, fmt]) + struct.pack('>H', div))
    hdr += _vlq(len(chan_meta))
    for ch, n in chan_meta: hdr.append(ch); hdr += _vlq(n)
    hdr += _vlq(len(globals_))
    hdr += _vlq(len(streams))
    for s in streams: hdr += _vlq(len(s))
    return bytes(hdr) + brotli.compress(b''.join(streams), quality=11, lgwin=24)

class Reader:
    def __init__(self, buf): self.buf = buf; self.i = 0
    def vlq(self):
        v = 0
        while True:
            b = self.buf[self.i]; self.i += 1; v = (v << 7) | (b & 0x7f)
            if not (b & 0x80): return v
    def byte(self):
        b = self.buf[self.i]; self.i += 1; return b
    def take(self, n):
        d = bytes(self.buf[self.i:self.i+n]); self.i += n; return d

def decode_events(blob):
    assert blob[:4] == b'CMID' and blob[4] == 1
    fmt = blob[5]; div = struct.unpack('>H', blob[6:8])[0]
    hr = Reader(blob[8:])
    nch = hr.vlq(); chan_meta = []
    for _ in range(nch):
        ch = hr.byte(); chan_meta.append((ch, hr.vlq()))
    nglob = hr.vlq(); nstreams = hr.vlq()
    lens = [hr.vlq() for _ in range(nstreams)]
    raw = brotli.decompress(blob[8 + hr.i:])
    streams = {}; off = 0
    for k, ln in zip(STREAM_ORDER, lens):
        streams[k] = raw[off:off+ln]; off += ln
    rd = {k: Reader(v) for k, v in streams.items()}
    events = []; seq = 0
    for ch, count in chan_meta:
        tick = 0; last_pitch = 0; last_cc = {}; last_bend = 8192
        for _ in range(count):
            tick += rd['dt'].vlq(); tag = rd['tag'].byte()
            if tag == TAG_NOTE:
                pitch = last_pitch + unzz(rd['pitch'].vlq()); last_pitch = pitch
                vel = rd['vel'].byte(); dur = rd['dur'].vlq(); offvel = rd['offvel'].byte()
                events.append((0, tick, seq, 0x90, ch, pitch, vel, b'')); seq += 1
                if dur > 0:
                    events.append((0, tick + dur - 1, seq, 0x80, ch, pitch, offvel, b'')); seq += 1
            elif tag == TAG_OFF:
                pitch = last_pitch + unzz(rd['pitch'].vlq()); last_pitch = pitch
                events.append((0, tick, seq, 0x80, ch, pitch, rd['vel'].byte(), b'')); seq += 1
            elif tag == TAG_CC:
                ctl = rd['ccn'].byte(); val = last_cc.get(ctl, 0) + unzz(rd['ccv'].vlq()); last_cc[ctl] = val
                events.append((0, tick, seq, 0xb0, ch, ctl, val, b'')); seq += 1
            elif tag == TAG_PROG:
                events.append((0, tick, seq, 0xc0, ch, rd['prog'].byte(), 0, b'')); seq += 1
            elif tag == TAG_BEND:
                val = last_bend + unzz(rd['bend'].vlq()); last_bend = val
                events.append((0, tick, seq, 0xe0, ch, val & 0x7f, (val >> 7) & 0x7f, b'')); seq += 1
            elif tag == TAG_CP:
                events.append((0, tick, seq, 0xd0, ch, rd['cp'].byte(), 0, b'')); seq += 1
            elif tag == TAG_PP:
                events.append((0, tick, seq, 0xa0, ch, rd['pp'].byte(), rd['pp'].byte(), b'')); seq += 1
    tick = 0
    for _ in range(nglob):
        tick += rd['g_dt'].vlq(); tag = rd['g_tag'].byte()
        mt = rd['g_type'].byte() if tag == 0 else 0
        ln = rd['g_len'].vlq(); data = rd['g_blob'].take(ln)
        kind = 0xff if tag == 0 else (0xf0 if tag == 1 else 0xf7)
        events.append((0, tick, seq, kind, 0, mt, 0, data)); seq += 1
    return fmt, div, events

def run(path):
    fmt, ntrk, div, events = parse(path)
    blob = encode_events(fmt, div, events)
    fmt2, div2, back = decode_events(blob)
    key = lambda evs: sorted((t, k, c, a, b, d) for (_, t, _, k, c, a, b, d) in evs)
    ok = key(back) == key(events) and fmt2 == fmt and div2 == div
    # also verify a full SMF re-emit parses to the same event multiset
    smf = emit(0, 1, div2, back)
    _, _, _, events2 = parse_bytes(smf)
    ok2 = key(events2) == key(events)
    raw = len(open(path, 'rb').read())
    print(f"{path.split('/')[-1]}: raw={raw} cmid={len(blob)} ({raw/len(blob):.1f}x) semantic_exact={ok} smf_reemit_exact={ok2}")

def parse_bytes(d):
    import io, tempfile, os
    fd, p = tempfile.mkstemp(suffix='.mid'); os.write(fd, d); os.close(fd)
    r = parse(p); os.unlink(p); return r

if __name__ == '__main__':
    import os, sys
    here = os.path.dirname(os.path.abspath(__file__))
    for t in [os.path.join(here, 'promenade.mid')] + sys.argv[1:]:
        run(t)
