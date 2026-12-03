# v2: per-channel streams + note pairing + column separation, Brotli on top.
# Criterion: playback-semantic equality (same event multiset per tick/channel, meta sequence intact).
import struct, brotli
from collections import defaultdict, deque
from midi_comp import parse, _vlq, vlq_read

def zz(n): return (n << 1) if n >= 0 else ((-n << 1) - 1)
def unzz(v): return (v >> 1) ^ -(v & 1)

TAG_NOTE, TAG_CC, TAG_PROG, TAG_BEND, TAG_CP, TAG_PP, TAG_OFF = range(7)

def build(events):
    chans = defaultdict(list)
    globals_ = []
    for e in events:
        (globals_ if e[3] in (0xff, 0xf0, 0xf7) else chans[e[4]]).append(e)
    chan_blobs = {}
    for ch, evs in chans.items():
        evs = sorted(evs, key=lambda e: (e[1], e[2]))
        # pair notes
        open_notes = defaultdict(deque)  # pitch -> deque of record dicts
        records = []  # (tick, tag, fields...)
        for (_, tick, _, kind, _, p1, p2, _) in evs:
            if kind == 0x90 and p2 > 0:
                rec = [tick, TAG_NOTE, p1, p2, None, 64]
                open_notes[p1].append(rec); records.append(rec)
            elif kind == 0x80 or (kind == 0x90 and p2 == 0):
                if open_notes[p1]:
                    rec = open_notes[p1].popleft()
                    rec[4] = tick - rec[0]; rec[5] = p2
                else:
                    records.append([tick, TAG_OFF, p1, p2])
            elif kind == 0xb0: records.append([tick, TAG_CC, p1, p2])
            elif kind == 0xc0: records.append([tick, TAG_PROG, p1])
            elif kind == 0xe0: records.append([tick, TAG_BEND, p1 | (p2 << 7)])
            elif kind == 0xd0: records.append([tick, TAG_CP, p1])
            elif kind == 0xa0: records.append([tick, TAG_PP, p1, p2])
        s = {k: bytearray() for k in ('dt', 'tag', 'pitch', 'vel', 'dur', 'offvel', 'ccn', 'ccv', 'prog', 'bend', 'cp', 'pp')}
        last_tick = 0; last_pitch = 0; last_cc = {}; last_bend = 8192
        for rec in records:
            tick, tag = rec[0], rec[1]
            s['dt'] += _vlq(tick - last_tick); last_tick = tick
            s['tag'].append(tag)
            if tag == TAG_NOTE:
                s['pitch'] += _vlq(zz(rec[2] - last_pitch)); last_pitch = rec[2]
                s['vel'].append(rec[3])
                s['dur'] += _vlq(0 if rec[4] is None else rec[4] + 1)
                s['offvel'].append(rec[5])
            elif tag == TAG_OFF:
                s['pitch'] += _vlq(zz(rec[2] - last_pitch)); last_pitch = rec[2]
                s['vel'].append(rec[3])
            elif tag == TAG_CC:
                s['ccn'].append(rec[2])
                s['ccv'] += _vlq(zz(rec[3] - last_cc.get(rec[2], 0))); last_cc[rec[2]] = rec[3]
            elif tag == TAG_PROG: s['prog'].append(rec[2])
            elif tag == TAG_BEND:
                s['bend'] += _vlq(zz(rec[2] - last_bend)); last_bend = rec[2]
            elif tag == TAG_CP: s['cp'].append(rec[2])
            elif tag == TAG_PP: s['pp'] += bytes([rec[2], rec[3]])
        chan_blobs[ch] = s
    g = {k: bytearray() for k in ('dt', 'tag', 'type', 'len', 'blob')}
    last_tick = 0
    for (_, tick, _, kind, _, p1, _, data) in sorted(globals_, key=lambda e: (e[1], e[2])):
        g['dt'] += _vlq(tick - last_tick); last_tick = tick
        if kind == 0xff:
            g['tag'].append(0); g['type'].append(p1)
        else:
            g['tag'].append(1 if kind == 0xf0 else 2)
        g['len'] += _vlq(len(data)); g['blob'] += data
    return chan_blobs, g

def pack(chan_blobs, g, mode):
    if mode == 'per-channel':
        total = 0; parts = []
        for ch in sorted(chan_blobs):
            blob = b''.join(bytes(chan_blobs[ch][k]) for k in ('dt', 'tag', 'pitch', 'vel', 'dur', 'offvel', 'ccn', 'ccv', 'prog', 'bend', 'cp', 'pp'))
            c = brotli.compress(blob, quality=11); parts.append(c); total += len(c)
        gblob = b''.join(bytes(g[k]) for k in ('dt', 'tag', 'type', 'len', 'blob'))
        total += len(brotli.compress(gblob, quality=11))
        return total
    else:  # grouped columns across channels
        cols = defaultdict(bytearray)
        for ch in sorted(chan_blobs):
            for k, v in chan_blobs[ch].items(): cols[k] += v
        for k, v in g.items(): cols['g_' + k] += v
        return sum(len(brotli.compress(bytes(v), quality=11)) for v in cols.values())

def rebuild(chan_blobs, g):
    events = []
    for ch, s in chan_blobs.items():
        pos = {k: 0 for k in s}
        def read_vlq(name):
            buf = s[name]; v = 0
            while True:
                b = buf[pos[name]]; pos[name] += 1; v = (v << 7) | (b & 0x7f)
                if not (b & 0x80): return v
        def read_byte(name):
            b = s[name][pos[name]]; pos[name] += 1; return b
        tick = 0; last_pitch = 0; last_cc = {}; last_bend = 8192; seq = 0
        for tag in list(s['tag']):
            tick += read_vlq('dt')
            if tag == TAG_NOTE:
                pitch = last_pitch + unzz(read_vlq('pitch')); last_pitch = pitch
                vel = read_byte('vel'); dur = read_vlq('dur'); offvel = read_byte('offvel')
                events.append((0, tick, seq, 0x90, ch, pitch, vel, b'')); seq += 1
                if dur > 0:
                    events.append((0, tick + dur - 1, seq, 0x80, ch, pitch, offvel, b'')); seq += 1
            elif tag == TAG_OFF:
                pitch = last_pitch + unzz(read_vlq('pitch')); last_pitch = pitch
                events.append((0, tick, seq, 0x80, ch, pitch, read_byte('vel'), b'')); seq += 1
            elif tag == TAG_CC:
                ctl = read_byte('ccn'); val = last_cc.get(ctl, 0) + unzz(read_vlq('ccv')); last_cc[ctl] = val
                events.append((0, tick, seq, 0xb0, ch, ctl, val, b'')); seq += 1
            elif tag == TAG_PROG:
                events.append((0, tick, seq, 0xc0, ch, read_byte('prog'), 0, b'')); seq += 1
            elif tag == TAG_BEND:
                val = last_bend + unzz(read_vlq('bend')); last_bend = val
                events.append((0, tick, seq, 0xe0, ch, val & 0x7f, (val >> 7) & 0x7f, b'')); seq += 1
            elif tag == TAG_CP:
                events.append((0, tick, seq, 0xd0, ch, read_byte('cp'), 0, b'')); seq += 1
            elif tag == TAG_PP:
                events.append((0, tick, seq, 0xa0, ch, read_byte('pp'), read_byte('pp'), b'')); seq += 1
    pos = {k: 0 for k in g}
    def g_vlq(name):
        buf = g[name]; v = 0
        while True:
            b = buf[pos[name]]; pos[name] += 1; v = (v << 7) | (b & 0x7f)
            if not (b & 0x80): return v
    def g_byte(name):
        b = g[name][pos[name]]; pos[name] += 1; return b
    tick = 0; seq = 10**9
    for tag in list(g['tag']):
        tick += g_vlq('dt')
        mt = g_byte('type') if tag == 0 else 0
        ln = g_vlq('len'); data = bytes(g['blob'][pos['blob']:pos['blob']+ln]); pos['blob'] += ln
        kind = 0xff if tag == 0 else (0xf0 if tag == 1 else 0xf7)
        events.append((0, tick, seq, kind, 0, mt, 0, data)); seq += 1
    return events

def run(path):
    fmt, ntrk, div, events = parse(path)
    chan_blobs, g = build(events)
    raw = len(open(path, 'rb').read())
    a = pack(chan_blobs, g, 'per-channel')
    b = pack(chan_blobs, g, 'grouped')
    back = rebuild(chan_blobs, g)
    key = lambda evs: sorted((t, k, c, p1, p2, d) for (_, t, _, k, c, p1, p2, d) in evs)
    ok = key(back) == key(events)
    print(f"{path.split('/')[-1]}: events={len(events)} raw={raw} per-channel={a} ({raw/a:.1f}x) grouped={b} ({raw/b:.1f}x) semantic_exact={ok}")

if __name__ == '__main__':
    import os, sys
    here = os.path.dirname(os.path.abspath(__file__))
    for t in [os.path.join(here, 'promenade.mid')] + sys.argv[1:]:
        run(t)
