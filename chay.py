#!/usr/bin/env python3
"""tach <goi> <thu muc>            tach goi
phan <thu muc> <i> <n> <ra>        lam net phan thu i trong n phan
gop <thu muc> <cac phan> <goi ra>  gop lai"""
import glob, json, os, struct, sys, time, zlib
import numpy as np, cv2
from lib import Jxb, Up, PAD, sprite, tile, frame, upscale, encode, bleed, pack
def index(f):
    assert f.read(4) == b'JXP1'; n, = struct.unpack('<I', f.read(4)); r = []
    for _ in range(n): l, = struct.unpack('<H', f.read(2)); k = f.read(l).decode(); r.append((k, *struct.unpack('<2q', f.read(16))))
    return r
def unpack(src, out):
    with open(src, 'rb') as f:
        for k, a, s in index(f):
            p = os.path.join(out, k); os.makedirs(os.path.dirname(p), exist_ok=True); f.seek(a)
            with open(p, 'wb') as o:
                while s > 0: b = f.read(min(s, 1 << 22)); o.write(b); s -= len(b)
def jpg(d): return cv2.imdecode(np.frombuffer(d[d.index(b'\xff\xd8\xff'):], np.uint8), 1)[..., ::-1]
def maps(R): return sorted(os.listdir(R + '/Map'))
def flat(J): return [k for k, e in J.e.items() if e[0] == 1 and k != 'Minimap']
def jobs(R):
    """moi viec: (diem anh, loai, ten...) chia deu theo khoi luong"""
    S = Jxb(R + '/MapSpr.jxb'); L = []
    for s in S.e: L.append((sum(w * h for w, h, _, _ in sprite(S.get(s))[1]) * 1.3 + 1, 'anh', s, ''))
    for c in maps(R):
        T = flat(Jxb('%s/Map/%s/Image.jxb' % (R, c)))
        for i in range(0, len(T), 20): L.append((len(T[i:i + 20]) * 512 * 512 * 1.1, 'o', c, ','.join(T[i:i + 20])))
    return sorted(L, reverse=True)
def part(R, i, n, out):
    load = [0] * n; mine = []
    for j in jobs(R):
        k = load.index(min(load)); load[k] += j[0]
        if k == i: mine.append(j)
    os.makedirs(out, exist_ok=True); net = Up('nang'); S = Jxb(R + '/MapSpr.jxb'); W = json.load(open('khung.json')); t0 = time.time(); best = {}; M = {}; cache = {}
    need = {int(j[2]) for j in mine if j[1] == 'anh'}
    for c in maps(R):
        J = M[c] = Jxb('%s/Map/%s/Image.jxb' % (R, c))
        for nm, e in J.e.items():
            if e[0] != 4: continue
            w, h, P = tile(J.get(nm)); P = P[np.isin(P[:, 0], list(need))]
            for s, k, x, y in P.tolist():
                q = min(x, y, 0)
                if (s, k) not in best or q > best[s, k][0]: best[s, k] = (q, c, nm, x, y)
    print(i, '/', n, len(mine), 'viec', round(load[i] / 1e6), 'trieu diem', flush=True)
    def fr(s, k):
        if s not in cache:
            if len(cache) > 300: cache.clear()
            d = S.get(str(s)); cache[s] = (d, *sprite(d), {})
        d, pal, F, c = cache[s]
        if k not in c: c[k] = frame(d, pal, F[k])
        return c[k]
    solid = lambda im: im.size and (im[..., 3] > 0).mean() > .999
    def context(s, k, im):
        if (s, k) not in best or not solid(im): return None
        _, code, nm, x, y = best[s, k]; w, h, P = tile(M[code].get(nm)); H, Q = im.shape[0] + 2 * PAD, im.shape[1] + 2 * PAD; c = np.zeros((H, Q, 3), np.uint8); m = np.zeros((H, Q), bool)
        for s2, k2, x2, y2 in P.tolist():
            dx, dy = x2 - x + PAD, y2 - y + PAD
            if dx >= Q or dy >= H: continue
            q = fr(s2, k2)
            if dx + q.shape[1] <= 0 or dy + q.shape[0] <= 0 or not solid(q): continue
            a, b, a1, b1 = max(dx, 0), max(dy, 0), min(dx + q.shape[1], Q), min(dy + q.shape[0], H); c[b:b1, a:a1] = q[b - dy:b1 - dy, a - dx:a1 - dx, :3]; m[b:b1, a:a1] = True
        c[PAD:-PAD, PAD:-PAD] = im[..., :3]; m[PAD:-PAD, PAD:-PAD] = True; return bleed(c, m)
    def grid(code):
        """vi tri tung o: phan 2048 danh so tu goc trai duoi, o 512 danh tu goc trai tren cua phan"""
        w, h = W[code]; hc = -(-w // 2048); P = {}
        for nm in flat(M[code]):
            a, b, c = map(int, nm.split('_')); row, col = divmod(a - 1, hc); P[col * 2048 + b * 512, max(0, h - (row + 1) * 2048) + c * 512] = nm
        return P, {v: k for k, v in P.items()}
    for num, (_, kind, a, b) in enumerate(mine):
        if kind == 'anh':
            d = S.get(a); s = int(a); F = []
            for k in range(len(sprite(d)[1])):
                im = fr(s, k); F.append(upscale(net, im, context(s, k, im)) if im.shape[0] * im.shape[1] and (im[..., 3] > 0).any() else np.zeros((im.shape[0] * 2, im.shape[1] * 2, 4), np.uint8))
            x = encode(F); z = zlib.compress(x, 9)[2:-4]; z = z if len(z) < len(x) else x; open('%s/%d.bin' % (out, s), 'wb').write(struct.pack('<I', len(x)) + z)
        else:
            J = M[a]; P, Q = grid(a); im = {}
            def get(nm):
                if nm not in im: im[nm] = jpg(J.get(nm))
                return im[nm]
            for nm in b.split(','):
                t = get(nm); h, w = t.shape[:2]; big = np.pad(t, ((PAD, PAD), (PAD, PAD), (0, 0)), mode='edge'); x, y = Q[nm]
                for (dx, dy) in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1)):
                    # o ben canh: tim o phu diem sat mep
                    px = x - 1 if dx < 0 else x + w if dx > 0 else x; py = y - 1 if dy < 0 else y + h if dy > 0 else y
                    for (qx, qy), o in P.items():
                        if not (qx <= px < qx + 512 and qy <= py < qy + 512): continue
                        g = get(o); X0, Y0 = max(x - PAD, qx), max(y - PAD, qy); X1, Y1 = min(x + w + PAD, qx + g.shape[1]), min(y + h + PAD, qy + g.shape[0])
                        if X0 < X1 and Y0 < Y1: big[Y0 - y + PAD:Y1 - y + PAD, X0 - x + PAD:X1 - x + PAD] = g[Y0 - qy:Y1 - qy, X0 - qx:X1 - qx]
                big[PAD:PAD + h, PAD:PAD + w] = t
                r = upscale(net, np.dstack([t, np.full((h, w), 255, np.uint8)]), big)[..., :3] if t.max() > 12 else np.zeros((h * 2, w * 2, 3), np.uint8)
                os.makedirs('%s/o/%s' % (out, a), exist_ok=True); cv2.imwrite('%s/o/%s/%s.jpg' % (out, a, nm), r[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 82])
        if num % 20 == 0: print(num, round(time.time() - t0), 's', flush=True)
def write_jxb(p, E):
    n = 8 + sum(15 + len(x[1].encode()) for x in E); o = n; ix = b''
    for k, nm, c, r in E: b = nm.encode(); ix += bytes([k]) + struct.pack('<H', len(b)) + b + struct.pack('<3I', o, len(c), r); o += len(c)
    with open(p, 'wb') as f: f.write(b'JXB1' + struct.pack('<I', len(E)) + ix); [f.write(x[2]) for x in E]
def join(R, parts, out):
    os.makedirs('bin', exist_ok=True)
    for p in glob.glob(parts + '/*/*.bin'): os.replace(p, 'bin/' + os.path.basename(p))
    S = Jxb(R + '/MapSpr.jxb'); assert len(glob.glob('bin/*.bin')) == len(S.e), 'thieu anh'; pack('bin', R + '/MapSpr2.jxb')
    for c in maps(R):
        T = flat(Jxb('%s/Map/%s/Image.jxb' % (R, c))); E = []
        for nm in T:
            f, = glob.glob('%s/*/o/%s/%s.jpg' % (parts, c, nm)); im = open(f, 'rb').read(); h, w = cv2.imdecode(np.frombuffer(im, np.uint8), 0).shape; b = nm.encode()
            d = struct.pack('<2H', 1, len(b)) + b + struct.pack('<6i', 0, 0, w, h, 0, 0) + im; E.append((7, nm, d, len(d)))
        if T: p = '%s/Map/%s/Image2.jxb' % (R, c); write_jxb(p, E); print(c, len(T), round(os.path.getsize(p) / 1e6, 1), 'MB', flush=True)
    top = R[:-len('Data/Resources')] if R.endswith('Data/Resources') else R + '/../../'; F = []
    for d, _, fs in os.walk(top + 'Data'):
        for f in fs:
            if f in ('MapSpr2.jxb', 'Image2.jxb'): p = os.path.join(d, f); F.append((os.path.relpath(p, top).replace(os.sep, '/'), p))
    F.sort(); c = 0      # chi phan net, goi goc de nguyen
    for k, p in F:
        c = zlib.crc32(('%s %d' % (k, os.path.getsize(p))).encode(), c)
        with open(p, 'rb') as f:
            while True:
                b = f.read(1 << 22)
                if not b: break
                c = zlib.crc32(b, c)
    ident = '%08x' % c; open(top + 'Data/maps.id', 'w').write(ident); F = sorted(F + [('Data/maps.id', top + 'Data/maps.id')])
    head = 8 + sum(18 + len(k.encode()) for k, _ in F); at = (head + 15) // 16 * 16; ix = b''; A = []
    for k, p in F: s = os.path.getsize(p); b = k.encode(); ix += struct.pack('<H', len(b)) + b + struct.pack('<2q', at, s); A.append(at); at = (at + s + 15) // 16 * 16
    with open(out, 'wb') as o:
        o.write(b'JXP1' + struct.pack('<I', len(F)) + ix)
        for (k, p), a in zip(F, A):
            o.write(b'\0' * (a - o.tell()))
            with open(p, 'rb') as f:
                while True:
                    b = f.read(1 << 22)
                    if not b: break
                    o.write(b)
    open(out + '.id', 'w').write('%s %d' % (ident, os.path.getsize(out))); print(open(out + '.id').read())
if __name__ == '__main__':
    a = sys.argv[2:]; {'tach': lambda: unpack(*a), 'phan': lambda: part(a[0], int(a[1]), int(a[2]), a[3]), 'gop': lambda: join(*a)}[sys.argv[1]]()
