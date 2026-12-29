#!/usr/bin/env python3
import argparse, collections, glob, os, struct, sys, time, zlib
import numpy as np, cv2
PAD, TILE = 10, 384
class Jxb:
    def __init__(s, p):
        s.f = open(p, 'rb'); assert s.f.read(4) == b'JXB1'; n, = struct.unpack('<I', s.f.read(4)); s.e = {}
        for _ in range(n): k = s.f.read(1)[0]; l, = struct.unpack('<H', s.f.read(2)); nm = s.f.read(l).decode(); s.e[nm] = (k, *struct.unpack('<3I', s.f.read(12)))
    def get(s, nm): k, o, c, r = s.e[nm]; s.f.seek(o); d = s.f.read(c); return zlib.decompress(d, -15) if c < r else d
def sprite(d):
    nc, n = struct.unpack_from('<2H', d); pal = np.frombuffer(d, np.uint8, nc * 3, 4).reshape(-1, 3); p = 4 + nc * 3; o = p + n * 8; F = []
    for i in range(n): w, h, l = struct.unpack_from('<2HI', d, p + i * 8); F.append((w, h, o, l)); o += l
    return pal, F
def frame(d, pal, f):
    w, h, p, l = f; end = p + l; idx = np.zeros(w * h, np.uint8); al = np.zeros(w * h, np.uint8); at = 0
    while p + 1 < end and at < w * h:
        c, a = d[p], d[p + 1]; p += 2
        if a: m = min(c, w * h - at); idx[at:at + m] = np.frombuffer(d, np.uint8, m, p); al[at:at + m] = a; p += c
        at += c
    im = np.column_stack([pal[np.minimum(idx, len(pal) - 1)], al]).reshape(h, w, 4); im[im[..., 3] == 0] = 0; return im
def tile(d):
    w, h = struct.unpack_from('<2H', d); p = 5 + d[4] * 16; kn, n = struct.unpack_from('<2H', d, p); p += 4
    key = np.frombuffer(d, '<u2', kn * 2, p).reshape(-1, 2); p += kn * 4; ids, xs, ys = np.frombuffer(d, '<u2', n, p), np.frombuffer(d, '<i2', n, p + n * 2), np.frombuffer(d, '<i2', n, p + n * 4)
    return w, h, (np.column_stack([key[ids], xs, ys]).astype(int) if n else np.zeros((0, 4), int))
class Up:
    def __init__(s, folder):
        import torch, torch.nn as nn; s.t = torch; torch.set_num_threads(os.cpu_count())
        b = [nn.Conv2d(3, 64, 3, 1, 1), nn.PReLU(64)]
        for _ in range(32): b += [nn.Conv2d(64, 64, 3, 1, 1), nn.PReLU(64)]
        b.append(nn.Conv2d(64, 48, 3, 1, 1)); s.net = nn.ModuleList(b)
        a, w = [torch.load('%s/realesr-general%s-x4v3.pth' % (folder, k), map_location='cpu', weights_only=True)['params'] for k in ('', '-wdn')]
        s.net.load_state_dict({k.replace('body.', '', 1): a[k] * .5 + w[k] * .5 for k in a}); s.net.eval()
    def run(s, im):
        F = s.t.nn.functional
        with s.t.inference_mode():
            x = o = s.t.from_numpy(im.copy()).permute(2, 0, 1)[None].float() / 255
            for l in s.net: o = l(o)
            r = F.avg_pool2d(F.pixel_shuffle(o, 4) + F.interpolate(x, scale_factor=4, mode='nearest'), 2)[0].permute(1, 2, 0).numpy() * 255
        # giữ đúng màu gốc: máy hay làm nhạt màu đất, màu gỗ
        q = cv2.resize(im, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR).astype(np.float32); r = r + cv2.GaussianBlur(q - r, (0, 0), 5)
        return np.clip(r + .5, 0, 255).astype(np.uint8)
def bleed(rgb, m):
    """lấp màu ra ngoài mép để phóng không kéo viền đen"""
    if m.all() or not m.any(): return rgb
    _, l = cv2.distanceTransformWithLabels((~m).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL); ys, xs = np.nonzero(m); t = np.zeros((l.max() + 1, 2), int); t[l[ys, xs]] = np.column_stack([ys, xs]); q = t[l]
    return rgb[q[..., 0], q[..., 1]]
def upscale(net, im, ctx):
    h, w = im.shape[:2]; a = im[..., 3]; big = ctx if ctx is not None else np.pad(bleed(im[..., :3], a > 0), ((PAD, PAD), (PAD, PAD), (0, 0)), mode='edge'); out = np.zeros((h * 2, w * 2, 3), np.uint8)
    for y in range(0, h, TILE):
        for x in range(0, w, TILE):
            ch, cw = min(TILE, h - y), min(TILE, w - x); r = net.run(big[y:y + ch + 2 * PAD, x:x + cw + 2 * PAD]); out[y * 2:(y + ch) * 2, x * 2:(x + cw) * 2] = r[2 * PAD:2 * PAD + ch * 2, 2 * PAD:2 * PAD + cw * 2]
    if (a == 255).all(): return np.dstack([out, np.full((h * 2, w * 2), 255, np.uint8)])
    q = cv2.resize(np.pad(a, 4, mode='edge'), None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)[8:-8, 8:-8].astype(np.float32)
    if np.isin(a, (0, 255)).mean() > .98: q = (q - 127.5) * 1.6 + 127.5
    A = np.clip(q, 0, 255).astype(np.uint8); A[A < 8] = 0; A[A > 247] = 255; return np.dstack([out, A])
def rle(idx, al):
    """đúng cách ghi của dữ liệu gốc: (số điểm, độ đục) rồi chỉ số màu; độ đục gộp về 32 mức cho gọn"""
    h, w = al.shape; o = bytearray(); al = np.where((al > 0) & (al < 255), (al.astype(int) // 8) * 8 + 4, al).astype(np.uint8)
    for y in range(h):
        r = al[y]; cut = np.flatnonzero(np.diff(r)) + 1; st = np.concatenate([[0], cut]); en = np.concatenate([cut, [w]]); row = idx[y].tobytes()
        for a, b in zip(st.tolist(), en.tolist()):
            v = int(r[a])
            while a < b:
                c = min(255, b - a); o += bytes((c, v)); a += c
                if v: o += row[a - c:a]
    return bytes(o)
def encode(F):
    from PIL import Image
    px = [f[..., :3][f[..., 3] > 0] for f in F]; al = np.concatenate(px) if px else np.zeros((0, 3), np.uint8)
    if len(al) == 0: pal = np.zeros((1, 3), np.uint8); I = None
    else:
        n = len(al); s = al if n <= 1 << 20 else al[np.random.default_rng(1).choice(n, 1 << 20, False)]; side = int(np.ceil(np.sqrt(len(s)))); q = np.resize(s, (side, side, 3))
        I = Image.fromarray(q).quantize(256, method=Image.Quantize.MEDIANCUT, kmeans=3, dither=Image.Dither.NONE); pal = np.array(I.getpalette()[:768], np.uint8).reshape(-1, 3)
    D = []
    for f in F:
        ix = np.zeros(f.shape[:2], np.uint8) if I is None else np.array(Image.fromarray(f[..., :3]).quantize(palette=I, dither=Image.Dither.NONE)); D.append(rle(ix, f[..., 3]))
    return struct.pack('<2H', len(pal), len(F)) + pal.tobytes() + b''.join(struct.pack('<2HI', f.shape[1], f.shape[0], len(x)) for f, x in zip(F, D)) + b''.join(D)
def pack(folder, out):
    E = []
    for p in sorted(glob.glob(folder + '/*.bin'), key=lambda p: int(os.path.basename(p)[:-4])): d = open(p, 'rb').read(); E.append((os.path.basename(p)[:-4], d[4:], struct.unpack('<I', d[:4])[0]))
    n = 8 + sum(15 + len(x[0]) for x in E); o = n; ix = b''
    for nm, c, r in E: ix += b'\0' + struct.pack('<H', len(nm)) + nm.encode() + struct.pack('<3I', o, len(c), r); o += len(c)
    with open(out, 'wb') as f: f.write(b'JXB1' + struct.pack('<I', len(E)) + ix); [f.write(x[1]) for x in E]
    print(out, len(E), 'sprite', round(o / 1e6, 1), 'MB')
if __name__ == '__main__':
    A = argparse.ArgumentParser(); A.add_argument('src'); A.add_argument('weights'); A.add_argument('out'); A.add_argument('--maps'); A.add_argument('--part', default='0/1'); A.add_argument('--pack'); A.add_argument('--minutes', type=float, default=1e9); g = A.parse_args()
    os.makedirs(g.out, exist_ok=True); S = Jxb(g.src + '/MapSpr.jxb'); best = {}; M = {}; t0 = time.time()
    for code in (g.maps.split(',') if g.maps else sorted(os.listdir(g.src + '/Map'))):
        p = '%s/Map/%s/Image.jxb' % (g.src, code)
        if not os.path.exists(p): continue
        J = M[code] = Jxb(p)
        for nm, e in J.e.items():
            if e[0] not in (4, 5): continue
            w, h, P = tile(J.get(nm))
            for s, k, x, y in P.tolist():      # ô chứa mảnh gọn nhất: cách mép càng xa càng tốt
                v = min(x, y, 0) if e[0] == 4 else -9999
                if (s, k) not in best or v > best[s, k][0]: best[s, k] = (v, code, nm, x, y)
    part, parts = map(int, g.part.split('/')); ids = sorted({s for s, _ in best}); todo = [s for s in ids[part::parts] if not os.path.exists('%s/%d.bin' % (g.out, s))]
    print(len(ids), 'sprite cần dùng, còn', len(todo), flush=True); cache = {}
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
        v, code, nm, x, y = best[s, k]
        if v == -9999: return None
        w, h, P = tile(M[code].get(nm)); H, W = im.shape[0] + 2 * PAD, im.shape[1] + 2 * PAD; c = np.zeros((H, W, 3), np.uint8); m = np.zeros((H, W), bool)
        for s2, k2, x2, y2 in P.tolist():
            dx, dy = x2 - x + PAD, y2 - y + PAD
            if dx >= W or dy >= H: continue
            q = fr(s2, k2)
            if dx + q.shape[1] <= 0 or dy + q.shape[0] <= 0 or not solid(q): continue
            a, b, a1, b1 = max(dx, 0), max(dy, 0), min(dx + q.shape[1], W), min(dy + q.shape[0], H); c[b:b1, a:a1] = q[b - dy:b1 - dy, a - dx:a1 - dx, :3]; m[b:b1, a:a1] = True
        c[PAD:-PAD, PAD:-PAD] = im[..., :3]; m[PAD:-PAD, PAD:-PAD] = True; return bleed(c, m)
    net = None; n = 0
    for s in todo:
        if time.time() - t0 > g.minutes * 60: print('hết giờ, còn lại chạy lần sau'); break
        net = net or Up(g.weights); d = S.get(str(s)); F = []
        for k in range(len(sprite(d)[1])):
            im = fr(s, k); n += im.shape[0] * im.shape[1]
            F.append(upscale(net, im, context(s, k, im)) if im.shape[0] * im.shape[1] and (im[..., 3] > 0).any() else np.zeros((im.shape[0] * 2, im.shape[1] * 2, 4), np.uint8))
        x = encode(F); z = zlib.compress(x, 9)[2:-4]; z = z if len(z) < len(x) else x; t = '%s/%d.tmp' % (g.out, s); open(t, 'wb').write(struct.pack('<I', len(x)) + z); os.replace(t, t[:-3] + 'bin')
    if n: print('phóng', round(n / 1e6, 1), 'triệu điểm,', round(time.time() - t0), 'giây', flush=True)
    if g.pack: pack(g.out, g.pack)
