# Transition v3 : sniper qui se reconstruit en 3D (pièces avec épaisseur et reflets) pendant un vol 3D ;
# passage de la map 1 à la map 2 À TRAVERS LA LENTILLE DE LA LUNETTE (portail 3D, sans flash blanc) ;
# la lunette revient se clipser -> kill direct.
import subprocess, math, wave, sys
import numpy as np, cv2
from scipy import signal
import onnxruntime as ort

W, H, FPS = 1920, 1080, 60
TEST = '--test' in sys.argv
ONLY = [float(x) for x in sys.argv[sys.argv.index('--at') + 1].split(',')] if '--at' in sys.argv else None

def read(path, t0, t1, w, h):
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-ss', str(t0), '-t', str(t1 - t0), '-i', path, '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'],
                         capture_output=True, check=True).stdout
    a = np.frombuffer(raw, np.uint8); n = len(a) // (w * h * 3)
    return a[:n * w * h * 3].reshape(n, h, w, 3)
A = read('A.mov', 0.0, 0.8, 2508, 956)
B = read('B.mov', 1.8, 4.75, 2556, 962)

def frame_crop(im, zoom_top):
    h, w = im.shape[:2]
    ch = h * (1 - 0.34 * zoom_top); cw = ch * 16 / 9
    x0 = (w - cw) / 2; y0 = (h - ch) / 2 * (1 - zoom_top)
    M = np.float32([[W / cw, 0, -x0 * W / cw], [0, H / ch, -y0 * H / ch]])
    o = cv2.warpAffine(im, M, (W, H), flags=cv2.INTER_CUBIC)
    return cv2.addWeighted(o, 1.4, cv2.GaussianBlur(o, (0, 0), 1.1), -0.4, 0)
def zoom(img, s, cx=W / 2, cy=H / 2):
    M = np.float32([[s, 0, cx * (1 - s)], [0, s, cy * (1 - s)]])
    return cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
def zoom_blur(img, amt, n=8, cx=W / 2, cy=H / 2):
    if amt < 0.003: return img
    acc = np.zeros_like(img, np.float32)
    for k in range(n): acc += zoom(img, 1 + amt * k / (n - 1), cx, cy)
    return acc / n

def ease_in(u): u = min(max(u, 0), 1); return u ** 3
def ease_out(u): u = min(max(u, 0), 1); return 1 - (1 - u) ** 3
def smooth(u): u = min(max(u, 0), 1); return u * u * (3 - 2 * u)
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

# ---------------------------------------------------------------- profondeur et vol
sess = ort.InferenceSession('../models/midas_small.onnx')
def depth(img):
    x = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    x = (x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    d = sess.run(None, {'0': x.transpose(2, 0, 1)[None].astype(np.float32)})[0][0]
    d = (d - np.percentile(d, 1)) / (np.percentile(d, 99) - np.percentile(d, 1) + 1e-6)
    return cv2.GaussianBlur(cv2.resize(np.clip(d, 0, 1), (W, H), interpolation=cv2.INTER_CUBIC).astype(np.float32), (0, 0), 9)
def fly(img, dep, zoomf, up, side, roll):
    d = dep - 0.35; cx, cy = W / 2, H * 0.55
    z = zoomf * (1 + 0.55 * (zoomf - 1) * d)
    qx = xx - cx - side * d; qy = yy - cy - up * d
    cr, sr = math.cos(roll), math.sin(roll)
    rx = qx * cr + qy * sr; ry = -qx * sr + qy * cr
    return cv2.remap(img, (cx + rx / z).astype(np.float32), (cy + ry / z).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

rs = np.random.default_rng(9)
SL = [(rs.uniform(0, 2 * np.pi), rs.uniform(0.15, 1.0), rs.uniform(0.3, 1)) for _ in range(140)]
def speed_lines(img, k, cx=W / 2, cy=H * 0.55):
    if k < 0.02: return img
    lay = np.zeros((H, W), np.float32)
    for a, r0, g in SL:
        r1 = r0 * W * 0.9; r2 = r1 + (80 + 420 * k) * g
        cv2.line(lay, (int(cx + math.cos(a) * r1), int(cy + math.sin(a) * r1 * 0.6)), (int(cx + math.cos(a) * r2), int(cy + math.sin(a) * r2 * 0.6)), float(g * k), 2, cv2.LINE_AA)
    return img + cv2.GaussianBlur(lay, (0, 0), 1.2)[..., None] * np.float32([235, 225, 190])

# ---------------------------------------------------------------- timeline
T_RAMP, T_FREEZE = 0.30, 0.62
T_DIVE0, T_PORTAL = 1.95, 2.45      # la lunette vient au centre, la caméra plonge dans la lentille
T_BACK, T_LOCK = 2.85, 3.45         # la lunette revient et se clipse
A_FREEZE = T_RAMP + (T_FREEZE - T_RAMP) * 0.4
FA = frame_crop(A[int(A_FREEZE * FPS)], 1.0); DA = depth(FA)
FB = frame_crop(B[int((3.30 - 1.8) * FPS)], 1.0); DB = depth(FB)
JUMP = 3.95
SLOW_A, SLOW_B, SLOW, KILL_SRC = 4.05, 4.32, 0.33, 4.22
def b_src(t):
    s = JUMP + (t - T_LOCK)
    if s <= SLOW_A: return s
    dd = (SLOW_B - SLOW_A) / SLOW
    if s <= SLOW_A + dd: return SLOW_A + (s - SLOW_A) * SLOW
    return SLOW_B + (s - SLOW_A - dd)
DUR = T_LOCK + (SLOW_A - JUMP) + (SLOW_B - SLOW_A) / SLOW + (4.74 - SLOW_B)
KILL_OUT = T_LOCK + (SLOW_A - JUMP) + (KILL_SRC - SLOW_A) / SLOW
N = int(DUR * FPS)
print('duree', round(DUR, 2), 'kill', round(KILL_OUT, 2), flush=True)

def map1_view(t):
    u = (t - T_FREEZE) / (T_PORTAL - T_FREEZE); e = u ** 2.0
    return fly(FA, DA, 1 + 1.9 * e, -420 * smooth(u), 260 * e, math.radians(-6) * smooth(u)), e
def map2_view(t):
    u = min(1, max(0, (t - T_PORTAL) / (T_LOCK - T_PORTAL))); e = (1 - u) ** 2.4
    return fly(FB, DB, 1 + 0.85 * e, 300 * e, -200 * e, math.radians(5) * e), e

# ---------------------------------------------------------------- pièces du sniper
PN = ['1_base_mains', '3_canon', '4_rail', '2_lunette']
P = {k: cv2.imread(f'sniper_{k}.png', cv2.IMREAD_UNCHANGED).astype(np.float32) for k in PN}
S = 1.30
GX, GY = W - 851 * S + 30, H - 718 * S + 70
CEN = {}
for k, im in P.items():
    ys, xs = np.nonzero(im[..., 3] > 20); CEN[k] = (xs.mean(), ys.mean())
LENS = (697.0, 238.0, 138.0)       # centre et rayon du verre de la lunette (px image pièce)
lm = np.zeros((718, 851), np.float32); cv2.circle(lm, (697, 238), 138, 1.0, -1, cv2.LINE_AA)
LENS_MASK = lm
CFG = {
    '1_base_mains': dict(app=0.25, lock=0.85, off=(60, 760), rot=-14, yaw=0),
    '3_canon':     dict(app=0.50, lock=1.45, off=(-560, -250), rot=24, yaw=60),
    '4_rail':      dict(app=0.65, lock=2.05, off=(-330, 250), rot=-30, yaw=-55),
    '2_lunette':   dict(app=0.80, lock=T_LOCK, off=(-430, -330), rot=16, yaw=45),
}
SNAP = 0.16

def float_state(k, t):
    c = CFG[k]; fx, fy = c['off']; ph = (hash(k) % 7) * 0.9
    return dict(dx=fx + math.cos(t * 1.7 + ph) * 16, dy=fy + math.sin(t * 2.3 + ph) * 20,
                rot=c['rot'] + math.sin(t * 1.3 + ph) * 10, yaw=c['yaw'] * math.cos(t * 1.9 + ph), sc=1.0)

def piece_state(k, t):
    c = CFG[k]
    if t < c['app']: return None
    a = smooth((t - c['app']) / 0.25)
    if k == '1_base_mains':
        u = ease_out((t - c['app']) / (c['lock'] - c['app']))
        return dict(dx=60 * (1 - u), dy=760 * (1 - u), rot=-14 * (1 - u), yaw=0, sc=1, a=1, glow=1 - 0.7 * u)
    if k == '2_lunette':
        if T_DIVE0 <= t < T_PORTAL:          # la lunette se place devant la caméra : plongée dans la lentille
            u = (t - T_DIVE0) / (T_PORTAL - T_DIVE0)
            st = float_state(k, T_DIVE0); e = smooth(min(1, u * 1.6))
            sc = 1 + 9.0 * ease_in(u) * 1.0 + 0.4 * e
            return dict(lens=True, u=u, e=e, base=st, sc=sc, rot=st['rot'] * (1 - e), yaw=st['yaw'] * (1 - e), a=1, glow=1)
        if T_PORTAL <= t < T_BACK: return None
        if t >= T_BACK:                      # elle revient de derrière la caméra et se clipse
            u = (t - T_BACK) / (T_LOCK - T_BACK)
            if u >= 1: return dict(dx=0, dy=0, rot=0, yaw=0, sc=1, a=1, glow=max(0, 1 - (t - T_LOCK) / 0.35))
            e = ease_in(u)
            return dict(dx=(-200) * (1 - e), dy=(-520) * (1 - e), rot=40 * (1 - e), yaw=70 * (1 - e) * math.cos(u * 6), sc=1 + 2.2 * (1 - ease_out(u)), a=min(1, u * 5), glow=1)
    t0 = c['lock'] - SNAP
    if t < t0:
        st = float_state(k, t); st.update(sc=0.82 + 0.18 * a, a=a, glow=1.0); return st
    if t >= c['lock']: return dict(dx=0, dy=0, rot=0, yaw=0, sc=1, a=1, glow=max(0, 1 - (t - c['lock']) / 0.35))
    u = ease_in((t - t0) / SNAP); st = float_state(k, t0)
    return dict(dx=st['dx'] * (1 - u), dy=st['dy'] * (1 - u), rot=st['rot'] * (1 - u), yaw=st['yaw'] * (1 - u), sc=1, a=1, glow=1)

def piece_matrix(k, st):
    yaw = math.radians(st['yaw']); r = math.radians(st['rot'])
    sx = max(0.3, math.cos(yaw)) * S * st['sc']; sy = S * st['sc']
    R = np.array([[math.cos(r), -math.sin(r)], [math.sin(r), math.cos(r)]]) @ np.diag([sx, sy])
    R[0, 1] += math.sin(yaw) * 0.18 * S * st['sc']
    if st.get('lens'):                       # ancre = centre du verre, qui va au centre de l'écran
        b = st['base']; cx, cy = CEN[k]
        p_float = np.array([GX + cx * S + b['dx'], GY + cy * S + b['dy']]) + (np.array(LENS[:2]) - [cx, cy]) * S
        dst = p_float * (1 - st['e']) + np.array([W / 2, H * 0.55]) * st['e']
        anchor = np.array(LENS[:2])
    else:
        cx, cy = CEN[k]; anchor = np.array([cx, cy])
        dst = np.array([GX + cx * S + st['dx'], GY + cy * S + st['dy']])
    t = dst - R @ anchor
    return np.hstack([R, t[:, None]]).astype(np.float32), yaw

def shade(rgba, yaw, t):
    """épaisseur (extrusion) + reflet métallique qui balaye la pièce"""
    al = rgba[..., 3]
    out = np.zeros_like(rgba)
    th = int(4 + 14 * abs(math.sin(yaw)))
    dxs = (1 if math.sin(yaw) >= 0 else -1)
    for j in range(th, 0, -2):                # tranches arrière, plus sombres
        M = np.float32([[1, 0, dxs * j], [0, 1, j * 0.35]])
        sl = cv2.warpAffine(rgba, M, (W, H))
        f = 0.22 + 0.12 * (1 - j / max(th, 1))
        a = sl[..., 3:4] / 255
        out[..., :3] = out[..., :3] * (1 - a) + sl[..., :3] * f * a
        out[..., 3:4] = np.maximum(out[..., 3:4], sl[..., 3:4])
    a = al[..., None] / 255
    # reflet : bande diagonale qui se déplace avec le temps et le lacet
    pos = (math.sin(t * 2.1 + yaw * 2) * 0.5 + 0.5) * (W + H)
    band = np.exp(-((xx + yy * 0.6 - pos) / 90) ** 2)[..., None] * 0.45
    col = rgba[..., :3] * (1 + band) + band * 120
    out[..., :3] = out[..., :3] * (1 - a) + col * a
    out[..., 3:4] = np.maximum(out[..., 3:4], rgba[..., 3:4])
    return out

def render_pieces(t):
    acc = np.zeros((H, W, 4), np.float32); glow = np.zeros((H, W), np.float32); lens = None
    for k in PN:
        st = piece_state(k, t)
        if st is None: continue
        st2 = piece_state(k, t - 1 / FPS)
        n = 1
        if st2 is not None and not st.get('lens') and not st2.get('lens'):
            if abs(st['dx'] - st2['dx']) + abs(st['dy'] - st2['dy']) > 6: n = 5
        lay = np.zeros((H, W, 4), np.float32)
        for j in range(n):
            s = piece_state(k, t - j / FPS / max(1, n - 1)) if n > 1 else st
            M, yaw = piece_matrix(k, s or st)
            lay += cv2.warpAffine(P[k], M, (W, H), flags=cv2.INTER_LINEAR)
        lay /= n
        M, yaw = piece_matrix(k, st)
        if st.get('lens'):
            lens = cv2.warpAffine(LENS_MASK, M, (W, H), flags=cv2.INTER_LINEAR)
            lay[..., 3] *= (1 - lens)        # le verre devient une fenêtre vers la map 2
        lay[..., 3] *= st['a']
        lay = shade(lay, yaw, t)
        a = lay[..., 3:4] / 255
        acc[..., :3] = acc[..., :3] * (1 - a) + lay[..., :3] * a
        acc[..., 3:4] = acc[..., 3:4] + (255 - acc[..., 3:4]) * a
        if st['glow'] > 0.01:
            al = lay[..., 3]
            edge = cv2.dilate(al, np.ones((5, 5), np.uint8)) - cv2.erode(al, np.ones((3, 3), np.uint8))
            glow += np.clip(edge, 0, 255) / 255 * st['glow']
    return acc, glow, lens

# ---------------------------------------------------------------- étincelles (à chaque emboîtement)
SPK = []
rr = np.random.default_rng(4)
for k in ['3_canon', '4_rail', '2_lunette']:
    cx, cy = CEN[k]; p = (GX + cx * S, GY + cy * S); n = 70 if k == '2_lunette' else 40
    for _ in range(n):
        a = rr.uniform(0, 2 * np.pi); v = rr.uniform(300, 1400) * (1.4 if k == '2_lunette' else 1)
        SPK.append((CFG[k]['lock'], p[0] + rr.normal(0, 30), p[1] + rr.normal(0, 30), math.cos(a) * v, math.sin(a) * v - 200, rr.uniform(0.2, 0.45)))
def sparks(t):
    lay = np.zeros((H, W), np.float32); ring = np.zeros((H, W), np.float32)
    for t0, x, y, vx, vy, life in SPK:
        dt = t - t0
        if dt < 0 or dt > life: continue
        f = 1 - dt / life
        x1, y1 = x + vx * dt, y + vy * dt + 900 * dt * dt
        x0, y0 = x1 - vx * 0.025, y1 - (vy + 1800 * dt) * 0.025
        cv2.line(lay, (int(x0), int(y0)), (int(x1), int(y1)), float(f), 2, cv2.LINE_AA)
    for k in ['3_canon', '4_rail', '2_lunette']:
        dt = t - CFG[k]['lock']
        if 0 <= dt < 0.3:
            cx, cy = CEN[k]; e = dt / 0.3
            cv2.circle(ring, (int(GX + cx * S), int(GY + cy * S)), int(40 + 520 * ease_out(e) * (1.6 if k == '2_lunette' else 1)), float(1 - e), 4, cv2.LINE_AA)
    g = lay + ring
    return cv2.GaussianBlur(g, (0, 0), 1.2) * 1.6 + cv2.GaussianBlur(g, (0, 0), 8) * 1.8

# ---------------------------------------------------------------- impacts
def shake_at(t):
    v = 0
    for t0, a in [(CFG['1_base_mains']['lock'], 6), (CFG['3_canon']['lock'], 10), (CFG['4_rail']['lock'], 10), (T_LOCK, 26), (KILL_OUT, 36)]:
        if t >= t0: v += a * math.exp(-(t - t0) / 0.07)
    return v
RRv = np.sqrt(((xx - W / 2) / W) ** 2 + ((yy - H / 2) / H) ** 2)
VIG = (1 - 0.3 * np.clip((RRv - 0.3) / 0.45, 0, 1) ** 1.5)[..., None]
def grade(o, t):
    L = o.mean(2, keepdims=True); o = L + (o - L) * 1.14
    o = np.clip((o - 6) * 1.07, 0, 255) * VIG
    if t >= KILL_OUT and t < KILL_OUT + 0.4:   # punch au tir : contraste et teinte chaude, pas de blanc
        k = math.exp(-(t - KILL_OUT) / 0.09)
        o = np.clip((o - 128) * (1 + 0.35 * k) + 128, 0, 255) * (1 + np.float32([-0.08, 0.0, 0.12]) * k)
    return o

def render(t):
    if t < T_FREEZE:
        src = t if t < T_RAMP else T_RAMP + (t - T_RAMP) * 0.4
        bg = frame_crop(A[min(len(A) - 1, int(src * FPS))], 1.0).astype(np.float32)
    elif t < T_PORTAL:
        v, e = map1_view(t)
        bg = speed_lines(zoom_blur(v, 0.10 * e + 0.01), smooth((t - T_FREEZE) / 0.6))
    elif t < T_LOCK:
        v, e = map2_view(t)
        bg = speed_lines(zoom_blur(v, 0.07 * e), e)
    else:
        bg = frame_crop(B[min(len(B) - 1, int((b_src(t) - 1.8) * FPS))], 0.0).astype(np.float32)
        if abs(t - KILL_OUT) < 0.3:
            k = math.exp(-abs(t - KILL_OUT) / 0.08)
            bg = zoom_blur(zoom(bg, 1 + 0.12 * k), 0.10 * k)
    o = bg.astype(np.float32)
    if t < T_LOCK + 0.03:
        lay, glow, lens = render_pieces(t)
        if lens is not None:                 # dans le verre : la map 2 (réfractée), avec un liseré cyan
            v2, _ = map2_view(T_PORTAL)
            cx, cy = W / 2, H * 0.55
            ref = cv2.remap(v2, (cx + (xx - cx) * 0.92).astype(np.float32), (cy + (yy - cy) * 0.92).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            b_, g_, r_ = cv2.split(ref.astype(np.float32))
            r_ = cv2.warpAffine(r_, np.float32([[1.01, 0, -W * 0.005], [0, 1.01, -H * 0.005]]), (W, H), borderMode=cv2.BORDER_REFLECT)
            ref = cv2.merge([b_, g_, r_])
            m = lens[..., None]
            o = o * (1 - m) + ref * m
            rim = cv2.dilate(lens, np.ones((7, 7), np.uint8)) - lens
            glow += rim * 2
        a = lay[..., 3:4] / 255
        o = o * (1 - a) + lay[..., :3] * a
        gl = cv2.GaussianBlur(glow, (0, 0), 3) * 2.2 + cv2.GaussianBlur(glow, (0, 0), 12) * 2.5
        o += gl[..., None] * np.float32([255, 230, 140]) * 0.55
    o += sparks(t)[..., None] * np.float32([255, 235, 170])
    o = grade(o, t)
    sh = shake_at(t)
    if sh > 0.5:
        M = np.float32([[1.03, 0, -W * 0.015 + sh * math.sin(t * 91)], [0, 1.03, -H * 0.015 + sh * math.cos(t * 77)]])
        o = cv2.warpAffine(o, M, (W, H), borderMode=cv2.BORDER_REFLECT)
        if sh > 4:
            c = sh * 0.35; b_, g_, r_ = cv2.split(o)
            b_ = cv2.warpAffine(b_, np.float32([[1, 0, -c], [0, 1, 0]]), (W, H), borderMode=cv2.BORDER_REFLECT)
            r_ = cv2.warpAffine(r_, np.float32([[1, 0, c], [0, 1, 0]]), (W, H), borderMode=cv2.BORDER_REFLECT)
            o = cv2.merge([b_, g_, r_])
    return np.clip(o, 0, 255).astype(np.uint8)

if ONLY:
    for t in ONLY: cv2.imwrite(f'tst/t{t:.2f}.jpg', cv2.resize(render(t), (960, 540)))
    sys.exit()
if TEST:
    for f in range(0, N, 15): cv2.imwrite(f'tst/{f:04d}.jpg', cv2.resize(render(f / FPS), (640, 360)))
    sys.exit()
out = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
                        '-c:v', 'libx264', '-preset', 'slow', '-crf', '17', '-pix_fmt', 'yuv420p', 'video3.mp4'], stdin=subprocess.PIPE)
for f in range(N): out.stdin.write(render(f / FPS).tobytes())
out.stdin.close(); out.wait()

# ---------------------------------------------------------------- son
SR = 48000
def aud(path, t0, t1):
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-ss', str(t0), '-t', str(t1 - t0), '-i', path, '-vn', '-ac', '2', '-ar', str(SR), '-f', 'f32le', '-'], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, 2).copy()
sec = lambda x: int(round(x * SR))
aA = aud('A.mov', 0, 0.6); aB = aud('B.mov', JUMP, 4.75)
i0, i1 = sec(SLOW_A - JUMP), sec(SLOW_B - JUMP)
seg = aB[i0:i1]; n2 = int(len(seg) / SLOW)
slow = np.stack([np.interp(np.linspace(0, len(seg) - 1, n2), np.arange(len(seg)), seg[:, c]) for c in range(2)], 1).astype(np.float32)
aB2 = np.concatenate([aB[:i0], slow, aB[i1:]])
Y = np.zeros((sec(DUR) + SR, 2), np.float32)
fa = np.ones(len(aA)); k0 = sec(T_RAMP); fa[k0:] = np.linspace(1, 0, len(aA) - k0)
Y[:len(aA)] += aA * fa[:, None] * 0.8
Y[sec(T_LOCK):sec(T_LOCK) + len(aB2)] += aB2[:len(Y) - sec(T_LOCK)] * 0.95
rng = np.random.default_rng(5)
def bp(x, lo, hi): b, a = signal.butter(2, [lo / (SR / 2), hi / (SR / 2)], 'band'); return signal.lfilter(b, a, x)
def st2(m, p=0.0): return np.stack([m * math.sqrt((1 - p) / 2), m * math.sqrt((1 + p) / 2)], 1).astype(np.float32)
def put(clip, at):
    i = sec(at); j = min(len(Y), i + len(clip)); Y[i:j] += clip[:j - i]
def whoosh(d, g=0.35, up=True):
    n = sec(d); x = rng.standard_normal(n); y = np.zeros(n); blk = 512
    for b in range(0, n, blk):
        u = b / n; fq = (300 + 3500 * u) if up else (3800 - 3400 * u)
        bb, aa = signal.butter(2, [max(60, fq * 0.6) / (SR / 2), min(20000, fq * 1.6) / (SR / 2)], 'band'); y[b:b + blk] = signal.lfilter(bb, aa, x[b:b + blk])
    tt = np.linspace(0, 1, n); e = (tt ** 2 if up else (1 - tt) ** 1.5) * np.clip(tt / 0.04, 0, 1)
    return st2(y / (np.abs(y).max() + 1e-6) * e * g)
def wind(d, g=0.3):
    n = sec(d); t = np.arange(n) / SR
    y = bp(rng.standard_normal(n), 150, 1200) * (0.6 + 0.4 * np.sin(2 * np.pi * 0.7 * t)) * np.clip(t / 0.3, 0, 1) * np.clip((d - t) / 0.2, 0, 1)
    return st2(y / np.abs(y).max() * g)
def sub(d, g=0.4):
    n = sec(d); t = np.arange(n) / SR
    return st2(np.sin(2 * np.pi * 40 * t) * (t / d) ** 2 * np.clip((d - t) / 0.05, 0, 1) * g)
def click(g=0.5, f=2800):
    n = sec(0.12); t = np.arange(n) / SR
    y = bp(rng.standard_normal(n), 1500, 9000) * np.exp(-t * 120) + np.sin(2 * np.pi * f * t) * np.exp(-t * 70) * 0.5 + np.sin(2 * np.pi * 180 * t) * np.exp(-t * 40) * 0.6
    return st2(y / np.abs(y).max() * g)
def clunk(g=0.8):
    n = sec(0.9); t = np.arange(n) / SR
    y = np.sin(2 * np.pi * np.cumsum(90 * np.exp(-t * 5) + 40) / SR) * np.exp(-t * 6) + bp(rng.standard_normal(n), 800, 8000) * np.exp(-t * 50) * 0.8
    y += sum(np.sin(2 * np.pi * f * t) * np.exp(-t * d) for f, d in ((3150, 7), (4720, 9), (6890, 12))) * 0.25
    return st2(np.tanh(y * 1.5) * g)
def boom(g=0.8):
    n = sec(1.4); t = np.arange(n) / SR
    y = np.sin(2 * np.pi * np.cumsum(55 * np.exp(-t * 1.5) + 28) / SR) * np.exp(-t * 2.5) + bp(rng.standard_normal(n), 100, 3000) * np.exp(-t * 35) * 0.5
    return st2(np.tanh(y * 1.6) * g)
def glassy(d, g=0.25):
    n = sec(d); t = np.arange(n) / SR
    y = sum(np.sin(2 * np.pi * f * t * (1 + 0.5 * t / d)) for f in (880, 1320, 1760)) * np.clip(t / 0.05, 0, 1) * np.exp(-t * 2)
    return st2(y / 3 * g)
put(whoosh(0.5, 0.3), 0.1); put(click(0.35, 1800), CFG['1_base_mains']['lock'] - 0.01)
put(wind(T_LOCK - T_FREEZE, 0.3), T_FREEZE)
put(whoosh(T_PORTAL - T_FREEZE, 0.45), T_FREEZE); put(glassy(0.6, 0.22), T_PORTAL - 0.25)
put(whoosh(T_LOCK - T_PORTAL, 0.4, False), T_PORTAL); put(sub(T_LOCK - T_PORTAL, 0.35), T_PORTAL)
for k in ['3_canon', '4_rail', '2_lunette']: put(whoosh(0.35, 0.18, False), CFG[k]['app'])
for k in ['3_canon', '4_rail']:
    put(whoosh(SNAP + 0.05, 0.25), CFG[k]['lock'] - SNAP - 0.05); put(click(0.6), CFG[k]['lock'] - 0.005)
put(whoosh(T_LOCK - T_BACK, 0.35), T_BACK); put(clunk(0.85), T_LOCK - 0.005)
put(boom(0.8), KILL_OUT - 0.01)
pk = np.abs(Y).max()
if pk > 0.98: Y = np.tanh(Y / pk * 1.3) * 0.96
with wave.open('audio3.wav', 'wb') as wf:
    wf.setnchannels(2); wf.setsampwidth(2); wf.setframerate(SR); wf.writeframes((np.clip(Y, -1, 1) * 32767).astype(np.int16).tobytes())
subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', 'video3.mp4', '-i', 'audio3.wav', '-map', '0:v', '-map', '1:a', '-shortest', '-c:v', 'copy',
                '-c:a', 'aac', '-b:a', '320k', '-movflags', '+faststart', 'Transition_Sniper_3D_v3.mp4'], check=True)
print('DONE')
