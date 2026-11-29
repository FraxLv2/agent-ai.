# Transition « assemblage du sniper » : map 1 (mains vides) -> pièces qui volent et s'emboîtent
# -> passage sur la map 2 -> la lunette se clipse (flash) -> kill au ralenti.
import subprocess, math, wave, sys
import numpy as np, cv2
from scipy import signal

W, H, FPS = 1920, 1080, 60
TEST = '--test' in sys.argv

def read(path, t0, t1):
    w, h = 2508 if 'A' in path else 2556, 956 if 'A' in path else 962
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-ss', str(t0), '-t', str(t1 - t0), '-i', path, '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'],
                         capture_output=True, check=True).stdout
    a = np.frombuffer(raw, np.uint8)
    n = len(a) // (w * h * 3)
    return a[:n * w * h * 3].reshape(n, h, w, 3)

A = read('A.mov', 0.0, 0.8)
B = read('B.mov', 1.8, 4.75)
print('frames', len(A), len(B), flush=True)

def frame_crop(im, zoom_top):
    """recadrage 16:9 ; zoom_top=1 : on ne garde que le haut (l'arme du jeu sort de l'image)"""
    h, w = im.shape[:2]
    ch = h * (1 - 0.34 * zoom_top)
    cw = ch * 16 / 9
    x0 = (w - cw) / 2; y0 = 0 if zoom_top > 0 else (h - ch) / 2
    y0 = (h - ch) / 2 * (1 - zoom_top)
    M = np.float32([[W / cw, 0, -x0 * W / cw], [0, H / ch, -y0 * H / ch]])
    o = cv2.warpAffine(im, M, (W, H), flags=cv2.INTER_CUBIC)
    b = cv2.GaussianBlur(o, (0, 0), 1.1)
    return cv2.addWeighted(o, 1.4, b, -0.4, 0)

def zoom(img, s, cx=W / 2, cy=H / 2):
    M = np.float32([[s, 0, cx * (1 - s)], [0, s, cy * (1 - s)]])
    return cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

def zoom_blur(img, amt, n=8):
    if amt < 0.003: return img
    acc = np.zeros_like(img, np.float32)
    for k in range(n): acc += zoom(img, 1 + amt * k / (n - 1))
    return (acc / n).astype(np.uint8)

# ---------------------------------------------------------------- pièces
PN = ['1_base_mains', '3_canon', '4_rail', '2_lunette']
P = {k: cv2.imread(f'sniper_{k}.png', cv2.IMREAD_UNCHANGED).astype(np.float32) for k in PN}
S = 1.30                                   # échelle de l'arme assemblée
GX, GY = W - 851 * S + 30, H - 718 * S + 70  # position (coin haut gauche) de l'arme assemblée
CEN = {}
for k, im in P.items():
    ys, xs = np.nonzero(im[..., 3] > 20); CEN[k] = (xs.mean(), ys.mean())

def ease_in(u): u = min(max(u, 0), 1); return u ** 3
def ease_out(u): u = min(max(u, 0), 1); return 1 - (1 - u) ** 3
def smooth(u): u = min(max(u, 0), 1); return u * u * (3 - 2 * u)

# temps (sortie) : apparition, emboîtement ; position flottante (px écran, relative), rotation, lacet 3D
T_LOCK = 3.40
CFG = {
    '1_base_mains': dict(app=0.25, lock=0.85, off=(60, 760), rot=-14, yaw=0, mode='rise'),
    '3_canon':     dict(app=0.55, lock=1.60, off=(-560, -250), rot=24, yaw=55),
    '4_rail':      dict(app=0.70, lock=2.50, off=(-330, 260), rot=-30, yaw=-50),
    '2_lunette':   dict(app=0.85, lock=T_LOCK, off=(-430, -330), rot=16, yaw=40),
}
DUR_SNAP = 0.16

def piece_state(k, t):
    c = CFG[k]
    if t < c['app']: return None
    fx, fy = c['off']; ph = hash(k) % 7
    if c.get('mode') == 'rise':
        u = ease_out((t - c['app']) / (c['lock'] - c['app']))
        return dict(dx=fx * (1 - u), dy=fy * (1 - u), rot=c['rot'] * (1 - u), yaw=0, sc=1, a=1, glow=1 - u * 0.7, locked=u >= 1)
    a = smooth((t - c['app']) / 0.25)
    t0 = c['lock'] - DUR_SNAP
    # flottement : petite dérive + rotation lente + lacet
    bob = math.sin(t * 2.3 + ph) * 18; bx = math.cos(t * 1.7 + ph) * 14
    yaw = c['yaw'] * math.cos(t * 1.9 + ph)
    rot = c['rot'] + math.sin(t * 1.3 + ph) * 8
    sc = 0.82 + 0.18 * a
    if t < t0:
        return dict(dx=fx + bx, dy=fy + bob, rot=rot, yaw=yaw, sc=sc, a=a, glow=1.0, locked=False)
    u = ease_in((t - t0) / DUR_SNAP)               # emboîtement : accélère et claque
    bob0 = math.sin(t0 * 2.3 + ph) * 18; bx0 = math.cos(t0 * 1.7 + ph) * 14
    yaw0 = c['yaw'] * math.cos(t0 * 1.9 + ph); rot0 = c['rot'] + math.sin(t0 * 1.3 + ph) * 8
    if u >= 1:
        return dict(dx=0, dy=0, rot=0, yaw=0, sc=1, a=1, glow=max(0, 1 - (t - c['lock']) / 0.35), locked=True)
    return dict(dx=(fx + bx0) * (1 - u), dy=(fy + bob0) * (1 - u), rot=rot0 * (1 - u), yaw=yaw0 * (1 - u),
                sc=1, a=1, glow=1, locked=False)

def warp_piece(k, st):
    im = P[k]; cx, cy = CEN[k]
    yaw = math.radians(st['yaw'])
    sx = max(0.3, math.cos(yaw)) * S * st['sc']; sy = S * st['sc']
    r = math.radians(st['rot'])
    # rotation 2D + compression horizontale (rotation 3D simulée) autour du centre de la pièce
    R = np.array([[math.cos(r), -math.sin(r)], [math.sin(r), math.cos(r)]]) @ np.diag([sx, sy])
    R[0, 1] += math.sin(yaw) * 0.18 * S                       # léger cisaillement = perspective
    dst_c = np.array([GX + cx * S + st['dx'], GY + cy * S + st['dy']])
    t = dst_c - R @ np.array([cx, cy])
    M = np.hstack([R, t[:, None]]).astype(np.float32)
    return cv2.warpAffine(im, M, (W, H), flags=cv2.INTER_LINEAR)

def render_pieces(t, dt_blur):
    """calque RGBA (float) des pièces + lueur, avec flou de mouvement par sous-échantillons"""
    acc = np.zeros((H, W, 4), np.float32); glow = np.zeros((H, W), np.float32)
    for k in PN:
        st = piece_state(k, t)
        if st is None: continue
        st2 = piece_state(k, t - dt_blur)
        moving = st2 is not None and (abs(st['dx'] - st2['dx']) + abs(st['dy'] - st2['dy']) > 6)
        n = 5 if moving else 1
        lay = np.zeros((H, W, 4), np.float32)
        for j in range(n):
            s = piece_state(k, t - dt_blur * j / max(1, n - 1) * (1 if moving else 0)) or st
            lay += warp_piece(k, s)
        lay /= n
        lay[..., 3] *= st['a']
        # composition (par-dessus)
        a = lay[..., 3:4] / 255
        acc[..., :3] = acc[..., :3] * (1 - a) + lay[..., :3] * a
        acc[..., 3:4] = acc[..., 3:4] + (255 - acc[..., 3:4]) * a
        if st['glow'] > 0.01:
            al = lay[..., 3]
            edge = cv2.dilate(al, np.ones((5, 5), np.uint8)) - cv2.erode(al, np.ones((3, 3), np.uint8))
            glow += np.clip(edge, 0, 255) / 255 * st['glow']
    return acc, glow


# ---------------------------------------------------------------- vol 3D entre les deux maps
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
import onnxruntime as ort
sess = ort.InferenceSession('../models/midas_small.onnx')
def depth(img):
    x = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    x = (x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    d = sess.run(None, {'0': x.transpose(2, 0, 1)[None].astype(np.float32)})[0][0]
    d = (d - np.percentile(d, 1)) / (np.percentile(d, 99) - np.percentile(d, 1) + 1e-6)
    d = cv2.resize(np.clip(d, 0, 1), (W, H), interpolation=cv2.INTER_CUBIC)
    return cv2.GaussianBlur(d.astype(np.float32), (0, 0), 9)

T_RAMP, T_FREEZE, T_SWAP = 0.30, 0.62, 2.05     # ralenti -> figé -> on traverse vers la map 2
A_FREEZE = 0.30 + (T_FREEZE - T_RAMP) * 0.4     # temps source de l'image figée de la map 1
FA = frame_crop(A[int(A_FREEZE * FPS)], 1.0); DA = depth(FA)
JUMP = 3.95
FB = frame_crop(B[int((3.30 - 1.8) * FPS)], 1.0); DB = depth(FB)

def fly(img, dep, zoomf, up, side, roll):
    """caméra virtuelle : avance (zoom selon la profondeur), monte, glisse ; inverse par remap"""
    d = dep - 0.35
    cx, cy = W / 2, H * 0.55
    z = zoomf * (1 + 0.55 * (zoomf - 1) * d)
    qx = xx - cx - side * d; qy = yy - cy - up * d
    cr, sr = math.cos(roll), math.sin(roll)
    rx = qx * cr + qy * sr; ry = -qx * sr + qy * cr
    mx = (cx + rx / z).astype(np.float32); my = (cy + ry / z).astype(np.float32)
    return cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

rngs = np.random.default_rng(9)
SL = [(rngs.uniform(0, 2 * np.pi), rngs.uniform(0.15, 1.0), rngs.uniform(0.3, 1)) for _ in range(140)]
def speed_lines(img, k):
    if k < 0.02: return img
    lay = np.zeros((H, W), np.float32)
    for a, r0, g in SL:
        r1 = r0 * W * 0.9; r2 = r1 + (80 + 420 * k) * g
        p1 = (int(W / 2 + math.cos(a) * r1), int(H * 0.55 + math.sin(a) * r1 * 0.6))
        p2 = (int(W / 2 + math.cos(a) * r2), int(H * 0.55 + math.sin(a) * r2 * 0.6))
        cv2.line(lay, p1, p2, float(g * k), 2, cv2.LINE_AA)
    lay = cv2.GaussianBlur(lay, (0, 0), 1.2)
    return img + lay[..., None] * 200

SLOW_A, SLOW_B, SLOW = 4.05, 4.32, 0.33
KILL_SRC = 4.22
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

def shake_at(t):
    v = 0
    for t0, a in [(CFG['1_base_mains']['lock'], 6), (CFG['3_canon']['lock'], 9), (CFG['4_rail']['lock'], 9), (T_LOCK, 24), (KILL_OUT, 34)]:
        if t >= t0: v += a * math.exp(-(t - t0) / 0.07)
    return v
def flash_at(t):
    f = 0
    if t >= T_LOCK - 0.06: f += 0.95 * math.exp(-max(0, t - T_LOCK) / 0.07) * min(1, (t - T_LOCK + 0.06) / 0.06)
    if t >= KILL_OUT: f += 0.7 * math.exp(-(t - KILL_OUT) / 0.06)
    for k in ['3_canon', '4_rail']:
        if t >= CFG[k]['lock']: f += 0.22 * math.exp(-(t - CFG[k]['lock']) / 0.05)
    if abs(t - T_SWAP) < 0.12: f += 0.5 * (1 - abs(t - T_SWAP) / 0.12) ** 2
    return min(f, 1.0)

RR = np.sqrt(((xx - W / 2) / W) ** 2 + ((yy - H / 2) / H) ** 2)
VIG = (1 - 0.3 * np.clip((RR - 0.3) / 0.45, 0, 1) ** 1.5)[..., None]
def grade(o):
    L = o.mean(2, keepdims=True); o = L + (o - L) * 1.12
    return np.clip((o - 6) * 1.06, 0, 255) * VIG

out = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
                        '-c:v', 'libx264', '-preset', 'slow', '-crf', '17', '-pix_fmt', 'yuv420p', 'video.mp4'], stdin=subprocess.PIPE)
for f in range(N):
    t = f / FPS
    if TEST and f % 15: continue
    if t < T_FREEZE:                                   # course puis ralenti jusqu'à l'arrêt
        src = t if t < T_RAMP else T_RAMP + (t - T_RAMP) * 0.4
        bg = frame_crop(A[min(len(A) - 1, int(src * FPS))], 1.0)
    elif t < T_SWAP:                                   # envol au-dessus de la map 1
        u = (t - T_FREEZE) / (T_SWAP - T_FREEZE)
        e = u ** 2.2
        bg = fly(FA, DA, 1 + 1.6 * e, -420 * smooth(u), 260 * e, math.radians(-6) * smooth(u))
        bg = zoom_blur(bg, 0.12 * e + 0.01)
        bg = speed_lines(bg.astype(np.float32), smooth(u)).clip(0, 255).astype(np.uint8)
    elif t < T_LOCK:                                   # arrivée et descente sur la map 2
        u = (t - T_SWAP) / (T_LOCK - T_SWAP)
        e = (1 - u) ** 2.4
        bg = fly(FB, DB, 1 + 1.4 * e, 380 * e, -240 * e, math.radians(5) * e)
        bg = zoom_blur(bg, 0.12 * e)
        bg = speed_lines(bg.astype(np.float32), e).clip(0, 255).astype(np.uint8)
    else:                                              # la lunette est montée : visée et tir
        si = min(len(B) - 1, int((b_src(t) - 1.8) * FPS))
        bg = frame_crop(B[si], 0.0)
        if abs(t - KILL_OUT) < 0.25:
            k = math.exp(-abs(t - KILL_OUT) / 0.08)
            bg = zoom_blur(zoom(bg, 1 + 0.10 * k), 0.08 * k)
    o = bg.astype(np.float32)
    if t < T_LOCK + 0.03:
        lay, glow = render_pieces(t, 1 / FPS)
        a = lay[..., 3:4] / 255
        o = o * (1 - a) + lay[..., :3] * a
        g = cv2.GaussianBlur(glow, (0, 0), 3) * 2.2 + cv2.GaussianBlur(glow, (0, 0), 12) * 2.5
        o += g[..., None] * np.float32([255, 230, 140]) * 0.55
    o = grade(o)
    fl = flash_at(t)
    if fl > 0.005: o = o * (1 - fl) + 255 * fl
    sh = shake_at(t)
    if sh > 0.5:
        M = np.float32([[1.03, 0, -W * 0.015 + sh * math.sin(t * 91)], [0, 1.03, -H * 0.015 + sh * math.cos(t * 77)]])
        o = cv2.warpAffine(o, M, (W, H), borderMode=cv2.BORDER_REFLECT)
        if sh > 4:
            c = sh * 0.35; b_, g_, r_ = cv2.split(o)
            b_ = cv2.warpAffine(b_, np.float32([[1, 0, -c], [0, 1, 0]]), (W, H), borderMode=cv2.BORDER_REFLECT)
            r_ = cv2.warpAffine(r_, np.float32([[1, 0, c], [0, 1, 0]]), (W, H), borderMode=cv2.BORDER_REFLECT)
            o = cv2.merge([b_, g_, r_])
    o8 = np.clip(o, 0, 255).astype(np.uint8)
    if TEST: cv2.imwrite(f'tst/{f:04d}.jpg', cv2.resize(o8, (640, 360)))
    else: out.stdin.write(o8.tobytes())
out.stdin.close(); out.wait()
if TEST: sys.exit()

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
def st(m, p=0.0): return np.stack([m * math.sqrt((1 - p) / 2), m * math.sqrt((1 + p) / 2)], 1).astype(np.float32)
def put(clip, at):
    i = sec(at); j = min(len(Y), i + len(clip)); Y[i:j] += clip[:j - i]
def whoosh(d, g=0.35, up=True):
    n = sec(d); x = rng.standard_normal(n); y = np.zeros(n); blk = 512
    for b in range(0, n, blk):
        u = b / n; fq = (300 + 3500 * u) if up else (3800 - 3400 * u)
        bb, aa = signal.butter(2, [max(60, fq * 0.6) / (SR / 2), min(20000, fq * 1.6) / (SR / 2)], 'band'); y[b:b + blk] = signal.lfilter(bb, aa, x[b:b + blk])
    tt = np.linspace(0, 1, n); e = (tt ** 2 if up else (1 - tt) ** 1.5) * np.clip(tt / 0.04, 0, 1)
    return st(y / (np.abs(y).max() + 1e-6) * e * g)
def wind(d, g=0.3):
    n = sec(d); t = np.arange(n) / SR
    y = bp(rng.standard_normal(n), 150, 1200) * (0.6 + 0.4 * np.sin(2 * np.pi * 0.7 * t)) * np.clip(t / 0.3, 0, 1) * np.clip((d - t) / 0.2, 0, 1)
    return st(y / np.abs(y).max() * g)
def sub(d, g=0.4):
    n = sec(d); t = np.arange(n) / SR
    return st(np.sin(2 * np.pi * 40 * t) * (t / d) ** 2 * np.clip((d - t) / 0.05, 0, 1) * g)
def click(g=0.5, f=2800):
    n = sec(0.12); t = np.arange(n) / SR
    y = bp(rng.standard_normal(n), 1500, 9000) * np.exp(-t * 120) + np.sin(2 * np.pi * f * t) * np.exp(-t * 70) * 0.5 + np.sin(2 * np.pi * 180 * t) * np.exp(-t * 40) * 0.6
    return st(y / np.abs(y).max() * g)
def clunk(g=0.8):
    n = sec(0.9); t = np.arange(n) / SR
    y = np.sin(2 * np.pi * np.cumsum(90 * np.exp(-t * 5) + 40) / SR) * np.exp(-t * 6) + bp(rng.standard_normal(n), 800, 8000) * np.exp(-t * 50) * 0.8
    y += sum(np.sin(2 * np.pi * f * t) * np.exp(-t * d) for f, d in ((3150, 7), (4720, 9), (6890, 12))) * 0.25
    return st(np.tanh(y * 1.5) * g)
def boom(g=0.8):
    n = sec(1.4); t = np.arange(n) / SR
    y = np.sin(2 * np.pi * np.cumsum(55 * np.exp(-t * 1.5) + 28) / SR) * np.exp(-t * 2.5) + bp(rng.standard_normal(n), 100, 3000) * np.exp(-t * 35) * 0.5
    return st(np.tanh(y * 1.6) * g)
put(whoosh(0.5, 0.3), 0.1); put(click(0.35, 1800), CFG['1_base_mains']['lock'] - 0.01)
put(wind(T_LOCK - T_FREEZE, 0.3), T_FREEZE)
put(whoosh(T_SWAP - T_FREEZE, 0.45), T_FREEZE); put(whoosh(T_LOCK - T_SWAP, 0.4, False), T_SWAP)
put(sub(T_LOCK - T_SWAP, 0.35), T_SWAP)
for k in ['3_canon', '4_rail', '2_lunette']: put(whoosh(0.35, 0.18, False), CFG[k]['app'])
for k in ['3_canon', '4_rail']:
    put(whoosh(DUR_SNAP + 0.05, 0.25), CFG[k]['lock'] - DUR_SNAP - 0.05); put(click(0.6), CFG[k]['lock'] - 0.005)
put(whoosh(DUR_SNAP + 0.05, 0.3), T_LOCK - DUR_SNAP - 0.05); put(clunk(0.85), T_LOCK - 0.005)
put(boom(0.8), KILL_OUT - 0.01)
pk = np.abs(Y).max()
if pk > 0.98: Y = np.tanh(Y / pk * 1.3) * 0.96
with wave.open('audio.wav', 'wb') as wf:
    wf.setnchannels(2); wf.setsampwidth(2); wf.setframerate(SR); wf.writeframes((np.clip(Y, -1, 1) * 32767).astype(np.int16).tobytes())
subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', 'video.mp4', '-i', 'audio.wav', '-map', '0:v', '-map', '1:a', '-shortest', '-c:v', 'copy',
                '-c:a', 'aac', '-b:a', '320k', '-movflags', '+faststart', 'Transition_Vol3D_Sniper.mp4'], check=True)
print('DONE')
