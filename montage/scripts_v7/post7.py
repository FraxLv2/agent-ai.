# Effets 3D en post-production à partir des passes couleur + profondeur et de la caméra exportée :
# profondeur de champ, pluie 3D au ralenti (occultée par le décor), éclaboussures au sol,
# particules en suspension, rayons de lumière, éclair, étalonnage froid, grain.
# La première image reste identique à l'image d'origine (effets en fondu d'entrée).
# usage: python3 post7.py RDIR OUTDIR [frames...]
import sys, os, json, math
import numpy as np, cv2

RD, OD = sys.argv[1], sys.argv[2]
os.makedirs(OD, exist_ok=True)
CAM = json.load(open(os.path.join(RD, 'cam.json')))
FR = {c['f']: c for c in CAM['frames']}
FPS = 60
ONLY = [int(x) for x in sys.argv[3:]] if len(sys.argv) > 3 else sorted(FR)
rng = np.random.default_rng(21)
PIV = np.array(CAM['piv'])

def smooth(x): x = min(max(x, 0.0), 1.0); return x * x * (3 - 2 * x)

# ---------------------------------------------------------------- particules du monde
NR = 9000
rain0 = np.stack([rng.uniform(-9, 9, NR), rng.uniform(0.3, 26, NR), rng.uniform(0, 7, NR)], 1) + np.array([PIV[0], 0, 0])
rain_v = np.array([0.9, 0.25, -11.0]) * 0.30            # ralenti cinéma
rain_a = rng.uniform(0.18, 0.55, NR)
NS = 260
spl = np.stack([rng.uniform(-5, 5, NS) + PIV[0], rng.uniform(0.8, 14, NS), np.zeros(NS)], 1)
spl_ph = rng.uniform(0, 1, NS); spl_per = rng.uniform(0.6, 1.1, NS)
ND = 420
dust0 = np.stack([rng.normal(PIV[0], 2.2, ND), rng.uniform(0.8, 12, ND), rng.uniform(0.02, 2.6, ND)], 1)
dust_v = np.stack([rng.normal(0.05, 0.05, ND), rng.normal(0, 0.03, ND), rng.normal(0.02, 0.03, ND)], 1)
dust_a = rng.uniform(0.25, 0.9, ND); dust_ph = rng.uniform(0, 6.28, ND)
dust_col = np.where(rng.random(ND)[:, None] < 0.8, np.array([1.0, 0.95, 0.88]), np.array([1.0, 0.85, 0.6]))   # BGR

def project(P, c, W, H):
    R = np.array(c['rot']); loc = np.array(c['loc'])
    q = (P - loc) @ R                    # coordonnées caméra (x droite, y haut, -z devant)
    z = -q[:, 2]
    f = (W / 2) / math.tan(c['fov'] / 2)
    u = W / 2 + f * q[:, 0] / np.maximum(z, 1e-4); v = H / 2 - f * q[:, 1] / np.maximum(z, 1e-4)
    return u, v, z, f

def lightning(t):
    v = 0.0
    for t0, a in [(4.55, 1.0), (4.68, 0.7), (4.82, 0.45)]:
        if t >= t0: v += a * math.exp(-(t - t0) / 0.05)
    return min(v, 1.4)

def process(fi):
    c = FR[fi]; t = (fi - 1) / FPS
    col = cv2.imread(os.path.join(RD, f'c{fi:04d}.png')).astype(np.float32) / 255
    dep = cv2.imread(os.path.join(RD, f'd{fi:04d}.png'), cv2.IMREAD_UNCHANGED).astype(np.float32)
    dep = (dep[..., 0] if dep.ndim == 3 else dep) / 65535 * 400
    dep[dep <= 0.001] = 400
    H, W = col.shape[:2]; s = W / 1920
    k_in = smooth(t / 1.0)                    # fondu d'entrée des effets (image 1 = original)
    zf = c['focus']
    # --- profondeur de champ
    coc = np.clip(np.abs(1 / dep - 1 / zf) * 3.4 - 0.04, 0, 1) * smooth(t / 1.6)
    if coc.max() > 0.01:
        b1 = cv2.GaussianBlur(col, (0, 0), 2.2 * s); b2 = cv2.GaussianBlur(col, (0, 0), 5.0 * s); b3 = cv2.GaussianBlur(col, (0, 0), 9.0 * s)
        cc = coc[..., None] * 3
        w1 = np.clip(cc, 0, 1); w2 = np.clip(cc - 1, 0, 1); w3 = np.clip(cc - 2, 0, 1)
        col = col * (1 - w1) + b1 * w1; col = col * (1 - w2) + b2 * w2; col = col * (1 - w3) + b3 * w3
    # --- rayons de lumière depuis la trouée du ciel
    sky = (dep > 200).astype(np.float32)[..., None]
    br = np.clip(col.mean(2, keepdims=True) - 0.42, 0, 1) * sky * col
    u_s, v_s, z_s, _ = project(np.array([[-67.0, 286.0, 64.5]]), c, W, H)
    if z_s[0] > 0:
        acc = np.zeros_like(br); n = 14
        for k in range(n):
            sc = 1 + 0.045 * k
            M = np.float32([[sc, 0, u_s[0] * (1 - sc)], [0, sc, v_s[0] * (1 - sc)]])
            acc += cv2.warpAffine(br, M, (W, H)) * (1 - k / n)
        col += acc / n * 0.9 * k_in * (0.85 + 0.15 * math.sin(t * 2.1))
    # --- éclair
    L = lightning(t)
    if L > 0.01:
        col = col * (1 + 0.35 * L) + sky * 0.55 * L * np.float32([1.0, 0.95, 0.9])
    # --- pluie 3D au ralenti
    lay = np.zeros((H, W), np.float32); layn = np.zeros((H, W), np.float32)
    P = rain0 + rain_v * t; P[:, 2] = np.mod(P[:, 2], 7.0)
    P2 = P - rain_v * 0.11                     # traînée (filé de l'obturateur)
    u1, v1, z1, f = project(P, c, W, H); u2, v2, z2, _ = project(P2, c, W, H)
    ok = (z1 > 0.15) & (z2 > 0.15) & (u1 > -20) & (u1 < W + 20) & (v1 > -20) & (v1 < H + 20)
    iu = np.clip(u1.astype(int), 0, W - 1); iv = np.clip(v1.astype(int), 0, H - 1)
    ok &= z1 < dep[iv, iu] * 1.02
    for i in np.nonzero(ok)[0]:
        a = rain_a[i] * min(1.0, 2.5 / z1[i]) * 0.9
        th = 1 if z1[i] > 2.0 else 2
        tgt = layn if z1[i] < 1.2 else lay
        cv2.line(tgt, (int(u1[i] * 4), int(v1[i] * 4)), (int(u2[i] * 4), int(v2[i] * 4)), float(a), th, cv2.LINE_AA, 2)
    lay = cv2.GaussianBlur(lay, (0, 0), 0.5 * s) + cv2.GaussianBlur(layn, (0, 0), 3.5 * s) * 0.7
    # --- éclaboussures (anneaux sur le sol mouillé)
    sl = np.zeros((H, W), np.float32)
    ph = np.mod(t / spl_per + spl_ph, 1.0)
    ang = np.linspace(0, 2 * np.pi, 14)
    for i in range(NS):
        if ph[i] > 0.45: continue
        e = ph[i] / 0.45; r = 0.012 + 0.06 * e
        ring = spl[i] + np.stack([np.cos(ang) * r, np.sin(ang) * r, np.zeros_like(ang) + 0.003], 1)
        uu, vv, zz, _ = project(ring, c, W, H)
        if (zz < 0.2).any(): continue
        if not (0 <= uu.mean() < W and 0 <= vv.mean() < H): continue
        if zz.mean() > dep[int(np.clip(vv.mean(), 0, H - 1)), int(np.clip(uu.mean(), 0, W - 1))] * 1.05: continue
        pts = np.stack([uu * 4, vv * 4], 1).astype(np.int32)
        cv2.polylines(sl, [pts], True, float(0.5 * (1 - e) * min(1, 3 / zz.mean())), 1, cv2.LINE_AA, 2)
    lay += cv2.GaussianBlur(sl, (0, 0), 0.6 * s)
    col += lay[..., None] * np.float32([0.95, 0.92, 0.85]) * 0.75 * k_in
    # --- particules en suspension (avec flou selon la profondeur)
    D = dust0 + dust_v * t + np.stack([np.sin(dust_ph + t * 0.8) * 0.05, np.zeros(ND), np.cos(dust_ph + t * 0.6) * 0.04], 1)
    u, v, z, _ = project(D, c, W, H)
    dl = np.zeros((H, W, 3), np.float32)
    for i in range(ND):
        if z[i] < 0.2 or not (0 <= u[i] < W and 0 <= v[i] < H): continue
        if z[i] > dep[int(v[i]), int(u[i])] * 1.02: continue
        cz = abs(1 / z[i] - 1 / zf) * 3.4
        rad = max(0.8, (0.9 + 9 * cz) * s * 1.2)
        a = dust_a[i] * (0.6 + 0.4 * math.sin(dust_ph[i] + t * 3)) / (1 + 2.5 * cz * cz) * 0.55
        cv2.circle(dl, (int(u[i] * 4), int(v[i] * 4)), int(rad * 4), (dust_col[i] * a).tolist(), -1, cv2.LINE_AA, 2)
    dl = cv2.GaussianBlur(dl, (0, 0), 1.0 * s) + cv2.GaussianBlur(dl, (0, 0), 5 * s) * 0.6
    col += dl * k_in
    # --- étalonnage froid, désaturé, contrasté
    g = k_in
    Lm = col.mean(2, keepdims=True)
    graded = Lm + (col - Lm) * 0.78
    graded = graded * np.float32([1.06, 1.0, 0.92])                    # BGR : bleuté
    graded = np.clip(graded, 0, None)
    graded = graded / (1 + graded * 0.08)
    graded = np.clip((graded - 0.05) * 1.22, 0, None) ** 1.12
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    rr = np.sqrt(((xx - W / 2) / W) ** 2 + ((yy - H / 2) / H) ** 2)
    graded *= (1 - 0.32 * np.clip((rr - 0.3) / 0.45, 0, 1) ** 1.6)[..., None]
    col = col * (1 - g) + graded * g
    col += rng.normal(0, 0.012, (H, W, 1)).astype(np.float32) * g
    cv2.imwrite(os.path.join(OD, f'p{fi:04d}.png'), np.clip(col * 255, 0, 255).astype(np.uint8))

for fi in ONLY:
    if os.path.exists(os.path.join(OD, f'p{fi:04d}.png')) and len(sys.argv) <= 3: continue
    process(fi)
print('DONE')
