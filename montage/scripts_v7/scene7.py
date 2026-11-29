# Reconstruction 3D de l'image (projection caméra sur géométrie) + mouvement de caméra 8 s.
# Couches : sol, décor (rochers / bâtiments / ruines à leur distance), ciel lointain, mur du
# premier plan, personnage (carte avec volume), reflet dynamique du personnage, nappes de brouillard.
# Rendu : passe couleur + passe profondeur (pour le flou de profondeur, la pluie et les particules).
# usage: python3 scene7.py WD OUT [--test]
import bpy, bmesh, sys, os, math, json
import numpy as np
from mathutils import Vector, Matrix, Euler

WD, OUT = sys.argv[1], sys.argv[2]
TEST = '--test' in sys.argv
FPS, DUR = 60, 8.0
N = int(FPS * DUR)
IW, IH = 1522, 856                       # image (recadrée 16:9)
HFOV0 = math.radians(60)
FPX = (IW / 2) / math.tan(HFOV0 / 2)     # focale en px image
CX, CY = IW / 2, IH / 2
HORIZ = 470                              # ligne d'horizon (px)
PITCH = math.atan((HORIZ - CY) / FPX)    # caméra légèrement plongeante
C0 = Vector((0, 0, 0.85))                # caméra d'origine (basse)
R0 = Euler((math.pi / 2 - PITCH, 0, 0)).to_matrix()

def ray(u, v):
    return (R0 @ Vector(((u - CX) / FPX, (CY - v) / FPX, -1.0))).normalized()

def on_ground(u, v):
    d = ray(u, v)
    if d.z >= -1e-4: return None
    return C0 + d * (-C0.z / d.z)

def on_plane_y(u, v, Y):
    d = ray(u, v); return C0 + d * ((Y - C0.y) / d.y)

def interp(pts, x):
    xs, ys = zip(*pts); return float(np.interp(x, xs, ys))

# profondeur des structures par colonne et ligne de ciel
DSTR = [(-600, 46), (0, 44), (560, 40), (610, 34), (700, 30), (900, 22), (1000, 19), (1110, 15), (1230, 13), (1522, 12), (2100, 12)]
SKY = [(-600, 260), (0, 260), (165, 215), (260, 205), (400, 225), (490, 300), (560, 330), (640, 330), (714, 246), (800, 175),
       (902, 88), (1000, 110), (1110, 150), (1253, 164), (1300, 175), (1522, 215), (2100, 215)]

# ---------------------------------------------------------------- matériaux
def mat_tex(name, path, alpha=False, alpha_mul=1.0, strength=1.0):
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    tex = nt.nodes.new('ShaderNodeTexImage'); tex.image = bpy.data.images.load(path); tex.interpolation = 'Cubic'; tex.extension = 'EXTEND'
    em = nt.nodes.new('ShaderNodeEmission'); em.inputs['Strength'].default_value = strength
    # commutateur couleur / profondeur
    cam = nt.nodes.new('ShaderNodeCameraData')
    dv = nt.nodes.new('ShaderNodeMath'); dv.operation = 'DIVIDE'; dv.inputs[1].default_value = 400.0
    nt.links.new(cam.outputs['View Z Depth'], dv.inputs[0])
    sw = nt.nodes.new('ShaderNodeValue'); sw.name = 'SW'; sw.outputs[0].default_value = 0.0
    mix = nt.nodes.new('ShaderNodeMix'); mix.data_type = 'RGBA'
    nt.links.new(sw.outputs[0], mix.inputs['Factor']); nt.links.new(tex.outputs['Color'], mix.inputs['A'])
    nt.links.new(dv.outputs[0], mix.inputs['B']); nt.links.new(mix.outputs['Result'], em.inputs['Color'])
    if alpha:
        tr = nt.nodes.new('ShaderNodeBsdfTransparent'); ms = nt.nodes.new('ShaderNodeMixShader')
        am = nt.nodes.new('ShaderNodeMath'); am.operation = 'MULTIPLY'; am.inputs[1].default_value = alpha_mul
        nt.links.new(tex.outputs['Alpha'], am.inputs[0])
        nt.links.new(am.outputs[0], ms.inputs['Fac']); nt.links.new(tr.outputs[0], ms.inputs[1]); nt.links.new(em.outputs[0], ms.inputs[2])
        nt.links.new(ms.outputs[0], out.inputs['Surface'])
    else:
        nt.links.new(em.outputs[0], out.inputs['Surface'])
    return m

def grid_mesh(name, us, vs, fn, mat, keep_face=None):
    """maillage en grille (u,v) image ; fn(u,v) -> point 3D (ou None) ; UV = position dans l'image"""
    bm = bmesh.new(); uvl = bm.loops.layers.uv.new()
    V = {}
    for j, v in enumerate(vs):
        for i, u in enumerate(us):
            p = fn(u, v)
            if p is not None: V[(i, j)] = (bm.verts.new(p), u, v)
    for j in range(len(vs) - 1):
        for i in range(len(us) - 1):
            ks = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
            if not all(k in V for k in ks): continue
            if keep_face and not keep_face([V[k] for k in ks]): continue
            f = bm.faces.new([V[k][0] for k in ks])
            for lp, k in zip(f.loops, ks):
                lp[uvl].uv = (V[k][1] / IW, 1 - V[k][2] / IH)
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free()
    ob = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(ob)
    ob.data.materials.append(mat); ob.visible_shadow = False
    return ob

# ---------------------------------------------------------------- scène
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = 'CYCLES'; sc.cycles.device = 'CPU'
sc.cycles.samples = 3 if TEST else int(os.environ.get('SAMPLES', 8)); sc.cycles.use_adaptive_sampling = False
sc.cycles.use_denoising = False; sc.cycles.max_bounces = 0; sc.cycles.transparent_max_bounces = 24
sc.render.resolution_x, sc.render.resolution_y = 1920, 1080
sc.render.resolution_percentage = 40 if TEST else 100
sc.render.fps = FPS; sc.frame_start, sc.frame_end = 1, N
sc.render.use_motion_blur = False
sc.render.image_settings.file_format = 'PNG'
sc.view_settings.view_transform = 'Standard'; sc.view_settings.look = 'None'
w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True
w.node_tree.nodes['Background'].inputs['Color'].default_value = (0.012, 0.016, 0.022, 1)

bgm = mat_tex('bg', os.path.join(WD, 'bg_plate.png'))
# ciel lointain (sphère de projection à 300 m)
us = np.linspace(-0.45 * IW, 1.45 * IW, 120); vs = np.linspace(-0.9 * IH, 0.62 * IH, 70)
grid_mesh('sky', us, vs, lambda u, v: C0 + ray(u, v) * 300.0, mat_tex('skym', os.path.join(WD, 'sky_plate.png')))
# décor : structures à leur distance, sol devant
def bgpt(u, v):
    if v < interp(SKY, u) - 2: return None
    g = on_ground(u, v); ds = interp(DSTR, u)
    if g is not None and g.y < ds: return g
    return on_plane_y(u, v, ds)
us = np.linspace(-0.45 * IW, 1.45 * IW, 900); vs = np.concatenate([np.linspace(-0.2 * IH, 0.62 * IH, 260), np.linspace(0.62 * IH, 1.6 * IH, 90)[1:]])
grid_mesh('env', us, vs, bgpt, bgm)
# sol prolongé sous la caméra (pour les mouvements bas)
grid_mesh('ground', np.linspace(-0.45 * IW, 1.45 * IW, 140), np.linspace(HORIZ + 8, 2.6 * IH, 90), on_ground, bgm)

# mur du premier plan
pilm = mat_tex('pil', os.path.join(WD, 'pillar_rgba.png'), alpha=True)
grid_mesh('pillar', np.linspace(-0.6 * IW, 175, 30), np.linspace(-0.8 * IH, 1.8 * IH, 40), lambda u, v: on_plane_y(u, v, 1.25), pilm)

# personnage : carte à la distance de ses pieds + volume (relief le long des rayons)
FEET = on_ground(480, 630); DC = FEET.y
thick = np.load(os.path.join(WD, 'char_thick.npy'))
def chpt(u, v):
    p = on_plane_y(u, v, DC)
    t = float(thick[int(np.clip(v, 0, IH - 1)), int(np.clip(u, 0, IW - 1))])
    return p - ray(u, v) * (0.2 * t)
cu = np.arange(398, 772, 2.0); cv = np.arange(322, 650, 2.0)
chm = mat_tex('char', os.path.join(WD, 'char_rgba.png'), alpha=True)
char = grid_mesh('char', cu, cv, chpt, chm)
# reflet dynamique : copie miroir sous le sol mouillé
rfm = mat_tex('refl', os.path.join(WD, 'char_refl.png'), alpha=True, alpha_mul=0.9)
refl = grid_mesh('refl', cu, cv, lambda u, v: (lambda p: Vector((p.x, p.y, -p.z - 0.005)))(chpt(u, v)), rfm)
print('char distance', DC, 'feet', tuple(FEET))

# nappes de brouillard (bruit animé, transparentes)
def fog_mat(name, col, dens, scale, speed):
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial'); em = nt.nodes.new('ShaderNodeEmission'); tr = nt.nodes.new('ShaderNodeBsdfTransparent')
    ms = nt.nodes.new('ShaderNodeMixShader'); em.inputs['Color'].default_value = (*col, 1)
    tc = nt.nodes.new('ShaderNodeTexCoord'); mp = nt.nodes.new('ShaderNodeMapping')
    nt.links.new(tc.outputs['Object'], mp.inputs['Vector'])
    mp.inputs['Scale'].default_value = (scale, scale, scale * 2.2)
    nz = nt.nodes.new('ShaderNodeTexNoise'); nz.noise_dimensions = '4D'; nz.inputs['Scale'].default_value = 1.0
    nz.inputs['Detail'].default_value = 6; nz.inputs['Roughness'].default_value = 0.6
    nt.links.new(mp.outputs['Vector'], nz.inputs['Vector'])
    for f, wv, ox in [(1, 0.0, 0.0), (N, speed * 0.6, speed)]:
        nz.inputs['W'].default_value = wv; nz.inputs['W'].keyframe_insert('default_value', frame=f)
        mp.inputs['Location'].default_value = (ox, 0, 0); mp.inputs['Location'].keyframe_insert('default_value', frame=f)
    rp = nt.nodes.new('ShaderNodeMapRange'); rp.inputs['From Min'].default_value = 0.42; rp.inputs['From Max'].default_value = 0.75
    rp.inputs['To Max'].default_value = dens
    for f_, v_ in [(1, 0.0), (int(FPS * 0.9), dens)]:
        rp.inputs['To Max'].default_value = v_; rp.inputs['To Max'].keyframe_insert('default_value', frame=f_)
    nt.links.new(nz.outputs['Fac'], rp.inputs['Value'])
    # plus dense près du sol
    sep = nt.nodes.new('ShaderNodeSeparateXYZ'); nt.links.new(tc.outputs['Generated'], sep.inputs[0])
    gr = nt.nodes.new('ShaderNodeMapRange'); gr.inputs['From Min'].default_value = 0.0; gr.inputs['From Max'].default_value = 1.0
    gr.inputs['To Min'].default_value = 1.0; gr.inputs['To Max'].default_value = 0.0
    nt.links.new(sep.outputs['Z'], gr.inputs['Value'])
    mu = nt.nodes.new('ShaderNodeMath'); mu.operation = 'MULTIPLY'
    nt.links.new(rp.outputs['Result'], mu.inputs[0]); nt.links.new(gr.outputs['Result'], mu.inputs[1])
    nt.links.new(mu.outputs[0], ms.inputs['Fac']); nt.links.new(tr.outputs[0], ms.inputs[1]); nt.links.new(em.outputs[0], ms.inputs[2])
    nt.links.new(ms.outputs[0], out.inputs['Surface'])
    return m
FOG = []
for k, (y, hgt, dens, sc_, sp) in enumerate([(3.2, 1.6, 0.10, 0.55, 1.6), (5.8, 2.2, 0.12, 0.4, -1.3), (9.5, 3.0, 0.15, 0.3, 1.1),
                                           (14, 4.0, 0.17, 0.22, -0.9), (24, 7.0, 0.18, 0.12, 0.7)]):
    bpy.ops.mesh.primitive_plane_add(size=1)
    o = bpy.context.object; o.name = f'fog{k}'
    o.scale = (60, 1, hgt); o.rotation_euler = (math.pi / 2, 0, 0); o.location = (0, y, hgt / 2 - 0.05)
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    o.data.materials.append(fog_mat(f'fogm{k}', (0.42, 0.5, 0.6), dens, sc_, sp)); o.visible_shadow = False
    FOG.append(o)
# brouillard au ras du sol (horizontal)
bpy.ops.mesh.primitive_plane_add(size=1); o = bpy.context.object; o.name = 'fogG'
o.scale = (60, 60, 1); o.location = (0, 20, 0.12); bpy.ops.object.transform_apply(location=False, scale=True)
o.data.materials.append(fog_mat('fogmG', (0.45, 0.52, 0.62), 0.13, 0.35, 1.0)); FOG.append(o)

# ---------------------------------------------------------------- caméra
cd = bpy.data.cameras.new('cam'); cd.sensor_fit = 'HORIZONTAL'; cd.sensor_width = 36; cd.clip_start = 0.05; cd.clip_end = 2000
cam = bpy.data.objects.new('cam', cd); sc.collection.objects.link(cam); sc.camera = cam
cam.rotation_mode = 'QUATERNION'
PIV = FEET + Vector((0.12, 0.0, 0.52))                    # centre du personnage
CEN = C0 + ray(CX, CY) * DC                               # point visé à l'origine
def smoother(x): x = min(max(x, 0.0), 1.0); return x * x * x * (x * (6 * x - 15) + 10)
PHI = math.radians(float(os.environ.get('PHI', 32)))     # amplitude de l'orbite
R1 = float(os.environ.get('R1', 3.1)); Z1 = 0.36
start_off = C0 - PIV; r0 = math.hypot(start_off.x, start_off.y); a0 = math.atan2(start_off.y, start_off.x)
camlog = []
for f in range(1, N + 1):
    t = (f - 1) / FPS
    sd = smoother(t / 2.8)                                 # travelling avant 0 → 2,8 s
    so = smoother((t - 2.2) / (DUR - 2.2))                 # orbite 2,2 → 8 s (ralentit jusqu'à l'arrêt)
    r = r0 + (R1 - r0) * sd
    a = a0 - PHI * so                                      # la caméra passe sur la gauche du perso
    z = C0.z + (Z1 - C0.z) * sd
    loc = PIV + Vector((r * math.cos(a), r * math.sin(a), 0)); loc.z = z
    tgt = CEN.lerp(PIV, smoother(t / 2.2))
    fov = math.radians(60 - 22 * sd)
    cd.lens = 18 / math.tan(fov / 2)
    q = (tgt - loc).to_track_quat('-Z', 'Y')
    roll = math.radians(1.2) * math.sin(math.pi * so)
    q = q @ Matrix.Rotation(roll, 4, 'Z').to_quaternion()
    cam.location = loc; cam.rotation_quaternion = q
    cam.keyframe_insert('location', frame=f); cam.keyframe_insert('rotation_quaternion', frame=f); cd.keyframe_insert('lens', frame=f)
    M = cam.matrix_world if False else Matrix.LocRotScale(loc, q, Vector((1, 1, 1)))
    camlog.append(dict(f=f, loc=list(loc), rot=[list(r_) for r_ in q.to_matrix()], fov=fov, focus=(PIV - loc).length))
os.makedirs(OUT, exist_ok=True)
json.dump(dict(frames=camlog, W=1920, H=1080, piv=list(PIV), feet=list(FEET)), open(os.path.join(OUT, 'cam.json'), 'w'))

def set_depth(on):
    for m in bpy.data.materials:
        if m.node_tree and 'SW' in m.node_tree.nodes: m.node_tree.nodes['SW'].outputs[0].default_value = 1.0 if on else 0.0
    for o in FOG: o.hide_render = on
    sc.view_settings.view_transform = 'Raw' if on else 'Standard'
    sc.render.image_settings.color_depth = '16' if on else '8'
    sc.cycles.samples = 1 if on else (3 if TEST else int(os.environ.get('SAMPLES', 8)))
    sc.cycles.filter_width = 0.01 if on else 1.5

frames = [int(x) for x in os.environ['ONLY'].split(',')] if os.environ.get('ONLY') else (
    [1, 90, 150, 240, 330, 420, 480] if TEST else list(range(1, N + 1)))
for f in frames:
    pc = os.path.join(OUT, f'c{f:04d}.png'); pd = os.path.join(OUT, f'd{f:04d}.png')
    sc.frame_set(f)
    if not os.path.exists(pc) or TEST:
        set_depth(False); sc.render.filepath = pc; bpy.ops.render.render(write_still=True)
    if not os.path.exists(pd) or TEST:
        set_depth(True); sc.render.filepath = pd; bpy.ops.render.render(write_still=True)
print('DONE')
