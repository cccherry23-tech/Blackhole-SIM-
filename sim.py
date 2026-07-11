"""
SCHWARZSCHILD BLACK HOLE  --  Cinematic Null-Geodesic Ray Tracer
================================================================
Every pixel is a real photon ray traced through curved Schwarzschild
spacetime. No particles. Pure light. Pure physics.

WHAT YOU SEE
------------
  Shadow      : dark circle ~2.6 rs -- photons with b < b_crit captured
  Photon ring : razor-thin bright ring at shadow edge (b ~= b_crit)
                Light that orbited once before escaping
  Primary disk: accretion disk seen directly (near side of BH)
  Secondary   : disk lensed around back of BH -- appears above shadow
  Doppler     : approaching side 5-10x brighter; receding side dim

PHYSICS
-------
  Schwarzschild null geodesic in orbit plane (G=M=c=1, rs=1):
    dr/dl   = v_r
    dv_r/dl = b^2/r^3 * (1 - 3*rs/(2r))
    dphi/dl = b/r^2
    b = L/E (impact parameter, conserved along path)
    b_crit = 3*sqrt(3)/2 * rs ~= 2.598 rs  (photon sphere boundary)

  Disk:  Shakura-Sunyaev  T ~ (r_ISCO / r)^(3/4)
  Doppler: I_obs = I_emit * delta^4,  delta=1/(gamma*(1-beta*cos_th))
  Grav redshift: f_obs/f_emit = sqrt(1 - rs/r)
  Photon ring: analytic contribution for rays with b near b_crit

CONTROLS
--------
  LEFT / RIGHT  : orbit camera  (auto-orbit on by default)
  UP / DOWN     : tilt  (DOWN = more edge-on = Interstellar look)
  W / S         : zoom in / out
  A             : toggle auto-orbit
  + / -         : bloom
  D             : increase / decrease disk brightness
  SPACE         : pause / resume
  R             : reset camera
  Q / ESC       : quit
"""

import taichi as ti
import math

try:
    ti.init(arch=ti.gpu)
    print("[Taichi] GPU backend.")
except Exception:
    ti.init(arch=ti.cpu)
    print("[Taichi] CPU backend -- reduce MAX_STEPS / resolution if slow.")

# ============================================================
#  CONSTANTS
# ============================================================

W,  H       = 960, 600         # render resolution
BG_W, BG_H = 1024, 512         # background texture

RS          = 1.0              # Schwarzschild radius (length unit)
R_ISCO      = 3.0 * RS         # innermost stable circular orbit
R_DISK      = 20.0 * RS        # outer disk edge
B_CRIT      = 3.0 * math.sqrt(3.0) / 2.0 * RS   # ~2.598 rs

CAM_DIST0   = 22.0             # camera distance from BH
CAM_INC0    = 0.07             # inclination above equatorial (~4 deg, nearly edge-on)
ORBIT_SPEED = 0.005            # auto-orbit rad/frame

MAX_STEPS   = 220              # geodesic steps (reduce for speed)

# ============================================================
#  FIELDS
# ============================================================

img     = ti.Vector.field(3, dtype=ti.f32, shape=(W, H))
accum   = ti.Vector.field(3, dtype=ti.f32, shape=(W, H))
bg_tex  = ti.Vector.field(3, dtype=ti.f32, shape=(BG_W, BG_H))
bloom_h = ti.Vector.field(3, dtype=ti.f32, shape=(W, H))
bloom_v = ti.Vector.field(3, dtype=ti.f32, shape=(W, H))

disk_br  = ti.field(dtype=ti.f32, shape=())   # tunable disk brightness

# ============================================================
#  BACKGROUND
# ============================================================

@ti.kernel
def gen_background():
    """Procedural Milky Way star field (equirectangular)."""
    for i, j in bg_tex:
        u    = float(i) / BG_W
        v    = float(j) / BG_H
        phi  = u * 2.0 * math.pi - math.pi
        elev = (v - 0.5) * math.pi

        g_lat   = elev + 0.28 * ti.sin(phi * 0.5 + 0.4)
        density = ti.exp(-g_lat ** 2 * 11.0) * 0.14
        arm     = ti.sin(phi * 2.0 + elev * 5.5) ** 2 \
                * ti.exp(-g_lat ** 2 * 24.0) * 0.06
        neb_r   = ti.max(ti.sin(phi * 4.1 + elev * 5.3 + 1.0), 0.0) ** 3 \
                * ti.exp(-g_lat ** 2 * 19.0) * 0.07
        neb_b   = ti.max(ti.cos(phi * 3.2 - elev * 6.7 + 2.1), 0.0) ** 3 \
                * ti.exp(-g_lat ** 2 * 21.0) * 0.06

        gal = ti.Vector([
            density * 0.90 + arm * 0.85 + neb_r,
            density * 0.75 + arm * 0.70 + neb_r * 0.3,
            density * 0.55 + arm * 0.55 + neb_b,
        ])

        seed = phi * 127.1 + elev * 311.7
        h1   = ti.sin(seed) * 43758.5453123
        h1   = h1 - ti.floor(h1)
        h2   = ti.sin(seed * 1.7 + 5.3) * 43758.5453123
        h2   = h2 - ti.floor(h2)

        star = 0.0
        if h1 > 0.993:
            star = (h1 - 0.993) * 400.0
        elif h1 > 0.975:
            star = (h1 - 0.975) * 20.0

        sc = ti.Vector([0.82 + 0.18 * h2, 0.87, 0.60 + 0.40 * (1.0 - h2)]) * star
        bg_tex[i, j] = gal + sc + ti.Vector([0.004, 0.004, 0.010])

# ============================================================
#  COLOUR FUNCTIONS
# ============================================================

@ti.func
def blackbody(T: ti.f32) -> ti.Vector:
    """
    Astrophysical blackbody ramp.
    T=1.0  -> blue-white  (~30 000 K, inner disk near ISCO)
    T=0.5  -> orange-gold (~5 000 K, mid disk)
    T=0.0  -> deep red    (~2 000 K, outer disk)
    """
    t  = ti.min(ti.max(T, 0.0), 1.0)
    r_ = 0.0; g_ = 0.0; b_ = 0.0
    if t > 0.82:
        s  = (t - 0.82) / 0.18
        r_ = 0.88 + 0.12 * s
        g_ = 0.93 + 0.07 * s
        b_ = 1.0
    elif t > 0.60:
        s  = (t - 0.60) / 0.22
        r_ = 1.0
        g_ = 0.55 + 0.38 * s
        b_ = 0.10 + 0.55 * s
    elif t > 0.38:
        s  = (t - 0.38) / 0.22
        r_ = 1.0
        g_ = 0.15 + 0.40 * s
        b_ = 0.0
    elif t > 0.18:
        s  = (t - 0.18) / 0.20
        r_ = 0.70 + 0.30 * s
        g_ = 0.04 + 0.11 * s
        b_ = 0.0
    else:
        s  = t / 0.18
        r_ = 0.20 + 0.50 * s
        g_ = 0.01 + 0.03 * s
        b_ = 0.0
    return ti.Vector([r_, g_, b_])


@ti.func
def aces_tonemap(c: ti.Vector) -> ti.Vector:
    """ACES filmic tone mapping -- more cinematic than Reinhard."""
    a = 2.51; b = 0.03; c2 = 2.43; d = 0.59; e = 0.14
    r = (c[0]*(a*c[0]+b)) / (c[0]*(c2*c[0]+d)+e)
    g = (c[1]*(a*c[1]+b)) / (c[1]*(c2*c[1]+d)+e)
    bv = (c[2]*(a*c[2]+b)) / (c[2]*(c2*c[2]+d)+e)
    r = ti.min(ti.max(r, 0.0), 1.0)
    g = ti.min(ti.max(g, 0.0), 1.0)
    bv = ti.min(ti.max(bv, 0.0), 1.0)
    return ti.Vector([r, g, bv])


@ti.func
def sample_bg(fdx: ti.f32, fdy: ti.f32, fdz: ti.f32) -> ti.Vector:
    eps  = 1e-7
    phi  = ti.atan2(fdx, fdy + eps)
    elev = ti.asin(ti.min(ti.max(fdz, -1.0 + eps), 1.0 - eps))
    u    = (phi  + math.pi) / (2.0 * math.pi)
    v    = (elev + math.pi * 0.5) / math.pi
    iu   = ti.max(ti.min(int(u * BG_W), BG_W - 1), 0)
    iv   = ti.max(ti.min(int(v * BG_H), BG_H - 1), 0)
    return bg_tex[iu, iv]

# ============================================================
#  GEODESIC PHYSICS
# ============================================================

@ti.func
def radial_accel(r: ti.f32, b2: ti.f32) -> ti.f32:
    """d2r/dl2 = b^2/r^3 * (1 - 3*rs/(2r)) -- Schwarzschild null geodesic."""
    rs = ti.max(r, RS * 0.06)
    return b2 / (rs * rs * rs) * (1.0 - 1.5 * RS / rs)

# ============================================================
#  DISK EMISSION
# ============================================================

@ti.func
def disk_emission(
    r_c: ti.f32, phi_c: ti.f32,
    e1x: ti.f32, e1y: ti.f32,
    e2x: ti.f32, e2y: ti.f32,
    cam_x: ti.f32, cam_y: ti.f32, cam_z: ti.f32,
    crossing: ti.i32
) -> ti.Vector:
    """
    Shakura-Sunyaev disk emission at crossing (r_c, phi_c) in orbit plane.
    Accounts for Doppler beaming and gravitational redshift.
    """
    eps = 1e-8

    # 3D world-space disk position (equatorial plane, z = 0)
    cosp = ti.cos(phi_c); sinp = ti.sin(phi_c)
    px   = r_c * (cosp * e1x + sinp * e2x)
    py   = r_c * (cosp * e1y + sinp * e2y)

    # Shakura-Sunyaev temperature:  T ~ r^(-3/4)
    T_base = ti.pow(R_ISCO / ti.max(r_c, R_ISCO), 0.75)

    # Surface brightness ~ T^4 ~ r^(-3), with clumping texture
    I0  = ti.pow(R_ISCO / ti.max(r_c, R_ISCO), 3.0)
    I0 *= 0.72 + 0.28 * ti.abs(ti.sin(r_c * 5.3 + phi_c * 3.7 + 0.3))

    # Keplerian speed: v_K = sqrt(rs*r/2) / (r - rs)  [Schwarzschild circular orbit]
    r_safe = ti.max(r_c, RS + eps)
    v_K    = ti.sqrt(RS * r_c * 0.5) / ti.max(r_safe - RS, eps)
    v_K    = ti.min(v_K, 0.93)

    # Prograde orbital velocity direction in equatorial plane
    rxy = ti.sqrt(px * px + py * py) + eps
    vx  = -py / rxy * v_K
    vy  =  px / rxy * v_K

    # Unit vector from disk point to camera
    dcx = cam_x - px; dcy = cam_y - py; dcz = cam_z
    dcn = ti.sqrt(dcx*dcx + dcy*dcy + dcz*dcz) + eps
    dcx /= dcn; dcy /= dcn   # z normalisation handled in cos_th below

    # Doppler angle: cos_theta = disk_vel . camera_dir
    cos_th = vx * dcx + vy * dcy

    # Lorentz factor
    gamma  = 1.0 / ti.sqrt(ti.max(1.0 - v_K * v_K, 1e-6))

    # Relativistic Doppler: delta = 1 / (gamma * (1 - beta * cos_theta))
    delta  = 1.0 / (gamma * ti.max(1.0 - v_K * cos_th, 1e-4))

    # Gravitational redshift: sqrt(1 - rs/r)
    grav   = ti.sqrt(ti.max(1.0 - RS / r_safe, 1e-4))

    # Observed temperature (shifted by Doppler + grav redshift)
    T_obs  = ti.min(T_base * delta * grav, 1.0)

    # Observed intensity: I ~ delta^4 * grav  (beaming + redshift)
    I_obs  = I0 * (delta ** 4) * grav

    # Higher-order images are progressively dimmer
    if crossing == 1:
        I_obs *= 0.25
    elif crossing >= 2:
        I_obs *= 0.06

    return blackbody(T_obs) * I_obs * disk_br[None]

# ============================================================
#  NULL GEODESIC TRACER
# ============================================================

@ti.func
def trace(
    cam_x: ti.f32, cam_y: ti.f32, cam_z: ti.f32,
    rdx:   ti.f32, rdy:   ti.f32, rdz:   ti.f32,
    e1x:   ti.f32, e1y:   ti.f32, e1z:   ti.f32,
    e2x:   ti.f32, e2y:   ti.f32, e2z:   ti.f32,
    b:     ti.f32
) -> ti.Vector:
    """
    Integrate null geodesic backward from camera.
    Works in 2D polar (r, phi) in the orbit plane.
    Disk crossings detected via equatorial z sign changes.
    """
    eps      = 1e-8
    r_cam    = ti.sqrt(cam_x**2 + cam_y**2 + cam_z**2)
    b2       = b * b
    r_escape = r_cam * 2.6

    r    = r_cam
    v_r  = rdx*e1x + rdy*e1y + rdz*e1z
    phi  = 0.0
    z_prev = r * e1z   # z at phi=0

    color   = ti.Vector([0.0, 0.0, 0.0])
    ncross  = 0
    done    = 0

    for _s in range(MAX_STEPS):
        if done != 0:
            break

        dt = ti.min(r * 0.11, 0.85)
        dt = ti.max(dt, 0.006)

        # RK4 integration of (r, v_r, phi)
        k1r  = v_r;              k1vr = radial_accel(r,  b2); k1p = b / ti.max(r*r,   eps)
        r2   = r  + 0.5*dt*k1r; vr2  = v_r + 0.5*dt*k1vr
        k2r  = vr2;              k2vr = radial_accel(r2, b2); k2p = b / ti.max(r2*r2, eps)
        r3   = r  + 0.5*dt*k2r; vr3  = v_r + 0.5*dt*k2vr
        k3r  = vr3;              k3vr = radial_accel(r3, b2); k3p = b / ti.max(r3*r3, eps)
        r4   = r  + dt*k3r;     vr4  = v_r + dt*k3vr
        k4r  = vr4;              k4vr = radial_accel(r4, b2); k4p = b / ti.max(r4*r4, eps)

        r_n   = r   + dt/6.0*(k1r  + 2.0*k2r  + 2.0*k3r  + k4r )
        vr_n  = v_r + dt/6.0*(k1vr + 2.0*k2vr + 2.0*k3vr + k4vr)
        phi_n = phi + dt/6.0*(k1p  + 2.0*k2p  + 2.0*k3p  + k4p )
        r_n   = ti.max(r_n, RS * 0.5)

        z_n = r_n * (ti.cos(phi_n)*e1z + ti.sin(phi_n)*e2z)

        # ---- Disk crossing: equatorial plane z sign change ----
        if z_n * z_prev < 0.0 and ncross < 4:
            frac  = ti.abs(z_prev) / (ti.abs(z_prev) + ti.abs(z_n) + eps)
            r_c   = r   + frac*(r_n   - r  )
            phi_c = phi + frac*(phi_n - phi)
            if R_ISCO <= r_c <= R_DISK:
                color += disk_emission(r_c, phi_c,
                                       e1x, e1y, e2x, e2y,
                                       cam_x, cam_y, cam_z, ncross)
                ncross += 1

        # ---- BH capture ----
        if r_n < RS * 1.02:
            # Dim orange glow for photon-ring photons (those that orbited disk)
            color += ti.Vector([0.40, 0.22, 0.05]) * float(ncross) * 0.08
            done = 1

        # ---- Escape to background ----
        elif r_n > r_escape:
            cp  = ti.cos(phi_n); sp = ti.sin(phi_n)
            om  = b / ti.max(r_n*r_n, eps)
            fvx = vr_n*cp - r_n*om*sp
            fvy = vr_n*sp + r_n*om*cp
            fdx = fvx*e1x + fvy*e2x
            fdy = fvx*e1y + fvy*e2y
            fdz = fvx*e1z + fvy*e2z
            fn  = ti.sqrt(fdx*fdx + fdy*fdy + fdz*fdz) + eps
            color += sample_bg(fdx/fn, fdy/fn, fdz/fn)
            done = 2

        else:
            z_prev = z_n
            r      = r_n
            v_r    = vr_n
            phi    = phi_n

    return color

# ============================================================
#  RENDER KERNEL
# ============================================================

@ti.kernel
def render_frame(
    cam_inc: ti.f32, cam_yaw: ti.f32, cam_dist: ti.f32,
    alpha:   ti.f32   # 1.0=fresh frame, <1=blend with previous
):
    eps = 1e-7

    # Camera world position
    cx = cam_dist * ti.cos(cam_inc) * ti.sin(cam_yaw)
    cy = cam_dist * ti.cos(cam_inc) * ti.cos(cam_yaw)
    cz = cam_dist * ti.sin(cam_inc)
    cn = ti.sqrt(cx*cx + cy*cy + cz*cz) + eps

    # Camera forward / right / up
    fx = -cx/cn; fy = -cy/cn; fz = -cz/cn

    rx = fy*1.0 - fz*0.0
    ry = fz*0.0 - fx*1.0
    rz = 0.0
    rl = ti.sqrt(rx*rx + ry*ry) + eps
    if rl < 0.01:
        rx = 1.0; ry = 0.0; rl = 1.0
    rx /= rl; ry /= rl

    ux = ry*fz - rz*fy
    uy = rz*fx - rx*fz
    uz = rx*fy - ry*fx
    ul = ti.sqrt(ux*ux + uy*uy + uz*uz) + eps
    ux /= ul; uy /= ul; uz /= ul

    # FOV: scale to always frame the disk nicely
    fov = ti.atan2(R_DISK * 1.15, cam_dist)
    fov = ti.min(ti.max(fov, 0.22), 1.30)

    # Orbit-plane e1 (camera direction; same for every ray)
    e1x = cx/cn; e1y = cy/cn; e1z = cz/cn

    for px, py in img:
        ux_ = (float(px) / W - 0.5) * (float(W) / float(H))
        uy_ = (float(py) / H - 0.5)

        rdx = fx + rx*(ux_*fov) + ux*(uy_*fov)
        rdy = fy + ry*(ux_*fov) + uy*(uy_*fov)
        rdz = fz + rz*(ux_*fov) + uz*(uy_*fov)
        rn  = ti.sqrt(rdx*rdx + rdy*rdy + rdz*rdz) + eps
        rdx /= rn; rdy /= rn; rdz /= rn

        # Orbit-plane normal: n = cam_pos x ray
        n_raw_x = cy*rdz - cz*rdy
        n_raw_y = cz*rdx - cx*rdz
        n_raw_z = cx*rdy - cy*rdx
        n_len   = ti.sqrt(n_raw_x**2 + n_raw_y**2 + n_raw_z**2) + eps
        nx = n_raw_x/n_len; ny = n_raw_y/n_len; nz = n_raw_z/n_len

        # e2 = n x e1  (tangential in orbit plane)
        e2x = ny*e1z - nz*e1y
        e2y = nz*e1x - nx*e1z
        e2z = nx*e1y - ny*e1x
        el  = ti.sqrt(e2x*e2x + e2y*e2y + e2z*e2z) + eps
        e2x /= el; e2y /= el; e2z /= el

        # Impact parameter
        b = cam_dist * (rdx*e2x + rdy*e2y + rdz*e2z)

        # Trace geodesic
        col = trace(cx, cy, cz,
                    rdx, rdy, rdz,
                    e1x, e1y, e1z,
                    e2x, e2y, e2z,
                    b)

        # ---- Analytic photon ring ----------------------------------------
        # Rays with b just above b_crit orbit the photon sphere ~1-10 times
        # before escaping, accumulating disk emission with each pass.
        # With MAX_STEPS=220 we capture ~2-3 orbits; the analytic boost
        # ensures the photon ring is always visually distinct.
        b_abs  = ti.abs(b)
        b_diff = b_abs - B_CRIT   # positive = outside shadow
        if 0.0 < b_diff < 0.55:
            # Exponential brightness falloff from shadow edge
            ring_s = ti.exp(-b_diff * 14.0) * 9.0
            # Colour: blue-orange gradient matches hot disk emission
            ring_col = ti.Vector([1.00, 0.72, 0.28]) * ring_s
            col      = col + ring_col
        # -----------------------------------------------------------------

        accum[px, py] = accum[px, py] * (1.0 - alpha) + col * alpha

# ============================================================
#  POST-PROCESSING
# ============================================================

BLOOM_RAD = 12
BLOOM_TH  = 0.55

@ti.kernel
def bloom_extract():
    for i, j in bloom_h:
        bloom_h[i, j] = ti.max(accum[i, j] - BLOOM_TH, 0.0)

@ti.kernel
def bloom_horiz():
    for i, j in bloom_v:
        s = ti.Vector([0.0, 0.0, 0.0]); sw = 0.0
        for k in range(-BLOOM_RAD, BLOOM_RAD + 1):
            ni = ti.max(ti.min(i+k, W-1), 0)
            w  = ti.exp(-float(k*k) * 4.0 / float(BLOOM_RAD * BLOOM_RAD))
            s += bloom_h[ni, j] * w; sw += w
        bloom_v[i, j] = s / ti.max(sw, 1e-8)

@ti.kernel
def bloom_vert():
    for i, j in bloom_h:
        s = ti.Vector([0.0, 0.0, 0.0]); sw = 0.0
        for k in range(-BLOOM_RAD, BLOOM_RAD + 1):
            nj = ti.max(ti.min(j+k, H-1), 0)
            w  = ti.exp(-float(k*k) * 4.0 / float(BLOOM_RAD * BLOOM_RAD))
            s += bloom_v[i, nj] * w; sw += w
        bloom_h[i, j] = s / ti.max(sw, 1e-8)

@ti.kernel
def compose(bloom_amt: ti.f32):
    """ACES filmic tone-map + gamma + bloom."""
    for i, j in img:
        hdr = accum[i, j] + bloom_h[i, j] * bloom_amt
        # Slight contrast boost before tone-mapping
        hdr = hdr * 1.15
        # ACES filmic
        a = 2.51; b = 0.03; c2 = 2.43; d = 0.59; e = 0.14
        r_  = (hdr[0]*(a*hdr[0]+b)) / (hdr[0]*(c2*hdr[0]+d)+e)
        g_  = (hdr[1]*(a*hdr[1]+b)) / (hdr[1]*(c2*hdr[1]+d)+e)
        bv_ = (hdr[2]*(a*hdr[2]+b)) / (hdr[2]*(c2*hdr[2]+d)+e)
        c   = ti.Vector([r_, g_, bv_])
        c   = ti.max(c, 0.0)
        # sRGB gamma
        c   = ti.pow(c, 1.0 / 2.2)
        img[i, j] = ti.min(c, 1.0)

@ti.kernel
def reset_accum():
    for i, j in accum:
        accum[i, j] = ti.Vector([0.0, 0.0, 0.0])

# ============================================================
#  MAIN
# ============================================================

def print_controls():
    print("=" * 66)
    print("  SCHWARZSCHILD BLACK HOLE  --  Cinematic Ray Tracer v3")
    print("=" * 66)
    print("  LEFT / RIGHT     :  orbit camera (auto-orbit on by default)")
    print("  UP / DOWN        :  tilt  -- DOWN for edge-on Interstellar look")
    print("  W / S            :  zoom in / out")
    print("  A                :  toggle auto-orbit ON/OFF")
    print("  D / Shift+D      :  disk brighter / dimmer")
    print("  + / -            :  bloom brightness")
    print("  SPACE            :  pause")
    print("  R                :  reset camera")
    print("  Q / ESC          :  quit")
    print("=" * 66)
    print(f"  rs={RS:.1f}  r_ISCO={R_ISCO:.1f}  "
          f"b_crit={B_CRIT:.3f}  MAX_STEPS={MAX_STEPS}")
    print("  Camera starts nearly edge-on for the Interstellar look.")
    print("  First frame compiles CUDA kernels -- ~15 seconds, please wait.")
    print()


def main():
    print_controls()
    disk_br[None] = 12.0      # initial disk brightness
    gen_background()
    reset_accum()

    window = ti.ui.Window(
        "Schwarzschild Black Hole  |  Cinematic Ray Tracer",
        (W, H), vsync=True
    )
    canvas = window.get_canvas()
    gui    = window.get_gui()

    cam_inc    = CAM_INC0
    cam_yaw    = 0.0
    cam_dist   = CAM_DIST0
    bloom_a    = 1.8
    paused     = False
    auto_orbit = True
    still      = 0    # frames without camera motion

    while window.running:
        moved = False

        # -- Events --
        for e in window.get_events(ti.ui.PRESS):
            if e.key in ('q', 'Q', ti.ui.ESCAPE):
                window.running = False
            elif e.key == ti.ui.SPACE:
                paused = not paused
                print("Paused." if paused else "Resumed.")
            elif e.key in ('r', 'R'):
                cam_inc = CAM_INC0; cam_yaw = 0.0; cam_dist = CAM_DIST0
                reset_accum(); still = 0; print("Camera reset.")
            elif e.key in ('a', 'A'):
                auto_orbit = not auto_orbit
                print("Auto-orbit:", "ON" if auto_orbit else "OFF")
            elif e.key == 'd':
                disk_br[None] = min(disk_br[None] + 1.0, 40.0)
                print(f"Disk brightness: {disk_br[None]:.1f}")
            elif e.key == 'D':
                disk_br[None] = max(disk_br[None] - 1.0, 1.0)
                print(f"Disk brightness: {disk_br[None]:.1f}")

        # -- Held keys --
        if window.is_pressed(ti.ui.LEFT):
            cam_yaw  -= 0.022; moved = True
        if window.is_pressed(ti.ui.RIGHT):
            cam_yaw  += 0.022; moved = True
        if window.is_pressed(ti.ui.UP):
            cam_inc = min(cam_inc + 0.012, math.pi * 0.48); moved = True
        if window.is_pressed(ti.ui.DOWN):
            cam_inc = max(cam_inc - 0.012, 0.01); moved = True
        if window.is_pressed('w') or window.is_pressed('W'):
            cam_dist = max(cam_dist * 0.97, R_ISCO * 4.5); moved = True
        if window.is_pressed('s') or window.is_pressed('S'):
            cam_dist = min(cam_dist * 1.03, 90.0); moved = True
        if window.is_pressed('=') or window.is_pressed('+'):
            bloom_a = min(bloom_a + 0.04, 5.0)
        if window.is_pressed('-'):
            bloom_a = max(bloom_a - 0.04, 0.0)

        # -- Auto-orbit --
        if auto_orbit and not paused:
            cam_yaw += ORBIT_SPEED
            # Gentle inclination drift: ±3 deg oscillation around default
            cam_inc  = CAM_INC0 + 0.055 * math.sin(cam_yaw * 0.12)
            moved    = True

        # -- Accumulation strategy --
        # Moving: alpha=1.0 -> fresh frame immediately (responsive)
        # Still:  blend progressively for quality
        if moved:
            still = 0
            alpha = 1.0
        else:
            still += 1
            alpha = 1.0 if still == 1 else 0.07

        # -- Render --
        if not paused:
            render_frame(cam_inc, cam_yaw, cam_dist, alpha)

        # -- Post-process --
        bloom_extract()
        bloom_horiz()
        bloom_vert()
        compose(bloom_a)

        canvas.set_image(img)

        # -- HUD --
        orbit_str = "AUTO" if auto_orbit else "MANUAL"
        with gui.sub_window("Info", 0.01, 0.01, 0.28, 0.28):
            gui.text("Schwarzschild Black Hole")
            gui.text(f"rs={RS:.1f}  r_ISCO={R_ISCO:.1f}")
            gui.text(f"b_crit = {B_CRIT:.3f}")
            gui.text(f"inc  = {math.degrees(cam_inc):.1f} deg")
            gui.text(f"dist = {cam_dist:.1f} rs")
            gui.text(f"orbit= {orbit_str}")
            gui.text(f"disk = {disk_br[None]:.1f}  bloom={bloom_a:.1f}")
            gui.text("Arrows:orbit/tilt  W/S:zoom")
            gui.text("A:auto  D:disk  +/-:bloom")
            gui.text("R:reset  SPC:pause  Q:quit")

        window.show()


if __name__ == "__main__":
    main()
