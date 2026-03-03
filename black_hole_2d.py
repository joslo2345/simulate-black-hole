"""
Black Hole 2D Gravitational Lensing Simulation
Python port of: https://github.com/kavan010/black_hole/blob/main/2D_lensing.cpp

Simulates photon geodesics around a Schwarzschild black hole (Sagittarius A*)
using RK4 numerical integration of the geodesic equations.

Requirements:
    pip install pygame numpy

Controls:
    LEFT CLICK + DRAG  - Spawn rays from click position toward black hole
    RIGHT CLICK        - Spawn a fan of rays from that position
    SCROLL WHEEL       - Zoom in/out
    MIDDLE MOUSE DRAG  - Pan the view
    R                  - Reset / clear all rays
    ESC                - Quit
"""

import pygame
import numpy as np
import sys
import math

# ─────────────────────────────────────────────
#  Physical constants (SI units)
# ─────────────────────────────────────────────
C = 299_792_458.0          # speed of light  [m/s]
G = 6.67430e-11            # gravitational constant [m³ kg⁻¹ s⁻²]

# ─────────────────────────────────────────────
#  Black hole: Sagittarius A*
# ─────────────────────────────────────────────
BH_MASS   = 8.54e36        # [kg]  (~4.3 million solar masses)
RS        = 2.0 * G * BH_MASS / (C * C)   # Schwarzschild radius [m]

# ─────────────────────────────────────────────
#  Simulation parameters
# ─────────────────────────────────────────────
D_LAMBDA      = 1.0        # affine parameter step
MAX_TRAIL_PTS = 800        # max trail length per ray
STEPS_PER_FRAME = 40       # geodesic steps computed each frame


# ─────────────────────────────────────────────────────────────────────────────
#  Physics: Schwarzschild null geodesic (polar coordinates)
#
#  State vector: [r, phi, dr/dλ, dphi/dλ]
#
#  d²r/dλ²   = -(rs/2r²)*f*(dt/dλ)² + (rs/2r²f)*(dr/dλ)² + (r-rs)*(dphi/dλ)²
#  d²phi/dλ² = -2*(dr/dλ)*(dphi/dλ) / r
#  where f = 1 - rs/r,  and E = f*(dt/dλ) is conserved.
# ─────────────────────────────────────────────────────────────────────────────

def geodesic_rhs(state, rs, E):
    """Return [dr, dphi, d²r, d²phi] given current state and conserved energy E."""
    r, phi, dr, dphi = state
    if r <= rs:
        return np.zeros(4)

    f = 1.0 - rs / r
    dt_dlam = E / f

    d2r = (
        -(rs / (2 * r * r)) * f * (dt_dlam ** 2)
        + (rs / (2 * r * r * f)) * (dr ** 2)
        + (r - rs) * (dphi ** 2)
    )
    d2phi = -2.0 * dr * dphi / r

    return np.array([dr, dphi, d2r, d2phi])


def rk4_step(state, rs, E, dlam):
    """Classic RK4 integration step."""
    k1 = geodesic_rhs(state,                   rs, E)
    k2 = geodesic_rhs(state + k1 * dlam / 2,  rs, E)
    k3 = geodesic_rhs(state + k2 * dlam / 2,  rs, E)
    k4 = geodesic_rhs(state + k3 * dlam,       rs, E)
    return state + (dlam / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


# ─────────────────────────────────────────────
#  Ray class
# ─────────────────────────────────────────────

class Ray:
    """
    A photon ray integrated in Schwarzschild polar coordinates.

    pos_cart : (x, y) in meters, cartesian
    vel_cart : (vx, vy) initial velocity direction (will be normalised × c)
    """

    def __init__(self, pos_cart, vel_cart, color=(255, 255, 255)):
        x, y = pos_cart
        vx, vy = vel_cart

        # normalise direction then scale to c
        mag = math.sqrt(vx * vx + vy * vy) or 1.0
        vx, vy = vx / mag * C, vy / mag * C

        # polar position
        r   = math.sqrt(x * x + y * y)
        phi = math.atan2(y, x)

        # polar velocity (chain rule)
        dr   =  vx * math.cos(phi) + vy * math.sin(phi)
        dphi = (-vx * math.sin(phi) + vy * math.cos(phi)) / r

        # conserved quantities
        L = r * r * dphi
        f = 1.0 - RS / r
        dt_dlam = math.sqrt((dr * dr) / (f * f) + (r * r * dphi * dphi) / f)
        self.E = f * dt_dlam
        self.L = L                          # not needed for integration but stored
        self.rs = RS

        # mutable state: [r, phi, dr, dphi]
        self.state = np.array([r, phi, dr, dphi], dtype=np.float64)

        # cartesian for rendering
        self.x = x
        self.y = y

        self.trail  = [(x, y)]
        self.color  = color
        self.active = True                  # False once inside event horizon

    def step(self, dlam=D_LAMBDA):
        if not self.active:
            return
        if self.state[0] <= self.rs:
            self.active = False
            return

        self.state = rk4_step(self.state, self.rs, self.E, dlam)
        r, phi = self.state[0], self.state[1]

        if r <= self.rs:
            self.active = False
            return

        self.x = r * math.cos(phi)
        self.y = r * math.sin(phi)
        self.trail.append((self.x, self.y))

        # trim trail to avoid unbounded memory
        if len(self.trail) > MAX_TRAIL_PTS:
            self.trail = self.trail[-MAX_TRAIL_PTS:]


# ─────────────────────────────────────────────
#  Coordinate helpers
# ─────────────────────────────────────────────

class Camera:
    """Maps world-space meters ↔ screen pixels."""

    def __init__(self, screen_w, screen_h):
        self.screen_w = screen_w
        self.screen_h = screen_h
        # world units per pixel
        self.world_w = 2.0e11   # ±1e11 m in x
        self.world_h = 1.5e11   # ±7.5e10 m in y
        self.offset_x = 0.0
        self.offset_y = 0.0
        self.zoom = 1.0

    def world_to_screen(self, wx, wy):
        cx = self.screen_w / 2
        cy = self.screen_h / 2
        sx = cx + (wx - self.offset_x) / (self.world_w / self.screen_w) * self.zoom
        sy = cy - (wy - self.offset_y) / (self.world_h / self.screen_h) * self.zoom
        return int(sx), int(sy)

    def screen_to_world(self, sx, sy):
        cx = self.screen_w / 2
        cy = self.screen_h / 2
        wx = (sx - cx) / self.zoom * (self.world_w / self.screen_w) + self.offset_x
        wy = -(sy - cy) / self.zoom * (self.world_h / self.screen_h) + self.offset_y
        return wx, wy

    def rs_in_pixels(self):
        """Schwarzschild radius in screen pixels."""
        px_per_m = self.screen_w / self.world_w * self.zoom
        return max(3, int(RS * px_per_m))


# ─────────────────────────────────────────────
#  Drawing helpers
# ─────────────────────────────────────────────

def draw_black_hole(surface, cam):
    sx, sy = cam.world_to_screen(0, 0)
    r_px   = cam.rs_in_pixels()

    # Event horizon glow (additive layers)
    for glow in range(5, 0, -1):
        radius_glow = max(1, r_px + glow * 4)
        alpha = min(255, int(30 * glow))
        g_val = min(255, int(40 * glow))
        b_val = min(255, int(80 * glow))
        col   = pygame.Color(0, g_val, b_val, alpha)
        glow_surf = pygame.Surface((surface.get_width(), surface.get_height()), pygame.SRCALPHA)
        pygame.draw.circle(glow_surf, col, (sx, sy), radius_glow)
        surface.blit(glow_surf, (0, 0))

    # Photon sphere (~1.5 rs) thin ring
    ps_r = int(1.5 * r_px)
    if ps_r > 2:
        pygame.draw.circle(surface, (80, 60, 0), (sx, sy), ps_r, 1)

    # Event horizon
    pygame.draw.circle(surface, (0, 0, 0), (sx, sy), r_px)
    pygame.draw.circle(surface, (255, 80, 0), (sx, sy), r_px, 1)


def draw_ray_trails(surface, rays, cam, trail_surf):
    """Draw fading trails onto trail_surf, then blit to main surface."""
    # Fade existing trails slightly each frame
    fade = pygame.Surface(trail_surf.get_size(), pygame.SRCALPHA)
    fade.fill((0, 0, 0, 18))
    trail_surf.blit(fade, (0, 0))

    for ray in rays:
        pts = ray.trail
        if len(pts) < 2:
            continue
        n = len(pts)
        for i in range(max(0, n - STEPS_PER_FRAME - 1), n - 1):
            alpha = int(200 * (i / max(n - 1, 1)))
            r_col, g_col, b_col = ray.color
            col = (r_col, g_col, b_col, max(alpha, 15))
            p1 = cam.world_to_screen(*pts[i])
            p2 = cam.world_to_screen(*pts[i + 1])
            pygame.draw.line(trail_surf, col, p1, p2, 1)

    surface.blit(trail_surf, (0, 0))


def draw_ui(surface, font, rays, rs_m):
    active = sum(1 for r in rays if r.active)
    lines = [
        f"Rays: {len(rays)}  (active: {active})",
        f"Rs = {rs_m:.3e} m  (Sagittarius A*)",
        "",
        "RIGHT CLICK  — fan of rays",
        "LEFT DRAG    — aimed ray",
        "SCROLL       — zoom",
        "MIDDLE DRAG  — pan",
        "R            — clear",
    ]
    y = 10
    for line in lines:
        col = (180, 200, 255) if line else (80, 80, 120)
        txt = font.render(line, True, col)
        surface.blit(txt, (10, y))
        y += 18


def spawn_fan(rays, world_pos, n_rays=24):
    """Spawn a radial fan of rays aimed inward from world_pos."""
    wx, wy = world_pos
    dist = math.sqrt(wx * wx + wy * wy) or 1.0
    # direction toward black hole + spread
    base_angle = math.atan2(-wy, -wx)
    spread = math.pi / 3   # ±60°

    hues = [(int(255 * i / n_rays), int(180 - 100 * i / n_rays), 255) for i in range(n_rays)]

    for i in range(n_rays):
        angle = base_angle - spread / 2 + spread * i / (n_rays - 1)
        vx = math.cos(angle) * C
        vy = math.sin(angle) * C
        rays.append(Ray((wx, wy), (vx, vy), color=hues[i]))


def spawn_aimed(rays, world_pos, target_pos):
    """Spawn a single ray from world_pos aimed at target_pos."""
    wx, wy = world_pos
    tx, ty = target_pos
    vx, vy = tx - wx, ty - wy
    col = (255, 220, 80)
    rays.append(Ray((wx, wy), (vx, vy), color=col))


# ─────────────────────────────────────────────
#  Main loop
# ─────────────────────────────────────────────

def main():
    pygame.init()
    WIDTH, HEIGHT = 1200, 800
    screen = pygame.display.set_mode((WIDTH, HEIGHT), pygame.RESIZABLE)
    pygame.display.set_caption("Black Hole 2D Lensing — Python port")
    clock  = pygame.time.Clock()
    font   = pygame.font.SysFont("monospace", 13)

    cam    = Camera(WIDTH, HEIGHT)
    rays   = []

    # Persistent trail surface (SRCALPHA so we can fade)
    trail_surf = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
    trail_surf.fill((0, 0, 0, 0))

    # Interaction state
    mid_drag       = False
    last_mouse     = (0, 0)
    left_dragging  = False
    drag_start_world = (0.0, 0.0)

    # Starfield background (static dots)
    rng  = np.random.default_rng(42)
    stars = list(zip(
        rng.integers(0, WIDTH,  500).tolist(),
        rng.integers(0, HEIGHT, 500).tolist(),
        rng.integers(100, 220,  500).tolist(),   # brightness
    ))

    running = True
    while running:
        # ── Events ──────────────────────────────────────────
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_r:
                    rays.clear()
                    trail_surf.fill((0, 0, 0, 0))

            elif event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 2:           # middle
                    mid_drag   = True
                    last_mouse = event.pos
                elif event.button == 1:         # left
                    left_dragging    = True
                    drag_start_world = cam.screen_to_world(*event.pos)
                elif event.button == 3:         # right → fan
                    wp = cam.screen_to_world(*event.pos)
                    spawn_fan(rays, wp)
                elif event.button == 4:         # scroll up → zoom in
                    cam.zoom *= 1.15
                elif event.button == 5:         # scroll down → zoom out
                    cam.zoom /= 1.15

            elif event.type == pygame.MOUSEBUTTONUP:
                if event.button == 2:
                    mid_drag = False
                elif event.button == 1:
                    if left_dragging:
                        wp = cam.screen_to_world(*event.pos)
                        spawn_aimed(rays, drag_start_world, wp)
                    left_dragging = False

            elif event.type == pygame.MOUSEMOTION:
                if mid_drag:
                    dx = event.pos[0] - last_mouse[0]
                    dy = event.pos[1] - last_mouse[1]
                    cam.offset_x -= dx / cam.zoom * (cam.world_w / cam.screen_w)
                    cam.offset_y += dy / cam.zoom * (cam.world_h / cam.screen_h)
                    last_mouse = event.pos

            elif event.type == pygame.VIDEORESIZE:
                WIDTH, HEIGHT = event.w, event.h
                cam.screen_w, cam.screen_h = WIDTH, HEIGHT
                trail_surf = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
                trail_surf.fill((0, 0, 0, 0))

        # ── Physics steps ────────────────────────────────────
        for ray in rays:
            for _ in range(STEPS_PER_FRAME):
                ray.step(D_LAMBDA)

        # Remove rays that have been swallowed AND their trail is tiny
        rays = [r for r in rays if r.active or len(r.trail) > 1]

        # ── Draw ─────────────────────────────────────────────
        screen.fill((4, 4, 12))

        # Starfield
        for sx, sy, br in stars:
            screen.set_at((sx, sy), (br, br, br))

        # Trails
        draw_ray_trails(screen, rays, cam, trail_surf)

        # Black hole
        draw_black_hole(screen, cam)

        # Drag preview line
        if left_dragging:
            ws = cam.world_to_screen(*drag_start_world)
            pygame.draw.line(screen, (255, 220, 80, 180), ws, pygame.mouse.get_pos(), 1)

        # UI overlay
        draw_ui(screen, font, rays, RS)

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()
