import pygame
import numpy as np

# --- Configuration ---
WIDTH, HEIGHT = 1000, 700
FPS = 60
CENTER = np.array([WIDTH // 2, HEIGHT // 2], dtype=np.float64)

# Physics Constants
RS = 50.0       # Schwarzschild Radius (size of the black hole)
C = 1.0         # Speed of light
DT = 1.0        # Time step for integration
STEP_LIMIT = 2000 # Max path length to prevent infinite loops

# Colors
COLOR_BG = (10, 10, 15)
COLOR_BH = (0, 0, 0)           # Black Hole
COLOR_DISK = (255, 140, 0)     # Accretion Disk (Visual)
COLOR_RAY = (100, 150, 255)    # Photon Path

class Photon:
    def __init__(self, pos, vel):
        self.pos = np.array(pos, dtype=np.float64)
        self.vel = np.array(vel, dtype=np.float64)
        self.path = [self.pos.copy()]
        self.active = True
        self.status = "flying" # flying, captured, or escaped

    def get_accel(self, p):
        """Calculates acceleration based on Schwarzschild geodesic logic."""
        r_vec = p - CENTER
        r = np.linalg.norm(r_vec)
        if r < 0.1: return np.zeros(2)
        
        # Relativistic correction: light is bent by 1.5 * RS * h^2 / r^5
        # where h is angular momentum (r x v)
        h2 = (r_vec[0] * self.vel[1] - r_vec[1] * self.vel[0])**2
        accel = -1.5 * RS * h2 * r_vec / (r**5)
        return accel

    def update(self):
        if not self.active:
            return

        # RK4 Integration for smooth trajectories
        p = self.pos
        v = self.vel
        
        k1_v = self.get_accel(p)
        k1_p = v
        
        k2_v = self.get_accel(p + k1_p * DT / 2)
        k2_p = v + k1_v * DT / 2
        
        k3_v = self.get_accel(p + k2_p * DT / 2)
        k3_p = v + k2_v * DT / 2
        
        k4_v = self.get_accel(p + k3_p * DT)
        k4_p = v + k3_v * DT

        self.vel += (DT / 6.0) * (k1_v + 2*k2_v + 2*k3_v + k4_v)
        self.pos += (DT / 6.0) * (k1_p + 2*k2_p + 2*k3_p + k4_p)
        
        self.path.append(self.pos.copy())

        # Check bounds and capture
        dist = np.linalg.norm(self.pos - CENTER)
        if dist < RS:
            self.active = False
            self.status = "captured"
        elif dist > WIDTH * 1.5 or len(self.path) > STEP_LIMIT:
            self.active = False
            self.status = "escaped"

def main():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Black Hole Lensing Simulation (Python)")
    clock = pygame.time.Clock()

    photons = []
    
    # Create a grid of photons coming from the left
    for y in range(0, HEIGHT, 20):
        photons.append(Photon([0, y], [2.0, 0]))

    running = True
    while running:
        screen.fill(COLOR_BG)
        
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            # Click to shoot a photon from the mouse position
            if event.type == pygame.MOUSEBUTTONDOWN:
                mx, my = pygame.mouse.get_pos()
                photons.append(Photon([0, my], [3.0, 0]))

        # Draw Schwarzschild radius and Photon Sphere (1.5 * RS)
        pygame.draw.circle(screen, (30, 30, 50), CENTER, int(RS * 1.5), 1)
        pygame.draw.circle(screen, COLOR_BH, CENTER, int(RS))

        # Update and Draw Photons
        for p in photons:
            if p.active:
                p.update()
            
            if len(p.path) > 1:
                # Draw the curved path
                pygame.draw.lines(screen, COLOR_RAY, False, p.path, 1)

        # Draw UI
        font = pygame.font.SysFont("Arial", 16)
        txt = font.render(f"Photons: {len(photons)} | Click to fire new ray", True, (200, 200, 200))
        screen.blit(txt, (20, 20))

        pygame.display.flip()
        clock.tick(FPS)

    pygame.quit()

if __name__ == "__main__":
    main()