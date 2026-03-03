import pygame
import moderngl
import numpy as np

# --- Shader Code (Includes Doppler & Bloom) ---
FRAGMENT_SHADER = """
#version 330

uniform vec2 iResolution;
uniform float iTime;
uniform vec3 u_camPos;
uniform vec3 u_target;

out vec4 fragColor;

#define ITERATIONS 140
#define STEP_SIZE 0.09
#define RS 1.0 

mat3 getCamMatrix(vec3 ro, vec3 ta, float roll) {
    vec3 ww = normalize(ta - ro);
    vec3 uu = normalize(cross(ww, vec3(sin(roll), cos(roll), 0.0)));
    vec3 vv = normalize(cross(uu, ww));
    return mat3(uu, vv, ww);
}

void main() {
    // Correct UV coordinates based on the actual resolution passed from Python
    vec2 uv = (gl_FragCoord.xy - 0.5 * iResolution.xy) / iResolution.y;
    
    mat3 camMat = getCamMatrix(u_camPos, u_target, 0.0);
    vec3 rd = camMat * normalize(vec3(uv, 1.5));
    vec3 p = u_camPos;
    vec3 v = rd;
    
    vec3 finalColor = vec3(0.0);
    float glow = 0.0;
    
    for(int i = 0; i < ITERATIONS; i++) {
        float r = length(p);
        if (r < RS * 0.95) { break; } 
        
        float h2 = dot(cross(p, v), cross(p, v));
        vec3 accel = -1.5 * RS * h2 * p / pow(r, 5.0);
        v += accel * STEP_SIZE;
        p += v * STEP_SIZE;
        
        float distToDiskPlane = abs(p.y);
        
        if (distToDiskPlane < 0.06 && r > 2.2 && r < 5.8) {
            vec3 diskVel = normalize(vec3(-p.z, 0.0, p.x));
            float doppler = dot(diskVel, -rd); 
            float swirl = sin(r * 4.0 - iTime * 2.5);
            float baseBright = (0.6 / (r - RS)) * (0.7 + 0.3 * swirl);
            float shift = pow(1.0 + doppler * 0.9, 3.0); 
            vec3 colorBase = mix(vec3(1.0, 0.2, 0.0), vec3(1.0, 0.9, 0.8), clamp(doppler + 0.5, 0.0, 1.0));
            finalColor = colorBase * baseBright * shift;
            break;
        }

        if (r > 2.0 && r < 6.5) {
            glow += 0.012 / (0.01 + distToDiskPlane * distToDiskPlane);
        }
        
        if (r > 35.0) {
            float stars = pow(fract(sin(dot(v.xyz, vec3(12.989, 78.233, 45.164))) * 43758.5453), 25.0);
            finalColor = vec3(stars);
            break;
        }
    }
    
    finalColor += vec3(1.0, 0.4, 0.1) * (glow * 0.012);
    finalColor = finalColor / (finalColor + vec3(0.2)); 
    fragColor = vec4(pow(finalColor, vec3(0.7)), 1.0);
}
"""

class InteractiveBlackHole:
    def __init__(self):
        pygame.init()
        # Set window size
        self.window_size = (1280, 720)
        
        # Mac-specific GL attributes
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION, 3)
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MINOR_VERSION, 3)
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE)
        
        # Create window with Double Buffering and OpenGL
        self.screen = pygame.display.set_mode(self.window_size, pygame.OPENGL | pygame.DOUBLEBUF)
        self.ctx = moderngl.create_context()
        
        # --- CRITICAL FIX: Detect Retina/High-DPI Scale ---
        # This gets the actual pixel width/height which can be 2x the window size on Mac
        self.render_res = self.ctx.screen.size 
        self.ctx.viewport = (0, 0, self.render_res[0], self.render_res[1])
        
        # Define a full-screen quad using a simple Triangle Fan order
        # Vertices: x, y
        self.vertices = np.array([
            -1.0, -1.0,
             1.0, -1.0,
             1.0,  1.0,
            -1.0,  1.0,
        ], dtype='f4')
        
        self.vbo = self.ctx.buffer(self.vertices)
        self.prog = self.ctx.program(
            vertex_shader="""
            #version 330
            in vec2 in_vert;
            void main() {
                gl_Position = vec4(in_vert, 0.0, 1.0);
            }
            """,
            fragment_shader=FRAGMENT_SHADER
        )
        self.vao = self.ctx.simple_vertex_array(self.prog, self.vbo, 'in_vert')

        self.yaw, self.pitch, self.distance = 0.0, 0.2, 12.0
        self.dragging = False

    def run(self):
        clock = pygame.time.Clock()
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit(); return
                
                if event.type == pygame.MOUSEBUTTONDOWN:
                    if event.button == 1: self.dragging = True
                    if event.button == 4: self.distance = max(2.5, self.distance - 0.5)
                    if event.button == 5: self.distance = min(30.0, self.distance + 0.5)
                elif event.type == pygame.MOUSEBUTTONUP:
                    if event.button == 1: self.dragging = False
                elif event.type == pygame.MOUSEMOTION and self.dragging:
                    dx, dy = event.rel
                    self.yaw += dx * 0.007
                    self.pitch = np.clip(self.pitch + dy * 0.007, -1.5, 1.5)

            # Convert spherical to cartesian
            x = self.distance * np.cos(self.pitch) * np.sin(self.yaw)
            y = self.distance * np.sin(self.pitch)
            z = self.distance * np.cos(self.pitch) * np.cos(self.yaw)
            
            # Pass the ACTUAL render resolution to the shader for UV mapping
            self.prog['iResolution'].value = (float(self.render_res[0]), float(self.render_res[1]))
            self.prog['iTime'].value = pygame.time.get_ticks() / 1000.0
            self.prog['u_camPos'].value = (float(x), float(y), float(z))
            self.prog['u_target'].value = (0.0, 0.0, 0.0)

            self.ctx.clear()
            self.vao.render(moderngl.TRIANGLE_FAN) # Using Triangle Fan for stability
            pygame.display.flip()
            clock.tick(60)

if __name__ == "__main__":
    InteractiveBlackHole().run()