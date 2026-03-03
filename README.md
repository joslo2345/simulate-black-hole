# Black Hole Gravitational Lensing Simulations

This repository contains three Python-based simulations of gravitational lensing around a Schwarzschild black hole. These projects are inspired by and ported from the work of [Kavan](https://github.com/kavan010), specifically his video "[Simulating Black Holes in C++](https://youtu.be/8-B6ryuBkCM)".

The simulations use the Schwarzschild metric and Runge-Kutta (RK4) numerical integration to calculate the geodesics (the paths) of light rays as they are warped by intense gravity.

## 📂 Repository Structure

### 1. Simple 2D Simulation (`black_hole_2d_version_2.py`)
A lightweight 2D demonstration of light bending using `pygame` and `numpy`.
* **Features**:
    * Shoots a grid of photons from the left side of the screen by default.
    * Real-time calculation of photon acceleration based on Schwarzschild logic.
    * Interactive "click-to-fire" mechanic to launch new rays from the mouse position.
    * Visualizes both the Event Horizon (Schwarzschild Radius) and the Photon Sphere ($1.5 \times R_s$).

### 2. Advanced 2D Simulation (`black_hole_2d.py`)
A detailed Python port of the original C++ implementation, simulating the supermassive black hole Sagittarius A*.
* **Features**:
    * Uses real-world physical constants (SI units) and the mass of Sagittarius A* (~4.3 million solar masses).
    * Implements a full coordinate-mapping camera system for zooming and panning.
    * Visualizes a starfield background and fading ray trails.
    * **Advanced Spawning**: Launch single aimed rays or a "fan" of multiple rays at once.

### 3. Interactive 3D Simulation (`black_hole_3d.py`)
A high-performance 3D rendering using `moderngl` and GLSL shaders for real-time ray-marching.
* **Features**:
    * GPU-accelerated calculations performed in a fragment shader.
    * **Accretion Disk Visualization**: Simulates a rotating disk with relativistic effects.
    * **Doppler Effect**: Includes redshifting and blueshifting of the accretion disk based on the direction of rotation relative to the observer.
    * **Visual Polish**: Features volumetric glow, bloom effects, and a procedural star background.

---

## ⚙️ Requirements

To run these simulations, you will need Python 3.x and the following libraries:
* `pygame` (Visuals and Input)
* `numpy` (Vector math)
* `moderngl` (Required for the 3D simulation)

Install them via pip:
```bash
pip install pygame numpy moderngl