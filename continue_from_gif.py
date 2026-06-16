"""
Continue the 2D KS simulation from the last frame of a GIF.

Steps:
  1. Extract last GIF frame and invert the RdBu_r colormap -> normalised field.
  2. Re-scale to a physically reasonable amplitude.
  3. Run solve_ks2d for 100 s.
  4. Save result as a new GIF.
"""

import numpy as np
import jax.numpy as jnp
from PIL import Image
from matplotlib import colormaps

# ── 1. Extract last frame ────────────────────────────────────────────────────

GIF_PATH   = "ks2d_gaussian_5.gif"
OUT_PATH   = "ks2d_continuation.gif"
T_SPAN     = 100.0
N_FRAMES   = 201          # ~8 s at 25 fps

gif = Image.open(GIF_PATH)
last_frame = None
try:
    while True:
        last_frame = gif.copy()
        gif.seek(gif.tell() + 1)
except EOFError:
    pass

# Shape is (Ny, Nx, 3) in PIL convention
rgb = np.array(last_frame.convert("RGB"), dtype=np.float64) / 255.0
print(f"Last frame RGB shape: {rgb.shape}")

# ── 2. Invert the colormap ───────────────────────────────────────────────────
# save_gif applied:
#   norm = clip(field / (2*vmax) + 0.5, 0, 1)
#   rgba = cmap(norm)  -> shape (Nx, Ny, 4)
#   img  = np.flip(rgba.transpose(0, 2, 1, 3), axis=1)  -> (Ny, Nx, 4), y-flipped
#
# Inversion:
#   1. flip y back  -> (Ny, Nx, 3)   (still Ny rows, Nx cols)
#   2. transpose    -> (Nx, Ny, 3)
#   3. nearest-neighbour search in colormap LUT -> norm
#   4. field = (norm - 0.5) * 2 * vmax

# Build a dense LUT: 4096 samples of RdBu_r
N_LUT = 4096
lut_t  = np.linspace(0.0, 1.0, N_LUT)
cmap   = colormaps["RdBu_r"]
lut_rgb = cmap(lut_t)[:, :3]   # (N_LUT, 3)

# Undo flip and transpose
rgb_unflipped  = np.flip(rgb, axis=0)          # (Ny, Nx, 3)
rgb_transposed = rgb_unflipped.transpose(1, 0, 2)  # (Nx, Ny, 3)

Nx, Ny = rgb_transposed.shape[:2]
print(f"Field shape will be: ({Nx}, {Ny})")

# Vectorised nearest-neighbour: reshape to (Nx*Ny, 3), compute L2 to LUT
pixels = rgb_transposed.reshape(-1, 3)          # (Nx*Ny, 3)
# Chunk to avoid huge memory allocation
chunk  = 4096
norm_flat = np.empty(pixels.shape[0])
for i in range(0, pixels.shape[0], chunk):
    diff = pixels[i:i+chunk, None, :] - lut_rgb[None, :, :]  # (c, N_LUT, 3)
    idx  = np.argmin(np.sum(diff**2, axis=-1), axis=-1)
    norm_flat[i:i+chunk] = lut_t[idx]

norm_field = norm_flat.reshape(Nx, Ny)         # values in [0, 1]

# Recover linear field (up to the unknown vmax scale factor)
linear_field = norm_field - 0.5               # centred; range ≈ [-0.5, 0.5]

# Re-scale to amplitude similar to what KS produces (std ≈ 5–15)
target_std = 10.0
current_std = linear_field.std()
if current_std > 0:
    linear_field = linear_field * (target_std / current_std)

print(f"Recovered u0: min={linear_field.min():.3f}, max={linear_field.max():.3f}, "
      f"std={linear_field.std():.3f}")

# ── 3. Run the solver ────────────────────────────────────────────────────────
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from ks_spectral_2D import solve_ks2d, save_gif

u0  = jnp.array(linear_field)
ts  = jnp.linspace(0.0, T_SPAN, N_FRAMES)

print(f"\nRunning 2D KS for {T_SPAN} s ({N_FRAMES} save points) …")
u, uhat, stats = solve_ks2d(
    u0, ts,
    lengths=(128.0, 128.0),
    alpha=1.0, beta=1.0, gamma=1.0,
    progress=True,
)

print(f"\nSolver stats: {stats}")
print(f"u shape: {u.shape}, finite: {bool(jnp.all(jnp.isfinite(u)))}")

# ── 4. Save GIF ──────────────────────────────────────────────────────────────
save_gif(u, OUT_PATH, fps=25, upscale=1)
print(f"\nDone — continuation saved to {OUT_PATH}")
