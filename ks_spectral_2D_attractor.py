"""
Pseudo-spectral solver for the 2D Kuramoto-Sivashinsky equation
================================================================

    u_t + (alpha/2) * |grad u|^2 + beta * Lap u + gamma * Lap^2 u = 0,
    (x, y) in [0, Lx) x [0, Ly), doubly periodic.

Important clarification on "vectorial":
    In this (integrated / scalar) form of the 2D KS equation the unknown u
    remains a SCALAR field. What becomes vectorial is only the *gradient
    inside the nonlinearity*: |grad u|^2 = u_x^2 + u_y^2, which needs two
    inverse FFTs (one per component) instead of one. The Fourier state is
    therefore a single complex 2D array uhat = rfft2(u), and the linear
    operator stays DIAGONAL in Fourier space:

        F[ beta*Lap + gamma*Lap^2 ] u  ->  (-beta*k2 + gamma*k2^2) uhat,
        k2 = kx^2 + ky^2,

    so the whole 1D architecture carries over unchanged:
      * explicit term  : -alpha/2 * dealias( rfft2(u_x^2 + u_y^2) )
      * implicit term  : lam(k) * uhat,  lam = beta*k2 - gamma*k2^2
      * KenCarp3 IMEX with the same one-shot lineax diagonal root finder.

One genuine physical difference vs 1D:
    The spatial mean is NOT conserved here:  d/dt <u> = -(alpha/2) <|grad u|^2> <= 0,
    so u drifts downward in time (KPZ-like growth of -u). This is physics,
    not a bug. For visualisation the GIF renderer subtracts the per-frame
    mean by default.

Attractor initialisation:
    Rather than starting from a smooth analytical IC (which introduces a
    transient), this file loads the last frame of an existing KS GIF
    (produced by save_gif) and inverts the RdBu_r colormap to recover
    the scalar field. Because the source GIF was already deep in the
    chaotic regime, the simulation starts directly on the attractor with
    no spin-up cost. Pass a different GIF path as argv[1] to switch ICs.

V1 restrictions (as requested): single initial condition only (no batching).

Performance notes (applied in this file):
  1. progress=False by default: TqdmProgressMeter inserts a device->host sync
     every step, stalling the XLA pipeline. Pass progress=True only when
     actively debugging step counts.
  2. scan_kind="lax" on Sil3: the default "checkpointed" mode exists for
     reverse-mode autodiff through stages; we never differentiate through the
     solve, so this saves compile time and a small runtime constant.
  3. _complex_rms_norm avoids a redundant per-element sqrt: rms_norm(abs(x))
     computes hypot then immediately squares it away; the direct formulation
     sqrt(mean(re^2 + im^2)) skips that intermediate array.
  4. Fewer save points: 201 frames is ample for 8 s of 25 fps animation and
     cuts peak memory and interpolation bookkeeping vs 1001 frames.

Extras:
  * diffrax.TqdmProgressMeter for a live progress bar (opt-in: progress=True).
  * `save_gif(...)`: fast GIF rendering of the saved snapshots -- the
    colormap is applied to ALL frames in one vectorised numpy call (this is
    where naive per-frame matplotlib figures kill performance), then frames
    are upscaled with PIL and written in a single pass.

Requirements
------------
    pip install jax diffrax tqdm pillow matplotlib
"""

from __future__ import annotations

from collections.abc import Callable

import jax

# k^4 stiffness wants double precision. Must run before any array op.
jax.config.update("jax_enable_x64", True)

import equinox as eqx  # noqa: E402
import jax.flatten_util as jfu  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import jax.tree_util as jtu  # noqa: E402

import diffrax  # noqa: E402
import lineax as lx  # noqa: E402
import optimistix as optx  # noqa: E402


# ---------------------------------------------------------------------------
# 1. One-shot lineax root finder (identical to the 1D version)
# ---------------------------------------------------------------------------


class _OneShotState(eqx.Module):
    solved: jax.Array  # bool scalar


class FourierDiagonalLinearRootFinder(optx.AbstractRootFinder):
    """Exact solver for root problems ``f(z) = A z - b`` with diagonal ``A``.

    Valid for the implicit (ESDIRK) stages of diffrax IMEX solvers whenever
    the implicit vector field is linear and diagonal in the state
    representation -- here, a spectral operator acting on rfft2 coefficients.
    The affine structure is recovered by probing (f(0) = -b,
    f(1) - f(0) = diag(A)) and solved with lineax.Diagonal(). No tags are
    needed: DiagonalLinearOperator's structure is intrinsic (tags would only
    be required to make e.g. an opaque FunctionLinearOperator acceptable to
    lx.Diagonal()).
    """

    rtol: float = 1e-6
    atol: float = 1e-6
    norm: Callable = optx.max_norm

    def init(self, fn, y, args, options, f_struct, aux_struct, tags):
        del fn, y, args, options, f_struct, aux_struct, tags
        return _OneShotState(solved=jnp.array(False))

    def step(self, fn, y, args, options, state, tags):
        del options, tags
        # optimistix wraps fn so it always returns (value, aux).
        zero = jtu.tree_map(jnp.zeros_like, y)
        one = jtu.tree_map(jnp.ones_like, y)

        f0, aux = fn(zero, args)  # f(0)        = -b
        f1, _ = fn(one, args)     # f(1) - f(0) = diag(A)

        diag = jtu.tree_map(lambda a, c: a - c, f1, f0)
        rhs = jtu.tree_map(jnp.negative, f0)

        diag_flat, _ = jfu.ravel_pytree(diag)
        rhs_flat, unravel = jfu.ravel_pytree(rhs)

        operator = lx.DiagonalLinearOperator(diag_flat)
        sol = lx.linear_solve(operator, rhs_flat, solver=lx.Diagonal())

        return unravel(sol.value), _OneShotState(solved=jnp.array(True)), aux

    def terminate(self, fn, y, args, options, state, tags):
        del fn, y, args, options, tags
        return state.solved, optx.RESULTS.successful

    def postprocess(self, fn, y, aux, args, options, state, tags, result):
        del fn, args, options, state, tags, result
        return y, aux, {}


# ---------------------------------------------------------------------------
# 2. 2D spectral machinery
# ---------------------------------------------------------------------------


def _spectral_operators_2d(nx: int, ny: int, lx_dom: float, ly_dom: float):
    """Wavenumber grids and 2/3-rule de-aliasing mask for rfft2 layout.

    rfft2 layout: full FFT along axis 0 (x), real FFT along axis 1 (y),
    so uhat has shape (nx, ny//2 + 1).
    """
    kx = 2.0 * jnp.pi * jnp.fft.fftfreq(nx, d=lx_dom / nx)    # (nx,)
    ky = 2.0 * jnp.pi * jnp.fft.rfftfreq(ny, d=ly_dom / ny)   # (ny//2+1,)
    kx = kx[:, None]   # (nx, 1)
    ky = ky[None, :]   # (1, ny//2+1)
    k2 = kx**2 + ky**2  # |k|^2, broadcasts to (nx, ny//2+1)

    # Integer mode indices for the 2/3 rule (quadratic nonlinearity).
    jx = jnp.abs(jnp.fft.fftfreq(nx) * nx)[:, None]  # |mode| along x
    jy = jnp.arange(ny // 2 + 1)[None, :]            #  mode  along y
    dealias = ((jx <= nx // 3) & (jy <= ny // 3)).astype(jnp.float64)
    return kx, ky, k2, dealias


def _make_terms_2d(nx, ny, kx, ky, k2, dealias, alpha, beta, gamma):
    """diffrax MultiTerm(explicit_nonlinear, implicit_linear) for 2D KS.

    State is a single complex array uhat of shape (nx, ny//2+1) — identical
    layout to ks_spectral_2D.py.  The root finder (FourierDiagonalLinearRootFinder)
    already handles complex state: lam is real, so diag_flat has zero imaginary
    part and lx.Diagonal() solves re and im independently.

    Ghost cancellation: the implicit linear term lam*uhat amplifies any
    anti-Hermitian component as exp(lam_max*t).  The nonlinear VF subtracts
    lam*ghost so the net ghost rate (explicit + implicit) is exactly zero,
    keeping the state on the Hermitian manifold without a split representation.
    """

    # F[beta*Lap u + gamma*Lap^2 u] = (-beta*k2 + gamma*k2^2) uhat
    # Equation: uhat_t = -F[(alpha/2)|grad u|^2] + (beta*k2 - gamma*k2^2) uhat
    lam = beta * k2 - gamma * k2**2  # real, shape (nx, ny//2+1)

    # Combined de-aliasing + DC-pin mask: zeros aliased modes AND k=0.
    nl_mask = dealias * (k2 > 0).astype(jnp.float64)

    # Stack the two gradient multipliers so both inverse FFTs are issued as a
    # single batched transform (2 kernel launches per eval instead of 3).
    ik = jnp.stack([
        jnp.broadcast_to(1j * kx, k2.shape),
        jnp.broadcast_to(1j * ky, k2.shape),
    ])  # (2, nx, ny//2+1), complex precomputed constant

    # Enforce conjugate symmetry on the two self-paired columns (ky=0, ky=ny//2).
    # flip[kx] = uhat[(nx-kx) mod nx]: concatenate keeps kx=0 fixed, reverses kx>=1.
    def _hermitize(uhat_):
        flip = jnp.concatenate([uhat_[:1], uhat_[1:][::-1]], axis=0)  # k -> (nx-k) mod nx
        sym  = 0.5 * (uhat_ + jnp.conj(flip))
        uhat_ = uhat_.at[:, 0].set(sym[:, 0])
        if ny % 2 == 0:
            uhat_ = uhat_.at[:, ny // 2].set(sym[:, ny // 2])
        return uhat_

    def nonlinear_vf(t, uhat, args):
        del t, args
        g = jnp.fft.irfft2(ik * uhat, s=(nx, ny), axes=(-2, -1))  # (2, nx, ny): ux, uy
        grad2 = jnp.einsum("cij,cij->ij", g, g)                   # ux^2 + uy^2
        nl = (-0.5 * alpha) * (nl_mask * jnp.fft.rfft2(grad2))
        # Ghost cancellation: the implicit term lam*uhat amplifies the anti-Hermitian
        # part of uhat as exp(lam_max * t).  Subtracting lam*ghost from the explicit
        # term makes the net ghost rate (explicit + implicit) exactly zero.
        ghost = uhat - _hermitize(uhat)   # nonzero only on ky=0 / ky=ny//2 columns
        nl = nl - lam * ghost             # explicit term cancels linear ghost growth
        return nl

    def linear_vf(t, uhat, args):
        del t, args
        return lam * uhat                                          # diagonal, real, exact

    return diffrax.MultiTerm(diffrax.ODETerm(nonlinear_vf), diffrax.ODETerm(linear_vf))


def _complex_rms_norm(x) -> jax.Array:
    # rms_norm(abs(x)) would compute hypot then square it away; compute directly.
    # For complex leaves, .size counts complex elements; multiply by 2 so the norm
    # matches what a (re, im) split would give (same real DOF count either way).
    import numpy as np
    leaves = jtu.tree_leaves(x)
    total = sum(jnp.sum(jnp.real(l) ** 2 + jnp.imag(l) ** 2) for l in leaves)
    count = sum(2 * l.size if np.issubdtype(l.dtype, np.complexfloating) else l.size
                for l in leaves)
    return jnp.sqrt(total / count)


# ---------------------------------------------------------------------------
# 3. Public API
# ---------------------------------------------------------------------------


def solve_ks2d(
    u0,
    save_ts,
    lengths: tuple[float, float] = (32.0, 32.0),
    alpha: float = 1.0,
    beta: float = 1.0,
    gamma: float = 1.0,
    *,
    rtol: float = 1e-5,
    atol: float = 1e-4,
    dt0: float = 2e-2,
    max_steps: int = int(1e6),
    progress: bool = True,
    return_physical: bool = True,
    record_steps: bool = False,
):
    """Solve the 2D KS equation, doubly periodic on [0, Lx) x [0, Ly).

    Parameters
    ----------
    u0
        Initial condition, real, shape ``(Nx, Ny)``. V1: single IC only.
    save_ts
        1D array of save times; ``save_ts[-1]`` is the final time. t0 = 0.
    lengths, alpha, beta, gamma
        Domain sizes (Lx, Ly) and the 3 equation coefficients
        (nonlinear, Laplacian, bi-Laplacian). Defaults: 32, 1, 1, 1.
    progress
        Show a diffrax/tqdm progress bar during the solve. Disabled by default
        because TqdmProgressMeter inserts a device->host sync every step.
    return_physical
        If True (default) also reconstruct the physical-space solution via a
        batched inverse FFT. Set False to skip that pass when you only need the
        spectral coefficients (e.g. feeding ``save_gif`` reconstructs as
        needed); ``u`` is then returned as None.
    record_steps
        If True, record the solver time at every accepted step (only the scalar
        time, not the full state). Enables dt-through-time diagnostics.
        Returns a 4-tuple ``(u, uhat, stats, step_ts)`` instead of 3-tuple.

    Returns
    -------
    u : real array, shape ``(T, Nx, Ny)``, or None
        Solution in physical space at the requested times. None if
        ``return_physical`` is False.
    uhat : complex array, shape ``(T, Nx, Ny//2 + 1)``
        The corresponding rfft2 coefficients.
    stats : dict
        Solver statistics: ``num_steps``, ``num_accepted_steps``,
        ``num_rejected_steps``.
    step_ts : 1D array (only when ``record_steps=True``)
        Time at every accepted step (finite entries only, trimmed).
    rms_hat : 1D array (only when ``record_steps=True``)
        RMS of the Fourier state ``uhat`` at every accepted step.
        This is the same norm that feeds the PID controller's tolerance
        budget ``atol + rtol * rms_hat``; plotting it alongside ``atol``
        shows which regime (absolute vs relative) is driving step-size
        decisions at each moment.
    """
    u0 = jnp.asarray(u0, dtype=jnp.float64)
    if u0.ndim != 2:
        raise ValueError(f"V1 accepts a single 2D initial condition; got shape {u0.shape}.")
    save_ts = jnp.asarray(save_ts, dtype=jnp.float64)

    nx, ny = u0.shape
    lx_dom, ly_dom = lengths
    kx, ky, k2, dealias = _spectral_operators_2d(nx, ny, lx_dom, ly_dom)
    terms = _make_terms_2d(nx, ny, kx, ky, k2, dealias, alpha, beta, gamma)

    # scan_kind="lax": skips checkpointing machinery (only needed for grad-through-solve).
    solver = diffrax.Sil3(
        root_finder=FourierDiagonalLinearRootFinder(),
        root_find_max_steps=1,
        scan_kind="lax",
    )
    controller = diffrax.PIDController(rtol=rtol, atol=atol, norm=_complex_rms_norm)
    # controller = diffrax.ConstantStepSize()

    if record_steps:
        saveat = diffrax.SaveAt(subs={
            "data":    diffrax.SubSaveAt(ts=save_ts),
            "step_ts": diffrax.SubSaveAt(steps=True, fn=lambda t, y, args: t),
            "rms_hat": diffrax.SubSaveAt(steps=True, fn=lambda t, y, args: _complex_rms_norm(y)),
        })
    else:
        saveat = diffrax.SaveAt(ts=save_ts)

    meter = diffrax.TqdmProgressMeter() if progress else diffrax.NoProgressMeter()

    # Precompute once; reused for IC projection (DC pin) and captured by _solve closure.
    no_dc = (k2 > 0).astype(jnp.float64)

    @jax.jit
    def _solve(u0_):
        uhat0 = dealias * no_dc * jnp.fft.rfft2(u0_)  # complex, shape (nx, ny//2+1)
        sol = diffrax.diffeqsolve(
            terms,
            solver,
            t0=0.0,
            t1=save_ts[-1],
            dt0=dt0,
            y0=uhat0,
            saveat=saveat,
            stepsize_controller=controller,
            max_steps=max_steps,
            progress_meter=meter,
        )
        if record_steps:
            return sol.ys["data"], sol.ys["step_ts"], sol.ys["rms_hat"], sol.stats
        return sol.ys, sol.stats

    if record_steps:
        uhat, raw_step_ts, raw_rms_hat, stats = _solve(u0)
        raw_step_ts = jnp.asarray(raw_step_ts)
        mask = jnp.isfinite(raw_step_ts)
        step_ts = raw_step_ts[mask]
        rms_hat = jnp.asarray(raw_rms_hat)[mask]
    else:
        uhat, stats = _solve(u0)

    u = jnp.fft.irfft2(uhat, s=(nx, ny), axes=(-2, -1)) if return_physical else None
    if record_steps:
        return u, uhat, stats, step_ts, rms_hat
    return u, uhat, stats


def load_last_frame_from_gif(
    gif_path: str,
    target_std: float = 10.0,
    cmap: str = "RdBu_r",
):
    """Recover the scalar field from the last frame of a KS GIF.

    Inverts the save_gif colormap pipeline:
      img (Ny, Nx, 3) -> undo y-flip & transpose -> (Nx, Ny, 3)
      -> nearest-neighbour LUT search -> norm in [0,1]
      -> linear_field = norm - 0.5  (centred)
      -> rescale to target_std

    Parameters
    ----------
    gif_path
        Path to a GIF produced by ``save_gif`` with ``cmap="RdBu_r"`` and
        ``remove_mean=True``.
    target_std
        RMS amplitude to rescale the recovered field to (avoids dependence on
        the unknown per-run vmax baked into the 8-bit encoding).
    cmap
        Must match the colormap used when the GIF was saved.

    Returns
    -------
    u0 : float64 array, shape (Nx, Ny)
    """
    import numpy as np
    from matplotlib import colormaps
    from PIL import Image

    gif = Image.open(gif_path)
    last = None
    try:
        while True:
            last = gif.copy()
            gif.seek(gif.tell() + 1)
    except EOFError:
        pass

    rgb = np.array(last.convert("RGB"), dtype=np.float64) / 255.0  # (Ny, Nx, 3)

    # Build a dense LUT: 4096 uniformly-spaced samples of the colormap.
    N_LUT  = 4096
    lut_t  = np.linspace(0.0, 1.0, N_LUT)
    lut_rgb = colormaps[cmap](lut_t)[:, :3]  # (N_LUT, 3)

    # Undo y-flip and axis transpose applied in save_gif.
    rgb_field = np.flip(rgb, axis=0).transpose(1, 0, 2)  # (Nx, Ny, 3)

    # Nearest-neighbour colormap inversion in chunks to keep memory bounded.
    pixels    = rgb_field.reshape(-1, 3)
    norm_flat = np.empty(pixels.shape[0])
    chunk     = 4096
    for i in range(0, pixels.shape[0], chunk):
        diff = pixels[i:i+chunk, None, :] - lut_rgb[None, :, :]
        norm_flat[i:i+chunk] = lut_t[np.argmin(np.sum(diff**2, axis=-1), axis=-1)]

    linear = norm_flat.reshape(rgb_field.shape[:2]) - 0.5  # centred, range ≈ [-0.5, 0.5]

    std = linear.std()
    if std > 0:
        linear = linear * (target_std / std)

    print(f"Loaded last frame from {gif_path}  "
          f"shape={linear.shape}  min={linear.min():.3f}  "
          f"max={linear.max():.3f}  std={linear.std():.3f}")
    return linear.astype(np.float64)


# ---------------------------------------------------------------------------
# 4. Fast GIF rendering of the saved snapshots
# ---------------------------------------------------------------------------


def save_gif(
    u,
    path: str = "ks2d.gif",
    *,
    fps: int = 25,
    upscale: int = 4,
    cmap: str = "RdBu_r",
    remove_mean: bool = True,
    robust_percentile: float = 99.5,
):
    """Render (T, Nx, Ny) snapshots into a GIF, efficiently.

    Why this is fast:
      * NO matplotlib figures: the colormap LUT is applied to the whole
        (T, Nx, Ny) stack in a single vectorised numpy call.
      * One global, robust color scale (percentile-based) -> no per-frame
        normalisation passes and no flicker.
      * Frames upscaled with PIL (bilinear) and written in one pass.
    """
    import numpy as np
    from matplotlib import colormaps
    from PIL import Image

    frames = np.asarray(u, dtype=np.float64)  # (T, Nx, Ny)
    if remove_mean:
        frames = frames - frames.mean(axis=(1, 2), keepdims=True)

    vmax = np.percentile(np.abs(frames), robust_percentile)
    vmax = vmax if vmax > 0 else 1.0
    norm = np.clip(frames / (2.0 * vmax) + 0.5, 0.0, 1.0)

    rgba = (colormaps[cmap](norm) * 255).astype(np.uint8)
    rgba = np.flip(rgba.transpose(0, 2, 1, 3), axis=1)  # (T, Ny, Nx, 4)

    t_, h, w = rgba.shape[:3]
    size = (w * upscale, h * upscale)
    imgs = [
        Image.fromarray(f[..., :3]).resize(size, Image.BILINEAR) for f in rgba
    ]
    imgs[0].save(
        path,
        save_all=True,
        append_images=imgs[1:],
        duration=max(1, int(1000 / fps)),
        loop=0,
        optimize=False,
    )
    print(f"saved {t_} frames at {size[0]}x{size[1]} -> {path}")


# ---------------------------------------------------------------------------
# 5. Solver diagnostics
# ---------------------------------------------------------------------------


def plot_diagnostics(stats, step_ts=None, path: str = "ks2d_diagnostics.png"):
    """Print step-count statistics and (optionally) plot dt vs t.

    Parameters
    ----------
    stats
        The ``stats`` dict returned by ``solve_ks2d``.
    step_ts
        The ``step_ts`` array returned by ``solve_ks2d(..., record_steps=True)``.
        When None, only the text summary is printed.
    path
        Output path for the dt plot. Ignored when ``step_ts`` is None.
    """
    import numpy as np

    n_total    = int(stats["num_steps"])
    n_accepted = int(stats["num_accepted_steps"])
    n_rejected = int(stats["num_rejected_steps"])
    reject_pct = 100.0 * n_rejected / n_total if n_total > 0 else 0.0

    print("─" * 42)
    print(f"  Total steps    : {n_total:>10,}")
    print(f"  Accepted steps : {n_accepted:>10,}")
    print(f"  Rejected steps : {n_rejected:>10,}  ({reject_pct:.1f} %)")
    print("─" * 42)

    if step_ts is None:
        return

    import matplotlib.pyplot as plt

    ts = np.asarray(step_ts)
    dt = np.diff(ts)
    t_mid = 0.5 * (ts[:-1] + ts[1:])

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

    axes[0].semilogy(t_mid, dt, lw=0.4, alpha=0.7, color="steelblue")
    axes[0].set_ylabel("dt  (log scale)")
    axes[0].set_title("Adaptive time step through time")
    axes[0].grid(True, which="both", ls="--", alpha=0.35)

    window = max(1, len(dt) // 200)
    dt_smooth = np.convolve(dt, np.ones(window) / window, mode="valid")
    t_smooth  = t_mid[window - 1:]
    axes[1].semilogy(t_mid, dt, lw=0.3, alpha=0.35, color="steelblue", label="raw dt")
    axes[1].semilogy(t_smooth, dt_smooth, lw=1.2, color="tomato",
                     label=f"running mean (w={window})")
    axes[1].set_xlabel("t")
    axes[1].set_ylabel("dt  (log scale)")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, which="both", ls="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"saved diagnostics plot -> {path}")


# ---------------------------------------------------------------------------
# 5b. CFL condition diagnostics
# ---------------------------------------------------------------------------


def plot_cfl_diagnostics(
    uhat,
    save_ts,
    step_ts,
    lengths: tuple[float, float] = (32.0, 32.0),
    alpha: float = 1.0,
    rms_hat=None,
    rtol: float = 1e-5,
    atol: float = 1e-4,
    path: str = "ks2d_cfl_diagnostics.png",
):
    """Overlay max|∇u|(t) and adaptive dt to diagnose CFL-driven step collapses.

    The explicit nonlinear term carries an effective advection velocity α∇u,
    so the CFL constraint on the explicit part is roughly:
        dt * α * max|∇u| * k_max ≲ C_scheme
    When max|∇u| spikes, the controller must shrink dt to compensate.
    Anti-correlation between the two curves confirms CFL as the root cause.

    Parameters
    ----------
    uhat : complex array, shape (T, Nx, Ny//2+1)
        Spectral coefficients at the T saved frames.
    save_ts : 1D array, length T
        Times at which uhat was saved.
    step_ts : 1D array
        Times of all accepted solver steps (from record_steps=True).
    lengths : (Lx, Ly)
        Domain sizes in physical units.
    alpha : float
        Nonlinear coefficient (α in α/2 |∇u|²).
    rms_hat : 1D array, optional
        RMS of uhat at every accepted step (from solve_ks2d record_steps=True).
        When provided, a 4th panel is added showing the PID tolerance budget.
    rtol, atol : float
        Tolerances passed to PIDController; used to draw the threshold curves.
    path : str
        Output PNG path.
    """
    import numpy as np
    import matplotlib.pyplot as plt

    uhat_np  = np.asarray(uhat)        # (T, nx, ny//2+1), complex
    ts_save  = np.asarray(save_ts)     # (T,)
    ts_step  = np.asarray(step_ts)     # (S,)

    T, nx, nyhalf = uhat_np.shape
    ny = (nyhalf - 1) * 2
    Lx, Ly = lengths

    # Wavenumber grids (rfft2 layout, matching solve_ks2d)
    kx = 2.0 * np.pi * np.fft.fftfreq(nx, d=Lx / nx)[:, None]   # (nx, 1)
    ky = 2.0 * np.pi * np.fft.rfftfreq(ny, d=Ly / ny)[None, :]  # (1, ny//2+1)

    # 2/3-rule dealiasing mask (same as _spectral_operators_2d)
    jx = np.abs(np.fft.fftfreq(nx) * nx)[:, None]
    jy = np.arange(ny // 2 + 1)[None, :]
    dealias = (jx <= nx // 3) & (jy <= ny // 3)

    # Effective Nyquist after dealiasing: 2/3 of Nyquist in each direction
    k_max = (2.0 / 3.0) * np.pi * min(nx / Lx, ny / Ly)

    # ── Compute max|∇u|(t) at every saved frame ──────────────────────────────
    grad_max = np.empty(T)
    for i in range(T):
        uh = uhat_np[i] * dealias
        gx = np.fft.irfft2(1j * kx * uh, s=(nx, ny))
        gy = np.fft.irfft2(1j * ky * uh, s=(nx, ny))
        grad_max[i] = np.sqrt(gx**2 + gy**2).max()

    # ── dt at accepted solver steps ───────────────────────────────────────────
    dt_step  = np.diff(ts_step)           # (S-1,)
    t_mid    = 0.5 * (ts_step[:-1] + ts_step[1:])

    # Running-minimum dt per save interval — the "hardest" step the controller
    # took in each window; used to build the CFL estimate on the save_ts grid.
    dt_min_per_frame = np.empty(T)
    for i, t in enumerate(ts_save):
        t_lo = ts_save[i - 1] if i > 0 else 0.0
        mask = (t_mid >= t_lo) & (t_mid < t)
        dt_min_per_frame[i] = dt_step[mask].min() if mask.any() else np.nan

    # CFL estimate: C = α * max|∇u| * k_max * dt_min / 2
    # (the 1/2 comes from the (α/2)|∇u|² form of the nonlinearity)
    cfl = 0.5 * alpha * grad_max * k_max * dt_min_per_frame

    # ── Smoothed dt for overlay ───────────────────────────────────────────────
    window = max(1, len(dt_step) // 200)
    dt_smooth = np.convolve(dt_step, np.ones(window) / window, mode="valid")
    t_smooth  = t_mid[window - 1:]

    # ── Figure: 3 or 4 panels sharing x-axis ────────────────────────────────
    n_panels = 4 if rms_hat is not None else 3
    fig, axes = plt.subplots(n_panels, 1, figsize=(12, 4 * n_panels), sharex=True)

    # Panel 1 — dt at solver steps
    axes[0].semilogy(t_mid, dt_step, lw=0.3, alpha=0.4, color="steelblue", label="raw dt")
    axes[0].semilogy(t_smooth, dt_smooth, lw=1.3, color="tomato",
                     label=f"running mean (w={window})")
    axes[0].set_ylabel("dt  [log scale]")
    axes[0].set_title("Adaptive time-step  (should anti-correlate with max|∇u|)")
    axes[0].legend(fontsize=7)
    axes[0].grid(True, which="both", ls="--", alpha=0.35)

    # Panel 2 — max|∇u|(t) at saved frames
    axes[1].plot(ts_save, grad_max, lw=1.0, color="seagreen", label=r"max|∇u|(t)")
    # mark the first time max|∇u| exceeds half its final maximum
    half_max = 0.5 * grad_max.max()
    idx_rise = np.where(grad_max > half_max)[0]
    if idx_rise.size:
        t_rise = ts_save[idx_rise[0]]
        axes[1].axvline(t_rise, ls=":", color="k", alpha=0.7, lw=1.2,
                        label=f"first 50%-max at t≈{t_rise:.0f}")
    axes[1].set_ylabel(r"max |∇u|")
    axes[1].set_title(r"Max gradient magnitude  (CFL driver — rises ↔ dt falls)")
    axes[1].legend(fontsize=7)
    axes[1].grid(True, ls="--", alpha=0.35)

    # Panel 3 — CFL number estimate
    axes[2].plot(ts_save, cfl, lw=1.0, color="darkorchid", label=r"CFL = α·max|∇u|·k$_{max}$·dt/2")
    axes[2].axhline(1.0, ls="--", color="firebrick", lw=1.2, label="CFL = 1  (explicit stability limit)")
    axes[2].set_ylabel(r"CFL estimate")
    axes[2].set_title(
        r"CFL condition  (> 1 → controller forced to shrink dt; flat near 1 → CFL-limited regime)"
    )
    axes[2].legend(fontsize=7)
    axes[2].grid(True, ls="--", alpha=0.35)

    # Panel 4 — PID tolerance budget (only when rms_hat was recorded)
    if rms_hat is not None:
        rms_np = np.asarray(rms_hat)
        tol_budget = atol + rtol * rms_np   # threshold the controller compares err_norm against

        axes[3].semilogy(ts_step, rms_np, lw=0.4, alpha=0.7, color="purple",
                         label=r"RMS($\hat{u}$)  [state norm, proxy for |y|]")
        axes[3].semilogy(ts_step, tol_budget, lw=1.2, color="darkorange",
                         label=f"atol + rtol·RMS  =  {atol:.0e} + {rtol:.0e}·RMS  [PID tolerance budget]")
        axes[3].axhline(atol, ls=":", color="firebrick", lw=1.2,
                        label=f"atol = {atol:.0e}  (absolute floor; step refined when err below)")
        axes[3].axhline(atol / rtol, ls=":", color="steelblue", lw=1.0,
                        label=f"atol/rtol = {atol/rtol:.0e}  (crossover: rtol dominates above)")
        axes[3].set_ylabel("norm  [log scale]")
        axes[3].set_xlabel("t")
        axes[3].set_title(
            "PID tolerance budget: step is refined when err_norm > atol + rtol·RMS(ûhat)\n"
            f"atol={atol:.0e}, rtol={rtol:.0e}  —  below atol line: absolute-error regime; "
            "above atol/rtol line: relative-error regime"
        )
        axes[3].legend(fontsize=7)
        axes[3].grid(True, which="both", ls="--", alpha=0.35)
    else:
        axes[2].set_xlabel("t")

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"saved CFL diagnostics plot -> {path}")


# ---------------------------------------------------------------------------
# 6. Attractor diagnostics
# ---------------------------------------------------------------------------


def plot_attractor_diagnostics(
    u,
    save_ts,
    lengths: tuple[float, float] = (32.0, 32.0),
    beta: float = 1.0,
    gamma: float = 1.0,
    path_prefix: str = "ks2d_attractor",
    n_spectrum_times: int = 7,
):
    """Compute and plot attractor statistics at all saved times.

    Produces three separate figures:

    Fig 1 — time_series.png
        Spatial mean <u>(t), RMS fluctuations std(u)(t), energy density
        <u²>(t), and L2 norm ||u||_L2(t).  On the attractor the mean drifts
        down (KPZ physics) while RMS, energy, and L2 norm stay approximately
        stationary.

    Fig 2 — spectrum.png
        Radially-averaged 1D energy spectra E(k) at n_spectrum_times uniformly
        spaced saved frames, all on one log-scale plot. On the attractor the
        curves collapse. The linearly unstable peak k* = sqrt(β/2γ) is marked.

    Fig 3 — pdf.png
        Histogram of u - <u> values at the same selected times. Curves should
        overlap if the system is statistically stationary.
    """
    import numpy as np
    import matplotlib.pyplot as plt

    frames = np.asarray(u, dtype=np.float64)   # (T, Nx, Ny)
    T, nx, ny = frames.shape
    Lx, Ly = lengths
    ts = np.asarray(save_ts)

    # ── Time-series statistics ───────────────────────────────────────────────
    mean_t   = frames.mean(axis=(1, 2))
    energy_t = (frames ** 2).mean(axis=(1, 2))                       # <u²>
    rms_t    = np.sqrt(((frames - mean_t[:, None, None]) ** 2).mean(axis=(1, 2)))
    l2_t     = np.sqrt(energy_t * Lx * Ly)                           # ||u||_L2

    # ── Selected frame indices for spectrum / PDF ────────────────────────────
    idx = np.round(np.linspace(0, T - 1, n_spectrum_times)).astype(int)
    cmap_colors = plt.cm.plasma(np.linspace(0.1, 0.9, len(idx)))

    # ── Radially-averaged energy spectra ────────────────────────────────────
    # Use full fft2 (not rfft2) to avoid Hermitian-symmetry bookkeeping.
    kx_full = 2.0 * np.pi * np.fft.fftfreq(nx, d=Lx / nx)   # (nx,)
    ky_full = 2.0 * np.pi * np.fft.fftfreq(ny, d=Ly / ny)   # (ny,)
    k_mag_2d = np.sqrt(kx_full[:, None] ** 2 + ky_full[None, :] ** 2)  # (nx, ny)
    k_flat = k_mag_2d.ravel()

    k_max  = np.pi * min(nx / Lx, ny / Ly)   # Nyquist limit
    n_bins = min(nx, ny) // 2
    k_edges   = np.linspace(0.0, k_max, n_bins + 1)
    k_centers = 0.5 * (k_edges[:-1] + k_edges[1:])
    dk = k_edges[1] - k_edges[0]

    # Linearly unstable peak: lam(k) = β k² - γ k⁴, max at k* = sqrt(β/2γ).
    k_star = np.sqrt(beta / (2.0 * gamma))
    lam_k  = beta * k_centers ** 2 - gamma * k_centers ** 4   # for reference plot

    spectra = []
    for i in idx:
        uhat_full  = np.fft.fft2(frames[i]) / (nx * ny)
        power_flat = np.abs(uhat_full).ravel() ** 2
        E_k, _     = np.histogram(k_flat, bins=k_edges, weights=power_flat)
        counts, _  = np.histogram(k_flat, bins=k_edges)
        with np.errstate(invalid="ignore"):
            spectra.append(np.where(counts > 0, E_k / dk, 0.0))

    # ── Figure 1: time series ────────────────────────────────────────────────
    fig1, axes1 = plt.subplots(4, 1, figsize=(10, 10), sharex=True)

    axes1[0].plot(ts, mean_t, color="steelblue", lw=1.0)
    axes1[0].set_ylabel("<u>(t)")
    axes1[0].set_title("Spatial mean  (KPZ drift: expected to decrease)")
    axes1[0].grid(True, ls="--", alpha=0.35)

    axes1[1].plot(ts, rms_t, color="tomato", lw=1.0)
    axes1[1].set_ylabel("std(u)(t)")
    axes1[1].set_title("RMS fluctuations  (should be approx. constant on attractor)")
    axes1[1].grid(True, ls="--", alpha=0.35)

    axes1[2].plot(ts, energy_t, color="seagreen", lw=1.0)
    axes1[2].set_ylabel("E(t) = <u²>")
    axes1[2].set_title("Energy density  (should be approx. constant on attractor)")
    axes1[2].grid(True, ls="--", alpha=0.35)

    axes1[3].plot(ts, l2_t, color="darkorchid", lw=1.0)
    axes1[3].set_ylabel("||u||_L2")
    axes1[3].set_xlabel("t")
    axes1[3].set_title("L2 norm  (sqrt(Lx·Ly·<u²>))")
    axes1[3].grid(True, ls="--", alpha=0.35)

    fig1.tight_layout()
    p1 = f"{path_prefix}_time_series.png"
    fig1.savefig(p1, dpi=150)
    plt.close(fig1)
    print(f"saved time-series plot -> {p1}")

    # ── Figure 2: energy spectra ─────────────────────────────────────────────
    fig2, axes2 = plt.subplots(2, 1, figsize=(9, 8))

    # Top: energy spectra at selected times
    for j, (i, spec) in enumerate(zip(idx, spectra)):
        axes2[0].semilogy(k_centers, spec + 1e-30, color=cmap_colors[j],
                          lw=1.2, label=f"t={ts[i]:.1f}")
    axes2[0].axvline(k_star, ls="--", color="k", lw=1.2,
                     label=f"k* = {k_star:.3f}  (linear peak)")
    axes2[0].set_ylabel("E(k)  [log]")
    axes2[0].set_title("Radially-averaged energy spectrum  (curves should collapse on attractor)")
    axes2[0].legend(fontsize=7, ncol=2)
    axes2[0].grid(True, which="both", ls="--", alpha=0.35)

    # Bottom: linear growth rate for reference
    axes2[1].plot(k_centers, lam_k, color="steelblue", lw=1.5)
    axes2[1].axhline(0, color="k", lw=0.8, ls="--")
    axes2[1].axvline(k_star, ls="--", color="k", lw=1.2, label=f"k* = {k_star:.3f}")
    axes2[1].set_xlabel("wavenumber |k|")
    axes2[1].set_ylabel("λ(k) = βk² - γk⁴")
    axes2[1].set_title("Linear growth rate  (positive region = linearly unstable)")
    axes2[1].legend(fontsize=8)
    axes2[1].grid(True, ls="--", alpha=0.35)

    fig2.tight_layout()
    p2 = f"{path_prefix}_spectrum.png"
    fig2.savefig(p2, dpi=150)
    plt.close(fig2)
    print(f"saved spectrum plot -> {p2}")

    # ── Figure 3: PDF of centred u values ────────────────────────────────────
    fig3, ax3 = plt.subplots(figsize=(8, 5))
    for j, i in enumerate(idx):
        u_c = frames[i] - frames[i].mean()
        ax3.hist(u_c.ravel(), bins=120, density=True, histtype="step",
                 color=cmap_colors[j], lw=1.2, label=f"t={ts[i]:.1f}")
    ax3.set_xlabel("u - <u>")
    ax3.set_ylabel("PDF")
    ax3.set_title("Distribution of centred u  (curves should overlap on attractor)")
    ax3.legend(fontsize=7, ncol=2)
    ax3.grid(True, ls="--", alpha=0.35)

    fig3.tight_layout()
    p3 = f"{path_prefix}_pdf.png"
    fig3.savefig(p3, dpi=150)
    plt.close(fig3)
    print(f"saved PDF plot -> {p3}")

    # ── Print summary statistics ─────────────────────────────────────────────
    print("─" * 52)
    print(f"  Mean drift  : {mean_t[0]:+.4f}  ->  {mean_t[-1]:+.4f}")
    print(f"  RMS  range  : [{rms_t.min():.4f},  {rms_t.max():.4f}]  "
          f"(rel. var {(rms_t.max()-rms_t.min())/rms_t.mean()*100:.1f} %)")
    print(f"  Energy range: [{energy_t.min():.4f},  {energy_t.max():.4f}]  "
          f"(rel. var {(energy_t.max()-energy_t.min())/energy_t.mean()*100:.1f} %)")
    print(f"  L2 norm     : [{l2_t.min():.4f},  {l2_t.max():.4f}]")
    print("─" * 52)


# ---------------------------------------------------------------------------
# 6b. Hermitian diagnostics
# ---------------------------------------------------------------------------


def hermitian_diagnostics(uhat, nx: int, ny: int):
    """Measure how far the saved spectral state drifts from Hermitian symmetry.

    rfft2 stores only ky >= 0; the kx-conjugate pairing (uhat[kx,ky] =
    conj(uhat[-kx,-ky]) for ky=0 and ky=ny//2) is maintained purely by
    arithmetic inside the integrator.  A complex IMEX solver may violate it
    at double-precision roundoff each step; the unstable linear band then
    amplifies any symmetry-broken seed at rate lam_max, making the violation
    grow exponentially while the physical field (seen through irfft2) stays
    bounded.

    Returns a dict with keys ``herm_resid``, ``herm_resid_rel``,
    ``e_physical``, ``e_spectral_ghost``, ``parseval_ratio`` — each a 1-D
    array of length T.  See ``plot_hermitian_diagnostics`` for interpretation.
    """
    uhat = jnp.asarray(uhat)  # (T, nx, ny//2+1)

    # Round-trip: project onto the Hermitian manifold.
    u_rt = jnp.fft.irfft2(uhat, s=(nx, ny), axes=(-2, -1))
    uhat_herm = jnp.fft.rfft2(u_rt, axes=(-2, -1))

    delta = uhat - uhat_herm                                        # non-Hermitian part

    herm_resid     = jnp.abs(delta).max(axis=(-2, -1))             # (T,)
    uhat_amp       = jnp.abs(uhat).max(axis=(-2, -1))              # (T,)
    herm_resid_rel = herm_resid / (uhat_amp + 1e-300)

    e_physical       = (u_rt ** 2).mean(axis=(-2, -1))             # (T,)
    e_spectral_ghost = (jnp.abs(delta) ** 2).mean(axis=(-2, -1))   # (T,)

    # Parseval for rfft2: ky=0 and ky=ny//2 columns appear once; all others twice.
    w = jnp.ones(ny // 2 + 1, dtype=jnp.float64).at[1 : ny // 2].set(2.0)
    e_spectral    = (w * (jnp.abs(uhat) ** 2)).sum(axis=(-2, -1)) / (nx * ny) ** 2
    parseval_ratio = e_spectral / (e_physical + 1e-300)

    return {
        "herm_resid":       herm_resid,
        "herm_resid_rel":   herm_resid_rel,
        "e_physical":       e_physical,
        "e_spectral_ghost": e_spectral_ghost,
        "parseval_ratio":   parseval_ratio,
    }


def plot_hermitian_diagnostics(
    diag: dict,
    save_ts,
    path: str = "ks2d_hermitian.png",
):
    """Plot the Hermitian-symmetry diagnostics returned by ``hermitian_diagnostics``.

    Four panels:

    1. ``herm_resid`` (log) — absolute max non-Hermitian component; should sit
       near machine epsilon (~1e-16) for a well-behaved run. Exponential growth
       starting around t~175 confirms the symmetry-breaking instability.
    2. ``herm_resid_rel`` (log) — relative version; crosses 1 when ghost modes
       match physical amplitude (blow-up imminent).
    3. ``e_physical`` (lin) — physical energy seen by irfft2; stays bounded even
       as ghosts grow.
    4. Ghost energy ``e_spectral_ghost`` (log) and ``parseval_ratio`` (log) —
       both diverge when the non-Hermitian component carries significant energy.
    """
    import numpy as np
    import matplotlib.pyplot as plt

    ts  = np.asarray(save_ts)
    hr  = np.asarray(diag["herm_resid"])
    hrr = np.asarray(diag["herm_resid_rel"])
    ep  = np.asarray(diag["e_physical"])
    eg  = np.asarray(diag["e_spectral_ghost"])
    pr  = np.asarray(diag["parseval_ratio"])

    fig, axes = plt.subplots(4, 1, figsize=(10, 12), sharex=True)

    axes[0].semilogy(ts, hr, lw=1.0, color="steelblue")
    axes[0].axhline(1e-14, ls="--", lw=0.8, color="gray", label="~machine eps (float64)")
    axes[0].set_ylabel("max|δû|  (log)")
    axes[0].set_title("Hermitian residual — absolute")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, which="both", ls="--", alpha=0.35)

    axes[1].semilogy(ts, hrr, lw=1.0, color="darkorange")
    axes[1].axhline(1.0, ls="--", lw=0.8, color="red", label="ghost = physical amplitude")
    axes[1].set_ylabel("max|δû| / max|û|  (log)")
    axes[1].set_title("Hermitian residual — relative")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, which="both", ls="--", alpha=0.35)

    axes[2].plot(ts, ep, lw=1.0, color="seagreen")
    axes[2].set_ylabel("⟨u²⟩")
    axes[2].set_title("Physical energy  (irfft2 view — bounded even when ghosts grow)")
    axes[2].grid(True, ls="--", alpha=0.35)

    ax3  = axes[3]
    ax3b = ax3.twinx()
    ax3.semilogy(ts, eg, lw=1.0, color="tomato",  label="ghost energy ⟨|δû|²⟩")
    ax3b.semilogy(ts, pr, lw=1.0, color="purple", ls="--", label="Parseval ratio")
    ax3b.axhline(1.0, ls=":", lw=0.7, color="gray")
    ax3.set_ylabel("⟨|δû|²⟩  (log)", color="tomato")
    ax3b.set_ylabel("E_spectral / E_physical  (log)", color="purple")
    ax3.set_title("Ghost energy & Parseval ratio  (both diverge if symmetry is broken)")
    ax3.set_xlabel("t")
    lines1, labels1 = ax3.get_legend_handles_labels()
    lines2, labels2 = ax3b.get_legend_handles_labels()
    ax3.legend(lines1 + lines2, labels1 + labels2, fontsize=8)
    ax3.grid(True, which="both", ls="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"saved Hermitian diagnostics -> {path}")


# ---------------------------------------------------------------------------
# 7. Main: load attractor state from GIF last frame, then run + diagnostics
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    Lx = Ly = 128.0

    # Accept an optional GIF path as a command-line argument.
    gif_path = sys.argv[1] if len(sys.argv) > 1 else "ks2d_gaussian_22.gif"

    # ── Load attractor IC from last frame of the GIF ─────────────────────────
    print(f"=== Loading attractor IC from: {gif_path} ===")
    u_attractor = load_last_frame_from_gif(gif_path, target_std=10.0)

    # ── Run simulation from attractor ────────────────────────────────────────
    T_SIM    = 500.0
    N_FRAMES = 1001
    print(f"\n=== Simulation: {T_SIM} time units, {N_FRAMES} frames ===")
    ts = jnp.linspace(0.0, T_SIM, N_FRAMES)
    RTOL, ATOL = 1e-5, 1e-4
    u, uhat, stats, step_ts, rms_hat = solve_ks2d(
        u_attractor, ts, lengths=(Lx, Ly), record_steps=True, progress=True,
        rtol=RTOL, atol=ATOL,
    )

    print("u   :", u.shape, u.dtype)
    print("uhat:", uhat.shape, uhat.dtype)
    print("finite:", bool(jnp.all(jnp.isfinite(u))))
    means = u.mean(axis=(1, 2))
    print("spatial mean drift <u>(t): %.4f -> %.4f (decreasing = expected)"
          % (means[0], means[-1]))

    plot_diagnostics(stats, step_ts, path="ks2d_attractor_diagnostics.png")

    Nx, Ny = u_attractor.shape
    hdiag = hermitian_diagnostics(uhat, nx=Nx, ny=Ny)
    print("Hermitian residual (first/last):",
          float(hdiag["herm_resid"][0]), "->", float(hdiag["herm_resid"][-1]))
    print("Parseval ratio     (first/last):",
          float(hdiag["parseval_ratio"][0]), "->", float(hdiag["parseval_ratio"][-1]))
    plot_hermitian_diagnostics(hdiag, ts, path="ks2d_attractor_hermitian.png")

    plot_cfl_diagnostics(
        uhat, ts, step_ts, lengths=(Lx, Ly), alpha=1.0,
        rms_hat=rms_hat, rtol=RTOL, atol=ATOL,
        path="ks2d_cfl_diagnostics.png",
    )
    plot_attractor_diagnostics(
        u, ts, lengths=(Lx, Ly), beta=1.0, gamma=1.0,
        path_prefix="ks2d_attractor",
    )
    save_gif(u, "ks2d_attractor.gif", fps=25, upscale=1)
