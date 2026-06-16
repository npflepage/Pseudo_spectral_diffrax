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
      * Sil3 IMEX with the same one-shot lineax diagonal root finder.

One genuine physical difference vs 1D:
    The spatial mean is NOT conserved here:  d/dt <u> = -(alpha/2) <|grad u|^2> <= 0,
    so u drifts downward in time (KPZ-like growth of -u). This is physics,
    not a bug. For visualisation the GIF renderer subtracts the per-frame
    mean by default.

V1 restrictions (as requested): single initial condition only (no batching).

Performance notes:
  1. progress=False by default: TqdmProgressMeter inserts a device->host sync
     every step, stalling the XLA pipeline. Pass progress=True only when
     actively debugging step counts.
  2. scan_kind="lax" on Sil3: the default "checkpointed" mode exists for
     reverse-mode autodiff through stages; we never differentiate through the
     solve, so this saves compile time and a small runtime constant.
  3. _complex_rms_norm avoids a redundant per-element sqrt and counts complex
     DOFs correctly (2 real DOF per complex element).
  4. Ghost cancellation: the explicit nonlinear term subtracts lam*ghost so
     the net ghost rate (explicit + implicit) is exactly zero, keeping the
     state on the Hermitian manifold without a split representation.

Diagnostics (two figures):
  * plot_diagnostics — 4-panel combined: time step / RMS norm & Hermitian
    residual / max|∇u| / CFL estimate.
  * plot_field_stats — 2-panel: PDF of (u - <u>) and radially-averaged energy
    spectrum, both at 10 regularly spaced saved frames.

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
# 1. One-shot lineax root finder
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
    needed: DiagonalLinearOperator's structure is intrinsic.
    """

    rtol: float = 1e-6
    atol: float = 1e-6
    norm: Callable = optx.max_norm

    def init(self, fn, y, args, options, f_struct, aux_struct, tags):
        del fn, y, args, options, f_struct, aux_struct, tags
        return _OneShotState(solved=jnp.array(False))

    def step(self, fn, y, args, options, state, tags):
        del options, tags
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

    Ghost cancellation: the implicit linear term lam*uhat amplifies any
    anti-Hermitian component as exp(lam_max*t).  The nonlinear VF subtracts
    lam*ghost so the net ghost rate (explicit + implicit) is exactly zero,
    keeping the state on the Hermitian manifold without a split representation.
    """

    lam = beta * k2 - gamma * k2**2  # real, shape (nx, ny//2+1)

    # Combined de-aliasing + DC-pin mask.
    nl_mask = dealias * (k2 > 0).astype(jnp.float64)

    # Precompute ik = i*[kx; ky] so both gradient FFTs are batched.
    ik = jnp.stack([
        jnp.broadcast_to(1j * kx, k2.shape),
        jnp.broadcast_to(1j * ky, k2.shape),
    ])  # (2, nx, ny//2+1)

    # Project onto Hermitian manifold (only ky=0 and ky=ny//2 columns matter).
    def _hermitize(uhat_):
        flip = jnp.concatenate([uhat_[:1], uhat_[1:][::-1]], axis=0)
        sym  = 0.5 * (uhat_ + jnp.conj(flip))
        uhat_ = uhat_.at[:, 0].set(sym[:, 0])
        if ny % 2 == 0:
            uhat_ = uhat_.at[:, ny // 2].set(sym[:, ny // 2])
        return uhat_

    def nonlinear_vf(t, uhat, args):
        del t, args
        g = jnp.fft.irfft2(ik * uhat, s=(nx, ny), axes=(-2, -1))  # (2, nx, ny)
        grad2 = jnp.einsum("cij,cij->ij", g**2, g**2)                   # ux^2 + uy^2
        nl = (-0.5 * alpha) * (nl_mask * jnp.fft.rfft2(grad2))
        ghost = uhat - _hermitize(uhat)
        nl = nl - lam * ghost
        return nl

    def linear_vf(t, uhat, args):
        del t, args
        return lam * uhat

    return diffrax.MultiTerm(diffrax.ODETerm(nonlinear_vf), diffrax.ODETerm(linear_vf))


def _complex_rms_norm(x) -> jax.Array:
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
    dt0: float = 1e-1,
    max_steps: int = int(1e6),
    progress: bool = False,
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
        Domain sizes (Lx, Ly) and the 3 equation coefficients.
    progress
        Show a diffrax/tqdm progress bar. Disabled by default (inserts
        a device->host sync every step).
    return_physical
        If True (default) reconstruct the physical-space solution via irfft2.
        Set False to skip when you only need spectral coefficients.
    record_steps
        If True, record t and RMS(uhat) at every accepted step for diagnostics.
        Returns a 5-tuple ``(u, uhat, stats, step_ts, rms_hat)`` instead of 3.

    Returns
    -------
    u : real array (T, Nx, Ny) or None
    uhat : complex array (T, Nx, Ny//2+1)
    stats : dict  —  num_steps / num_accepted_steps / num_rejected_steps
    step_ts : 1D array  (only when record_steps=True)
    rms_hat : 1D array  (only when record_steps=True)
    """
    u0 = jnp.asarray(u0, dtype=jnp.float64)
    if u0.ndim != 2:
        raise ValueError(f"V1 accepts a single 2D initial condition; got shape {u0.shape}.")
    save_ts = jnp.asarray(save_ts, dtype=jnp.float64)

    nx, ny = u0.shape
    lx_dom, ly_dom = lengths
    kx, ky, k2, dealias = _spectral_operators_2d(nx, ny, lx_dom, ly_dom)
    terms = _make_terms_2d(nx, ny, kx, ky, k2, dealias, alpha, beta, gamma)

    solver = diffrax.Sil3(
        root_finder=FourierDiagonalLinearRootFinder(),
        root_find_max_steps=1,
        scan_kind="lax",
    )
    controller = diffrax.PIDController(rtol=rtol, atol=atol, norm=_complex_rms_norm)

    if record_steps:
        saveat = diffrax.SaveAt(subs={
            "data":    diffrax.SubSaveAt(ts=save_ts),
            "step_ts": diffrax.SubSaveAt(steps=True, fn=lambda t, y, args: t),
            "rms_hat": diffrax.SubSaveAt(steps=True, fn=lambda t, y, args: _complex_rms_norm(y)),
        })
    else:
        saveat = diffrax.SaveAt(ts=save_ts)

    meter = diffrax.TqdmProgressMeter() if progress else diffrax.NoProgressMeter()

    no_dc = (k2 > 0).astype(jnp.float64)

    @jax.jit
    def _solve(u0_):
        uhat0 = dealias * no_dc * jnp.fft.rfft2(u0_)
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


# ---------------------------------------------------------------------------
# 4. Fast GIF rendering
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

    Colormap applied to the entire (T, Nx, Ny) stack in one vectorised numpy
    call; frames upscaled with PIL in one pass. No matplotlib figures.
    """
    import numpy as np
    from matplotlib import colormaps
    from PIL import Image

    frames = np.asarray(u, dtype=np.float64)
    if remove_mean:
        frames = frames - frames.mean(axis=(1, 2), keepdims=True)

    vmax = np.percentile(np.abs(frames), robust_percentile)
    vmax = vmax if vmax > 0 else 1.0
    norm = np.clip(frames / (2.0 * vmax) + 0.5, 0.0, 1.0)

    rgba = (colormaps[cmap](norm) * 255).astype(np.uint8)
    rgba = np.flip(rgba.transpose(0, 2, 1, 3), axis=1)  # (T, Ny, Nx, 4)

    t_, h, w = rgba.shape[:3]
    size = (w * upscale, h * upscale)
    imgs = [Image.fromarray(f[..., :3]).resize(size, Image.BILINEAR) for f in rgba]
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
# 5. Combined solver diagnostics (4 panels)
# ---------------------------------------------------------------------------


def plot_diagnostics(
    stats,
    uhat,
    save_ts,
    step_ts=None,
    rms_hat=None,
    lengths: tuple[float, float] = (32.0, 32.0),
    alpha: float = 1.0,
    rtol: float = 1e-5,
    atol: float = 1e-4,
    path: str = "ks2d_diagnostics.png",
):
    """Four-panel combined solver diagnostic plot.

    Panel 1 — dt (time step history; requires step_ts).
    Panel 2 — RMS(uhat) at saved frames (norm following) + Hermitian residual
               on a twin log axis (symmetry health).
    Panel 3 — max|∇u|(t) at saved frames (CFL driver).
    Panel 4 — CFL number estimate α·max|∇u|·k_max·dt_min/2 (requires step_ts).

    If step_ts is None panels 1 and 4 are replaced by a text summary of
    step-count statistics.
    """
    import numpy as np
    import matplotlib.pyplot as plt

    # ── Print step-count summary ─────────────────────────────────────────────
    n_total    = int(stats["num_steps"])
    n_accepted = int(stats["num_accepted_steps"])
    n_rejected = int(stats["num_rejected_steps"])
    reject_pct = 100.0 * n_rejected / n_total if n_total > 0 else 0.0
    print("─" * 42)
    print(f"  Total steps    : {n_total:>10,}")
    print(f"  Accepted steps : {n_accepted:>10,}")
    print(f"  Rejected steps : {n_rejected:>10,}  ({reject_pct:.1f} %)")
    print("─" * 42)

    uhat_np  = np.asarray(uhat)       # (T, nx, ny//2+1)
    ts_save  = np.asarray(save_ts)    # (T,)
    T, nx, nyhalf = uhat_np.shape
    ny = (nyhalf - 1) * 2
    Lx, Ly = lengths

    # ── Quantities derived from saved uhat ──────────────────────────────────
    # RMS norm at saved frames (same formula as _complex_rms_norm).
    rms_frames = np.sqrt(
        np.mean(np.real(uhat_np)**2 + np.imag(uhat_np)**2, axis=(-2, -1))
    )

    # Hermitian residual: max|uhat - rfft2(irfft2(uhat))|
    u_rt      = np.fft.irfft2(uhat_np, s=(nx, ny), axes=(-2, -1))
    uhat_herm = np.fft.rfft2(u_rt, axes=(-2, -1))
    delta     = uhat_np - uhat_herm
    herm_abs  = np.abs(delta).max(axis=(-2, -1))                   # (T,)
    herm_rel  = herm_abs / (np.abs(uhat_np).max(axis=(-2, -1)) + 1e-300)

    # max|∇u| at saved frames.
    kx_np = 2.0 * np.pi * np.fft.fftfreq(nx, d=Lx / nx)[:, None]
    ky_np = 2.0 * np.pi * np.fft.rfftfreq(ny, d=Ly / ny)[None, :]
    jx_np = np.abs(np.fft.fftfreq(nx) * nx)[:, None]
    jy_np = np.arange(ny // 2 + 1)[None, :]
    dealias_np = (jx_np <= nx // 3) & (jy_np <= ny // 3)
    grad_max = np.empty(T)
    for i in range(T):
        uh = uhat_np[i] * dealias_np
        gx = np.fft.irfft2(1j * kx_np * uh, s=(nx, ny))
        gy = np.fft.irfft2(1j * ky_np * uh, s=(nx, ny))
        grad_max[i] = np.sqrt(gx**2 + gy**2).max()

    # ── Quantities from step_ts (optional) ──────────────────────────────────
    have_steps = step_ts is not None
    if have_steps:
        ts_step  = np.asarray(step_ts)
        dt_step  = np.diff(ts_step)
        t_mid    = 0.5 * (ts_step[:-1] + ts_step[1:])
        window   = max(1, len(dt_step) // 200)
        dt_smooth = np.convolve(dt_step, np.ones(window) / window, mode="valid")
        t_smooth  = t_mid[window - 1:]

        k_max = (2.0 / 3.0) * np.pi * min(nx / Lx, ny / Ly)
        dt_min_per_frame = np.empty(T)
        for i, t in enumerate(ts_save):
            t_lo = ts_save[i - 1] if i > 0 else 0.0
            mask = (t_mid >= t_lo) & (t_mid < t)
            dt_min_per_frame[i] = dt_step[mask].min() if mask.any() else np.nan
        cfl = 0.5 * alpha * grad_max * k_max * dt_min_per_frame

    # ── Figure ───────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(4, 1, figsize=(11, 12), sharex=True)

    # Panel 1 — dt
    if have_steps:
        axes[0].semilogy(t_mid, dt_step, lw=0.3, alpha=0.4, color="steelblue", label="raw dt")
        axes[0].semilogy(t_smooth, dt_smooth, lw=1.3, color="tomato",
                         label=f"running mean (w={window})")
        axes[0].legend(fontsize=7)
    else:
        axes[0].text(0.5, 0.5,
                     f"Steps: {n_total:,}  accepted: {n_accepted:,}  rejected: {n_rejected:,}",
                     ha="center", va="center", transform=axes[0].transAxes)
    axes[0].set_ylabel("dt  [log]")
    axes[0].set_title("Adaptive time step")
    axes[0].grid(True, which="both", ls="--", alpha=0.35)

    # Panel 2 — norm + Hermitian residual (twin axes)
    ax2b = axes[1].twinx()
    axes[1].semilogy(ts_save, rms_frames, lw=1.2, color="steelblue", label="RMS(ûhat)")
    ax2b.semilogy(ts_save, herm_abs, lw=1.0, color="tomato", ls="--", label="Herm. resid.")
    ax2b.semilogy(ts_save, herm_rel, lw=0.8, color="firebrick", ls=":", alpha=0.7,
                  label="Herm. resid. (rel.)")
    ax2b.axhline(1e-14, ls="--", lw=0.7, color="gray", label="~machine eps")
    axes[1].set_ylabel("RMS(ûhat)  [log]", color="steelblue")
    ax2b.set_ylabel("Hermitian residual  [log]", color="tomato")
    axes[1].set_title("State norm (RMS) and Hermitian residual")
    lines1, labels1 = axes[1].get_legend_handles_labels()
    lines2, labels2 = ax2b.get_legend_handles_labels()
    axes[1].legend(lines1 + lines2, labels1 + labels2, fontsize=7, loc="upper left")
    axes[1].grid(True, which="both", ls="--", alpha=0.35)

    # Panel 3 — max|∇u|
    axes[2].plot(ts_save, grad_max, lw=1.0, color="seagreen", label=r"max|∇u|(t)")
    half_max = 0.5 * grad_max.max()
    idx_rise = np.where(grad_max > half_max)[0]
    if idx_rise.size:
        t_rise = ts_save[idx_rise[0]]
        axes[2].axvline(t_rise, ls=":", color="k", alpha=0.6, lw=1.0,
                        label=f"first 50 %-max at t≈{t_rise:.0f}")
    axes[2].set_ylabel(r"max|∇u|")
    axes[2].set_title(r"Max gradient magnitude  (CFL driver — anti-correlates with dt)")
    axes[2].legend(fontsize=7)
    axes[2].grid(True, ls="--", alpha=0.35)

    # Panel 4 — CFL estimate
    if have_steps:
        axes[3].plot(ts_save, cfl, lw=1.0, color="darkorchid",
                     label=r"CFL = α·max|∇u|·k$_{max}$·dt/2")
        axes[3].axhline(1.0, ls="--", color="firebrick", lw=1.2, label="CFL = 1  (limit)")
        axes[3].legend(fontsize=7)
    else:
        axes[3].text(0.5, 0.5, "step_ts not recorded  —  pass record_steps=True",
                     ha="center", va="center", transform=axes[3].transAxes)
    axes[3].set_ylabel("CFL estimate")
    axes[3].set_xlabel("t")
    axes[3].set_title("CFL condition  (> 1 → controller forced to shrink dt)")
    axes[3].grid(True, ls="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"saved diagnostics -> {path}")


# ---------------------------------------------------------------------------
# 6. Field statistics (PDF + spectrum)
# ---------------------------------------------------------------------------


def plot_field_stats(
    u,
    save_ts,
    lengths: tuple[float, float] = (32.0, 32.0),
    beta: float = 1.0,
    gamma: float = 1.0,
    n_snapshots: int = 10,
    path: str = "ks2d_field_stats.png",
):
    """Two-panel field statistics at n_snapshots regularly spaced saved frames.

    Panel 1 — Histogram (PDF) of centred values u - <u>.
               Curves should overlap when the system is statistically stationary.
    Panel 2 — Radially-averaged 1D energy spectrum E(k).
               Curves should collapse on the attractor. The linearly unstable
               peak k* = sqrt(β / 2γ) is marked.
    """
    import numpy as np
    import matplotlib.pyplot as plt

    frames = np.asarray(u, dtype=np.float64)   # (T, Nx, Ny)
    T, nx, ny = frames.shape
    Lx, Ly = lengths
    ts = np.asarray(save_ts)

    idx    = np.round(np.linspace(0, T - 1, n_snapshots)).astype(int)
    colors = plt.cm.plasma(np.linspace(0.1, 0.9, len(idx)))

    # ── Radially-averaged spectra ────────────────────────────────────────────
    kx_full   = 2.0 * np.pi * np.fft.fftfreq(nx, d=Lx / nx)
    ky_full   = 2.0 * np.pi * np.fft.fftfreq(ny, d=Ly / ny)
    k_mag_2d  = np.sqrt(kx_full[:, None]**2 + ky_full[None, :]**2)
    k_flat    = k_mag_2d.ravel()
    k_max     = np.pi * min(nx / Lx, ny / Ly)
    n_bins    = min(nx, ny) // 2
    k_edges   = np.linspace(0.0, k_max, n_bins + 1)
    k_centers = 0.5 * (k_edges[:-1] + k_edges[1:])
    dk        = k_edges[1] - k_edges[0]
    k_star    = np.sqrt(beta / (2.0 * gamma))

    spectra = []
    for i in idx:
        uhat_full  = np.fft.fft2(frames[i]) / (nx * ny)
        power_flat = np.abs(uhat_full).ravel()**2
        E_k, _     = np.histogram(k_flat, bins=k_edges, weights=power_flat)
        counts, _  = np.histogram(k_flat, bins=k_edges)
        with np.errstate(invalid="ignore"):
            spectra.append(np.where(counts > 0, E_k / dk, 0.0))

    # ── Figure ───────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 1, figsize=(9, 9))

    # Panel 1 — PDF of u - <u>
    for j, i in enumerate(idx):
        u_c = frames[i] - frames[i].mean()
        axes[0].hist(u_c.ravel(), bins=120, density=True, histtype="step",
                     color=colors[j], lw=1.2, label=f"t={ts[i]:.1f}")
    axes[0].set_xlabel("u − ⟨u⟩")
    axes[0].set_ylabel("PDF")
    axes[0].set_title("Distribution of centred u  (curves overlap → stationary)")
    axes[0].legend(fontsize=7, ncol=2)
    axes[0].grid(True, ls="--", alpha=0.35)

    # Panel 2 — energy spectra
    for j, (i, spec) in enumerate(zip(idx, spectra)):
        axes[1].semilogy(k_centers, spec + 1e-30, color=colors[j],
                         lw=1.2, label=f"t={ts[i]:.1f}")
    axes[1].axvline(k_star, ls="--", color="k", lw=1.2,
                    label=f"k* = {k_star:.3f}  (linear peak)")
    axes[1].set_xlabel("wavenumber |k|")
    axes[1].set_ylabel("E(k)  [log]")
    axes[1].set_title("Radially-averaged energy spectrum  (curves collapse → attractor)")
    axes[1].legend(fontsize=7, ncol=2)
    axes[1].grid(True, which="both", ls="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"saved field statistics -> {path}")


# ---------------------------------------------------------------------------
# 7. Test: 2D Gaussian blob
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    Nx = Ny = 512+256
    Lx = Ly = 512.0
    x = jnp.linspace(0.0, Lx, Nx, endpoint=False)
    y = jnp.linspace(0.0, Ly, Ny, endpoint=False)
    X, Y = jnp.meshgrid(x, y, indexing="ij")

    sig2 = 2.0 * 3.0**2
    pos_centers = [(0.50 * Lx, 0.50 * Ly)]
    neg_centers = [
        (0.25 * Lx, 0.25 * Ly),
        (0.75 * Lx, 0.25 * Ly),
        (0.25 * Lx, 0.75 * Ly),
        (0.75 * Lx, 0.75 * Ly),
    ]
    sub_centers = [
        (fx * Lx, fy * Ly)
        for fx in (1/8, 3/8, 5/8, 7/8)
        for fy in (1/8, 3/8, 5/8, 7/8)
    ]
    gauss = lambda cx, cy: jnp.exp(-((X - cx)**2 + (Y - cy)**2) / sig2)
    u0 = (
          sum(10 * gauss(cx, cy) for cx, cy in pos_centers)
        - sum(10 * gauss(cx, cy) for cx, cy in neg_centers)
        + sum(10 * gauss(cx, cy) for cx, cy in sub_centers)
    )

    ts = jnp.linspace(0.0, 250, 501)
    RTOL, ATOL = 1e-4, 1e-4
    u, uhat, stats, step_ts, rms_hat = solve_ks2d(
        u0, ts, lengths=(Lx, Ly), record_steps=True, progress=True,
        rtol=RTOL, atol=ATOL,
    )

    print("u   :", u.shape, u.dtype)
    print("uhat:", uhat.shape, uhat.dtype)
    print("finite:", bool(jnp.all(jnp.isfinite(u))))
    means = u.mean(axis=(1, 2))
    print("spatial mean drift <u>(t): %.4f -> %.4f (decreasing = expected)"
          % (float(means[0]), float(means[-1])))

    plot_diagnostics(
        stats, uhat, ts, step_ts=step_ts, rms_hat=rms_hat,
        lengths=(Lx, Ly), alpha=1.0, rtol=RTOL, atol=ATOL,
        path="ks2d_diagnostics.png",
    )
    plot_field_stats(u, ts, lengths=(Lx, Ly), beta=1.0, gamma=1.0,
                     path="ks2d_field_stats.png")
    save_gif(u, "ks2d_gaussian.gif", fps=25, upscale=1)
