"""
Pseudo-spectral solver for 2D ACTIVE TURBULENCE
(generalised Navier-Stokes: NS advection + KS-type banded linear operator)
==========================================================================

    d_t w + (u . grad) w = beta * Lap w - gamma * Lap^2 w - mu * w,
    u = ( d_y psi, -d_x psi),   w = -Lap psi,
    (x, y) in [0, Lx) x [0, Ly), doubly periodic.

What this is — a deliberate KS x NS hybrid:
    Take the 2D Navier-Stokes vorticity equation and REPLACE the dissipative
    Laplacian  +nu*Lap w  with the Kuramoto-Sivashinsky linear operator
    "anti-diffusion + hyperdiffusion":
        F[ beta*Lap w - gamma*Lap^2 w ]  ->  (beta*k2 - gamma*k2^2) what,
    i.e. exactly the KS symbol  lam(k) = beta*k2 - gamma*k2^2.  The advection
    u.grad w is the genuine 2D Navier-Stokes convection (conservative).  This
    is the "generalised Navier-Stokes" / mesoscale active-turbulence model of
    Wensink, Dunkel et al. (bacterial suspensions, 2012-13): the banded linear
    instability stands in for the energy that active swimmers pump into the
    fluid, and there is NO external forcing term — the anti-diffusion IS the
    source.

Self-driven, no forcing needed:
    lam(k) = beta*k2 - gamma*k2^2 is POSITIVE on a band 0 < k < sqrt(beta/gamma),
    peaking at the pattern wavenumber  k* = sqrt(beta / (2 gamma))  with growth
    rate  lam_max = beta^2 / (4 gamma).  Low-to-moderate modes grow, advection
    saturates and stirs them, hyperdiffusion -gamma*k4 drains the small scales.
    Energy enters and leaves through the linear operator at opposite ends of
    the spectrum, so the equation feeds itself — delete the Kolmogorov forcing
    that the NS parent needed.

Why a large-scale drag -mu*w IS needed (the one new ingredient):
    Unlike the KS gradient nonlinearity (not energy-conserving, self-limiting),
    the NS advection here CONSERVES energy and, in 2D, sends it toward LARGE
    scales (inverse cascade).  But the only sink, -gamma*k4, sits at SMALL
    scales; at large scales lam ~ +beta*k2 > 0 keeps injecting with nothing to
    catch it -> a box-scale condensate would grow without bound.  A constant
    Ekman/Rayleigh drag  -mu  shifts lam down by mu, damping every mode below
    k_lo = sqrt(mu/beta) and killing the condensate, while leaving the band
    around k* unstable as long as  mu < lam_max = beta^2/(4 gamma).  It stays
    DIAGONAL, so the one-shot solver is untouched.

Architecture inherited verbatim:
    * State : single rfft2 array what (nx, ny//2+1), complex.  Velocity is
      recovered on demand from the streamfunction (psi = what/k2).
    * Implicit/linear  : lam * what,  lam = beta*k2 - gamma*k2^2 - mu
                         (DIAGONAL, real) -> same one-shot lineax Diagonal
                         root finder.  Treating the unstable band + the stiff
                         k^4 implicitly is exactly what KS does.
    * Explicit/nonlin  : -dealias( rfft2(u*w_x + v*w_y) ) - lam*ghost.
      The ghost-cancellation line is LOAD-BEARING here (positive band, like KS;
      unlike the purely-dissipative Kolmogorov NS where it was only hygiene).
    * Sil3 IMEX, PID controller, _complex_rms_norm, 2/3 dealiasing : identical.

Two observables, two of everything (as in the NS parent):
    Vorticity GIF (signed, diverging) + velocity-magnitude GIF (sequential),
    a 4-panel solver-health plot and a 3-panel field-statistics plot.

Requirements
------------
    pip install jax diffrax tqdm pillow matplotlib
"""

from __future__ import annotations

from collections.abc import Callable

import jax

# Anti-diffusion + k^4 hyperdiffusion -> stiff; spectral accuracy wants float64.
jax.config.update("jax_enable_x64", True)

import equinox as eqx  # noqa: E402
import jax.flatten_util as jfu  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import jax.tree_util as jtu  # noqa: E402

import diffrax  # noqa: E402
import lineax as lx  # noqa: E402
import optimistix as optx  # noqa: E402


# ---------------------------------------------------------------------------
# 1. One-shot lineax root finder  (identical to KS / NS)
# ---------------------------------------------------------------------------


class _OneShotState(eqx.Module):
    solved: jax.Array  # bool scalar


class FourierDiagonalLinearRootFinder(optx.AbstractRootFinder):
    """Exact solver for root problems ``f(z) = A z - b`` with diagonal ``A``.

    Valid for the implicit (ESDIRK) stages of diffrax IMEX solvers whenever
    the implicit vector field is linear and diagonal in the state
    representation -- here, the spectral symbol lam = beta*k2 - gamma*k2^2 - mu
    acting on rfft2 coefficients.  The affine structure is recovered by probing
    (f(0) = -b, f(1) - f(0) = diag(A)) and solved with lineax.Diagonal().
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
    """Wavenumber grids and 2/3-rule de-aliasing mask for rfft2 layout."""
    kx = 2.0 * jnp.pi * jnp.fft.fftfreq(nx, d=lx_dom / nx)    # (nx,)
    ky = 2.0 * jnp.pi * jnp.fft.rfftfreq(ny, d=ly_dom / ny)   # (ny//2+1,)
    kx = kx[:, None]   # (nx, 1)
    ky = ky[None, :]   # (1, ny//2+1)
    k2 = kx**2 + ky**2  # |k|^2, broadcasts to (nx, ny//2+1)

    jx = jnp.abs(jnp.fft.fftfreq(nx) * nx)[:, None]  # |mode| along x
    jy = jnp.arange(ny // 2 + 1)[None, :]            #  mode  along y
    dealias = ((jx <= nx // 3) & (jy <= ny // 3)).astype(jnp.float64)
    return kx, ky, k2, dealias


def _make_terms_2d(nx, ny, kx, ky, k2, dealias, beta, gamma, mu):
    """diffrax MultiTerm(explicit_nonlinear, implicit_linear) for active turb.

    Implicit linear : lam * what,  lam = beta*k2 - gamma*k2^2 - mu  (diagonal).
                      POSITIVE on the band sqrt(mu/beta) < k < (upper root):
                      this is the self-driving instability.
    Explicit nonlin : -dealias( rfft2(u*w_x + v*w_y) ) - lam*ghost.

    Ghost cancellation is LOAD-BEARING: the positive band would amplify any
    anti-Hermitian component as exp(lam_max*t) (the KS failure mode).  The
    explicit term subtracts lam*ghost so the net ghost rate is exactly zero.
    """

    lam = beta * k2 - gamma * k2**2 - mu             # real, shape (nx, ny//2+1)
    inv_k2 = jnp.where(k2 > 0, 1.0 / k2, 0.0)        # streamfunction solve; DC pinned
    nl_mask = dealias * (k2 > 0).astype(jnp.float64)

    # Project onto Hermitian manifold (only ky=0 and ky=ny//2 columns matter).
    def _hermitize(what_):
        flip = jnp.concatenate([what_[:1], what_[1:][::-1]], axis=0)
        sym  = 0.5 * (what_ + jnp.conj(flip))
        what_ = what_.at[:, 0].set(sym[:, 0])
        if ny % 2 == 0:
            what_ = what_.at[:, ny // 2].set(sym[:, ny // 2])
        return what_

    def nonlinear_vf(t, what, args):
        del t, args
        psi = inv_k2 * what
        # Batch the 4 inverse transforms: u, v, w_x, w_y in one kernel launch.
        spec = jnp.stack([
            1j * ky * psi,     # u  =  d_y psi
            -1j * kx * psi,    # v  = -d_x psi
            1j * kx * what,    # w_x
            1j * ky * what,    # w_y
        ])  # (4, nx, ny//2+1)
        u, v, wx, wy = jnp.fft.irfft2(spec, s=(nx, ny), axes=(-2, -1))  # (4, nx, ny)
        conv = u * wx + v * wy                                          # (u.grad) w
        nl = -(nl_mask * jnp.fft.rfft2(conv))
        ghost = what - _hermitize(what)
        nl = nl - lam * ghost                                           # load-bearing
        return nl

    def linear_vf(t, what, args):
        del t, args
        return lam * what

    return diffrax.MultiTerm(diffrax.ODETerm(nonlinear_vf), diffrax.ODETerm(linear_vf))


def _complex_rms_norm(x) -> jax.Array:
    import numpy as np
    leaves = jtu.tree_leaves(x)
    total = sum(jnp.sum(jnp.real(l) ** 2 + jnp.imag(l) ** 2) for l in leaves)
    count = sum(2 * l.size if np.issubdtype(l.dtype, np.complexfloating) else l.size
                for l in leaves)
    return jnp.sqrt(total / count)


# ---------------------------------------------------------------------------
# 3. Velocity recovery + turbulent initial condition
# ---------------------------------------------------------------------------


def velocity_from_vorticity(what, lengths):
    """Recover (u, v) in physical space from spectral vorticity ``what``.

    Vectorised over an optional leading time axis.  Pure numpy — used by the
    diagnostics, field statistics and GIF renderer (never inside the JIT solve).
        psi = what / k2,    u = d_y psi,    v = -d_x psi.
    """
    import numpy as np

    what = np.asarray(what)
    nx, nyh = what.shape[-2:]
    ny = (nyh - 1) * 2
    Lx, Ly = lengths

    kx = 2.0 * np.pi * np.fft.fftfreq(nx, d=Lx / nx)[:, None]
    ky = 2.0 * np.pi * np.fft.rfftfreq(ny, d=Ly / ny)[None, :]
    k2 = kx**2 + ky**2
    inv_k2 = np.where(k2 > 0, 1.0 / k2, 0.0)

    psi = what * inv_k2
    u = np.fft.irfft2( 1j * ky * psi, s=(nx, ny), axes=(-2, -1))
    v = np.fft.irfft2(-1j * kx * psi, s=(nx, ny), axes=(-2, -1))
    return u, v


def random_vorticity_ic(
    nx: int,
    ny: int,
    lengths,
    *,
    k_peak: float = 0.707,
    energy: float = 1.0,
    seed: int = 0,
):
    """Random, divergence-free, broadband initial vorticity peaked at ``k_peak``.

    Colour real white noise with the envelope A(k) = k * exp(-(k/k_peak)^2),
    inverse-transform to a real field (Hermitian by construction), then rescale
    to target kinetic energy 0.5<|u|^2>.  Seeding energy right at the unstable
    pattern wavenumber k* makes the characteristic vortex lattice emerge in a
    few growth times instead of waiting for a smooth bump to roughen up.
    """
    import numpy as np

    Lx, Ly = lengths
    kx = 2.0 * np.pi * np.fft.fftfreq(nx, d=Lx / nx)[:, None]
    ky = 2.0 * np.pi * np.fft.rfftfreq(ny, d=Ly / ny)[None, :]
    kmag = np.sqrt(kx**2 + ky**2)

    rng = np.random.default_rng(seed)
    white_hat = np.fft.rfft2(rng.standard_normal((nx, ny)))
    envelope = kmag * np.exp(-((kmag / k_peak) ** 2))
    w0 = np.fft.irfft2(envelope * white_hat, s=(nx, ny))       # real by construction

    u, v = velocity_from_vorticity(np.fft.rfft2(w0), lengths)
    e_now = 0.5 * np.mean(u**2 + v**2)
    if e_now > 0:
        w0 = w0 * np.sqrt(energy / e_now)

    print(f"random vorticity IC  shape={w0.shape}  k_peak={k_peak:.3f}  "
          f"target E={energy:.3f}  w_rms={w0.std():.3f}")
    return w0.astype(np.float64)


# ---------------------------------------------------------------------------
# 4. Public API
# ---------------------------------------------------------------------------


def solve_gns2d(
    w0,
    save_ts,
    lengths,
    beta: float = 1.0,
    gamma: float = 1.0,
    mu: float = 0.1,
    *,
    rtol: float = 1e-5,
    atol: float = 1e-4,
    dt0: float = 1e-2,
    max_steps: int = int(2e6),
    progress: bool = False,
    return_physical: bool = True,
    record_steps: bool = False,
):
    """Solve 2D active turbulence (generalised NS, vorticity form), periodic.

    Parameters
    ----------
    w0
        Initial vorticity, real, shape ``(Nx, Ny)``. Single IC only.
    save_ts
        1D array of save times; ``save_ts[-1]`` is the final time. t0 = 0.
    lengths
        Domain sizes (Lx, Ly).
    beta, gamma
        Anti-diffusion and hyperdiffusion coefficients.  Pattern wavenumber
        k* = sqrt(beta/2gamma), growth rate lam_max = beta^2/4gamma.
    mu
        Large-scale (Ekman) drag.  Must satisfy mu < beta^2/(4 gamma) to keep
        the band unstable; damps the inverse-cascade condensate.
    record_steps
        If True, also record t and RMS(what) at every accepted step; returns a
        5-tuple ``(w, what, stats, step_ts, rms_hat)`` instead of 3.

    Returns
    -------
    w : real array (T, Nx, Ny) or None     — physical vorticity at save_ts.
    what : complex array (T, Nx, Ny//2+1)   — spectral vorticity.
    stats : dict  —  num_steps / num_accepted_steps / num_rejected_steps
    step_ts, rms_hat : 1D arrays            (only when record_steps=True)
    """
    w0 = jnp.asarray(w0, dtype=jnp.float64)
    if w0.ndim != 2:
        raise ValueError(f"Single 2D initial vorticity expected; got shape {w0.shape}.")
    save_ts = jnp.asarray(save_ts, dtype=jnp.float64)

    nx, ny = w0.shape
    lx_dom, ly_dom = lengths
    kx, ky, k2, dealias = _spectral_operators_2d(nx, ny, lx_dom, ly_dom)
    terms = _make_terms_2d(nx, ny, kx, ky, k2, dealias, beta, gamma, mu)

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
    def _solve(w0_):
        what0 = dealias * no_dc * jnp.fft.rfft2(w0_)
        sol = diffrax.diffeqsolve(
            terms,
            solver,
            t0=0.0,
            t1=save_ts[-1],
            dt0=dt0,
            y0=what0,
            saveat=saveat,
            stepsize_controller=controller,
            max_steps=max_steps,
            progress_meter=meter,
        )
        if record_steps:
            return sol.ys["data"], sol.ys["step_ts"], sol.ys["rms_hat"], sol.stats
        return sol.ys, sol.stats

    if record_steps:
        what, raw_step_ts, raw_rms_hat, stats = _solve(w0)
        raw_step_ts = jnp.asarray(raw_step_ts)
        mask = jnp.isfinite(raw_step_ts)
        step_ts = raw_step_ts[mask]
        rms_hat = jnp.asarray(raw_rms_hat)[mask]
    else:
        what, stats = _solve(w0)

    w = jnp.fft.irfft2(what, s=(nx, ny), axes=(-2, -1)) if return_physical else None
    if record_steps:
        return w, what, stats, step_ts, rms_hat
    return w, what, stats


# ---------------------------------------------------------------------------
# 5. Fast GIF rendering  (diverging vorticity + sequential |u|)
# ---------------------------------------------------------------------------


def save_gif(
    field,
    path: str = "gns2d.gif",
    *,
    fps: int = 25,
    upscale: int = 1,
    cmap: str = "RdBu_r",
    diverging: bool = True,
    remove_mean: bool = True,
    robust_percentile: float = 99.5,
):
    """Render (T, Nx, Ny) snapshots into a GIF in one vectorised pass.

    diverging=True  : symmetric scale [-vmax, vmax]  (vorticity, RdBu_r).
    diverging=False : one-sided scale [vmin, vmax]    (|u|, sequential cmap).
    """
    import numpy as np
    from matplotlib import colormaps
    from PIL import Image

    frames = np.asarray(field, dtype=np.float64)
    if remove_mean:
        frames = frames - frames.mean(axis=(1, 2), keepdims=True)

    if diverging:
        vmax = np.percentile(np.abs(frames), robust_percentile)
        vmax = vmax if vmax > 0 else 1.0
        norm = np.clip(frames / (2.0 * vmax) + 0.5, 0.0, 1.0)
    else:
        vmax = np.percentile(frames, robust_percentile)
        vmax = vmax if vmax > 0 else 1.0
        vmin = frames.min()
        norm = np.clip((frames - vmin) / (vmax - vmin), 0.0, 1.0)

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


def save_both_gifs(w, what, lengths, prefix="gns2d", *, fps=25, upscale=1):
    """Write the vorticity GIF (diverging) and velocity-magnitude GIF (magma)."""
    import numpy as np

    u, v = velocity_from_vorticity(what, lengths)
    speed = np.sqrt(u**2 + v**2)

    save_gif(np.asarray(w), f"{prefix}_vorticity.gif", fps=fps, upscale=upscale,
             cmap="RdBu_r", diverging=True, remove_mean=True)
    save_gif(speed, f"{prefix}_velocity.gif", fps=fps, upscale=upscale,
             cmap="magma", diverging=False, remove_mean=False)


# ---------------------------------------------------------------------------
# 6. Combined solver diagnostics (4 panels)
# ---------------------------------------------------------------------------


def plot_diagnostics(
    stats,
    what,
    save_ts,
    step_ts=None,
    rms_hat=None,
    lengths=(256.0, 256.0),
    rtol: float = 1e-5,
    atol: float = 1e-4,
    path: str = "gns2d_diagnostics.png",
):
    """Four-panel solver-health diagnostic plot.

    Panel 1 — dt (adaptive time step; requires step_ts).
    Panel 2 — RMS(what) at saved frames + Hermitian residual (twin log axis).
               MUST stay flat at machine eps; this equation has a positive
               linear band, so a climbing residual means the ghost is winning.
    Panel 3 — max|u|(t): the advective velocity that sets the CFL limit.
    Panel 4 — CFL estimate max|u|*k_max*dt_min (requires step_ts).
    """
    import numpy as np
    import matplotlib.pyplot as plt

    n_total    = int(stats["num_steps"])
    n_accepted = int(stats["num_accepted_steps"])
    n_rejected = int(stats["num_rejected_steps"])
    reject_pct = 100.0 * n_rejected / n_total if n_total > 0 else 0.0
    print("─" * 42)
    print(f"  Total steps    : {n_total:>10,}")
    print(f"  Accepted steps : {n_accepted:>10,}")
    print(f"  Rejected steps : {n_rejected:>10,}  ({reject_pct:.1f} %)")
    print("─" * 42)

    what_np = np.asarray(what)
    ts_save = np.asarray(save_ts)
    T, nx, nyhalf = what_np.shape
    ny = (nyhalf - 1) * 2
    Lx, Ly = lengths

    rms_frames = np.sqrt(np.mean(np.real(what_np)**2 + np.imag(what_np)**2, axis=(-2, -1)))

    w_rt      = np.fft.irfft2(what_np, s=(nx, ny), axes=(-2, -1))
    what_herm = np.fft.rfft2(w_rt, axes=(-2, -1))
    delta     = what_np - what_herm
    herm_abs  = np.abs(delta).max(axis=(-2, -1))
    herm_rel  = herm_abs / (np.abs(what_np).max(axis=(-2, -1)) + 1e-300)

    u, v = velocity_from_vorticity(what_np, lengths)
    speed_max = np.sqrt(u**2 + v**2).max(axis=(-2, -1))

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
            m = (t_mid >= t_lo) & (t_mid < t)
            dt_min_per_frame[i] = dt_step[m].min() if m.any() else np.nan
        cfl = speed_max * k_max * dt_min_per_frame

    fig, axes = plt.subplots(4, 1, figsize=(11, 12), sharex=True)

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

    ax2b = axes[1].twinx()
    axes[1].semilogy(ts_save, rms_frames, lw=1.2, color="steelblue", label="RMS(ŵhat)")
    ax2b.semilogy(ts_save, herm_abs, lw=1.0, color="tomato", ls="--", label="Herm. resid.")
    ax2b.semilogy(ts_save, herm_rel, lw=0.8, color="firebrick", ls=":", alpha=0.7,
                  label="Herm. resid. (rel.)")
    ax2b.axhline(1e-14, ls="--", lw=0.7, color="gray", label="~machine eps")
    axes[1].set_ylabel("RMS(ŵhat)  [log]", color="steelblue")
    ax2b.set_ylabel("Hermitian residual  [log]", color="tomato")
    axes[1].set_title("State norm (RMS) and Hermitian residual  (MUST stay flat — positive band)")
    lines1, labels1 = axes[1].get_legend_handles_labels()
    lines2, labels2 = ax2b.get_legend_handles_labels()
    axes[1].legend(lines1 + lines2, labels1 + labels2, fontsize=7, loc="upper left")
    axes[1].grid(True, which="both", ls="--", alpha=0.35)

    axes[2].plot(ts_save, speed_max, lw=1.0, color="seagreen", label=r"max|u|(t)")
    axes[2].set_ylabel(r"max|u|")
    axes[2].set_title(r"Max velocity magnitude  (CFL driver — anti-correlates with dt)")
    axes[2].legend(fontsize=7)
    axes[2].grid(True, ls="--", alpha=0.35)

    if have_steps:
        axes[3].plot(ts_save, cfl, lw=1.0, color="darkorchid",
                     label=r"CFL = max|u|·k$_{max}$·dt")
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
# 7. Field statistics (energy/enstrophy + PDF + spectrum vs dispersion)
# ---------------------------------------------------------------------------


def plot_field_stats(
    w,
    what,
    save_ts,
    lengths,
    beta: float = 1.0,
    gamma: float = 1.0,
    mu: float = 0.1,
    n_snapshots: int = 10,
    path: str = "gns2d_field_stats.png",
):
    """Three-panel physics diagnostics for active turbulence.

    Panel 1 — Kinetic energy E(t)=0.5<|u|^2> and enstrophy Z(t)=0.5<w^2>;
               rise then plateau => statistically stationary (instability
               injection balances hyperdiffusion + drag).  A still-climbing E
               means the drag mu is too weak (inverse-cascade condensate).
    Panel 2 — Vorticity PDF at n_snapshots frames (coherent vortices => tails).
    Panel 3 — Kinetic energy spectrum E(k) overlaid with the linear growth
               rate lam(k) = beta*k2 - gamma*k4 - mu (twin axis).  The energy
               should pile up exactly on the unstable band; k* and the band
               edges are marked.
    """
    import numpy as np
    import matplotlib.pyplot as plt

    frames = np.asarray(w, dtype=np.float64)
    what_np = np.asarray(what)
    T, nx, ny = frames.shape
    Lx, Ly = lengths
    ts = np.asarray(save_ts)

    u_all, v_all = velocity_from_vorticity(what_np, lengths)
    energy_t    = 0.5 * np.mean(u_all**2 + v_all**2, axis=(1, 2))
    enstrophy_t = 0.5 * np.mean(frames**2,            axis=(1, 2))

    idx    = np.round(np.linspace(0, T - 1, n_snapshots)).astype(int)
    colors = plt.cm.plasma(np.linspace(0.1, 0.9, len(idx)))

    kx_full  = 2.0 * np.pi * np.fft.fftfreq(nx, d=Lx / nx)
    ky_full  = 2.0 * np.pi * np.fft.fftfreq(ny, d=Ly / ny)
    k_mag_2d = np.sqrt(kx_full[:, None]**2 + ky_full[None, :]**2)
    k_flat   = k_mag_2d.ravel()
    k_max    = np.pi * min(nx / Lx, ny / Ly)
    n_bins   = min(nx, ny) // 2
    k_edges   = np.linspace(0.0, k_max, n_bins + 1)
    k_centers = 0.5 * (k_edges[:-1] + k_edges[1:])
    dk        = k_edges[1] - k_edges[0]

    # Dispersion relation and band geometry.
    k_star = np.sqrt(beta / (2.0 * gamma))
    disc   = beta**2 - 4.0 * gamma * mu
    if disc > 0:
        k_lo = np.sqrt((beta - np.sqrt(disc)) / (2.0 * gamma))
        k_hi = np.sqrt((beta + np.sqrt(disc)) / (2.0 * gamma))
    else:
        k_lo = k_hi = k_star
    lam_k = beta * k_centers**2 - gamma * k_centers**4 - mu

    spectra = []
    for i in idx:
        uh = np.fft.fft2(u_all[i]) / (nx * ny)
        vh = np.fft.fft2(v_all[i]) / (nx * ny)
        power = 0.5 * (np.abs(uh)**2 + np.abs(vh)**2).ravel()
        E_k, _    = np.histogram(k_flat, bins=k_edges, weights=power)
        counts, _ = np.histogram(k_flat, bins=k_edges)
        with np.errstate(invalid="ignore"):
            spectra.append(np.where(counts > 0, E_k / dk, 0.0))

    fig, axes = plt.subplots(3, 1, figsize=(9, 12))

    # Panel 1 — energy & enstrophy
    ax0b = axes[0].twinx()
    l1, = axes[0].plot(ts, energy_t, lw=1.2, color="steelblue", label="E(t) = ½⟨|u|²⟩")
    l2, = ax0b.plot(ts, enstrophy_t, lw=1.2, color="tomato", ls="--", label="Z(t) = ½⟨ω²⟩")
    axes[0].set_xlabel("t")
    axes[0].set_ylabel("kinetic energy E", color="steelblue")
    ax0b.set_ylabel("enstrophy Z", color="tomato")
    axes[0].set_title("Energy & enstrophy  (rise then plateau → statistically stationary)")
    axes[0].legend(handles=[l1, l2], fontsize=8, loc="lower right")
    axes[0].grid(True, ls="--", alpha=0.35)

    # Panel 2 — vorticity PDF
    for j, i in enumerate(idx):
        axes[1].hist(frames[i].ravel(), bins=120, density=True, histtype="step",
                     color=colors[j], lw=1.2, label=f"t={ts[i]:.1f}")
    axes[1].set_xlabel("ω")
    axes[1].set_ylabel("PDF")
    axes[1].set_yscale("log")
    axes[1].set_title("Vorticity PDF  (coherent vortices → fat tails; overlap → stationary)")
    axes[1].legend(fontsize=7, ncol=2)
    axes[1].grid(True, which="both", ls="--", alpha=0.35)

    # Panel 3 — spectrum vs dispersion relation
    ax2 = axes[2]
    for j, (i, spec) in enumerate(zip(idx, spectra)):
        ax2.loglog(k_centers, spec + 1e-30, color=colors[j], lw=1.2, label=f"t={ts[i]:.1f}")
    ax2.axvspan(k_lo, k_hi, color="gold", alpha=0.12, label="unstable band")
    ax2.axvline(k_star, ls="--", color="k", lw=1.2, label=f"k* = {k_star:.3f}")
    ax2.set_xlabel("wavenumber |k|")
    ax2.set_ylabel("E(k)  [log]")
    ax2.set_title("Energy spectrum vs linear growth rate  (energy piles on the unstable band)")
    ax2.grid(True, which="both", ls="--", alpha=0.35)

    ax2b = ax2.twinx()
    ax2b.plot(k_centers, lam_k, color="seagreen", lw=1.4, alpha=0.8)
    ax2b.axhline(0.0, color="seagreen", lw=0.7, ls=":")
    ax2b.set_ylabel("λ(k) = βk² − γk⁴ − μ", color="seagreen")
    ax2b.set_xscale("log")
    ax2.legend(fontsize=7, ncol=2, loc="lower left")

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"saved field statistics -> {path}")


# ---------------------------------------------------------------------------
# 8. Main: self-driven active turbulence from a random IC
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import numpy as np

    # ── Parameters (chosen for a dense, chaotic, beautiful vortex field that
    #    stays in the 1-10 min runtime budget) ────────────────────────────────
    #
    # Unit coefficients keep the growth rate gentle (lam_max = beta^2/4gamma
    # = 0.25), so velocities — hence the advective CFL — stay modest.  The
    # vortex count is set by the BOX, not the coefficients: with k* = 0.707 the
    # pattern wavelength is Lambda = 2*pi/k* ~ 8.9, and L = 256 packs ~29
    # vortices per side (~830 total).  N = 512 -> ~18 points per wavelength and
    # k_max ~ 4.2, i.e. ~4x the band edge: the k^4 hyperdiffusion cutoff is
    # comfortably resolved.  Drag mu = 0.1 (< lam_max) kills the inverse-cascade
    # condensate while leaving the band 0.34 < k < 0.94 unstable.
    Nx = Ny = 512
    Lx = Ly = 128.0
    BETA, GAMMA, MU = 1.0, 1.0, 0.15

    k_star  = np.sqrt(BETA / (2.0 * GAMMA))
    lam_max = BETA**2 / (4.0 * GAMMA) - MU
    Lambda  = 2.0 * np.pi / k_star
    print("=== 2D active turbulence (generalised NS) ===")
    print(f"    beta={BETA} gamma={GAMMA} mu={MU}")
    print(f"    k* = {k_star:.3f}   lam_max(eff) = {lam_max:.3f}   "
          f"growth time ~ {1.0/lam_max:.1f}")
    print(f"    pattern wavelength Λ ≈ {Lambda:.2f}   "
          f"vortices/side ≈ {Lx/Lambda:.1f}   total ≈ {(Lx/Lambda)**2:.0f}")
    print(f"    Nx={Nx}  pts/Λ ≈ {Lambda*Nx/Lx:.1f}  "
          f"k_max ≈ {(2/3)*np.pi*Nx/Lx:.2f}  (band edge {np.sqrt(BETA/GAMMA):.2f})")

    # Seed energy right at the pattern scale so the lattice emerges fast.
    w0 = random_vorticity_ic(Nx, Ny, (Lx, Ly), k_peak=k_star, energy=1.0, seed=0)

    T_SIM, N_FRAMES = 150.0, 601
    ts = jnp.linspace(0.0, T_SIM, N_FRAMES)
    RTOL, ATOL = 1e-3, 1e-3
    w, what, stats, step_ts, rms_hat = solve_gns2d(
        w0, ts, lengths=(Lx, Ly), beta=BETA, gamma=GAMMA, mu=MU,
        record_steps=True, progress=True, rtol=RTOL, atol=ATOL,
    )

    print("w   :", w.shape, w.dtype)
    print("what:", what.shape, what.dtype)
    print("finite:", bool(jnp.all(jnp.isfinite(w))))

    plot_diagnostics(
        stats, what, ts, step_ts=step_ts, rms_hat=rms_hat,
        lengths=(Lx, Ly), rtol=RTOL, atol=ATOL,
        path="gns2d_diagnostics.png",
    )
    plot_field_stats(w, what, ts, lengths=(Lx, Ly), beta=BETA, gamma=GAMMA, mu=MU,
                     path="gns2d_field_stats.png")
    save_both_gifs(w, what, (Lx, Ly), prefix="gns2d_active", fps=25, upscale=1)