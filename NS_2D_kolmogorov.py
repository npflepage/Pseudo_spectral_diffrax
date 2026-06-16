"""
Pseudo-spectral solver for 2D Navier-Stokes — forced Kolmogorov flow
====================================================================

    d_t w + (u . grad) w = nu * Lap w - mu * w + phi,
    u = ( d_y psi, -d_x psi),   w = -Lap psi,
    (x, y) in [0, Lx) x [0, Ly), doubly periodic.

Why a SINGLE scalar field (not u, v, p):
    Primitive 2D NS has u, v, p, but p is NOT dynamical — there is no
    d_t p.  Pressure is a Lagrange multiplier that instantaneously enforces
    div(u) = 0; it is slaved to the velocity, never integrated.  And
    incompressibility removes one velocity component as an independent DOF.
    The true dynamical count is therefore 2 - 1 = 1 scalar field: the
    vorticity  w = d_x v - d_y u.  In the vorticity-streamfunction form the
    pressure drops out entirely (curl of grad(p) = 0), so the state is a
    single complex array  what = rfft2(w)  of shape (nx, ny//2+1) — exactly
    the rfft2 layout of the KS solver this file was ported from.

Mapping from the KS architecture (everything below carries over unchanged):
    * State            : single rfft2 array  what  (nx, ny//2+1), complex.
    * Implicit / linear : lam(k) * what,  lam = -nu*k2 - mu   (DIAGONAL, real).
      -> identical one-shot lineax Diagonal root finder; it never cared what
         lam was, only that it is diagonal.  In KS lam had a POSITIVE band
         (the instability) which grew the Hermitian ghost; here lam <= 0
         everywhere, so the linear operator DAMPS the ghost.  The symmetry
         problem that bit KS basically cannot happen — but we keep the cheap
         ghost-cancellation line anyway as hygiene.
    * Explicit / nonlinear : -dealias( rfft2( u*w_x + v*w_y ) ) + phi_hat.
      Same 2/3-rule dealiasing (the convection term is quadratic).  Two extra
      inverse FFTs vs KS: we now transform (u, v, w_x, w_y) — 4 batched
      inverse FFTs — instead of (u_x, u_y) — to build the advection term.
    * Sil3 IMEX, PID controller, _complex_rms_norm : identical.

Kolmogorov forcing:
    Body force  f = (chi * sin(n*y), 0)  injects energy at wavenumber n.
    In the vorticity equation it enters as the curl
        phi = (curl f)_z = -chi * n * cos(n*y),
    a single fixed cosine mode at k=(0, n), constant in time — precomputed
    once.  The laminar fixed point is u = (U0 sin(n y), 0) with
    U0 = chi/(nu n^2); it is linearly unstable for large enough Reynolds
    number and the flow transitions to sustained 2D turbulence.
    Optional linear (Ekman/Rayleigh) drag -mu*w arrests the inverse-cascade
    condensate so a statistically-steady state is reached; mu stays diagonal.

Two physical observables, two of everything:
    The state is vorticity, but velocity magnitude is the more intuitive view,
    so every run produces BOTH a vorticity GIF and a |u| GIF, and the field
    statistics cover both.  Velocity is recovered from what on demand via the
    streamfunction (psi = what / k2, u = d_y psi, v = -d_x psi).

Requirements
------------
    pip install jax diffrax tqdm matplotlib
    ffmpeg must be available on PATH (used for MP4 encoding).
"""

from __future__ import annotations

from collections.abc import Callable

import jax

# k^2 stiffness + spectral accuracy want double precision. Before any array op.
jax.config.update("jax_enable_x64", True)

import equinox as eqx  # noqa: E402
import jax.flatten_util as jfu  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import jax.tree_util as jtu  # noqa: E402

import diffrax  # noqa: E402
import lineax as lx  # noqa: E402
import optimistix as optx  # noqa: E402


# ---------------------------------------------------------------------------
# 1. One-shot lineax root finder  (identical to the KS solver)
# ---------------------------------------------------------------------------


class _OneShotState(eqx.Module):
    solved: jax.Array  # bool scalar


class FourierDiagonalLinearRootFinder(optx.AbstractRootFinder):
    """Exact solver for root problems ``f(z) = A z - b`` with diagonal ``A``.

    Valid for the implicit (ESDIRK) stages of diffrax IMEX solvers whenever
    the implicit vector field is linear and diagonal in the state
    representation -- here, the spectral operator lam = -nu*k2 - mu acting on
    rfft2 coefficients.  The affine structure is recovered by probing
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
    """Wavenumber grids and 2/3-rule de-aliasing mask for rfft2 layout.

    rfft2 layout: full FFT along axis 0 (x), real FFT along axis 1 (y),
    so what has shape (nx, ny//2 + 1).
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


def _make_terms_2d(nx, ny, kx, ky, k2, dealias, nu, mu, chi, n_forcing, ly_dom):
    """diffrax MultiTerm(explicit_nonlinear, implicit_linear) for 2D NS.

    Implicit linear : lam * what,  lam = -nu*k2 - mu   (diagonal, dissipative).
    Explicit nonlin : -dealias( rfft2(u*w_x + v*w_y) ) + phi_hat - lam*ghost.

    Ghost cancellation kept for parity with the KS solver.  Because lam <= 0
    here, the anti-Hermitian ghost would only DECAY without it; the
    cancellation simply pins it at roundoff instead.  Harmless, cheap, tidy.
    """

    lam = -nu * k2 - mu                              # real, <= 0, shape (nx, ny//2+1)
    inv_k2 = jnp.where(k2 > 0, 1.0 / k2, 0.0)        # streamfunction solve; DC pinned
    nl_mask = dealias * (k2 > 0).astype(jnp.float64)

    # Kolmogorov forcing in the vorticity equation: phi = -chi*n*cos(n*y).
    # k_f = n * 2*pi/Ly  is the physical forcing wavenumber.
    yy = jnp.linspace(0.0, ly_dom, ny, endpoint=False)
    k_f = n_forcing * 2.0 * jnp.pi / ly_dom
    phi_phys = -chi * k_f * jnp.cos(k_f * yy)[None, :]          # (1, ny) -> (nx, ny)
    phi_hat = jnp.fft.rfft2(jnp.broadcast_to(phi_phys, (nx, ny)))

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
        nl = -(nl_mask * jnp.fft.rfft2(conv)) + phi_hat
        ghost = what - _hermitize(what)
        nl = nl - lam * ghost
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
    """Recover (u, v) in physical space from the spectral vorticity ``what``.

    Vectorised over an optional leading time axis: ``what`` may be
    ``(nx, ny//2+1)`` or ``(T, nx, ny//2+1)``; the matching ``u, v`` come back
    as ``(nx, ny)`` or ``(T, nx, ny)``.  Pure numpy — used by the diagnostics,
    the field statistics, and the GIF renderer (never inside the JIT solve).

        psi = what / k2,    u = d_y psi,    v = -d_x psi.
    """
    import numpy as np

    what = np.asarray(what)
    nx, nyh = what.shape[-2:]
    ny = (nyh - 1) * 2
    Lx, Ly = lengths

    kx = 2.0 * np.pi * np.fft.fftfreq(nx, d=Lx / nx)[:, None]   # (nx, 1)
    ky = 2.0 * np.pi * np.fft.rfftfreq(ny, d=Ly / ny)[None, :]  # (1, nyh)
    k2 = kx**2 + ky**2
    inv_k2 = np.where(k2 > 0, 1.0 / k2, 0.0)

    psi = what * inv_k2
    u = np.fft.irfft2( 1j * ky * psi, s=(nx, ny), axes=(-2, -1))
    v = np.fft.irfft2(-1j * kx * psi, s=(nx, ny), axes=(-2, -1))
    return u, v


def random_vorticity_ic(
    nx: int,
    ny: int,
    lengths: tuple[float, float] = (2.0 * 3.141592653589793, 2.0 * 3.141592653589793),
    *,
    k_peak: float = 4.0,
    energy: float = 1.0,
    seed: int = 0,
):
    """Random, divergence-free, broadband initial vorticity for turbulence.

    Why this beats a Gaussian blob:
      * Divergence-free is automatic — ANY vorticity field gives a solenoidal
        velocity through the streamfunction, so there is no projection to do.
      * Broadband random phases seed every unstable mode at once, so the
        Kolmogorov instability triggers immediately instead of waiting for a
        single smooth bump to roughen up (no long laminar transient).
      * Energy concentrated near ``k_peak`` leaves room for both the inverse
        energy cascade (k < k_peak) and the forward enstrophy cascade
        (k > k_peak), landing close to the forced-dissipative attractor fast.

    Construction: colour real white noise with a vorticity envelope
    ``A(k) = k * exp(-(k/k_peak)^2)`` (so energy ~ |w|^2/k^2 is concentrated
    around ``k_peak`` and the k=0 mean vanishes), inverse-transform to a real
    field (Hermitian by construction), then rescale so the kinetic energy
    ``0.5 <|u|^2>`` equals ``energy``.  The precise spectral shape is not
    important: the statistical steady state is set by the forcing, not the IC.

    Returns
    -------
    w0 : float64 array (nx, ny)   — real vorticity initial condition.
    """
    import numpy as np

    Lx, Ly = lengths
    kx = 2.0 * np.pi * np.fft.fftfreq(nx, d=Lx / nx)[:, None]
    ky = 2.0 * np.pi * np.fft.rfftfreq(ny, d=Ly / ny)[None, :]
    kmag = np.sqrt(kx**2 + ky**2)

    rng = np.random.default_rng(seed)
    white = rng.standard_normal((nx, ny))
    white_hat = np.fft.rfft2(white)

    envelope = kmag * np.exp(-((kmag / k_peak) ** 2))          # vorticity amplitude
    w_hat = envelope * white_hat
    w0 = np.fft.irfft2(w_hat, s=(nx, ny))                      # real by construction

    # Rescale to target kinetic energy 0.5<|u|^2>.
    u, v = velocity_from_vorticity(np.fft.rfft2(w0), lengths)
    e_now = 0.5 * np.mean(u**2 + v**2)
    if e_now > 0:
        w0 = w0 * np.sqrt(energy / e_now)

    print(f"random vorticity IC  shape={w0.shape}  k_peak={k_peak}  "
          f"target E={energy:.3f}  w_rms={w0.std():.3f}")
    return w0.astype(np.float64)


# ---------------------------------------------------------------------------
# 4. Public API
# ---------------------------------------------------------------------------


def solve_ns2d(
    w0,
    save_ts,
    lengths: tuple[float, float] = (2.0 * 3.141592653589793, 2.0 * 3.141592653589793),
    nu: float = 1e-2,
    mu: float = 1e-2,
    chi: float = 1.0,
    n_forcing: int = 4,
    *,
    rtol: float = 1e-5,
    atol: float = 1e-4,
    dt0: float = 1e-2,
    max_steps: int = int(1e6),
    progress: bool = False,
    return_physical: bool = True,
    record_steps: bool = False,
):
    """Solve 2D NS Kolmogorov flow (vorticity form), doubly periodic.

    Parameters
    ----------
    w0
        Initial vorticity, real, shape ``(Nx, Ny)``. Single IC only.
    save_ts
        1D array of save times; ``save_ts[-1]`` is the final time. t0 = 0.
    lengths
        Domain sizes (Lx, Ly).  Default (2*pi, 2*pi) -> integer wavenumbers.
    nu, mu
        Kinematic viscosity and linear (Ekman) drag.  Together they form the
        diagonal dissipative operator lam = -nu*k2 - mu.
    chi, n_forcing
        Kolmogorov forcing amplitude and wavenumber: f = (chi*sin(n*y), 0).
    progress
        diffrax/tqdm progress bar (off by default: inserts a device sync/step).
    return_physical
        If True (default) also reconstruct physical vorticity via irfft2.
    record_steps
        If True, record t and RMS(what) at every accepted step.  Returns a
        5-tuple ``(w, what, stats, step_ts, rms_hat)`` instead of 3.

    Returns
    -------
    w : real array (T, Nx, Ny) or None   — physical vorticity at save_ts.
    what : complex array (T, Nx, Ny//2+1) — spectral vorticity.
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
    terms = _make_terms_2d(nx, ny, kx, ky, k2, dealias, nu, mu, chi, n_forcing, ly_dom)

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
# 5. Fast MP4 rendering  (handles diverging and sequential fields)
# ---------------------------------------------------------------------------


def save_mp4(
    field,
    path: str = "ns2d.mp4",
    *,
    fps: int = 25,
    cmap: str = "RdBu_r",
    diverging: bool = True,
    remove_mean: bool = True,
    robust_percentile: float = 99.5,
    crf: int = 18,
    preset: str = "fast",
):
    """Render (T, Nx, Ny) snapshots into an MP4 at the simulation's native resolution.

    Colormap is applied to the full (T, Nx, Ny) stack in one vectorised numpy
    call, then raw RGB bytes are piped directly into ffmpeg — no PIL, no
    per-frame disk writes, no upscaling overhead.

    diverging=True  : symmetric scale [-vmax, vmax] -> use for vorticity
                      (signed) with a diverging cmap such as RdBu_r.
    diverging=False : one-sided scale [0, vmax]      -> use for |u|
                      (non-negative) with a sequential cmap such as magma.

    crf    : constant-rate factor for libx264 (lower = better quality / larger file).
    preset : ffmpeg encoding speed preset ("ultrafast" .. "veryslow").
    """
    import subprocess
    import numpy as np
    from matplotlib import colormaps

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

    # Vectorised colormap over the full stack: (T, Nx, Ny) -> (T, Ny, Nx, 3) uint8.
    rgb = (colormaps[cmap](norm) * 255).astype(np.uint8)
    rgb = np.flip(rgb.transpose(0, 2, 1, 3)[..., :3], axis=1)  # flip y so +y is up

    t_, h, w, _ = rgb.shape
    # h264 requires even dimensions — crop one pixel if necessary.
    h_enc = h - (h % 2)
    w_enc = w - (w % 2)
    if h_enc != h or w_enc != w:
        rgb = rgb[:, :h_enc, :w_enc, :]

    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{w_enc}x{h_enc}",
        "-pix_fmt", "rgb24",
        "-r", str(fps),
        "-i", "pipe:0",
        "-vcodec", "libx264",
        "-pix_fmt", "yuv420p",
        "-preset", preset,
        "-crf", str(crf),
        path,
    ]
    proc = subprocess.run(cmd, input=rgb.tobytes(), capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed:\n{proc.stderr.decode()}")
    print(f"saved {t_} frames at {w_enc}x{h_enc} -> {path}")


def save_both_mp4s(w, what, lengths, prefix="ns2d", *, fps=25):
    """Convenience: write the vorticity MP4 and the velocity-magnitude MP4.

    Vorticity is signed -> diverging RdBu_r.
    Velocity magnitude |u| is non-negative -> sequential magma, no mean removal.
    """
    import numpy as np

    u, v = velocity_from_vorticity(what, lengths)
    speed = np.sqrt(u**2 + v**2)

    save_mp4(np.asarray(w), f"{prefix}_vorticity.mp4", fps=fps,
             cmap="RdBu_r", diverging=True, remove_mean=True)
    save_mp4(speed, f"{prefix}_velocity.mp4", fps=fps,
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
    lengths: tuple[float, float] = (2.0 * 3.141592653589793, 2.0 * 3.141592653589793),
    rtol: float = 1e-5,
    atol: float = 1e-4,
    path: str = "ns2d_diagnostics.png",
):
    """Four-panel solver-health diagnostic plot.

    Panel 1 — dt (adaptive time step history; requires step_ts).
    Panel 2 — RMS(what) at saved frames + Hermitian residual on a twin log
               axis (symmetry health — should sit at machine eps here).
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

    what_np = np.asarray(what)        # (T, nx, ny//2+1)
    ts_save = np.asarray(save_ts)     # (T,)
    T, nx, nyhalf = what_np.shape
    ny = (nyhalf - 1) * 2
    Lx, Ly = lengths

    # RMS norm at saved frames (same formula as _complex_rms_norm).
    rms_frames = np.sqrt(np.mean(np.real(what_np)**2 + np.imag(what_np)**2, axis=(-2, -1)))

    # Hermitian residual: max|what - rfft2(irfft2(what))|.
    w_rt      = np.fft.irfft2(what_np, s=(nx, ny), axes=(-2, -1))
    what_herm = np.fft.rfft2(w_rt, axes=(-2, -1))
    delta     = what_np - what_herm
    herm_abs  = np.abs(delta).max(axis=(-2, -1))
    herm_rel  = herm_abs / (np.abs(what_np).max(axis=(-2, -1)) + 1e-300)

    # max|u| at saved frames (CFL driver).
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

    # Panel 2 — norm + Hermitian residual
    ax2b = axes[1].twinx()
    axes[1].semilogy(ts_save, rms_frames, lw=1.2, color="steelblue", label="RMS(ŵhat)")
    ax2b.semilogy(ts_save, herm_abs, lw=1.0, color="tomato", ls="--", label="Herm. resid.")
    ax2b.semilogy(ts_save, herm_rel, lw=0.8, color="firebrick", ls=":", alpha=0.7,
                  label="Herm. resid. (rel.)")
    ax2b.axhline(1e-14, ls="--", lw=0.7, color="gray", label="~machine eps")
    axes[1].set_ylabel("RMS(ŵhat)  [log]", color="steelblue")
    ax2b.set_ylabel("Hermitian residual  [log]", color="tomato")
    axes[1].set_title("State norm (RMS) and Hermitian residual  (should stay flat at eps)")
    lines1, labels1 = axes[1].get_legend_handles_labels()
    lines2, labels2 = ax2b.get_legend_handles_labels()
    axes[1].legend(lines1 + lines2, labels1 + labels2, fontsize=7, loc="upper left")
    axes[1].grid(True, which="both", ls="--", alpha=0.35)

    # Panel 3 — max|u|
    axes[2].plot(ts_save, speed_max, lw=1.0, color="seagreen", label=r"max|u|(t)")
    axes[2].set_ylabel(r"max|u|")
    axes[2].set_title(r"Max velocity magnitude  (CFL driver — anti-correlates with dt)")
    axes[2].legend(fontsize=7)
    axes[2].grid(True, ls="--", alpha=0.35)

    # Panel 4 — CFL estimate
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
# 7. Field statistics (energy/enstrophy + PDFs + spectrum)
# ---------------------------------------------------------------------------


def plot_field_stats(
    w,
    what,
    save_ts,
    lengths: tuple[float, float] = (2.0 * 3.141592653589793, 2.0 * 3.141592653589793),
    n_forcing: int = 4,
    n_snapshots: int = 10,
    path: str = "ns2d_field_stats.png",
):
    """Three-panel physics diagnostics for forced-dissipative 2D turbulence.

    Panel 1 — Kinetic energy E(t)=0.5<|u|^2> and enstrophy Z(t)=0.5<w^2>.
               Both should rise from the IC then plateau: statistical
               stationarity (forcing injection balances dissipation).
    Panel 2 — PDF of vorticity at n_snapshots frames.  2D turbulence develops
               fat, non-Gaussian tails (coherent vortices); curves overlap once
               stationary.
    Panel 3 — Radially-averaged kinetic energy spectrum E(k) at the same
               frames.  Forcing wavenumber k_f marked; a k^-3 guide shows the
               expected forward enstrophy-cascade slope for k > k_f.
    """
    import numpy as np
    import matplotlib.pyplot as plt

    frames = np.asarray(w, dtype=np.float64)   # (T, Nx, Ny)  vorticity
    what_np = np.asarray(what)
    T, nx, ny = frames.shape
    Lx, Ly = lengths
    ts = np.asarray(save_ts)
    k_f = n_forcing * 2.0 * np.pi / Ly

    # Velocity at every frame for energy + spectrum.
    u_all, v_all = velocity_from_vorticity(what_np, lengths)           # (T, nx, ny)
    energy_t    = 0.5 * np.mean(u_all**2 + v_all**2, axis=(1, 2))
    enstrophy_t = 0.5 * np.mean(frames**2,            axis=(1, 2))

    idx    = np.round(np.linspace(0, T - 1, n_snapshots)).astype(int)
    colors = plt.cm.plasma(np.linspace(0.1, 0.9, len(idx)))

    # Radially-averaged kinetic-energy spectrum machinery.
    kx_full  = 2.0 * np.pi * np.fft.fftfreq(nx, d=Lx / nx)
    ky_full  = 2.0 * np.pi * np.fft.fftfreq(ny, d=Ly / ny)
    k_mag_2d = np.sqrt(kx_full[:, None]**2 + ky_full[None, :]**2)
    k_flat   = k_mag_2d.ravel()
    k_max    = np.pi * min(nx / Lx, ny / Ly)
    n_bins   = min(nx, ny) // 2
    k_edges   = np.linspace(0.0, k_max, n_bins + 1)
    k_centers = 0.5 * (k_edges[:-1] + k_edges[1:])
    dk        = k_edges[1] - k_edges[0]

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

    # Panel 1 — energy & enstrophy time series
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
    axes[1].set_title("Vorticity PDF  (fat tails = coherent vortices; overlap → stationary)")
    axes[1].legend(fontsize=7, ncol=2)
    axes[1].grid(True, which="both", ls="--", alpha=0.35)

    # Panel 3 — kinetic energy spectrum
    for j, (i, spec) in enumerate(zip(idx, spectra)):
        axes[2].loglog(k_centers, spec + 1e-30, color=colors[j], lw=1.2, label=f"t={ts[i]:.1f}")
    axes[2].axvline(k_f, ls="--", color="k", lw=1.2, label=f"k_f = {k_f:.2f}  (forcing)")
    # k^-3 enstrophy-cascade guide, anchored just above k_f.
    kg = k_centers[(k_centers > k_f) & (k_centers < 0.8 * k_max)]
    if kg.size:
        anchor = spectra[-1][np.searchsorted(k_centers, kg[0])] + 1e-30
        guide  = anchor * (kg / kg[0]) ** (-3.0)
        axes[2].loglog(kg, guide, color="gray", lw=1.5, ls=":", label=r"$k^{-3}$ guide")
    axes[2].set_xlabel("wavenumber |k|")
    axes[2].set_ylabel("E(k)  [log]")
    axes[2].set_title("Kinetic energy spectrum  (curves collapse → attractor)")
    axes[2].legend(fontsize=7, ncol=2)
    axes[2].grid(True, which="both", ls="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"saved field statistics -> {path}")


# ---------------------------------------------------------------------------
# 8. Test: forced Kolmogorov turbulence from a random IC
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import numpy as np

    Nx = Ny = 1024
    Lx = Ly = 2.0 * np.pi          # integer wavenumbers
    NU  = 2.5e-3                     # viscosity
    MU  = 1e-2                     # Ekman drag (arrests inverse-cascade condensate)
    CHI = 1.0                      # forcing amplitude
    N_F = 4                        # forcing wavenumber

    # Rough laminar reference: U0 = chi/(nu*k_f^2), Re ~ U0/(nu*k_f).
    k_f = N_F * 2.0 * np.pi / Ly
    U0  = CHI / (NU * k_f**2)
    print(f"=== Kolmogorov flow  Nx={Nx}  nu={NU}  mu={MU}  chi={CHI}  n={N_F} ===")
    print(f"    laminar U0 ≈ {U0:.3f}   Re ≈ {U0 / (NU * k_f):.1f}")

    w0 = random_vorticity_ic(Nx, Ny, (Lx, Ly), k_peak=k_f, energy=1.0, seed=0)

    T_SIM, N_FRAMES = 20.0, 401
    ts = jnp.linspace(0.0, T_SIM, N_FRAMES)
    RTOL, ATOL = 1e-5, 1e-5
    w, what, stats, step_ts, rms_hat = solve_ns2d(
        w0, ts, lengths=(Lx, Ly), nu=NU, mu=MU, chi=CHI, n_forcing=N_F,
        record_steps=True, progress=True, rtol=RTOL, atol=ATOL,
    )

    print("w   :", w.shape, w.dtype)
    print("what:", what.shape, what.dtype)
    print("finite:", bool(jnp.all(jnp.isfinite(w))))

    plot_diagnostics(
        stats, what, ts, step_ts=step_ts, rms_hat=rms_hat,
        lengths=(Lx, Ly), rtol=RTOL, atol=ATOL,
        path="ns2d_diagnostics.png",
    )
    plot_field_stats(w, what, ts, lengths=(Lx, Ly), n_forcing=N_F,
                     path="ns2d_field_stats.png")
    save_both_mp4s(w, what, (Lx, Ly), prefix="ns2d_kolmogorov", fps=25)