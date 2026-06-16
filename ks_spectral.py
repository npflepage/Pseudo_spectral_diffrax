"""
Pseudo-spectral solver for the 1D Kuramoto-Sivashinsky equation
================================================================

    u_t + alpha * u u_x + beta * u_xx + gamma * u_xxxx = 0,
    x in [0, L), periodic boundary conditions.

Design
------
* State is integrated in Fourier space: y = uhat = rfft(u), complex, shape (N//2 + 1,).
* Spatial discretisation: pseudo-spectral. The nonlinear term is computed in
  conservative form,  u u_x = d/dx (u^2 / 2)  ->  (i k / 2) * rfft(u^2),
  with the product evaluated in physical space and de-aliased with the 2/3 rule.
* The linear operator is diagonal in Fourier space:
      lambda(k) = beta * k^2 - gamma * k^4         (stiff part)
* Time integration: diffrax.KenCarp3, an additive 3rd-order IMEX Runge-Kutta:
      terms = MultiTerm(explicit_nonlinear_term, implicit_linear_term)
* The default Newton/Chord root finder of the implicit (ESDIRK) stages is
  replaced by `FourierDiagonalLinearRootFinder`, a custom
  `optimistix.AbstractRootFinder` that solves the stage equations *exactly in
  one shot* with a lineax diagonal linear solve. This is valid because the
  implicit vector field is linear and diagonal in the chosen state
  representation, so every stage residual is affine with a diagonal Jacobian:

      f(z) = A z - b,        A = diag(1 - h * a_ii * lambda(k))   (complex)

  The root finder never needs to know `lambda` or the step size: it recovers
  the affine structure by probing,
      f(0)        = -b
      f(1) - f(0) = A @ 1 = diag(A),
  builds `lineax.DiagonalLinearOperator(diag)` and calls
  `lineax.linear_solve(..., solver=lineax.Diagonal())`.

A note on lineax *tags* (asked in the design discussion):
  Tags are needed when lineax cannot see the structure of an operator, e.g. a
  `FunctionLinearOperator(matvec, ...)` wrapping an opaque function would need
  `tags=lineax.diagonal_tag` for `lineax.Diagonal()` (or `AutoLinearSolver`)
  to accept/exploit it -- the tag is an unchecked promise. Here we materialise
  the diagonal explicitly and use `DiagonalLinearOperator`, whose structure is
  intrinsic, so NO tags are required.

Requirements
------------
    pip install jax diffrax        # diffrax pulls equinox, lineax, optimistix
Tested API targets: diffrax >= 0.6, optimistix >= 0.0.7, lineax >= 0.0.4.

Caveat: diffrax's complex-number support is officially "work in progress"; it
works for this kind of ODE but may emit a warning. A complex-safe norm is
passed to the PID controller for the adaptive error estimate.
"""

from __future__ import annotations

import functools as ft
from collections.abc import Callable

import jax

# KS + k^4 stiffness really wants double precision. Must run before any array op.
jax.config.update("jax_enable_x64", True)

import equinox as eqx  # noqa: E402
import jax.flatten_util as jfu  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import jax.tree_util as jtu  # noqa: E402

import diffrax  # noqa: E402
import lineax as lx  # noqa: E402
import optimistix as optx  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Custom root finder: exact one-shot linear solve via lineax
# ---------------------------------------------------------------------------


class _OneShotState(eqx.Module):
    solved: jax.Array  # bool scalar


class FourierDiagonalLinearRootFinder(optx.AbstractRootFinder):
    """Exact solver for root problems ``f(z) = A z - b`` with diagonal ``A``.

    Intended as a drop-in replacement for the Newton/VeryChord root finder of
    diffrax's IMEX solvers (KenCarp3/4/5, Sil3, ...) whenever the *implicit*
    vector field is linear and diagonal in the state representation -- which
    is exactly the case for a spectral linear operator acting on Fourier
    coefficients.

    The affine structure is recovered with two residual evaluations
    (``f(0)`` and ``f(1)``); the diagonal system is then solved with
    ``lineax.Diagonal()``. Cost: 2 vector-field evaluations + O(N) division,
    no Jacobian autodiff, no iteration.

    ``rtol``/``atol``/``norm`` are unused (the solve is exact in floating
    point) but kept as fields so that diffrax's
    ``with_stepsize_controller_tols`` plumbing, which may inspect them on the
    ``root_finder`` of an ``AbstractImplicitSolver``, finds them.
    """

    rtol: float = 1e-8
    atol: float = 1e-8
    norm: Callable = optx.max_norm

    # -- optimistix.AbstractIterativeSolver interface -----------------------

    def init(self, fn, y, args, options, f_struct, aux_struct, tags):
        del fn, y, args, options, f_struct, aux_struct, tags
        return _OneShotState(solved=jnp.array(False))

    def step(self, fn, y, args, options, state, tags):
        del options, tags
        # Inside optimistix, `fn` is already wrapped so that it always returns
        # a 2-tuple ``(f(y), aux)`` (a NoneAux wrapper is inserted when the
        # original problem has no aux output).
        zero = jtu.tree_map(jnp.zeros_like, y)
        one = jtu.tree_map(jnp.ones_like, y)

        f0, aux = fn(zero, args)  # f(0)        = -b
        f1, _ = fn(one, args)     # f(1) - f(0) = diag(A)

        diag = jtu.tree_map(lambda a, c: a - c, f1, f0)
        rhs = jtu.tree_map(jnp.negative, f0)  # b

        # Flatten pytrees -> vectors for lineax (handles the general case;
        # for this solver y is a single complex array anyway).
        diag_flat, _ = jfu.ravel_pytree(diag)
        rhs_flat, unravel = jfu.ravel_pytree(rhs)

        # DiagonalLinearOperator's structure is intrinsic: no lineax tags
        # needed. (A FunctionLinearOperator would have required
        # tags=lx.diagonal_tag for lx.Diagonal() to accept it.)
        operator = lx.DiagonalLinearOperator(diag_flat)
        sol = lx.linear_solve(operator, rhs_flat, solver=lx.Diagonal())

        new_y = unravel(sol.value)
        return new_y, _OneShotState(solved=jnp.array(True)), aux

    def terminate(self, fn, y, args, options, state, tags):
        del fn, y, args, options, tags
        return state.solved, optx.RESULTS.successful

    def postprocess(self, fn, y, aux, args, options, state, tags, result):
        del fn, args, options, state, tags, result
        return y, aux, {}


# ---------------------------------------------------------------------------
# 2. Spectral machinery
# ---------------------------------------------------------------------------


def _spectral_operators(n: int, length: float):
    """Wavenumbers, linear symbol pieces and 2/3-rule de-aliasing mask."""
    # k_j = 2*pi*j / L,  j = 0..N/2  (rfft layout)
    k = 2.0 * jnp.pi * jnp.fft.rfftfreq(n, d=length / n)  # (N//2 + 1,)
    modes = jnp.arange(n // 2 + 1)
    # 2/3 rule for a quadratic nonlinearity: keep |j| <= N/3.
    dealias = (modes <= n // 3).astype(jnp.float64)
    return k, dealias


def _make_terms(n: int, k: jax.Array, dealias: jax.Array,
                alpha: float, beta: float, gamma: float):
    """Build diffrax MultiTerm(explicit_nonlinear, implicit_linear)."""

    lam = beta * k**2 - gamma * k**4  # diagonal linear symbol (real)

    def nonlinear_vf(t, uhat, args):
        # -alpha * F[u u_x] = -alpha * (i k / 2) * F[u^2], de-aliased.
        del t, args
        u = jnp.fft.irfft(uhat, n=n)
        return (-0.5j * alpha) * k * (dealias * jnp.fft.rfft(u * u))

    def linear_vf(t, uhat, args):
        del t, args
        return lam * uhat

    explicit = diffrax.ODETerm(nonlinear_vf)
    implicit = diffrax.ODETerm(linear_vf)
    return diffrax.MultiTerm(explicit, implicit)


def _complex_rms_norm(x) -> jax.Array:
    """rms norm that is safe for complex leaves (used by the PID controller)."""
    return optx.rms_norm(jtu.tree_map(jnp.abs, x))


# ---------------------------------------------------------------------------
# 3. Public API
# ---------------------------------------------------------------------------


def solve_ks(
    u0,
    save_ts,
    length: float = 32.0,
    alpha: float = 1.0,
    beta: float = 1.0,
    gamma: float = 1.0,
    *,
    rtol: float = 1e-6,
    atol: float = 1e-9,
    dt0: float = 1e-2,
    max_steps: int = 1_000_000,
):
    """Solve u_t + alpha*u*u_x + beta*u_xx + gamma*u_xxxx = 0, periodic on [0, L).

    Parameters
    ----------
    u0
        Initial condition, real, shape ``(N,)`` or batched ``(B, N)``. A
        batched input runs B independent simulations via ``jax.vmap``.
    save_ts
        1D array of times at which to store the solution; ``save_ts[-1]`` is
        the final integration time. Integration starts at t = 0.
    length, alpha, beta, gamma
        The 4 equation parameters: domain length L (default 32) and the
        coefficients of the nonlinear, second- and fourth-derivative terms
        (default 1 each).
    rtol, atol, dt0, max_steps
        Adaptive time-stepping (PID controller) settings for KenCarp3, which
        carries an embedded 2nd-order error estimate.

    Returns
    -------
    u : real array, shape ``(T, N)`` or ``(B, T, N)``
        Solution in physical space at the requested times.
    uhat : complex array, shape ``(T, N//2+1)`` or ``(B, T, N//2+1)``
        The corresponding Fourier (rfft) coefficients.
    """
    u0 = jnp.asarray(u0, dtype=jnp.float64)
    save_ts = jnp.asarray(save_ts, dtype=jnp.float64)
    if save_ts.ndim != 1:
        raise ValueError("save_ts must be a 1D array of times.")

    squeeze = u0.ndim == 1
    u0_batch = jnp.atleast_2d(u0)  # (B, N)
    n = u0_batch.shape[-1]

    k, dealias = _spectral_operators(n, length)
    terms = _make_terms(n, k, dealias, alpha, beta, gamma)

    solver = diffrax.KenCarp3(
        root_finder=FourierDiagonalLinearRootFinder(),
        root_find_max_steps=2,  # the solve is one-shot; 2 leaves headroom
    )
    controller = diffrax.PIDController(rtol=rtol, atol=atol, norm=_complex_rms_norm)
    saveat = diffrax.SaveAt(ts=save_ts)

    def _solve_one(u0_row):
        uhat0 = dealias * jnp.fft.rfft(u0_row)  # complex (N//2 + 1,)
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
        )
        return sol.ys  # (T, N//2 + 1) complex

    run = jax.jit(jax.vmap(_solve_one))
    uhat = run(u0_batch)                       # (B, T, N//2+1)
    u = jnp.fft.irfft(uhat, n=n, axis=-1)      # back to physical space

    if squeeze:
        u, uhat = u[0], uhat[0]
    return u, uhat


# ---------------------------------------------------------------------------
# 4. Test: Gaussian initial condition (single + batched)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    N = 128
    L = 64.0
    x = jnp.linspace(0.0, L, N, endpoint=False)
    ts = jnp.linspace(0.0, 500.0, 1001)

    # --- single simulation: one Gaussian bump ------------------------------
    u0 = jnp.exp(-((x - 0.5 * L) ** 2) / (2.0 * 2.0**2))
    u, uhat = solve_ks(u0, ts, length=L)

    print("single run :", "u", u.shape, u.dtype, "| uhat", uhat.shape, uhat.dtype)
    print("  finite   :", bool(jnp.all(jnp.isfinite(u))))
    print("  u range  : [%.4f, %.4f] at t=%.1f" % (u[-1].min(), u[-1].max(), ts[-1]))
    mean_drift = jnp.abs(u.mean(axis=-1) - u[0].mean()).max()
    print("  max |mean drift| over time: %.3e (should be ~0)" % mean_drift)

    # --- batched: 4 Gaussians with different centres/widths ----------------
    centers = jnp.array([0.25, 0.50, 0.65, 0.80]) * L
    widths = jnp.array([1.0, 1.5, 2.0, 3.0])
    u0_batch = jnp.exp(
        -((x[None, :] - centers[:, None]) ** 2) / (2.0 * widths[:, None] ** 2)
    )
    ub, uhatb = solve_ks(u0_batch, ts, length=L)
    print("batched run:", "u", ub.shape, "| uhat", uhatb.shape)
    print("  finite   :", bool(jnp.all(jnp.isfinite(ub))))

    # --- plot space-time diagrams ------------------------------------------
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 5, figsize=(20, 4), constrained_layout=True)
        for ax, field, title in zip(
            axes,
            [u] + [ub[i] for i in range(ub.shape[0])],
            ["single Gaussian"]
            + [f"batch {i}: c={c:.1f}, w={w:.1f}" for i, (c, w) in enumerate(zip(centers, widths))],
        ):
            im = ax.imshow(
                field.T,
                origin="lower",
                aspect="auto",
                extent=[float(ts[0]), float(ts[-1]), 0.0, L],
                cmap="RdBu_r",
            )
            ax.set_title(title)
            ax.set_xlabel("t")
        axes[0].set_ylabel("x")
        fig.colorbar(im, ax=axes, shrink=0.8, label="u(x, t)")
        fig.savefig("ks_gaussian.png", dpi=150)
        print("saved plot -> ks_gaussian.png")
    except Exception as exc:  # matplotlib optional
        print(f"(plotting skipped: {exc})")
