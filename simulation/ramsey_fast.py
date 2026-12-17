"""
Closed-form Ramsey signal for an NV electron spin coupled to 14N and n 13C spins
(secular hyperfine only), replacing the per-time-point matrix exponentials of
Simulations/simulation_N14.py.

Sequence:  square pulse (length t_pulse, Rabi frequency Omega, phase 0)
           -- free precession tau --
           square pulse (same length, phase -2*pi*f_art*tau)      <- "artificial detuning"

For one nuclear configuration the microwave is detuned from the electron line by
    delta = delta_c + A_N*m_N + sum_i A_i*m_i ,   m_N in {-1,0,1},  m_i in {-1/2,+1/2}
and the population transferred out of m_s=0 is

    P(tau) = 2|a|^2|b|^2 * [ 1 + cos( 2*pi*(delta + f_art)*tau - 2*arg(a) ) ]

    Oe = sqrt(Omega^2 + delta^2),  th = 2*pi*Oe*t_pulse
    a  = cos(th/2) - i*(delta/Oe)*sin(th/2),   |b|^2 = (Omega/Oe)^2 * sin(th/2)^2

Ideal instantaneous pi/2 pulses (the old model) are the limit |a|^2=|b|^2=1/2, arg(a)=0,
giving P = [1 + cos(2*pi*(delta+f_art)*tau)]/2.

Units: MHz and microseconds throughout.
"""
from __future__ import annotations
import itertools
import numpy as np

def _pulse_coeffs(delta, omega, t_pulse):
    if omega is None:                                    # ideal pulses
        return np.full_like(delta, 0.5), np.zeros_like(delta)
    oe = np.hypot(omega, delta); th = 2*np.pi*oe*t_pulse
    a = np.cos(th/2) - 1j*(delta/oe)*np.sin(th/2)
    b2 = (omega/oe)**2*np.sin(th/2)**2
    return 2*np.abs(a)**2*b2, 2*np.angle(a)              # amplitude, phase lag

def ramsey_probability(tau, f_art, A_c13, A_N=2.14, omega=None, t_pulse=None,
                       delta_c=0.0, A_weak=(), n_exact=12, t2=None):
    """
    tau      : array of free-precession times (us)
    f_art    : artificial detuning (MHz)
    A_c13    : 13C parallel couplings (MHz) treated exactly (line positions and pulse response)
    A_weak   : additional weak couplings (MHz), included as the envelope prod cos(pi*A*tau)
    t2       : Gaussian T2* (us) applied to the oscillating part, exp(-(tau/t2)^2); None -> no decay
    omega    : Rabi frequency (MHz); None -> ideal instantaneous pi/2 pulses
    t_pulse  : pulse length (us); default 1/(4*omega) (a pi/2 pulse on resonance)
    Returns the population transferred out of m_s=0, shape tau.shape.
    """
    tau = np.asarray(tau, float)
    A = np.asarray(A_c13, float); A = A[A != 0.0]
    weak = list(np.asarray(A_weak, float))
    if len(A) > n_exact:                                 # keep the strongest exactly
        order = np.argsort(-np.abs(A)); weak += list(A[order[n_exact:]]); A = A[order[:n_exact]]
    if omega is not None and t_pulse is None:
        t_pulse = 1.0/(4.0*omega)
    if len(A):
        dC = np.array(list(itertools.product((-0.5, 0.5), repeat=len(A)))) @ A
    else:
        dC = np.zeros(1)
    delta = (delta_c + A_N*np.array([-1.0, 0.0, 1.0])[:, None] + dC[None, :]).ravel()
    amp, lag = _pulse_coeffs(delta, omega, t_pulse)
    env = np.ones_like(tau)
    for aw in weak: env = env*np.cos(np.pi*aw*tau)
    if t2 is not None: env = env*np.exp(-(tau/t2)**2)
    osc = (amp[:, None]*np.cos(2*np.pi*(delta[:, None]+f_art)*tau[None, :] - lag[:, None])).mean(0)
    return amp.mean() + env*osc
