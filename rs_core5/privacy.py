"""Privacy accounting helpers for Core5 experiments."""

from __future__ import annotations

from opacus.accountants import create_accountant
from opacus.accountants.utils import get_noise_multiplier


def get_epsilon(
    sigma: float,
    sampling_rate: float,
    epochs: int,
    delta: float,
):
    accountant = create_accountant(mechanism="rdp")
    accountant.history = [(sigma, sampling_rate, int(epochs / sampling_rate))]
    return accountant.get_epsilon(delta=delta)


def get_epsilon_for_segments(
    *,
    sampling_rate: float,
    delta: float,
    sigma1: float | None = None,
    epochs1: int = 0,
    sigma2: float | None = None,
    epochs2: int = 0,
) -> float:
    accountant = create_accountant(mechanism="rdp")
    steps = []
    if sigma1 is not None and epochs1 > 0:
        steps.append((float(sigma1), sampling_rate, int(epochs1 / sampling_rate)))
    if sigma2 is not None and epochs2 > 0:
        steps.append((float(sigma2), sampling_rate, int(epochs2 / sampling_rate)))
    accountant.history = steps
    return float(accountant.get_epsilon(delta=delta))


def calibrate_two_phase_noise(
    *,
    eps_total: float,
    delta: float,
    sampling_rate: float,
    phase1_epochs: int,
    phase2_epochs: int,
    phase1_eps_frac: float,
) -> tuple[float, float, float]:
    eps1 = eps_total * phase1_eps_frac
    eps2 = eps_total * (1.0 - phase1_eps_frac)
    sigma1_base = get_noise_multiplier(
        target_epsilon=eps1,
        target_delta=delta,
        sample_rate=sampling_rate,
        epochs=phase1_epochs,
    )
    sigma2_base = get_noise_multiplier(
        target_epsilon=eps2,
        target_delta=delta,
        sample_rate=sampling_rate,
        epochs=phase2_epochs,
    )

    def epsilon_at(scale: float) -> float:
        return get_epsilon_for_segments(
            sampling_rate=sampling_rate,
            delta=delta,
            sigma1=sigma1_base * scale,
            epochs1=phase1_epochs,
            sigma2=sigma2_base * scale,
            epochs2=phase2_epochs,
        )

    lo = 1e-6
    hi = 1.0
    while epsilon_at(hi) > eps_total:
        hi *= 2.0

    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if epsilon_at(mid) > eps_total:
            lo = mid
        else:
            hi = mid

    sigma1 = sigma1_base * hi
    sigma2 = sigma2_base * hi
    epsilon = get_epsilon_for_segments(
        sampling_rate=sampling_rate,
        delta=delta,
        sigma1=sigma1,
        epochs1=phase1_epochs,
        sigma2=sigma2,
        epochs2=phase2_epochs,
    )
    return float(sigma1), float(sigma2), float(epsilon)
