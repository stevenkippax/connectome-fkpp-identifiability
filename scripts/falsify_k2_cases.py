"""Reproducible initial conditions for the two-rate K2 falsification sweep."""

import math
import random
from collections.abc import Iterator
from typing import NamedTuple


class AttackCase(NamedTuple):
    name: str
    rho1: float
    rho2: float
    alpha1: tuple[float, float]
    u0: tuple[float, float]
    tau: float


def _corner_cases() -> Iterator[AttackCase]:
    lo = 1e-5
    hi = 1 - lo
    yield AttackCase("rho-floor-gap-floor-tau-floor", .001, .002, (2, -3), (.8, .13), .001)
    yield AttackCase("rho-ceiling-gap-floor", 999.999, 1000, (.7, -.4), (.3, .7), 1)
    yield AttackCase("rho-floor-ratio-ceiling", .001, 1, (6, -9), (.16, .71), .02)
    yield AttackCase("rho-ceiling-ratio-ceiling", 1, 1000, (.4, -.6), (.71, .26), .08)
    yield AttackCase("rho-mid-ratio-ceiling-tau-ceiling", .01, 10, (.18, -.38), (.72, .21), 1000)
    yield AttackCase("rho-box-max-ratio-rank-reversal", .001, 1000, (4, -3), (.25, .64), .8)
    yield AttackCase("rho-ratio-1e5-tau-floor", .005, 500, (.4, .6), (.62, .13), .001)
    yield AttackCase("stiff-tau-floor", 100, 600, (38, -44), (.22, .65), .001)
    yield AttackCase("stiff-tau-ceiling", 300, 1000, (.45, -.65), (.19, .77), 1000)
    yield AttackCase("opposite-walls-mixed-rate-ends", .012, .024, (50, -50), (lo, hi), .016)
    yield AttackCase("both-low-walls", .14, .42, (-8, -3), (lo, 3 * lo), 8)
    yield AttackCase("one-low-wall", .031, .32, (.6, -2), (lo, .29), .8)
    yield AttackCase("one-high-wall", .19, .63, (1.1, -.2), (.67, hi), .5)
    yield AttackCase("near-uniform-mixed", .23, .69, (1.7, -.9), (.31, .31 + 1e-10), .72)
    yield AttackCase("uniform-start-mixed", .012, 1, (-1, 3), (.69, .69), 14)
    yield AttackCase("unequal-start-homogeneous-rates", .28, .61, (1.5, 1.5), (.23, .68), .77)
    yield AttackCase("rank-reversal-before-match", .045, .29, (5, -4), (.23, .68), .6)
    yield AttackCase("rank-reversal-after-match", .02, .06, (.6, -.4), (.24, .76), 5)
    yield AttackCase("rank-close-after-stiff-layer", 60, 130, (-5, 8), (.82, .18), .18)

    for name, rho1, rho2, state, perturbation, tau in (
        ("near-equilibrium-low", .012, .032, (.25, .74), (1e-6, -6e-7), .003),
        ("near-equilibrium-moderate", .8, 1.6, (.21, .67), (-1e-5, 3e-6), .55),
        ("near-equilibrium-stiff", 70, 100, (.49, .51), (1e-5, 2e-6), .04),
    ):
        x, y = state
        a, b = perturbation
        alpha1 = (rho1 * (x - y) / (x * (1 - x)) + a, rho1 * (y - x) / (y * (1 - y)) + b)
        yield AttackCase(name, rho1, rho2, alpha1, state, tau)

    for name, rho1, rho2, rate, x, tau in (
        ("complementary-fast-reversal", .08, .33, 4, .22, .2),
        ("complementary-late-reversal", .01, .025, .24, .2, 8),
        ("complementary-high-wall", .001, .002, 50, .83, 10),
        ("complementary-low-wall", .001, .002, -50, .15, 1000),
        ("complementary-stiff", 40, 90, 39, .12, .005),
    ):
        yield AttackCase(name, rho1, rho2, (rate, -rate), (x, 1 - x), tau)

    # A generic asymmetrical orbit has four distinct symmetry images.
    base = AttackCase("asymmetric", .31, 1.07, (2.2, -.7), (.64, .19), .65)
    a, b = base.alpha1
    x, y = base.u0
    yield base
    yield base._replace(name="asymmetric-swapped", alpha1=(b, a), u0=(y, x))
    yield base._replace(name="asymmetric-reflected", alpha1=(-a, -b), u0=(1 - x, 1 - y))
    yield base._replace(name="asymmetric-swapped-reflected", alpha1=(-b, -a), u0=(1 - y, 1 - x))


def _moderate_cases() -> Iterator[AttackCase]:
    profiles = (
        ((.65, -.9), (.28, .69)),
        ((-1.6, .45), (.72, .34)),
        ((.3, 1.4), (.67, .21)),
        ((-1.1, -.2), (.24, .8)),
        ((1.7, -.6), (.58, .57)),
        ((-.45, 1.15), (.68, .51)),
        ((.38, .42), (.19, .73)),
        ((-.66, -.08), (.7, .41)),
    )
    sweep = ((.035, .13, .015), (.2, .68, .33), (.73, 2.4, 2.5), (1.65, 4.3, 12))
    for index, (alpha1, u0) in enumerate(profiles):
        for offset in (0, 2):
            rho1, rho2, tau = sweep[(index + offset) % len(sweep)]
            yield AttackCase(f"moderate-{index:02d}-{offset}", rho1, rho2, alpha1, u0, tau)


def _strata(rng: random.Random, count: int) -> list[float]:
    values = [(index + rng.random()) / count for index in range(count)]
    rng.shuffle(values)
    return values


def _interior_cases(seed: int, count: int) -> Iterator[AttackCase]:
    rng = random.Random(seed)
    signs = ((1, -1), (-1, 1), (1, 1), (-1, -1))
    dimensions = [_strata(rng, count) for _ in range(7)]
    for index, (r, step, a, b, x, y, t) in enumerate(zip(*dimensions)):
        rho1 = 10 ** (-3 + 5.999 * r)
        rho2_min = rho1 + .001
        rho2 = math.exp(math.log(rho2_min) + step * math.log(1000 / rho2_min))
        sign_a, sign_b = signs[index % len(signs)]
        alpha1 = (sign_a * (0.07 + 13 * a**2), sign_b * (0.07 + 13 * b**2))
        u0 = (.01 + .98 * x, .01 + .98 * y)
        tau = 10 ** (-3 + 6 * t)
        yield AttackCase(f"interior-{index:03d}", rho1, rho2, alpha1, u0, tau)


def iter_cases(seed: int = 20261128, random_count: int = 60) -> Iterator[AttackCase]:
    """Yield fixed corners, a moderate sweep and seeded interior samples."""
    if random_count < 0:
        raise ValueError("random_count must be nonnegative")
    yield from _corner_cases()
    yield from _moderate_cases()
    yield from _interior_cases(seed, random_count)
