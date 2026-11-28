"""Scout scan-3 contrast roots and verify their signed logit mean discrepancy."""

import argparse
from dataclasses import dataclass
import json
import math

import numpy as np
from scipy.optimize import brentq

from falsify_k2_cases import AttackCase
from falsify_k2_flow import (NumericalError, SolverSettings, branch_derivative, logit, shoot_alpha, sigmoid,
                             solve_flow, solve_pair_tail)
from falsify_k2_search import ScoutFailure, score


@dataclass(frozen=True)
class Slice:
    name: str
    rho1: float
    rho2: float
    start: tuple[float, float]
    tau: float
    mean: float

    @property
    def equilibrium_mean(self):
        x = np.array(self.start)
        return float(self.rho1 / 2 * sum((x - x[::-1]) / (x * (1 - x))))

    @property
    def stationary_contrast(self):
        x = np.array(self.start)
        f = (x - x[::-1]) / (x * (1 - x))
        return float(self.rho1 * (f[0] - f[1]) / 2)

    @property
    def mean_offset(self):
        return self.mean - self.equilibrium_mean

    def case(self, contrast):
        return AttackCase(self.name, self.rho1, self.rho2,
                          (self.mean + contrast, self.mean - contrast), self.start, self.tau)


def _scout(slice_, contrast):
    data = score(slice_.case(contrast)).scores
    u = np.array([data["u3_0"], data["u3_1"]])
    delta = np.array([data["du0"], data["du1"]])
    if data["min_wall"] < 1e-6:
        raise ScoutFailure("contrast scout near a double precision wall")
    diff = np.log1p(delta / u) - np.log1p(-delta / (1 - u))
    return float(diff[0] - diff[1]), float(np.mean(diff)), [data["alpha20"], data["alpha21"]]


def _logit(slice_, contrast, settings):
    case = slice_.case(contrast)
    z0 = logit(case.u0)
    base = solve_flow(case.rho1, case.alpha1, z0, 1., settings, sensitivities=True)
    guess = np.array(case.alpha1) + (case.rho2 - case.rho1) * branch_derivative(base)
    shot = shoot_alpha(case.rho2, z0, base.z, guess, settings)
    pair = solve_pair_tail(case.rho1, case.alpha1, case.rho2, shot.alpha, base.z, case.tau, settings)
    if max(np.max(np.abs(pair.z_base)), np.max(np.abs(pair.z_other))) > 15:
        raise NumericalError("contrast replay too close to a wall")
    diff = pair.logit_difference
    return float(diff[0] - diff[1]), float(np.mean(diff)), shot.alpha.tolist()


def _root(slice_, left, right, sample):
    contrast = brentq(lambda b: sample(slice_, b)[0], left, right, xtol=2e-13, rtol=2e-15)
    defect, mean_delta, alpha2 = sample(slice_, contrast)
    step = min(1e-4, (right - left) / 100)
    slope = (sample(slice_, contrast + step)[0] - sample(slice_, contrast - step)[0]) / (2 * step)
    x = np.array(slice_.start)
    a = np.array(slice_.case(contrast).alpha1)
    speed = np.linalg.norm(x * (1 - x) * a - slice_.rho1 * (x - x[::-1]))
    return {"slice": vars(slice_), "bracket": [left, right], "b": float(contrast),
            "alpha1": a.tolist(), "alpha2": alpha2, "initial_speed": float(speed),
            "stationary_contrast": slice_.stationary_contrast,
            "mean_offset": float(slice_.mean_offset), "mean_delta": mean_delta,
            "product": float(mean_delta * slice_.mean_offset),
            "contrast_residual": defect, "contrast_slope": float(slope)}


def _slices(seed, count):
    yield Slice("asymmetric", .31, 1.07, (.64, .19), .65, .75)
    yield Slice("level-return", .0025, .0077, (.05, .18), 6., 3.16)
    yield Slice("moderate-mixed", .09, .22, (.25, .71), 2., -.2)
    yield Slice("short-time", .05, .65, (.27, .54), .06, .9)
    rng = np.random.default_rng(seed)
    for index in range(count):
        r = float(10 ** rng.uniform(-2.5, .12))
        s = r + float(10 ** rng.uniform(-2.3, .09))
        start = tuple(map(float, rng.uniform(.055, .945, size=2)))
        tau = float(10 ** rng.uniform(-1.35, .77))
        mean = float(rng.uniform(-2.65, 2.65))
        if abs(start[0] - start[1]) > .02:
            yield Slice(f"seeded-{index:03d}", r, s, start, tau, mean)


def _targeted_slices():
    for index, (r, s, x, tau, mean) in enumerate((
        (.006, .017, (.012, .94), 8., .17),
        (.009, .021, (.96, .025), 18., -.085),
        (.015, .073, (.02, .88), 40., .048),
        (.024, .17, (.98, .018), 85., -.012),
        (.11, .35, (.035, .93), 15., .12),
        (.43, .8, (.92, .065), 25., -.15),
        (.004, .011, (.985, .1), 30., .21),
        (.007, .08, (.14, .97), 55., -.09),
        (.04, .28, (.92, .04), 12., .45),
        (.2, .33, (.07, .89), 18., -.43),
    )):
        yield Slice(f"unequal-long-{index:02d}", r, s, x, tau, mean)
    for index, (r, s, x, tau) in enumerate((
        (.02, .07, (.2, .66), 3.), (.11, .26, (.2, .79), .3), (.24, .29, (.31, .71), 2.),
        (.35, .54, (.44, .56), 12.), (.83, 1.5, (.41, .66), 1.), (.009, .013, (.12, .86), 35.),
    )):
        reference = Slice("equilibrium-reference", r, s, x, tau, 0.)
        for offset in (-.004, .004):
            yield Slice(f"near-eq-{index:02d}-{offset:+.3f}", r, s, x, tau,
                        float(offset - reference.mean_offset))


def scout(seed=20261128, count=34, *, targeted=False):
    families = _targeted_slices() if targeted else _slices(seed, count)
    for slice_ in families:
        if abs(slice_.mean_offset) < (.0001 if targeted else .02):
            continue
        half = abs(slice_.mean)
        grid = set(np.linspace(-6, 6, 25)) | {-half - .15, -half, 0, half, half + .15}
        if targeted:
            start = np.array(slice_.start)
            eq_rates = slice_.rho1 * (start - start[::-1]) / (start * (1 - start))
            beq = (eq_rates[0] - eq_rates[1]) / 2
            grid.update(beq + np.array([-.2, -.05, -.008, -.001, 0., .001, .008, .05, .2]))
        last = None
        for contrast in sorted(grid):
            try:
                difference, _, _ = _scout(slice_, contrast)
            except (ScoutFailure, np.linalg.LinAlgError):
                last = None
                continue
            if difference == 0:
                continue
            if last is not None and last[1] * difference < 0:
                try:
                    result = _root(slice_, float(last[0]), float(contrast), _scout)
                except (ScoutFailure, np.linalg.LinAlgError):
                    pass
                else:
                    if abs(result["contrast_slope"]) > 1e-7 and abs(result["product"]) > 1e-10:
                        yield result
            last = (contrast, difference)


def equilibrium_mean_scout(seed=20261128, count=34, *, coverage=None):
    """Search both components of the b slice after splitting out stationary b."""
    families = list(_slices(seed, count)) + list(_targeted_slices())[:10]
    if coverage is None:
        coverage = {}
    coverage.update(families=len(families), scout_valid=0, scout_failed=0, speed_excluded=0,
                    b_above_beq_negative=0, b_below_beq_positive=0, sign_exceptions=[])
    for family in families:
        slice_ = Slice(family.name, family.rho1, family.rho2, family.start, family.tau, family.equilibrium_mean)
        beq = slice_.stationary_contrast
        u0 = np.array(slice_.start)
        speed_per_offset = np.linalg.norm(u0 * (1 - u0))
        offsets = np.r_[.015, .03, .08, .17, .33, np.linspace(.6, 9., 15)]
        for direction in (-1., 1.):
            last = None
            for contrast in sorted(beq + direction * offsets):
                if abs(contrast - beq) * speed_per_offset <= 5e-4:
                    coverage["speed_excluded"] += 1
                    last = None
                    continue
                try:
                    difference = _scout(slice_, contrast)[0]
                except (ScoutFailure, np.linalg.LinAlgError):
                    coverage["scout_failed"] += 1
                    last = None
                    continue
                coverage["scout_valid"] += 1
                if contrast > beq and difference < 0:
                    coverage["b_above_beq_negative"] += 1
                elif contrast < beq and difference > 0:
                    coverage["b_below_beq_positive"] += 1
                else:
                    coverage["sign_exceptions"].append({"slice": vars(slice_), "b": float(contrast),
                                                        "stationary_contrast": beq, "difference": difference})
                if difference == 0:
                    continue
                if last is not None and last[1] * difference < 0:
                    try:
                        row = _root(slice_, float(last[0]), float(contrast), _scout)
                    except (ScoutFailure, np.linalg.LinAlgError):
                        pass
                    else:
                        if (abs(row["b"] - beq) >= .015 and row["initial_speed"] > 5e-4
                                and abs(row["contrast_slope"]) > 1e-7):
                            yield row
                last = (contrast, difference)


def verify(result):
    slice_ = Slice(**result["slice"])
    checks = {}
    for method, rtol, atol in (("DOP853", 1e-12, 1e-14), ("Radau", 1e-13, 1e-15)):
        settings = SolverSettings(method=method, rtol=rtol, atol=atol)
        row = _root(slice_, *result["bracket"], lambda sl, b: _logit(sl, b, settings))
        case = slice_.case(row["b"])
        z0 = logit(case.u0)
        u = solve_flow(case.rho1, case.alpha1, z0, 1 + case.tau, settings, dense_output=True)
        v = solve_flow(case.rho2, row["alpha2"], z0, 1 + case.tau, settings, dense_output=True)
        diff = v.z - u.z
        x, y = sigmoid(u.z), sigmoid(v.z)
        spread_u, spread_v = x[0] - x[1], y[0] - y[1]
        level_gap = -(case.rho2 - case.rho1) / 2 * (spread_v - spread_u) * (spread_v + spread_u)
        level_gap += (np.array(row["alpha2"]) - case.alpha1) @ ((y - x) * ((x + y) / 2 - (x*x + x*y + y*y) / 3))
        row.update(rtol=rtol, atol=atol, unreset_scan2_logit_mismatch=float(np.max(np.abs(v.at(1.) - u.at(1.)))),
                   unreset_mean_delta=float(np.mean(diff)), unreset_contrast_residual=float(diff[0] - diff[1]),
                   unreset_scan3_u=x.tolist(), unreset_scan3_v=y.tolist(), level_gap=float(level_gap))
        checks[method] = row
    return checks


def _interpolate(first, second, fraction):
    r = math.exp((1 - fraction) * math.log(first.rho1) + fraction * math.log(second.rho1))
    d1, d2 = first.rho2 - first.rho1, second.rho2 - second.rho1
    gap = math.exp((1 - fraction) * math.log(d1) + fraction * math.log(d2))
    tau = math.exp((1 - fraction) * math.log(first.tau) + fraction * math.log(second.tau))
    initial = tuple((1 - fraction) * a + fraction * b for a, b in zip(first.start, second.start))
    offset = (1 - fraction) * first.mean_offset + fraction * second.mean_offset
    family = Slice(f"continue-{fraction:.6f}", r, r + gap, initial, tau, 0.)
    return Slice(family.name, r, r + gap, initial, tau, float(offset - family.mean_offset))


def continue_root(first, second, *, steps=24):
    source, target = (Slice(**row["slice"]) for row in (first, second))
    if source.mean_offset * target.mean_offset <= 0:
        raise ValueError("continuation crosses the excluded equilibrium mean")
    if (source.start[0] - source.start[1]) * (target.start[0] - target.start[1]) <= 0:
        raise ValueError("continuation crosses the excluded uniform initial state")
    previous = first
    for index in range(1, steps + 1):
        slice_ = _interpolate(source, target, index / steps)
        center = previous["b"]
        for radius in (.05, .12, .3, .7):
            try:
                root = _root(slice_, center - radius, center + radius, _scout)
            except (ScoutFailure, ValueError, np.linalg.LinAlgError):
                continue
            if root["contrast_slope"] * previous["contrast_slope"] > 0:
                break
        else:
            return
        yield root
        if root["product"] * previous["product"] < 0:
            return
        previous = root


def continue_equilibrium_mean(seed_root, epsilon=.004):
    """Follow the same simple contrast root to both sides of equilibrium mean."""
    origin = Slice(**seed_root["slice"])
    beq = origin.stationary_contrast
    records = [seed_root]
    for direction in (-1, 1):
        previous = seed_root
        for fraction in (.25, .5, .75, 1):
            offset = direction * epsilon * fraction
            family = Slice(f"{origin.name}-mean-{offset:+.5f}", origin.rho1, origin.rho2,
                           origin.start, origin.tau, origin.equilibrium_mean + offset)
            center = previous["b"]
            for radius in (.008, .02, .05, .12):
                radius = min(radius, .35 * (abs(center - beq) - .015))
                if radius <= 0:
                    raise ScoutFailure("continuation entered the excluded stationary contrast interval")
                try:
                    row = _root(family, center - radius, center + radius, _scout)
                except (ValueError, np.linalg.LinAlgError):
                    continue
                if row["contrast_slope"] * previous["contrast_slope"] > 0 and row["initial_speed"] > 5e-4:
                    break
            else:
                raise ScoutFailure(f"could not continue the simple root to mean offset {offset}")
            records.append(row)
            previous = row
    return sorted(records, key=lambda row: row["mean_offset"])


def replay_equilibrium_mean(root, epsilon):
    levels = continue_equilibrium_mean(root, epsilon)
    candidates = [pair for pair in zip(levels, levels[1:]) if pair[0]["mean_delta"] * pair[1]["mean_delta"] <= 0]
    checks = {"at_equilibrium_mean": verify(root), "lower_mean": verify(levels[0]),
              "upper_mean": verify(levels[-1])}
    return {"stage": "mean-continuation", "slice": root["slice"]["name"],
            "levels": levels, "possible_joint_root_brackets": candidates, **checks}


def stiff_taylor_replay(dps, equilibrium_offset=None):
    """Re-solve the named stiff lead in arbitrary-precision physical coordinates."""
    from mpmath import mp
    from falsify_k2_level_precision import taylor_flow

    with mp.workdps(dps + 14):
        r, s, tau = map(mp.mpf, ("7", "7.1", ".01"))
        x = tuple(map(mp.mpf, (".22", ".65")))
        p0, p1 = (u * (1 - u) for u in x)
        aeq = r * (x[0] - x[1]) * (1 / p0 - 1 / p1) / 2
        if equilibrium_offset is None:
            mean = mp.mpf(-1)
            bracket, seed = (2, 3), ("2.8525", "2.8528")
        else:
            mean = aeq + mp.mpf(equilibrium_offset)
            bracket, seed = (1, 3), ("2.11", "2.13")

        def sample(contrast):
            a = (mean + contrast, mean - contrast)
            target = taylor_flow(x, r, a, 1)

            def mismatch(a0, a1):
                end = taylor_flow(x, s, (a0, a1), 1)
                return tuple(v - u for u, v in zip(target, end))

            b = tuple(mp.findroot(mismatch, a))
            u, v = taylor_flow(x, r, a, 1 + tau), taylor_flow(x, s, b, 1 + tau)
            du = tuple(y - z for z, y in zip(u, v))
            dz = tuple(mp.log1p(d / z) - mp.log1p(-d / (1 - z)) for z, d in zip(u, du))
            return dz[0] - dz[1], (dz[0] + dz[1]) / 2, a, b, u, v, mismatch(*b), du

        bracket_values = tuple(sample(mp.mpf(edge))[0] for edge in bracket)
        if bracket_values[0] >= 0 or bracket_values[1] <= 0:
            raise NumericalError("arbitrary-precision stiff lead has no contrast bracket")
        b = mp.findroot(lambda value: sample(value)[0], tuple(map(mp.mpf, seed)))
        contrast, mean_delta, alpha1, alpha2, u, v, mismatch, state_gap = sample(b)
        if mean_delta <= 0:
            raise NumericalError("arbitrary-precision stiff lead did not retain its positive mean discrepancy")
        fields = {"contrast_bracket": bracket, "contrast_bracket_values": bracket_values,
                  "b": b, "alpha1": alpha1, "alpha2": alpha2,
                  "mean": mean, "equilibrium_mean": aeq, "mean_delta": mean_delta, "mean_offset": mean - aeq,
                  "product": mean_delta * (mean - aeq), "contrast_residual": contrast,
                  "scan2_residual": mismatch, "scan3_u": u, "scan3_v": v, "scan3_state_gap": state_gap}
        return {"dps": dps, **{
            key: [mp.nstr(entry, dps, min_fixed=-4) for entry in value]
            if isinstance(value, tuple) else mp.nstr(value, dps, min_fixed=-4)
            for key, value in fields.items()
        }}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--slices", type=int, default=34)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--targeted", action="store_true", help="run the fixed long-time and near-equilibrium cases")
    modes.add_argument("--equilibrium-mean", action="store_true", help="test A=Aeq and exclude stationary b")
    modes.add_argument("--stiff-lead", action="store_true", help="replay the positive-product stiff contrast root")
    modes.add_argument("--stiff-equilibrium-mean", action="store_true",
                       help="replay the nonstationary stiff root at A=Aeq and its two-sided continuation")
    modes.add_argument("--stiff-precision", type=int, metavar="DIGITS",
                       help="replay the stiff contrast root using this many decimal digits")
    parser.add_argument("--stiff-mean-offset", help="with --stiff-precision, use A=Aeq plus this decimal offset")
    parser.add_argument("--mean-epsilon", type=float, default=.004,
                        help="mean step to either side in equilibrium-mean mode")
    parser.add_argument("--verify", type=int, default=2, help="replay this many roots at each sign")
    parser.add_argument("--verify-closest", action="store_true", help="also replay the root closest to zero product")
    args = parser.parse_args()
    if args.mean_epsilon <= 0:
        parser.error("--mean-epsilon must be positive")
    if args.stiff_mean_offset is not None and args.stiff_precision is None:
        parser.error("--stiff-mean-offset requires --stiff-precision")
    if args.stiff_precision is not None:
        if args.stiff_precision < 25:
            parser.error("--stiff-precision requires at least 25 digits")
        print(json.dumps({"stage": "stiff-taylor",
                          **stiff_taylor_replay(args.stiff_precision, args.stiff_mean_offset)}), flush=True)
        return
    if args.stiff_equilibrium_mean:
        reference = Slice("stiff-mean-Aeq", 7., 7.1, (.22, .65), .01, 0.)
        family = Slice(reference.name, reference.rho1, reference.rho2, reference.start,
                       reference.tau, reference.equilibrium_mean)
        result = _root(family, 1., 3., _scout)
        print(json.dumps({"stage": "scout", **result}), flush=True)
        print(json.dumps(replay_equilibrium_mean(result, args.mean_epsilon)), flush=True)
        return
    if args.stiff_lead:
        family = Slice("stiff-positive-product", 7., 7.1, (.22, .65), .01, -1.)
        result = _root(family, 2., 3., _scout)
        print(json.dumps({"stage": "scout", **result}), flush=True)
        print(json.dumps({"stage": "replay", "slice": family.name, **verify(result)}), flush=True)
        return
    roots = []
    coverage = {}
    scan = (equilibrium_mean_scout(args.seed, args.slices, coverage=coverage) if args.equilibrium_mean
            else scout(args.seed, args.slices, targeted=args.targeted))
    for row in scan:
        roots.append(row)
        print(json.dumps({"stage": "scout", **row}), flush=True)
    if args.equilibrium_mean:
        print(json.dumps({"stage": "summary", "nonstationary_roots": len(roots), **coverage}), flush=True)
        for row in roots:
            try:
                checks = replay_equilibrium_mean(row, args.mean_epsilon)
            except (NumericalError, ValueError) as error:
                print(json.dumps({"stage": "mean-continuation-error", "slice": row["slice"]["name"],
                                  "error": str(error)}), flush=True)
            else:
                print(json.dumps(checks), flush=True)
        return
    selected = []
    for positive in (True, False):
        same_sign = sorted((row for row in roots if (row["product"] > 0) == positive),
                           key=lambda row: abs(row["product"]), reverse=True)
        selected.extend(same_sign[:args.verify])
    if args.verify_closest and roots:
        closest = min(roots, key=lambda row: abs(row["product"]))
        if closest not in selected:
            selected.append(closest)
    for row in selected:
        try:
            checks = verify(row)
        except (NumericalError, ValueError) as error:
            print(json.dumps({"stage": "replay-error", "slice": row["slice"]["name"], "error": str(error)}))
        else:
            print(json.dumps({"stage": "replay", "slice": row["slice"]["name"], **checks}), flush=True)


if __name__ == "__main__":
    main()
