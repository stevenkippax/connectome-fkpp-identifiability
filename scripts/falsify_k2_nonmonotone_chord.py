"""Condition a fixed-growth K2 trajectory on entry into both-positive motion."""

import argparse
from collections import Counter
import json

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from falsify_k2_cases import AttackCase
from falsify_k2_chord_deficits import logit_path, physical_path
from falsify_k2_flow import NumericalError, f, f_and_jacobian, logit, sigmoid, solve_flow
from falsify_k2_secant_operator import NUMERICAL_ERRORS, REPLAY_SETTINGS
from falsify_k2_two_rho import emit


WALL = 1e-5
ENTRY_MARGIN = 2e-6
POSITIVE_CHORD_FLOOR = 1e-6
DEEP_DIP = .01


def backwards(entry, r, a, horizon):
    def rhs(_t, x):
        return r*(x-x[::-1])-a*x*(1-x)

    def wall(_t, x):
        return float(np.min(np.minimum(x, 1-x)))-WALL

    wall.terminal = True
    wall.direction = -1
    settings = REPLAY_SETTINGS[0]
    result = solve_ivp(rhs, (0., horizon), entry, method=settings.method, events=wall,
                       rtol=settings.rtol, atol=settings.atol, dense_output=True)
    if not result.success:
        raise NumericalError(result.message)
    return result


def event_design(rng, negative, index):
    sector = (index//2) % 4
    if negative == 0:
        # This entry sector lets the positive-stage speed gap first rise
        # through equality below the anti-diagonal, then fall through it.
        x1 = float(sigmoid(rng.uniform(-4.2 if sector else -8., -.03)))
        weight = float(rng.uniform(.015, .995))
        x = np.array([x1+(1-2*x1)*weight, x1])
        contrast = (x[0]-x[1])*np.sum(1/(x*(1-x)))
        ratio = 1+10**rng.uniform(-2.7, 2.3 if sector == 0 else .1)
        rho = float(ratio/contrast)
    else:
        x = sigmoid(rng.uniform(-7., 7., size=2))
        if sector:
            x[0], x[1] = sorted(x, reverse=True)
        contrast = abs(float((x[0]-x[1])*np.sum(1/(x*(1-x)))))
        if sector == 3:
            shift = logit(x[0])-logit(x[1])
            excess = 2*np.sinh(shift)-contrast
            rho = float(10**rng.uniform(.05, 1.25)/max(1e-3, excess))
        else:
            rho = float(10**rng.uniform(-1.8, 1.8)/max(.12, contrast) if sector == 1 else 10**rng.uniform(-2.5, 2.))
    return x, rho, negative


def tie_design(rng, index):
    x = sigmoid(rng.uniform(-7., 7., size=2))
    p = x*(1-x)
    if p[0] > p[1]:
        x = x[::-1]
    if index % 3 == 0 and x[0] < x[1]:
        x = 1-x
    rho = float(10**rng.uniform(-2.8, 1.9))
    alpha = 1+rho*f(logit(x))
    bound = min(12., 49.9/np.max(abs(alpha)), 999.9/rho)
    history = backwards(x, rho, alpha, .94*bound)
    grid = np.unique(np.r_[np.linspace(0., history.t[-1], 41), history.t[-1]*np.geomspace(1e-7, 1., 31)])

    def velocity(elapsed):
        state = history.sol(elapsed)
        return alpha-rho*(state-state[::-1])/(state*(1-state))

    velocities = np.stack([velocity(t) for t in grid], axis=1)
    for node in range(2):
        roots = sign_roots(grid, velocities[node], lambda t: float(velocity(t)[node]))
        if roots and roots[0]["orientation"] < 0:
            clock = roots[0]["time"]
            speed = float(velocity(clock)[1-node])
            if speed > .002:
                return history.sol(clock), rho/speed, node
    return None


def candidates(entry, r, negative, name, counts):
    item_type = f"NM{negative+1}"
    if not (1e-5 < r <= 999.999 and np.min(np.minimum(entry, 1-entry))>WALL):
        return {}
    z_entry = logit(entry)
    entry_velocity = np.ones(2)
    entry_velocity[negative] = 0.
    a = entry_velocity+r*f(z_entry)
    bound = min(12., 49.9/np.max(abs(a)), 999.9/r)
    if bound < .001:
        return {}
    history = backwards(entry, r, a, .90*bound)
    end_back = float(history.t[-1])*(1-1e-7)
    if end_back < 1e-5:
        return {}
    pre = np.unique(np.r_[end_back*np.linspace(.035, 1., 17), end_back*np.geomspace(.002, 1., 11)])
    z0 = logit(history.sol(pre))
    x0 = history.sol(pre)
    p0 = x0*(1-x0)
    v0 = a[:, None]-r*(x0-x0[::-1])/p0
    dip = z0[negative]-z_entry[negative]
    ok_pre = (v0[negative] < -1e-5) & (v0[1-negative] > 1e-5) & (dip > 1e-5)
    if not np.any(ok_pre):
        return {}
    counts[item_type+"_has_initial_dip"] += 1
    tail = solve_flow(r, a, z_entry, bound, REPLAY_SETTINGS[0], dense_output=True)
    post = np.unique(np.r_[bound*np.linspace(.007, 1., 99), bound*np.geomspace(.0002, 1., 45)])
    z_end = tail.at(post)
    v_end = a[:, None]-r*tail.f_at(post)
    delta_entry, delta_terminal = float(z_entry[0]-z_entry[1]), z_end[0]-z_end[1]
    contrast = (1 if negative == 0 else -1)*(delta_terminal-delta_entry)
    wall = np.min(sigmoid(-abs(z_end)), axis=0)
    terminal_fastest = (v_end[1] > v_end[0]+1e-7) & (v_end[0] > 1e-7) & (wall > 1e-6)
    counts[item_type+"_has_terminal_fastest"] += int(np.any(terminal_fastest))
    counts[item_type+"_has_terminal_contrast"] += int(np.any(contrast > ENTRY_MARGIN))
    if negative == 0:
        terminal_fastest &= np.maximum.accumulate(v_end[0]-v_end[1]) > 1e-7
    counts[item_type+"_has_required_speed_switch"] += int(np.any(terminal_fastest))
    ok_post = terminal_fastest & (contrast > ENTRY_MARGIN)
    if not np.any(terminal_fastest):
        return {}
    counts[item_type+"_has_joint_post_conditions"] += int(np.any(ok_post))
    pre_indices, post_indices = np.flatnonzero(ok_pre), np.flatnonzero(terminal_fastest)
    widths = pre[pre_indices, None]+post[None, post_indices]
    elapsed = pre[pre_indices, None]/widths
    displacement = z_end[:, None, post_indices]-z0[:, pre_indices, None]
    terminal = v_end[1, post_indices][None, :]*widths
    chord_norm = np.max(abs(displacement), axis=0)
    usable_width = ((widths <= bound) & (widths*r >= .001) & (elapsed >= .005) & (elapsed <= .90)
                    & (terminal >= 1e-5) & (chord_norm >= 1e-5))
    qualified = usable_width & ok_post[None, post_indices]
    ratio = np.divide(terminal, chord_norm, out=np.full_like(terminal, -np.inf), where=usable_width)
    minimum_displacement = np.min(displacement, axis=0)
    both_forward = minimum_displacement>POSITIVE_CHORD_FLOOR
    mean_starts_negative = np.sum(v0[:, pre_indices], axis=0)<-1e-6
    choices = {"unrestricted": qualified, "both_forward": qualified & both_forward,
               "not_both_forward": qualified & (minimum_displacement < -POSITIVE_CHORD_FLOOR),
               "deep_dip": qualified & (dip[pre_indices, None]>=DEEP_DIP),
               "mean_reversal": qualified & mean_starts_negative[:, None],
               "positive_mean_start": qualified & ~mean_starts_negative[:, None]}
    post_logit_mean_travel = np.mean(z_end-z_entry[:, None], axis=0)
    miss = usable_width & ~ok_post[None, post_indices] & (post_logit_mean_travel[None, post_indices]>.02)
    relative_contrast = contrast[post_indices]/np.maximum(.02, post_logit_mean_travel[post_indices])
    choices.update(nearest_contrast_miss=miss & (dip[pre_indices, None]>=1e-4),
                   outside_contrast_both_forward=miss & both_forward,
                   outside_contrast_not_both_forward=miss & (minimum_displacement<-POSITIVE_CHORD_FLOOR),
                   outside_contrast_deep_dip=miss & (dip[pre_indices, None]>=DEEP_DIP))
    winners = {}
    for group, usable in choices.items():
        if not usable.any():
            continue
        metric = relative_contrast if group == "nearest_contrast_miss" else ratio
        i, j = np.unravel_index(np.argmax(np.where(usable, metric, -np.inf)), ratio.shape)
        n, k, h = pre_indices[i], post_indices[j], float(widths[i, j])
        case = AttackCase(name, r*h, r*h+.001, tuple(a*h), tuple(x0[:, n]), 1.)
        winners[group] = {"case": case._asdict(), "type": f"NM{negative+1}", "ratio": float(ratio[i, j]),
                          "entry_state_designed": entry, "design_rho": r, "design_width": h,
                          "entry_time_hint": float(elapsed[i, j]), "entry_gap_margin": float(contrast[k]),
                          "entry_relative_gap_margin": float(relative_contrast[j]),
                          "chord": displacement[:, i, j], "terminal_velocity": v_end[:, k]*h,
                          "initial_velocity": v0[:, n]*h, "dip_logit": float(dip[n]),
                          "window_count": int(np.sum(usable))}
    return winners


def sign_roots(times, trace, fn, floor=1e-11):
    good = np.flatnonzero(abs(trace)>floor)
    roots = []
    for i, j in zip(good, good[1:]):
        if trace[i]*trace[j] < 0:
            bounds = [float(times[i]), float(times[j])]
            roots.append({"time": brentq(fn, *bounds, xtol=1e-13), "bracket": bounds,
                          "bracket_values": [trace[i], trace[j]], "orientation": int(np.sign(trace[j]))})
    return roots


def verify(case, control, hint=None):
    rho, a = case.rho1, np.asarray(case.alpha1)
    if control.method == "Radau":
        z, velocity, atol = physical_path(case, 1., control)
    else:
        path = logit_path(case, 1., control, dense=True)
        z, atol = path.at, control.atol
        velocity = lambda t: a-rho*path.f_at(t)
    initial, terminal = velocity(0.), velocity(1.)
    if initial[0]*initial[1]>=0 or min(terminal)<=0 or terminal[1]<=terminal[0]:
        raise NumericalError("orbit lost its initial sign split or terminal orientation")
    negative = int(np.argmin(initial))
    grid = np.unique(np.r_[np.linspace(0., 1., 501), np.geomspace(1e-7, 1., 137),
                           [hint] if hint is not None and 0 < hint < 1 else []])
    values = np.stack([velocity(t) for t in grid], axis=1)
    entries = sign_roots(grid, values[negative], lambda t: float(velocity(t)[negative]))
    if len(entries)!=1 or entries[0]["orientation"] != 1:
        raise NumericalError("could not isolate one upward entry into both-positive motion")
    entry = entries[0]
    te = entry["time"]
    z_entry = z(te)
    entry.update(state=sigmoid(z_entry), velocity=velocity(te))
    _, jacobian = f_and_jacobian(z_entry)
    entry["velocity_slope"] = float((-rho*jacobian@entry["velocity"])[negative])
    after = grid > te
    if entry["velocity"][1-negative] <= 1e-8 or np.min(values[:, after]) <= -1e-10:
        raise NumericalError("entry lacks a resolved both-positive continuation")
    delta_entry, delta_terminal = float(z_entry[0]-z_entry[1]), float(z(1.)[0]-z(1.)[1])
    condition = (1 if negative == 0 else -1)*(delta_terminal-delta_entry)
    if terminal[1]-terminal[0] <= 1e-8:
        raise NumericalError("terminal speed ordering below resolution")
    def speed_difference(t):
        v0, v1 = velocity(t)
        return float(v0-v1)

    positive_ties = sign_roots(grid, values[0]-values[1], speed_difference)
    positive_ties = [item for item in positive_ties if item["time"]>te]
    if len(positive_ties) < (2 if negative == 0 else 1) or positive_ties[-1]["orientation"] != -1:
        raise NumericalError("expected post-entry fastest-node switch did not resolve")
    for tie in positive_ties:
        time = tie["time"]
        _, jacobian = f_and_jacobian(z(time))
        v = velocity(time)
        acceleration = -rho*jacobian@v
        tie.update(state=sigmoid(z(time)), velocity=v, slope=float(acceleration[0]-acceleration[1]))
    mean = np.mean(values, axis=0)
    mean_roots = sign_roots(grid, mean, lambda t: float(np.mean(velocity(t))))
    for root in mean_roots:
        root.update(velocity=velocity(root["time"]))

    def mean_slope(t):
        _, jacobian = f_and_jacobian(z(t))
        return float(np.mean(-rho*jacobian@velocity(t)))

    mean_slopes = np.array([mean_slope(t) for t in grid])
    extrema = sign_roots(grid, mean_slopes, mean_slope)
    mean_floor = min(float(np.min(mean)), *(float(np.mean(velocity(root["time"]))) for root in extrema)) if extrema else float(np.min(mean))
    chord = z(1.)-z(0.)
    dipped = float(z(0.)[negative]-z_entry[negative])
    terminal_norm = float(terminal[1])
    chord_norm = float(np.max(abs(chord)))
    return {"case": case._asdict(), "method": control.method, "rtol": control.rtol, "atol": atol,
            "coordinates": "physical complement" if control.method == "Radau" else "logit",
            "type": f"NM{negative+1}", "initial_velocity": initial, "terminal_velocity": terminal,
            "entry": entry, "tie_events": positive_ties, "delta_entry": delta_entry, "delta_terminal": delta_terminal,
            "entry_gap_margin": condition, "contrast_condition_qualified": bool(condition>ENTRY_MARGIN),
            "dip_logit": dipped, "end_state": sigmoid(z(1.)),
            "mean_roots": mean_roots, "mean_positive_throughout_grid": bool(mean_floor>1e-9),
            "mean_start_terminal": [float(mean[0]), float(mean[-1])], "mean_grid_minimum": mean_floor,
            "both_forward": bool(np.min(chord)>POSITIVE_CHORD_FLOOR), "terminal_norm": terminal_norm,
            "chord": chord, "chord_norm": chord_norm, "chord_abs_minus_terminal": abs(chord)-terminal_norm,
            "signed_chord_minus_terminal": chord-terminal_norm,
            "ratio": terminal_norm/chord_norm, "terminal_wall": float(np.min(sigmoid(-abs(z(1.)))))}


def replay(winner):
    case = AttackCase(**winner["case"])
    checks = []
    for control in REPLAY_SETTINGS:
        try:
            checks.append(verify(case, control, winner.get("entry_time_hint")))
        except NUMERICAL_ERRORS as error:
            checks.append({"method": control.method, "error": str(error)})
    agreed = False
    if all("error" not in item for item in checks):
        first, second = checks
        agreed = (first["type"]==second["type"] and first["both_forward"]==second["both_forward"]
                  and first["contrast_condition_qualified"]==second["contrast_condition_qualified"]
                  and abs(first["ratio"]-second["ratio"]) < 2e-8 and abs(first["entry"]["time"]-second["entry"]["time"]) < 1e-6
                  and len(first["tie_events"])==len(second["tie_events"])
                  and all(abs(a["time"]-b["time"])<1e-6 for a,b in zip(first["tie_events"],second["tie_events"]))
                  and len(first["mean_roots"])==len(second["mean_roots"])
                  and first["mean_positive_throughout_grid"]==second["mean_positive_throughout_grid"]
                  and min(first["terminal_wall"], second["terminal_wall"])>1e-6)
    return {"scout": winner, "checks": checks, "verified": bool(agreed),
            "verified_NM_contrast": bool(agreed and all(item["contrast_condition_qualified"] for item in checks)),
            "violation": bool(agreed and min(item["ratio"] for item in checks)>1+2e-7)}


def run(seed, count, tie_count, tuning, finalists):
    rng = np.random.default_rng(seed)
    pools, counts = {}, Counter()
    for index in range(count+tie_count+tuning):
        negative = index % 2
        item_type = f"NM{negative+1}"
        if index < count:
            entry, rho, _ = event_design(rng, negative, index)
        elif index < count+tie_count:
            counts["tie_design_attempts"] += 1
            try:
                design = tie_design(rng, index)
            except NUMERICAL_ERRORS:
                counts["tie_design_numerical_failures"] += 1
                continue
            if design is None:
                continue
            counts["tie_design_found_entry"] += 1
            entry, rho, negative = design
            item_type = f"NM{negative+1}"
        else:
            names = ("unrestricted", "both_forward", "deep_dip", "mean_reversal", "not_both_forward",
                     "nearest_contrast_miss", "outside_contrast_both_forward", "outside_contrast_not_both_forward",
                     "outside_contrast_deep_dip")
            anchors = [pools.get((item_type, name), []) for name in names]
            anchors = [pool for pool in anchors if pool]
            if anchors:
                pool = anchors[int(rng.integers(len(anchors)))]
                _, anchor = pool[int(rng.integers(len(pool)))]
                scale = float(10**rng.uniform(-1.75, -.25))
                entry = sigmoid(logit(anchor["entry_state_designed"])+scale*rng.normal(size=2))
                rho = anchor["design_rho"]*float(np.exp(scale*rng.normal()))
            else:
                entry, rho, _ = event_design(rng, negative, index)
        counts[item_type+"_attempts"] += 1
        try:
            rows = candidates(entry, rho, negative, f"{item_type}-{index:05d}", counts)
        except NUMERICAL_ERRORS:
            counts[item_type+"_numerical_failures"] += 1
            continue
        if "unrestricted" in rows:
            counts[item_type+"_usable_designs"] += 1
        for label in ("unrestricted", "outside_contrast_both_forward", "outside_contrast_not_both_forward"):
            if label in rows and rows[label]["ratio"] > 1+2e-7:
                emit({"kind": "positive_ratio_replay", "group": label, **replay(rows[label])})
        for group, row in rows.items():
            label = item_type, group
            counts[item_type+"_"+group+"_windows"] += row["window_count"]
            pool = pools.setdefault(label, [])
            score = row["entry_relative_gap_margin"] if group == "nearest_contrast_miss" else row["ratio"]
            pool.append((score, row))
            pool.sort(key=lambda item: item[0], reverse=True)
            del pool[max(4, finalists):]
    done = {}
    for label, pool in pools.items():
        for _, row in pool[:finalists]:
            key = (row["case"]["name"], *row["case"]["u0"], row["case"]["rho1"])
            if key not in done:
                done[key] = {**replay(row), "groups": []}
            done[key]["groups"].append(label)
    for row in done.values():
        emit({"kind": "finalist", **row})
    emit({"kind": "summary", "seed": seed, "counts": counts,
          "groups": [{"type": label[0], "group": label[1], "top_ratio": pool[0][1]["ratio"],
                      "entry_gap_margin": pool[0][1]["entry_gap_margin"]} for label,pool in pools.items()]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--count", type=int, default=600)
    parser.add_argument("--tie-count", type=int, default=0)
    parser.add_argument("--tune", type=int, default=120)
    parser.add_argument("--finalists", type=int, default=1)
    parser.add_argument("--case", help="replay one oriented canonical AttackCase JSON input")
    args = parser.parse_args()
    if min(args.count, args.tie_count, args.tune, args.finalists) < 0:
        parser.error("expected nonnegative counts")
    if args.case:
        emit({"kind": "manual", **replay({"case": json.loads(args.case)})})
    else:
        run(args.seed, args.count, args.tie_count, args.tune, args.finalists)


if __name__ == "__main__":
    main()
