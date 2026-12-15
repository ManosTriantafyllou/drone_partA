"""
pin_demo.py — Όλη η αλυσίδα του Μέρους Α πάνω στον Pinocchio προσομοιωτή (Model 1 «αλήθεια»):
  1. πτήση διέγερσης  ->  2. SysID (sysid.identify)  ->  3. hover LQR με αναγνωρισμένο μοντέλο
  4. σενάρια: επαναφορά, βήμα, κύκλος, ριπές   (+ «φάντασμα»: ονομαστικός LQR χωρίς SysID)
  5. εξαγωγή δεδομένων για 3D αναπαραγωγή (pin_demo.json)
"""
import json
from dataclasses import replace

import numpy as np

from so3 import Exp
from model import QuadParams, State, hover_point, ominus
from hover_lqr import design_hover_lqr
from truth_sim import TruthParams
from sysid import identify, weigh
from closed_loop import IdentifiedHoverLQR, NominalHoverLQR, step_ref
from pin_sim import PinocchioDrone, RigidParams

PRM = QuadParams()
XBAR, UBAR = hover_point(PRM)
TP = TruthParams()                      # «κρυφή» αλήθεια: m = 35.5 g, kT0 = 0.93, Δ = 20 ms, ...
RP = RigidParams()


def excitation(tp, T_flight=40.0, seed=0, freqs=(0.25, 0.18, 0.30), amps=(0.6, 0.5, 0.25)):
    """Ίδιο πείραμα με το sysid.excitation_flight, αλλά πάνω στο Pinocchio drone."""
    K = design_hover_lqr(PRM, XBAR, UBAR)["K"]
    rng = np.random.default_rng(seed + 1000)
    sim = PinocchioDrone(tp, RP, seed=seed)
    dt, N = tp.dt, int(round(T_flight / tp.dt))

    def steps(n, scale, dims):
        out, k = np.zeros((n, dims)), 0
        while k < n:
            L = rng.integers(5, 30)
            out[k:k + L] = scale * rng.uniform(-1, 1, dims)
            k += L
        return out
    dT, dW = steps(N, 0.04, 1)[:, 0], steps(N, 1.5, 3)
    f, A, ph = np.asarray(freqs), np.asarray(amps), np.array([0.0, 1.0, 2.0])

    def ref(t):
        w = 2 * np.pi * f
        return State(XBAR.p + A * np.sin(w * t + ph), XBAR.R, A * w * np.cos(w * t + ph))
    y = sim.reset(XBAR)
    ts, us, ys, vb = [], [], [y], []
    for k in range(N):
        t = k * dt
        vb.append(sim.measure_vbat())
        u = UBAR - K @ ominus(y, ref(t))
        u[0] += dT[k]
        u[1:4] += dW[k]
        u = sim._clip(u)
        y = sim.step(u)
        ts.append(t); us.append(u); ys.append(y)
    return dict(dt=dt, t=np.array(ts), u=np.array(us), y=ys, vbat=np.array(vb))


# ---------------- στόχοι ----------------
def hold(t):
    return XBAR


def circle(t, r=0.5, Tper=6.0, t0=1.0):
    if t < t0:
        return State(XBAR.p + np.array([r, 0, 0]), XBAR.R, np.zeros(3))
    w = 2 * np.pi / Tper
    s = min((t - t0) / 1.5, 1.0)                      # ομαλή εκκίνηση της γωνιακής ταχύτητας
    ph = w * ((t - t0) - 0.75 * (1 - (1 - s) ** 2)) if s < 1 else w * ((t - t0) - 0.75)
    wd = w * s
    p = XBAR.p + np.array([r * np.cos(ph), r * np.sin(ph), 0.15 * np.sin(2 * ph)])
    v = np.array([-r * np.sin(ph) * wd, r * np.cos(ph) * wd, 0.3 * np.cos(2 * ph) * wd])
    return State(p, XBAR.R, v)


def run(tp, ctrl_factory, ref, T_sim, x0=None, seed=21):
    sim = PinocchioDrone(tp, RP, seed=seed)
    ctrl = ctrl_factory(ref)
    y = sim.reset(x0 if x0 is not None else XBAR)
    N = int(round(T_sim / tp.dt))
    rec = dict(t=[], p=[], q=[], f=[], pref=[], wind=[], u=[])

    def log():
        rec["t"].append(sim.t); rec["p"].append(sim.p); rec["q"].append(sim.quat_wxyz())
        rec["f"].append(sim.f.copy()); rec["pref"].append(ref(sim.t).p); rec["wind"].append(sim.wind.copy())
    log()
    for k in range(N):
        t = k * tp.dt
        if hasattr(ctrl, "set_vbat"):
            ctrl.set_vbat(sim.measure_vbat())
        u = ctrl(t, y)
        y = sim.step(u)
        rec["u"].append(sim._clip(u))
        log()
        if np.linalg.norm(sim.p - XBAR.p) > 4:      # «συντριβή» — σταματάμε
            break
    out = {k: np.array(v) for k, v in rec.items()}
    R33 = 1 - 2 * (out["q"][:, 1] ** 2 + out["q"][:, 2] ** 2)
    out["tilt"] = np.rad2deg(np.arccos(np.clip(R33, -1, 1)))
    out["err"] = np.linalg.norm(out["p"] - out["pref"], axis=1)
    return out


def metrics(r, t_from=0.0):
    m = r["t"] >= t_from
    e = r["err"][m]
    return dict(rmse_cm=100 * np.sqrt(np.mean(e ** 2)), max_cm=100 * e.max(),
                max_tilt=r["tilt"].max(), fmin=r["f"].min(), fmax=r["f"].max())


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    print("1) Πτήση διέγερσης 40 s στο Pinocchio drone ...")
    log = excitation(TP)
    print("2) SysID ...")
    ident = identify(log, weigh(TP, rng))
    print(f"   m = {ident.m*1e3:.2f} g (αλήθεια {TP.m*1e3:.1f})   kT0 = {ident.kT0:.3f} (αλ. {TP.kT0})"
          f"   Δ = {ident.delay*1e3:.1f} ms (αλ. {TP.delay*1e3:.0f})")
    print(f"   τω = {ident.tau_w*1e3:.1f} ms (αλ.: δεν υπάρχει! P-loop {RP.K_rate}/s + κινητήρες {RP.tau_m*1e3:.0f} ms)"
          f"   τT = {ident.tau_T*1e3:.1f} ms (αλ. κινητήρες {RP.tau_m*1e3:.0f})")
    print("   D diag =", np.round(np.diag(ident.D), 4), "(αλ.", np.diag(TP.D), ")")

    idf = lambda ref: IdentifiedHoverLQR(ident, ref, compensate=True, max_pos_err=0.3)
    nomf = lambda ref: NominalHoverLQR(ref)
    x0_off = State(XBAR.p + np.array([-0.4, 0.3, -0.3]), Exp(np.deg2rad([12, -8, 25])), np.zeros(3))
    gusty = replace(TP, gust_rate=0.5, gust_amp=1.5)
    scen = [
        dict(key="recover", name="Επαναφορά από απόκλιση", tp=TP, ref=hold, T=6.0, x0=x0_off, t_from=3.0,
             desc="Ξεκινά 58 cm μακριά από τον στόχο, με κλίση 14° και yaw 25°. Ο LQR το φέρνει στο (0, 0, 1)."),
        dict(key="step", name="Βήμα θέσης", tp=TP, ref=step_ref, T=6.0, x0=None, t_from=0.0,
             desc="Στο t = 1 s ο στόχος «πηδάει» κατά (0.5, −0.3, 0.3) m."),
        dict(key="circle", name="Κύκλος r = 0.5 m", tp=TP, ref=circle, T=14.0, x0=State(XBAR.p + np.array([0.5, 0, 0]), XBAR.R, np.zeros(3)), t_from=3.0,
             desc="Κύκλος περιόδου 6 s με κυματισμό ύψους. Ο hover LQR δεν έχει feed-forward: η καθυστέρηση πίσω από τον στόχο είναι αυτό που λύνει ο TVLQR του Μέρους Β."),
        dict(key="gusts", name="Αιώρηση με ριπές", tp=gusty, ref=hold, T=12.0, x0=None, t_from=1.0,
             desc="Ριπές ανέμου έως 1.5 m/s (κατά μέσο όρο μία ανά 2 s) πάνω στον τυρβώδη άνεμο."),
    ]
    out = dict(ident=dict(m=ident.m, kT0=ident.kT0, delay=ident.delay, tau_w=ident.tau_w, tau_T=ident.tau_T,
                          D=np.diag(ident.D).tolist()),
               truth=dict(m=TP.m, kT0=TP.kT0, delay=TP.delay, tau_m=RP.tau_m, K_rate=RP.K_rate,
                          I=np.diag(RP.I).tolist(), arm=RP.arm, D=np.diag(TP.D).tolist()),
               scenarios=[])
    rd = lambda a, n=4: np.round(a, n).tolist()
    for s in scen:
        r = run(s["tp"], idf, s["ref"], s["T"], s["x0"])
        g = run(s["tp"], nomf, s["ref"], s["T"], s["x0"])
        M, Mg = metrics(r, s["t_from"]), metrics(g, s["t_from"])
        print(f"3) {s['name']:<26} SysID-LQR: RMSE {M['rmse_cm']:.2f} cm, max {M['max_cm']:.1f} cm, "
              f"κλίση ≤ {M['max_tilt']:.1f}°, f ∈ [{M['fmin']:.3f}, {M['fmax']:.3f}] N  |  "
              f"ονομαστικός: RMSE {Mg['rmse_cm']:.2f} cm, max {Mg['max_cm']:.1f} cm")
        out["scenarios"].append(dict(
            key=s["key"], name=s["name"], desc=s["desc"], t_from=s["t_from"],
            metrics={k: float(v) for k, v in M.items()}, metrics_nom={k: float(v) for k, v in Mg.items()},
            t=rd(r["t"], 3), p=rd(r["p"]), q=rd(r["q"]), f=rd(r["f"]), pref=rd(r["pref"]),
            tilt=rd(r["tilt"], 2), err=rd(r["err"]), wind=rd(r["wind"], 3), u=rd(r["u"]),
            gp=rd(g["p"]), gq=rd(g["q"]), gerr=rd(g["err"])))
    with open("pin_demo.json", "w") as fh:
        json.dump(out, fh, separators=(",", ":"))
    print("-> pin_demo.json")
