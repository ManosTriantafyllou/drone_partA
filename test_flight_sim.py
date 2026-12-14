"""
test_flight_sim.py — Μέρος Α, Βήμα 9: γέφυρα + ασφάλεια + logging, δοκιμασμένα στην προσομοίωση.

Ο ΙΔΙΟΣ κώδικας (flight.run_flight, safety, logger, ελεγκτής) θα τρέξει στο πραγματικό drone·
εδώ απλώς το drone είναι SimDrone (truth_sim) αντί για CrazyflieDrone.

  1. quaternion <-> R
  2. κανονική πτήση: καμία ενεργοποίηση ασφάλειας, αυτόματη προσγείωση στο τέλος
  3. geofence: στόχος ΕΞΩ από το κουτί -> προσγείωση μέσα στο κουτί
  4. kill-switch: μοτέρ σβήνουν αμέσως
  5. μπαταρία: χαμηλή τάση -> προσγείωση
  6. χάσιμο Lighthouse: σύντομο -> τυφλή κάθοδος + προσγείωση,  μεγάλο -> σβήσιμο
  7. preflight: δεν απογειώνεται χωρίς θέση / έξω από το κουτί
  8. logging: πτήση διέγερσης -> αρχείο .npz -> load_log -> sysid.identify  (ίδιος δρόμος με το εργαστήριο)

Τρέξτε:   python test_flight_sim.py        (~1 λεπτό)
"""
import os
import tempfile
from dataclasses import replace

import numpy as np

from so3 import Exp, quat_to_R, R_to_quat
from model import QuadParams, State, hover_point
from truth_sim import TruthParams
from sysid import Identified, identify, weigh
from closed_loop import IdentifiedHoverLQR
from drone_interface import SimDrone
from safety import SafetyMonitor, SafetyConfig, Geofence
from flight_logger import FlightLogger, load_log
from flight import run_flight, sinus_ref, ExcitationController

TP = TruthParams()
XBAR, _ = hover_point(QuadParams())
IDENT = Identified(m=TP.m, kT0=TP.kT0, kT_sag=TP.kT_sag, D=TP.D.copy(),     # (για τα τεστ ασφάλειας
                   tau_w=TP.tau_w, tau_T=TP.tau_T, delay=TP.delay)          #  χρειαζόμαστε απλώς έναν
CTRL = lambda ref: IdentifiedHoverLQR(IDENT, ref, max_pos_err=0.3)         #  καλό ελεγκτή)


def fly(T=4.0, ref=None, drone=None, on_step=None, cfg=None, x0=None):
    drone = drone or SimDrone(TP, x0=x0, seed=3)
    out = run_flight(drone, CTRL, ref or (lambda t: XBAR), T, SafetyMonitor(cfg=cfg),
                     on_step=on_step, verbose=False)
    return out, drone


# -----------------------------------------------------------------------------
def test_quaternions():
    rng = np.random.default_rng(0)
    for _ in range(500):
        R = Exp(rng.uniform(0, np.pi) * rng.normal(size=3) / 1.8)
        q = R_to_quat(R)
        assert np.allclose(quat_to_R(q), R) and np.allclose(quat_to_R(-q), R)   # q και −q: ίδιο R
    th, a = 0.7, np.array([0.0, 0.0, 1.0])
    assert np.allclose(quat_to_R([np.cos(th / 2), *(np.sin(th / 2) * a)]), Exp(th * a))


def test_normal_flight():
    out, d = fly(T=4.0)
    assert out["result"] == "LANDED", out["result"]
    acts = {e[1] for e in out["events"]}
    assert acts <= {"OK"}, out["events"]                     # καμία ενεργοποίηση ασφάλειας
    assert d.true_state.p[2] < 0.1
    return out


def test_geofence():
    """Ο στόχος «ξεφεύγει» προς x = 1.6 m με 0.5 m/s (το κουτί τελειώνει στο ~1.31 m):
    μόλις βγει από το κουτί -> προσγείωση στο πλησιέστερο σημείο ΜΕΣΑ."""
    def runaway(t):
        x = min(0.5 * max(t - 0.5, 0.0), 1.6)
        return State(np.array([x, 0.0, 1.0]), XBAR.R, np.array([0.5 if x < 1.6 else 0.0, 0, 0]))
    out, d = fly(T=6.0, ref=runaway)
    f = Geofence()
    assert out["result"] == "LANDED", out["result"]
    assert any("geofence" in e[2] for e in out["events"])
    log = out["logger"]
    xmax = max(p[0] for p in log.p)
    assert xmax < f.cage_hi[0] - 0.1                           # δεν πλησίασε το δίχτυ
    return xmax, f.hi[0], d.true_state.p


def test_kill_switch():
    def press(t, drone):
        if t >= 1.5:
            safety_kill[0].trigger("πλήκτρο 'k' (τεστ)")
    safety_kill = [None]
    s = SafetyMonitor()
    safety_kill[0] = s.kill
    d = SimDrone(TP, seed=3)
    out = run_flight(d, CTRL, lambda t: XBAR, 4.0, s, on_step=press, verbose=False)
    assert out["result"].startswith("KILLED") and len(out["logger"]) <= 151
    return out


def test_battery():
    d = SimDrone(TP, seed=3, vbat0=3.6, vbat_rate=0.15)     # «γρήγορη» μπαταρία
    out = run_flight(d, CTRL, lambda t: XBAR, 10.0, SafetyMonitor(), verbose=False)
    assert out["result"] == "LANDED" and any("μπαταρία" in e[2] for e in out["events"])
    return out


def test_lighthouse_loss():
    d1 = SimDrone(TP, seed=3, dropout=(1.0, 1.25))           # 0.25 s: τυφλή κάθοδος, μετά προσγείωση
    o1 = run_flight(d1, CTRL, lambda t: XBAR, 5.0, SafetyMonitor(), verbose=False)
    assert o1["result"] == "LANDED" and "BLIND" in o1["logger"].mode
    d2 = SimDrone(TP, seed=3, dropout=(1.0, 3.0))            # 2 s: σβήσιμο μετά από 0.5 s
    o2 = run_flight(d2, CTRL, lambda t: XBAR, 5.0, SafetyMonitor(), verbose=False)
    assert o2["result"].startswith("KILLED")
    return o1, o2


def test_preflight():
    d = SimDrone(TP, seed=3, dropout=(0.0, 9.0))
    o = run_flight(d, CTRL, lambda t: XBAR, 3.0, SafetyMonitor(), verbose=False)
    assert o["result"] == "ABORTED"
    outside = State(np.array([1.5, 0, 1.0]), np.eye(3), np.zeros(3))
    o2 = run_flight(SimDrone(TP, x0=outside), CTRL, lambda t: XBAR, 3.0, SafetyMonitor(), verbose=False)
    assert o2["result"] == "ABORTED"
    return o["reason"], o2["reason"]


def test_log_to_sysid():
    """Πτήση διέγερσης ΜΕΣΑ από run_flight -> .npz -> load_log -> identify.
    Ο ελεγκτής εδώ είναι ο «ονομαστικός-με-kT» (δεν ξέρουμε ακόμα τίποτα)."""
    guess = Identified(m=0.032, kT0=1.0, kT_sag=0.0, D=np.zeros((3, 3)), tau_w=0.0, tau_T=0.0, delay=0.0)
    ref = sinus_ref(XBAR.p, amps=(0.6, 0.5, 0.25))
    mk = lambda r: ExcitationController(IdentifiedHoverLQR(guess, r, compensate=False), seed=1,
                                        dT=0.04, dW=1.5, ramp=0.0)
    logger = FlightLogger(TP.dt, note="sysid")
    out = run_flight(SimDrone(TP, seed=0), mk, ref, 40.0, SafetyMonitor(), logger=logger, verbose=False)
    assert out["result"] == "LANDED", out["result"]
    path = logger.save(os.path.join(tempfile.mkdtemp(), "sysid_test.npz"))
    log = load_log(path)                                   # μόνο το κομμάτι «FLY»
    assert len(log["y"]) == len(log["u"]) + 1
    ident = identify(log, weigh(TP, np.random.default_rng(0)))
    assert abs(ident.delay - TP.delay) < 0.0015
    assert abs(ident.tau_w / TP.tau_w - 1) < 0.1 and abs(ident.tau_T / TP.tau_T - 1) < 0.15
    assert abs(ident.kT0 / TP.kT0 - 1) < 0.03
    return path, len(log["u"]), ident


if __name__ == "__main__":
    test_quaternions();       print("OK  quaternion <-> R  (και q, −q δίνουν τον ίδιο R)")
    o = test_normal_flight()
    print(f"OK  κανονική πτήση 4 s: {o['result']}, καμία ενεργοποίηση ασφάλειας")
    xmax, xfence, pland = test_geofence()
    print(f"OK  geofence: ο στόχος φεύγει προς x = 1.60 m, όριο κουτιού {xfence:.2f} m -> έφτασε έως x = {xmax:.2f} m, "
          f"προσγειώθηκε στο ({pland[0]:.2f}, {pland[1]:.2f})")
    o = test_kill_switch()
    print(f"OK  kill-switch στο t = 1.5 s: {o['result']}")
    o = test_battery()
    print(f"OK  μπαταρία: {[e for e in o['events'] if e[1] == 'LAND'][0][2]} -> {o['result']}")
    o1, o2 = test_lighthouse_loss()
    print(f"OK  χάσιμο Lighthouse 0.25 s: τυφλή κάθοδος {o1['logger'].mode.count('BLIND')} βήματα -> {o1['result']}")
    print(f"    χάσιμο Lighthouse 2 s:    {o2['result']}")
    r1, r2 = test_preflight()
    print(f"OK  preflight: «{r1}»,  «{r2}»")
    print("... πτήση διέγερσης 40 s μέσα από run_flight -> αρχείο -> SysID ...")
    path, n, ident = test_log_to_sysid()
    print(f"OK  logging -> SysID: {n} βήματα από το αρχείο, Δ = {1e3*ident.delay:.0f} ms, "
          f"τ_ω = {1e3*ident.tau_w:.1f} ms, τ_T = {1e3*ident.tau_T:.1f} ms, kT0 = {ident.kT0:.3f}")
