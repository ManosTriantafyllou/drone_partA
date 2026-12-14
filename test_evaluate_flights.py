"""
test_evaluate_flights.py — έλεγχος του evaluate_flights.py (και του logger με στόχο / χρόνο).

  1. Συνθετικό log με ΓΝΩΣΤΟ σφάλμα: p = p_ref + (3, 4, 0) cm,  R = R_ref·Exp(5° γύρω από x)
     -> RMSE θέσης ακριβώς 5 cm, σφάλμα στάσης ακριβώς 5°.
  2. Παλιό log (χωρίς στόχο): διαβάζεται, δεν «σκάει».
  3. Πραγματική ροή στην προσομοίωση: 3 πτήσεις (αιώρηση, βήμα, αιώρηση με ριπές) μέσα από
     run_flight -> logs -> evaluate_flights -> πίνακας, csv, γραφήματα.

Τρέξτε:   python test_evaluate_flights.py
"""
import os
import tempfile

import numpy as np

from so3 import Exp
from model import State
from flight_logger import FlightLogger, load_flight
from drone_interface import Reading
import evaluate_flights


def synthetic_log(path, N=500, with_ref=True):
    lg = FlightLogger(0.01, note="synthetic")
    Rref = Exp(np.array([0.0, 0.0, 0.3]))
    dR = Exp(np.radians(5.0) * np.array([1.0, 0.0, 0.0]))
    for k in range(N):
        pref = np.array([0.1 * np.sin(0.02 * k), 0.0, 1.0])
        x = State(pref + np.array([0.03, 0.04, 0.0]), Rref @ dR, np.zeros(3))
        r = Reading(t=k * 0.01, x=x, vbat=3.9 - 1e-4 * k, valid=True)
        ref = State(pref, Rref, np.zeros(3)) if with_ref else None
        lg.append(r, np.array([0.3, 0, 0, 0]), "FLY", ref=ref, t_comp=2e-4)
    return lg.save(path)


def test_synthetic(tmp):
    p = synthetic_log(os.path.join(tmp, "syn.npz"))
    res, _ = evaluate_flights.evaluate(load_flight(p), t_from=0.0)
    assert abs(res["rmse_pos"] - 5.0) < 1e-9, res["rmse_pos"]
    assert abs(res["rmse_x"] - 3.0) < 1e-9 and abs(res["rmse_y"] - 4.0) < 1e-9
    assert abs(res["rmse_att"] - 5.0) < 1e-6 and abs(res["max_att"] - 5.0) < 1e-6, res["rmse_att"]
    assert abs(res["tcomp_mean"] - 0.2) < 1e-9
    return res


def test_old_log(tmp):
    p = synthetic_log(os.path.join(tmp, "old.npz"), with_ref=False)
    d = np.load(p)
    keep = {k: d[k] for k in d.files if k not in ("p_ref", "R_ref", "v_ref", "t_comp")}
    np.savez_compressed(p, **keep)                              # όπως τα logs πριν την αλλαγή
    fl = load_flight(p)
    assert not fl["has_ref"]
    res, _ = evaluate_flights.evaluate(fl)
    assert np.isnan(res["rmse_pos"]) and np.isfinite(res["tilt_max"])


def sim_flights(tmp):
    from truth_sim import TruthParams
    from drone_interface import SimDrone
    from safety import SafetyMonitor
    from sysid import Identified
    from closed_loop import IdentifiedHoverLQR
    from flight import run_flight, MissionRef, step_mission
    tp = TruthParams()
    Vh = tp.vbat_oc0 - tp.vbat_load * tp.m * tp.g
    slope = (tp.kT(0, Vh + 1e-4) - tp.kT(0, Vh - 1e-4)) / 2e-4
    ident = Identified(m=tp.m, kT0=tp.kT(0, Vh), kT_sag=0.0, D=tp.D.copy(), tau_w=tp.tau_w,
                       tau_T=tp.tau_T, delay=tp.delay, kT_V=slope, V_ref=Vh)
    floor = State(np.zeros(3), np.eye(3), np.zeros(3))
    paths = []
    for name, tpx, mission, t_m in [("hover", tp, None, 6.0),
                                    ("step", tp, step_mission(dx=(0.2, 0, 0), t_hold=3.0), 9.0),
                                    ("hover_ριπές", TruthParams(gust_rate=0.5, gust_amp=1.5), None, 8.0)]:
        mref = MissionRef(h=1.0, climb=0.3, hold=2.0, mission=mission)
        lg = FlightLogger(0.01, note=name)
        out = run_flight(SimDrone(tpx, x0=floor, seed=4), lambda ref: IdentifiedHoverLQR(ident, ref, max_pos_err=0.3),
                         mref, mref.duration(t_m), SafetyMonitor(), logger=lg, verbose=False)
        assert out["result"] == "LANDED", out["result"]
        paths.append(lg.save(os.path.join(tmp, f"{name}.npz")))
    return paths


def test_sim_flights(tmp, out_prefix):
    paths = sim_flights(tmp)
    results, files = evaluate_flights.main(paths + ["--names", "hover", "step", "hover+ριπές",
                                                    "--out", out_prefix])
    h, s, g = results
    assert h["rmse_pos"] < 3.0, h["rmse_pos"]                   # αιώρηση: λίγα cm
    assert s["max_pos"] > 15.0                                  # το βήμα 20 cm φαίνεται στο σφάλμα
    assert g["rmse_pos"] > h["rmse_pos"]                        # οι ριπές χειροτερεύουν την αιώρηση
    assert all(r["tcomp_p95"] < 5.0 for r in results)           # ο ελεγκτής χωράει άνετα στα 10 ms
    assert os.path.exists(files["csv"])
    return results, files


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        r = test_synthetic(tmp)
        print(f"OK  γνωστό σφάλμα: RMSE θέσης {r['rmse_pos']:.3f} cm (θεωρία 5), "
              f"σφάλμα στάσης {r['rmse_att']:.3f}° (θεωρία 5)")
        test_old_log(tmp)
        print("OK  παλιό log χωρίς στόχο: διαβάζεται (μόνο κλίση / χρόνος / μπαταρία)")
        print("... 3 πτήσεις στην προσομοίωση -> αξιολόγηση ...")
        here = os.path.dirname(os.path.abspath(__file__))
        results, files = test_sim_flights(tmp, os.path.join(here, "eval_sim"))
        print("OK  αξιολόγηση: αιώρηση < 3 cm, το βήμα φαίνεται, οι ριπές χειροτερεύουν, t_comp (95%) < 5 ms")
