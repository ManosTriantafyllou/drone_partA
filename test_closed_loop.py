"""
test_closed_loop.py — Μέρος Α, Βήμα 8: ΤΕΣΤ 4 (Sim2Sim), κομμάτι 3α.

Ο hover LQR χτισμένος με το ΑΝΑΓΝΩΡΙΣΜΕΝΟ μοντέλο (βήμα 7) πετάει στον «αληθινό»
προσομοιωτή (άνεμος, θόρυβος Lighthouse, καθυστέρηση, lags, battery sag):

  1. μονάδες: LagTracker == sysid.lag_response,  πρόβλεψη x̂(t+Δ) ακριβής
  2. αιώρηση:  χωρίς την «πτώση» του ονομαστικού ελεγκτή
  3. βήμα θέσης και «χτύπημα»: επαναφορά
  4. αντιστάθμιση καθυστέρησης: τι κερδίζουμε όσο μεγαλώνει η καθυστέρηση
  5. 3 τυχαία drones: πτήση SysID -> αναγνώριση -> πτήση με τον νέο ελεγκτή

Τρέξτε:   python test_closed_loop.py        (~1–2 λεπτά)
"""
from dataclasses import replace

import numpy as np

from model import QuadParams, ominus
from truth_sim import TruthParams, TruthSim
from sysid import excitation_flight, weigh, identify, lag_response, Identified
from closed_loop import (LagTracker, IdentifiedHoverLQR, NominalHoverLQR, XBAR, hold_ref, step_ref,
                         run_scenario, metrics_hold, metrics_step, metrics_kick)


def perfect_ident(tp):
    """Οι ΑΛΗΘΙΝΕΣ τιμές ως «αναγνωρισμένες» — μόνο για τεστ μονάδας / σύγκριση."""
    Vh = tp.vbat_oc0 - tp.vbat_load * tp.m * tp.g                 # τάση στην αιώρηση (t = 0)
    slope = (tp.kT(0, Vh + 1e-4) - tp.kT(0, Vh - 1e-4)) / 2e-4       # γραμμικοποίηση της kT(V)
    return Identified(m=tp.m, kT0=tp.kT(0, Vh), kT_sag=tp.kT_sag, D=tp.D.copy(),
                      tau_w=tp.tau_w, tau_T=tp.tau_T, delay=tp.delay, kT_V=slope, V_ref=Vh)


# -----------------------------------------------------------------------------
def test_lag_tracker():
    """Το online LagTracker δίνει ακριβώς ό,τι το sysid.lag_response."""
    rng = np.random.default_rng(0)
    U = rng.uniform(-2, 2, (300, 3))
    X, _ = lag_response(U, 0.01, 0.023, [0.04])
    trk = LagTracker(0.04, 0.023, 0.01, U[0], U[0])
    err = 0.0
    for k in range(300):
        err = max(err, np.max(np.abs(trk.x - X[0, k])))
        trk.advance(U[k])
    assert err < 1e-12, err


def test_prediction():
    """Χωρίς θόρυβο/άνεμο και με σωστές παραμέτρους, η πρόβλεψη x̂(t+Δ) == η αλήθεια στο t+Δ."""
    tp = replace(TruthParams(), sigma_p=0, sigma_R=0, sigma_v=0, wind_sigma=0,
                 kT_exp=0.0, vbat_rate=0.0, vbat_load=0.0)          # (μπαταρία σταθερή: ακριβής σύγκριση)
    ctrl = IdentifiedHoverLQR(perfect_ident(tp), step_ref, compensate=True)
    sim = TruthSim(tp)
    y = sim.reset(XBAR)
    e_pred, e_meas = [], []
    pending = None
    for k in range(250):
        t = k * tp.dt
        if pending is not None and abs(t - pending[0]) < 1e-9:
            e_pred.append(np.linalg.norm(ominus(sim.x, pending[1])))
            e_meas.append(np.linalg.norm(ominus(sim.x, pending[2])))
        xhat = ctrl.predict(t, y)
        if k % 10 == 0 and k > 0:
            pending = (t + ctrl.n_pred * tp.dt, xhat, y)
        u = ctrl(t, y)
        y = sim.step(u)
    e_pred, e_meas = np.max(e_pred), np.max(e_meas)
    assert e_pred < 1e-4 and e_pred < 0.01 * e_meas, (e_pred, e_meas)
    return e_pred, e_meas


# -----------------------------------------------------------------------------
def identified_for(tp, seed=0, rng=None):
    rng = rng or np.random.default_rng(seed)
    log = excitation_flight(tp, T_flight=40.0, seed=seed)
    return identify(log, weigh(tp, rng))


def test_hold(tp, ident):
    """Αιώρηση 8 s: η «πτώση» του ονομαστικού (~6 cm) εξαφανίζεται."""
    rn = run_scenario(tp, NominalHoverLQR(hold_ref), hold_ref, T_sim=8.0)
    ri = run_scenario(tp, IdentifiedHoverLQR(ident, hold_ref), hold_ref, T_sim=8.0)
    mn, mi = metrics_hold(rn), metrics_hold(ri)
    assert abs(mn["dz"]) > 0.04 and abs(mi["dz"]) < 0.01
    return mn, mi, rn, ri


def test_step_and_kick(tp, ident):
    """Βήμα θέσης (0.5, −0.3, 0.3) m και «χτύπημα» Δv = (1, 0, 0.5) m/s."""
    rs = run_scenario(tp, IdentifiedHoverLQR(ident, step_ref), step_ref, T_sim=5.0)
    rk = run_scenario(tp, IdentifiedHoverLQR(ident, hold_ref), hold_ref, T_sim=5.0, kick=(1.0, [1.0, 0, 0.5]))
    ms, mk = metrics_step(rs), metrics_kick(rk)
    assert ms["settle"] < 1.5 and ms["final"] < 0.02
    assert mk["recover"] < 1.5
    return ms, mk, rs, rk


def test_delay_compensation():
    """Καθυστέρηση 20 / 30 / 40 ms (lag ω 60 ms): με και χωρίς πρόβλεψη."""
    out = []
    for delay in [0.02, 0.03, 0.04]:
        tp = replace(TruthParams(), delay=delay, tau_w=0.06)
        idt = perfect_ident(tp)
        r0 = run_scenario(tp, IdentifiedHoverLQR(idt, step_ref, compensate=False), step_ref, T_sim=5.0)
        r1 = run_scenario(tp, IdentifiedHoverLQR(idt, step_ref, compensate=True), step_ref, T_sim=5.0)
        out.append((delay, metrics_step(r0), metrics_step(r1), r0, r1))
    # στα 30 ms (άνω όριο εκφώνησης) η πρόβλεψη πρέπει να βοηθάει καθαρά
    _, m0, m1, _, _ = out[1]
    assert m1["max_tilt"] < m0["max_tilt"] - 10 and m1["settle"] <= m0["settle"]
    return out


def test_random_drones(n=3):
    rng = np.random.default_rng(7)
    out = []
    for i in range(n):
        tp = TruthParams.random(QuadParams(), rng)
        ident = identified_for(tp, seed=30 + i, rng=rng)
        rn = run_scenario(tp, NominalHoverLQR(hold_ref), hold_ref, T_sim=6.0, seed=40 + i)
        ri = run_scenario(tp, IdentifiedHoverLQR(ident, hold_ref), hold_ref, T_sim=6.0, seed=40 + i)
        rs = run_scenario(tp, IdentifiedHoverLQR(ident, step_ref), step_ref, T_sim=5.0, seed=40 + i)
        mn, mi, ms = metrics_hold(rn), metrics_hold(ri), metrics_step(rs)
        assert abs(mi["dz"]) < 0.015 and ms["settle"] < 1.5
        out.append((tp, mn, mi, ms))
    return out


# -----------------------------------------------------------------------------
def plot(hold, step, kick, comp, path="closed_loop.png"):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    fig, ax = plt.subplots(2, 2, figsize=(11, 7.5))
    rn, ri = hold
    a = ax[0, 0]
    a.plot(rn["t"], 100 * rn["err"][:, 2], label="ονομαστικό μοντέλο")
    a.plot(ri["t"], 100 * ri["err"][:, 2], label="αναγνωρισμένο μοντέλο")
    a.axhline(0, c="k", lw=0.8)
    a.set_title("(α) αιώρηση: σφάλμα ύψους")
    a.set_xlabel("t [s]")
    a.set_ylabel("z − στόχος [cm]")
    a.legend()
    a = ax[0, 1]
    for lab, j in [("x", 0), ("y", 1), ("z", 2)]:
        a.plot(step["t"], step["P"][:, j] - step["Pref"][0, j], f"C{j}", label=f"{lab}")
        a.plot(step["t"], step["Pref"][:, j] - step["Pref"][0, j], f"C{j}--", lw=0.8)
    a.set_title("(β) βήμα θέσης στο t = 1 s (αναγνωρισμένο)")
    a.set_xlabel("t [s]")
    a.set_ylabel("μετατόπιση [m]  (-- = στόχος)")
    a.legend()
    a = ax[1, 0]
    a.plot(kick["t"], 100 * np.linalg.norm(kick["err"], axis=1), "C3")
    a.axvline(1.0, c="k", ls=":", lw=0.8)
    a.set_title("(γ) «χτύπημα» Δv = (1, 0, 0.5) m/s στο t = 1 s")
    a.set_xlabel("t [s]")
    a.set_ylabel("‖σφάλμα θέσης‖ [cm]")
    a = ax[1, 1]
    for (delay, m0, m1, r0, r1), c in zip(comp, ["C0", "C1", "C2"]):
        a.plot(r0["t"], r0["tilt"], c + "--", lw=1, label=f"Δ = {1e3*delay:.0f} ms, χωρίς πρόβλεψη")
        a.plot(r1["t"], r1["tilt"], c, lw=1.6, label=f"Δ = {1e3*delay:.0f} ms, με πρόβλεψη")
    a.set_title("(δ) αντιστάθμιση καθυστέρησης: κλίση στο βήμα θέσης")
    a.set_xlabel("t [s]")
    a.set_ylabel("κλίση [deg]")
    a.legend(fontsize=7)
    for a in ax.flat:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=105)
    plt.close(fig)
    return path


if __name__ == "__main__":
    test_lag_tracker();                  print("OK  LagTracker == lag_response του SysID")
    ep, em = test_prediction()
    print(f"OK  πρόβλεψη x̂(t+Δ): σφάλμα {ep:.1e}   (αν χρησιμοποιούσαμε τη μέτρηση: {em:.1e})")
    print("... πτήση SysID 40 s και αναγνώριση (όπως στο βήμα 7) ...")
    tp = TruthParams()
    ident = identified_for(tp, seed=0)
    mn, mi, rn, ri = test_hold(tp, ident)
    print(f"OK  αιώρηση 8 s:  ονομαστικό  μέσο Δz {100*mn['dz']:+.1f} cm, RMS {100*mn['rms']:.1f} cm")
    print(f"                  αναγνωρισμένο μέσο Δz {100*mi['dz']:+.1f} cm, RMS {100*mi['rms']:.1f} cm")
    ms, mk, rs, rk = test_step_and_kick(tp, ident)
    print(f"OK  βήμα θέσης:   αποκατάσταση σε {ms['settle']:.2f} s, υπερακόντιση {ms['overshoot']:.1f} %, "
          f"μέγ. κλίση {ms['max_tilt']:.0f}°, τελικό σφάλμα {100*ms['final']:.1f} cm")
    print(f"OK  «χτύπημα»:    απομακρύνθηκε {100*mk['max_dev']:.0f} cm, γύρισε (< 5 cm) σε {mk['recover']:.2f} s")
    comp = test_delay_compensation()
    print("OK  αντιστάθμιση καθυστέρησης (βήμα θέσης, lag ω 60 ms):")
    for delay, m0, m1, _, _ in comp:
        print(f"    Δ = {1e3*delay:.0f} ms:  χωρίς πρόβλεψη  κλίση {m0['max_tilt']:4.0f}°, αποκατάσταση {m0['settle']:.2f} s"
              f"   |   με πρόβλεψη  κλίση {m1['max_tilt']:4.0f}°, αποκατάσταση {m1['settle']:.2f} s")
    print("... 3 τυχαία drones: SysID -> νέος ελεγκτής ...")
    for i, (t_, mn_, mi_, ms_) in enumerate(test_random_drones()):
        print(f"OK  drone {i} (m {1e3*t_.m:.1f} g, kT {t_.kT0:.2f}, Δ {1e3*t_.delay:.0f} ms):  "
              f"Δz ονομαστικό {100*mn_['dz']:+.1f} cm -> αναγνωρισμένο {100*mi_['dz']:+.1f} cm,  "
              f"βήμα σε {ms_['settle']:.2f} s")
    p = plot((rn, ri), rs, rk, comp)
    if p:
        print(f"γράφημα -> {p}")
