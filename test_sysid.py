"""
test_sysid.py — Μέρος Α, Βήμα 7: ΤΕΣΤ 4 (Sim2Sim), κομμάτι 2 — αναγνώριση παραμέτρων.

  1. Ο τύπος lag + καθυστέρησης του SysID συμπίπτει με τον προσομοιωτή (μονάδα).
  2. Ανάκτηση των κρυφών παραμέτρων του «αληθινού» drone από μια θορυβώδη πτήση 40 s.
  3. Held-out: σε ΑΛΛΗ πτήση, το αναγνωρισμένο μοντέλο προβλέπει πολύ καλύτερα από το ονομαστικό.
  4. Βαθμονόμηση ώσης–τάσης: το kT(V) προβλέπει την ώση σε ΑΛΛΗ πτήση καλύτερα από το kT(t).
  5. Το ίδιο σε 3 τυχαία drones μέσα στα όρια της εκφώνησης.

Τρέξτε:   python test_sysid.py          (~1 λεπτό: κάθε πτήση 40 s προσομοιώνεται με βήμα 1 ms)
"""
import numpy as np

from model import QuadParams, hover_point
from truth_sim import TruthParams, TruthSim
from sysid import (excitation_flight, weigh, identify, lag_response, rollout, rollout_errors,
                   kT_curve_error, kT_points, report)

T_FLIGHT = 40.0


def check(ident, tp, log):
    """Ανοχές: Δ ±1.5 ms,  τ ±10 %,  kT(t, V) ±3 % σε όλη την πτήση,  D ±25 %."""
    assert abs(ident.delay - tp.delay) < 0.0015, ident.delay
    assert abs(ident.tau_w / tp.tau_w - 1) < 0.10, ident.tau_w
    assert abs(ident.tau_T / tp.tau_T - 1) < 0.10, ident.tau_T
    assert ident.kT_V > 0, ident.kT_V                 # χρησιμοποιήθηκε η τάση (kT αυξάνει με V)
    assert kT_curve_error(ident, tp, log) < 0.03
    assert np.all(np.abs(np.diag(ident.D) / np.diag(tp.D) - 1) < 0.25), np.diag(ident.D)


# -----------------------------------------------------------------------------
def test_lag_formula_matches_simulator():
    """Η ω του προσομοιωτή (lag + καθυστέρηση) == ο κλειστός τύπος lag_response."""
    tp = TruthParams(sigma_p=0, sigma_R=0, sigma_v=0, wind_sigma=0)
    sim = TruthSim(tp)
    xbar, _ = hover_point(QuadParams())
    T_h = tp.m * tp.g / tp.kT0
    rng = np.random.default_rng(0)
    U = np.column_stack([np.full(200, T_h), rng.uniform(-2, 2, (200, 3))])
    sim.reset(xbar, U[0])
    W = [sim.w.copy()]
    for k in range(200):
        sim.step(U[k])
        W.append(sim.w.copy())
    X, _ = lag_response(U[:, 1:4], tp.dt, tp.delay, [tp.tau_w])
    err = np.max(np.abs(X[0] - np.array(W)))
    assert err < 1e-7, err          # ο προσομοιωτής κάνει RK4, ο τύπος είναι ακριβής
    return err


def test_recover_parameters():
    """Η κύρια δοκιμή: πτήση 40 s στο «αληθινό» drone -> εκτίμηση -> σύγκριση με την αλήθεια."""
    tp = TruthParams()
    log = excitation_flight(tp, T_flight=T_FLIGHT, seed=0)
    ident = identify(log, weigh(tp, np.random.default_rng(0)))
    check(ident, tp, log)
    return ident, tp, log


def test_held_out(ident, tp):
    """ΑΛΛΗ πτήση (άλλες συχνότητες, άλλος θόρυβος): rollouts 0.5 s."""
    log2 = excitation_flight(tp, T_flight=20.0, seed=5, freqs=(0.2, 0.27, 0.22), amps=(0.5, 0.6, 0.2))
    e_id, e_nom = rollout_errors(log2, ident)
    assert e_id < 0.3 * e_nom
    return e_id, e_nom, log2


def test_kT_V_vs_t(log, tp, log2):
    """Ίδια πτήση, δύο μοντέλα ώσης: kT(V) (τάση) και kT(t) (χρόνος).
    Κρίνονται στην ΑΛΛΗ πτήση (άλλο φορτίο -> άλλη τάση): το kT(V) πρέπει να είναι καλύτερο."""
    m = weigh(tp, np.random.default_rng(0))
    idV = identify(log, m, kT_model="V")
    idt = identify(log, m, kT_model="t")
    eV, et = kT_curve_error(idV, tp, log2), kT_curve_error(idt, tp, log2)
    assert eV < 0.02 and eV < et, (eV, et)
    return eV, et


def test_kT_calibration(ident, tp):
    """Βαθμονόμηση ώσης–τάσης από 3 πτήσεις με γεμάτη / μισή / χαμηλή μπαταρία:
    η κλίση dkT/dV και η καμπύλη kT(V) σε όλο το εύρος τάσεων."""
    from dataclasses import replace
    from sysid import calibrate_kT_V
    logs = [excitation_flight(replace(tp, vbat_oc0=v0), T_flight=20.0, seed=30 + i)
            for i, v0 in enumerate((4.15, 3.95, 3.75))]
    cal, V, k = calibrate_kT_V(logs, ident)
    slope_true = tp.kT0 * tp.kT_exp * cal.V_ref ** (tp.kT_exp - 1) / tp.V_ref ** tp.kT_exp
    Vg = np.linspace(V.min(), V.max(), 30)
    err = np.max([abs(cal.kT(0, v) - tp.kT(0, v)) / tp.kT(0, v) for v in Vg])
    assert abs(cal.kT_V / slope_true - 1) < 0.15, (cal.kT_V, slope_true)
    assert err < 0.015, err
    return cal, slope_true, err, V, k


def test_random_drones(n=3):
    rng = np.random.default_rng(42)
    out = []
    for i in range(n):
        tp = TruthParams.random(QuadParams(), rng)
        log = excitation_flight(tp, T_flight=T_FLIGHT, seed=10 + i)
        ident = identify(log, weigh(tp, rng))
        check(ident, tp, log)
        out.append((ident, tp, log))
    return out


# -----------------------------------------------------------------------------
def plot(ident, tp, log, log2, path="sysid.png", cal_pts=None):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    from sysid import identify_rates
    rot = identify_rates(log)
    fig = plt.figure(figsize=(15, 7.5))
    # (α) κόστος J(Δ, τ_ω)
    ax = fig.add_subplot(2, 3, 1)
    Jn = np.log10(rot["J"] / rot["J"].min())
    cs = ax.contourf(1e3 * rot["taus"], 1e3 * rot["delays"], Jn, levels=20, cmap="viridis")
    ax.plot(1e3 * tp.tau_w, 1e3 * tp.delay, "r+", ms=14, mew=2, label="αλήθεια")
    ax.plot(1e3 * ident.tau_w, 1e3 * ident.delay, "wx", ms=10, mew=2, label="εκτίμηση")
    ax.set_xlabel("τ_ω [ms]")
    ax.set_ylabel("Δ [ms]")
    ax.set_title("(α) κόστος log₁₀ J(Δ, τ_ω) / J_min")
    ax.legend(loc="upper right")
    fig.colorbar(cs, ax=ax)
    # (β) κόστος ως προς τ_T
    from sysid import identify_translation
    tr = identify_translation(log, ident.m, ident.delay)
    ax = fig.add_subplot(2, 3, 2)
    ax.plot(1e3 * tr["taus"], tr["Js"] / tr["Js"].min())
    ax.axvline(1e3 * tp.tau_T, c="r", ls="--", label="αλήθεια")
    ax.axvline(1e3 * ident.tau_T, c="k", ls=":", label="εκτίμηση")
    ax.set_xlabel("τ_T [ms]")
    ax.set_ylabel("J / J_min")
    ax.set_title("(β) κόστος μεταφοράς ως προς τ_T")
    ax.legend()
    ax.grid(alpha=0.3)
    # (γ, δ) held-out rollout
    k0, H = 700, 100
    Pm, Pi, Pn = rollout(log2, ident, k0, H)
    t = np.arange(H + 1) * log2["dt"]
    for j, (lab, idx) in enumerate([("x", 0), ("z", 2)]):
        ax = fig.add_subplot(2, 3, 4 + j)
        ax.plot(t, Pm[:, idx], "k.", ms=3, label="μέτρηση (άλλη πτήση)")
        ax.plot(t, Pi[:, idx], "C1", lw=2, label="αναγνωρισμένο μοντέλο")
        ax.plot(t, Pn[:, idx], "C0--", lw=2, label="ονομαστικό μοντέλο")
        ax.set_xlabel("t [s] από την αρχή του rollout")
        ax.set_ylabel(f"{lab} [m]")
        ax.set_title(f"({'γ' if j == 0 else 'δ'}) open-loop πρόβλεψη 1 s: {lab}")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    # (ε) βαθμονόμηση ώσης–τάσης kT(V)
    ax = fig.add_subplot(2, 3, 3)
    Vp, kp = kT_points(log, ident) if cal_pts is None else cal_pts
    ax.plot(Vp, kp, "k.", ms=4, label="σημεία (παράθυρα 1 s, 3 πτήσεις)")
    Vg = np.linspace(min(Vp.min(), ident.V_ref) - 0.03, max(Vp.max(), ident.V_ref) + 0.03, 50)
    ax.plot(Vg, [ident.kT(0, v) for v in Vg], "C1", lw=2, label="αναγνωρισμένο kT(V)")
    ax.plot(Vg, [tp.kT(0, v) for v in Vg], "r--", lw=1.5, label="αλήθεια")
    ax.set_xlabel("τάση μπαταρίας V [V]")
    ax.set_ylabel("kT = T_πραγμ. / T_εντολή")
    ax.set_title("(ε) βαθμονόμηση ώσης ως προς την τάση kT(V)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    # (στ) τάση στη διάρκεια της πτήσης
    ax = fig.add_subplot(2, 3, 6)
    ax.plot(log["t"], log["vbat"], ".", ms=1, c="0.6", label="pm.vbat (μέτρηση)")
    from sysid import smooth_vbat
    ax.plot(log["t"], smooth_vbat(log["vbat"]), "C0", label="εξομαλυμένη")
    ax.set_xlabel("t [s]")
    ax.set_ylabel("V [V]")
    ax.set_title("(στ) τάση μπαταρίας στη διάρκεια της πτήσης")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=105)
    plt.close(fig)
    return path


if __name__ == "__main__":
    e = test_lag_formula_matches_simulator()
    print(f"OK  τύπος lag + καθυστέρησης == προσομοιωτής   (διαφορά {e:.1e})")
    print("... πτήση διέγερσης 40 s και αναγνώριση ...")
    ident, tp, log = test_recover_parameters()
    print("OK  ανάκτηση παραμέτρων του «αληθινού» drone:")
    print(report(ident, tp))
    print(f"    kT(t, V) σε όλη την πτήση: μέγιστο σφάλμα {100 * kT_curve_error(ident, tp, log):.2f} %")
    e_id, e_nom, log2 = test_held_out(ident, tp)
    print(f"OK  held-out (άλλη πτήση), σφάλμα θέσης μετά από 0.5 s open-loop:")
    print(f"    αναγνωρισμένο {100 * e_id:.1f} cm    vs    ονομαστικό {100 * e_nom:.1f} cm")
    eV, et = test_kT_V_vs_t(log, tp, log2)
    print(f"OK  βαθμονόμηση ώσης–τάσης, σφάλμα κλίμακας ώσης στην ΑΛΛΗ πτήση:")
    print(f"    kT(V) {100 * eV:.2f} %    vs    kT(t) {100 * et:.2f} %")
    cal, s_true, err, Vc, kc = test_kT_calibration(ident, tp)
    print(f"OK  βαθμονόμηση ώσης–τάσης από 3 πτήσεις (τάσεις {Vc.min():.2f}–{Vc.max():.2f} V):")
    print(f"    dkT/dV = {cal.kT_V:.3f} /V  (αλήθεια {s_true:.3f}),  kT({cal.V_ref:.2f} V) = {cal.kT0:.3f},"
          f"  μέγιστο σφάλμα καμπύλης {100 * err:.2f} %")
    print("... 3 τυχαία drones ...")
    for i, (idt, t_, lg) in enumerate(test_random_drones()):
        print(f"OK  drone {i}: Δ {1e3*idt.delay:.0f}/{1e3*t_.delay:.1f} ms,  "
              f"τ_ω {1e3*idt.tau_w:.1f}/{1e3*t_.tau_w:.1f} ms,  τ_T {1e3*idt.tau_T:.1f}/{1e3*t_.tau_T:.1f} ms,  "
              f"kT(V) σφάλμα {100*kT_curve_error(idt, t_, lg):.1f} %   (εκτίμηση/αλήθεια)")
    p = plot(cal, tp, log, log2, cal_pts=(Vc, kc))
    if p:
        print(f"γράφημα -> {p}")
