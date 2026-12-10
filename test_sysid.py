"""
test_sysid.py — Μέρος Α, Βήμα 7: ΤΕΣΤ 4 (Sim2Sim), κομμάτι 2 — αναγνώριση παραμέτρων.

  1. Ο τύπος lag + καθυστέρησης του SysID συμπίπτει με τον προσομοιωτή (μονάδα).
  2. Ανάκτηση των κρυφών παραμέτρων του «αληθινού» drone από μια θορυβώδη πτήση 40 s.
  3. Held-out: σε ΑΛΛΗ πτήση, το αναγνωρισμένο μοντέλο προβλέπει πολύ καλύτερα από το ονομαστικό.
  4. Το ίδιο σε 3 τυχαία drones μέσα στα όρια της εκφώνησης.

Τρέξτε:   python test_sysid.py          (~1 λεπτό: κάθε πτήση 40 s προσομοιώνεται με βήμα 1 ms)
"""
import numpy as np

from model import QuadParams, hover_point
from truth_sim import TruthParams, TruthSim
from sysid import (excitation_flight, weigh, identify, lag_response, rollout, rollout_errors,
                   kT_curve_error, report)

T_FLIGHT = 40.0


def check(ident, tp):
    """Ανοχές: Δ ±1.5 ms,  τ ±10 %,  kT(t) ±3 %,  D ±25 %."""
    assert abs(ident.delay - tp.delay) < 0.0015, ident.delay
    assert abs(ident.tau_w / tp.tau_w - 1) < 0.10, ident.tau_w
    assert abs(ident.tau_T / tp.tau_T - 1) < 0.10, ident.tau_T
    assert kT_curve_error(ident, tp, T_FLIGHT) < 0.03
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
    check(ident, tp)
    return ident, tp


def test_held_out(ident, tp):
    """ΑΛΛΗ πτήση (άλλες συχνότητες, άλλος θόρυβος): rollouts 0.5 s."""
    log2 = excitation_flight(tp, T_flight=20.0, seed=5, freqs=(0.2, 0.27, 0.22), amps=(0.5, 0.6, 0.2))
    e_id, e_nom = rollout_errors(log2, ident)
    assert e_id < 0.3 * e_nom
    return e_id, e_nom, log2


def test_random_drones(n=3):
    rng = np.random.default_rng(42)
    out = []
    for i in range(n):
        tp = TruthParams.random(QuadParams(), rng)
        log = excitation_flight(tp, T_flight=T_FLIGHT, seed=10 + i)
        ident = identify(log, weigh(tp, rng))
        check(ident, tp)
        out.append((ident, tp))
    return out


# -----------------------------------------------------------------------------
def plot(ident, tp, log, log2, path="sysid.png"):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    from sysid import identify_rates
    rot = identify_rates(log)
    fig = plt.figure(figsize=(11, 7.5))
    # (α) κόστος J(Δ, τ_ω)
    ax = fig.add_subplot(2, 2, 1)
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
    ax = fig.add_subplot(2, 2, 2)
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
        ax = fig.add_subplot(2, 2, 3 + j)
        ax.plot(t, Pm[:, idx], "k.", ms=3, label="μέτρηση (άλλη πτήση)")
        ax.plot(t, Pi[:, idx], "C1", lw=2, label="αναγνωρισμένο μοντέλο")
        ax.plot(t, Pn[:, idx], "C0--", lw=2, label="ονομαστικό μοντέλο")
        ax.set_xlabel("t [s] από την αρχή του rollout")
        ax.set_ylabel(f"{lab} [m]")
        ax.set_title(f"({'γ' if j == 0 else 'δ'}) open-loop πρόβλεψη 1 s: {lab}")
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
    ident, tp = test_recover_parameters()
    print("OK  ανάκτηση παραμέτρων του «αληθινού» drone:")
    print(report(ident, tp))
    print(f"    kT(t) σε όλη την πτήση: μέγιστο σφάλμα {100 * kT_curve_error(ident, tp, T_FLIGHT):.2f} %")
    e_id, e_nom, log2 = test_held_out(ident, tp)
    print(f"OK  held-out (άλλη πτήση), σφάλμα θέσης μετά από 0.5 s open-loop:")
    print(f"    αναγνωρισμένο {100 * e_id:.1f} cm    vs    ονομαστικό {100 * e_nom:.1f} cm")
    print("... 3 τυχαία drones ...")
    for i, (idt, t_) in enumerate(test_random_drones()):
        print(f"OK  drone {i}: Δ {1e3*idt.delay:.0f}/{1e3*t_.delay:.1f} ms,  "
              f"τ_ω {1e3*idt.tau_w:.1f}/{1e3*t_.tau_w:.1f} ms,  τ_T {1e3*idt.tau_T:.1f}/{1e3*t_.tau_T:.1f} ms,  "
              f"kT(t) σφάλμα {100*kT_curve_error(idt, t_, T_FLIGHT):.1f} %   (εκτίμηση/αλήθεια)")
    log = excitation_flight(tp, T_flight=T_FLIGHT, seed=0)
    p = plot(ident, tp, log, log2)
    if p:
        print(f"γράφημα -> {p}")
