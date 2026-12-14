"""
test_truth_sim.py — Μέρος Α, Βήμα 6: έλεγχοι του ground-truth προσομοιωτή.

  * Χωρίς διαταραχές λύνει τις ΙΔΙΕΣ εξισώσεις με το model.py
  * RKMK4: σφάλμα 4ης τάξης,  R στο SO(3)
  * Κάθε διαταραχή κάνει αυτό που λέει: καθυστέρηση, lag, κλίμακα ώσης/μάζα, θόρυβος, άνεμος
  * Επίδειξη: ο hover LQR του ΟΝΟΜΑΣΤΙΚΟΥ μοντέλου πάνω στην «αλήθεια» -> γιατί χρειάζεται SysID

Τρέξτε:   python test_truth_sim.py
"""
from dataclasses import replace

import numpy as np

from so3 import Exp
from model import QuadParams, State, hover_point, ominus, step_euler
from truth_sim import TruthParams, TruthSim, run_closed_loop

rng = np.random.default_rng(4)


def random_state(tilt=0.6):
    phi = rng.normal(size=3)
    phi *= tilt / np.linalg.norm(phi)
    return State(rng.uniform(-1, 1, 3), Exp(phi), rng.normal(size=3))


# -----------------------------------------------------------------------------
def test_ideal_matches_model_equations():
    """Χωρίς διαταραχές, 1 βήμα του truth_sim  ==  πολλά μικροσκοπικά βήματα του model.py.
       (Ίδιες εξισώσεις — άρα το model.py είναι ειδική περίπτωση της «αλήθειας».)"""
    prm = QuadParams()
    prm.D = np.diag([0.01, 0.012, 0.02])
    worst = 0.0
    for _ in range(10):
        x0 = random_state()
        u = np.array([rng.uniform(0.2, 0.5), *rng.uniform(-3, 3, 3)])
        sim = TruthSim(TruthParams.ideal(prm, substeps=10))
        sim.reset(x0, u)
        sim.step(u)
        x = x0
        for _ in range(5000):                         # «σχεδόν συνεχές» αναφοράς
            x = step_euler(x, u, prm, dt=prm.dt / 5000)
        e = np.linalg.norm(ominus(sim.x, x))
        worst = max(worst, e)
        assert e < 1e-5, e
    return worst


def test_rkmk4_fourth_order():
    """Υποδιπλασιάζοντας το λεπτό βήμα, το σφάλμα πέφτει ~2⁴ = 16 φορές (με lag, drag, άνεμο 0)."""
    tp = TruthParams(delay=0.0, kT_sag=0.0, wind_sigma=0.0, sigma_p=0, sigma_R=0, sigma_v=0)
    x0 = random_state(1.0)
    u = np.array([0.4, 2.0, -3.0, 1.5])

    def final(substeps):
        sim = TruthSim(replace(tp, substeps=substeps))
        sim.reset(x0, np.array([0.3, 0, 0, 0]))
        for _ in range(5):
            sim.step(u)
        return sim.x

    ref = final(512)
    e1 = np.linalg.norm(ominus(final(4), ref))      # h = 2.5 ms
    e2 = np.linalg.norm(ominus(final(8), ref))      # h = 1.25 ms
    ratio = e1 / e2
    assert 14 < ratio < 18, ratio
    return ratio


def test_R_stays_on_SO3():
    """30 s με τυχαίες εντολές: RᵀR = I, det R = 1."""
    sim = TruthSim(TruthParams(), seed=1)
    sim.reset(State(np.zeros(3), np.eye(3), np.zeros(3)))
    for _ in range(3000):
        sim.step([0.35, *rng.uniform(-4, 4, 3)])
    R = sim.R
    assert np.linalg.norm(R.T @ R - np.eye(3)) < 1e-10 and abs(np.linalg.det(R) - 1) < 1e-10


# -----------------------------------------------------------------------------
def test_delay_and_rate_lag():
    """Βήμα στην εντολή ωx = 1 rad/s τη στιγμή 0, με Δ = 20 ms και τ_ω = 40 ms:
         t = Δ          ->  ω = 0          (η εντολή δεν έχει φτάσει ακόμα)
         t = Δ + τ_ω    ->  ω = 1 − e⁻¹ ≈ 0.632"""
    tp = TruthParams(sigma_p=0, sigma_R=0, sigma_v=0, wind_sigma=0)
    sim = TruthSim(tp)
    xbar, _ = hover_point(QuadParams())
    sim.reset(xbar)
    T_h = tp.m * tp.g / tp.kT0
    ws = []
    for _ in range(6):                               # 6 × 10 ms = 60 ms = Δ + τ_ω
        sim.step([T_h, 1.0, 0.0, 0.0])
        ws.append(sim.w[0])
    assert abs(ws[1]) < 1e-12                        # t = 20 ms
    assert abs(ws[5] - (1 - np.exp(-1))) < 1e-6      # t = 60 ms
    return ws


def test_thrust_scale_and_mass():
    """Εντολή «ονομαστικής αιώρησης» T = m_ον g σε drone με m ≠ m_ον, kT ≠ 1:
         a_z = kT · m_ον g / m − g  ≠ 0   -> το drone πέφτει/ανεβαίνει."""
    prm = QuadParams()
    tp = TruthParams(tau_T=0.0, tau_w=0.0, delay=0.0, kT_sag=0.0, D=np.zeros((3, 3)),
                     sigma_p=0, sigma_R=0, sigma_v=0, wind_sigma=0,
                     kT_exp=0.0, vbat_rate=0.0, vbat_load=0.0)        # (η μπαταρία: χωριστό τεστ)
    sim = TruthSim(tp)
    xbar, ubar = hover_point(prm)
    sim.reset(xbar, ubar)
    sim.step(ubar)
    a_z = sim.v[2] / tp.dt
    expected = tp.kT0 * prm.m * prm.g / tp.m - prm.g
    assert np.isclose(a_z, expected, rtol=1e-6)
    return a_z


def test_battery_thrust():
    """Μπαταρία: V = V_oc0 − r_V t − R_load T,  και  kT = kT0 (V/V_ref)^n.
    Με ίδια εντολή, όσο αδειάζει η μπαταρία η ώση πέφτει — ακριβώς όπως λέει ο τύπος."""
    tp = TruthParams(tau_T=0.0, delay=0.0, sigma_p=0, sigma_R=0, sigma_v=0, wind_sigma=0,
                     sigma_vbat=0.0, vbat_rate=0.01)                  # «γρήγορη» μπαταρία
    sim = TruthSim(tp)
    sim.reset(State(np.array([0, 0, 1.0]), np.eye(3), np.zeros(3)))
    u = np.array([0.35, 0, 0, 0])
    rows = []
    for k in range(3000):                                              # 30 s
        sim.step(u)
        if k % 1000 == 999:
            V = sim.vbat_true()
            rows.append((sim.t, V, sim.T / u[0], sim.T))
    for t, V, ratio, T in rows:
        # η τάση σε ισορροπία:  V = V_oc − R T,  T = kT(V) u   (η ώση του βήματος = kT(V_προηγ.)·u)
        assert abs(V - (tp.vbat_oc0 - tp.vbat_rate * t - tp.vbat_load * T)) < 2e-3
        assert abs(ratio - tp.kT(t, V)) < 2e-3
    assert rows[-1][2] < rows[0][2] - 0.04                             # η ώση έπεσε > 4 %
    return rows


def test_gusts():
    """Ριπές 1 − cos: εμφανίζονται, έχουν το σωστό μέγιστο και κρατούν gust_dur."""
    tp = TruthParams(wind_sigma=0.0, gust_rate=0.5, gust_amp=1.2, gust_dur=0.6)
    sim = TruthSim(tp, seed=5)
    sim.reset(State(np.zeros(3), np.eye(3), np.zeros(3)))
    W = []
    for _ in range(6000):                                              # 60 s
        sim._update_wind()
        W.append(np.linalg.norm(sim.wind))
        sim.t += tp.dt
    W = np.array(W)
    active = W > 1e-9
    starts = np.sum(active[1:] & ~active[:-1])
    assert 15 <= starts <= 45, starts                                  # ~0.5/s × 60 s = 30
    assert 1.0 < W.max() < 2.5 * tp.gust_amp                           # (μπορεί να επικαλυφθούν)
    assert abs(np.mean(active) - tp.gust_rate * tp.gust_dur) < 0.12    # ποσοστό χρόνου με ριπή
    return starts, W.max()


def test_measurement_noise():
    """Η τυπική απόκλιση του θορύβου είναι αυτή που ορίσαμε."""
    tp = TruthParams()
    sim = TruthSim(tp, seed=7)
    sim.reset(State(np.zeros(3), np.eye(3), np.zeros(3)))
    dp = np.array([sim.measure().p - sim.p for _ in range(4000)])
    dR = np.array([ominus(sim.measure(), sim.x)[3:6] for _ in range(4000)])
    assert abs(dp.std() / tp.sigma_p - 1) < 0.05
    assert abs(dR.std() / tp.sigma_R - 1) < 0.05


def test_wind_statistics():
    """Ο άνεμος OU έχει τυπική απόκλιση ≈ wind_sigma."""
    tp = TruthParams()
    sim = TruthSim(tp, seed=3)
    sim.reset(State(np.zeros(3), np.eye(3), np.zeros(3)))
    W = []
    for _ in range(20_000):
        sim._update_wind()
        W.append(sim.wind.copy())
    assert abs(np.std(W) / tp.wind_sigma - 1) < 0.15


# -----------------------------------------------------------------------------
# Επίδειξη: γιατί χρειαζόμαστε SysID
# -----------------------------------------------------------------------------
def demo_nominal_lqr_on_truth(T_sim=8.0, plot_path=None):
    """Ο hover LQR σχεδιασμένος με το ΟΝΟΜΑΣΤΙΚΟ model.py, στην «αλήθεια»,
       σε σύγκριση με τον ίδιο LQR αν ξέραμε τα σωστά m, kT (ū = σωστή ώση αιώρησης)."""
    from hover_lqr import design_hover_lqr
    prm = QuadParams()
    xbar, ubar = hover_point(prm)
    K = design_hover_lqr(prm, xbar, ubar)["K"]
    tp = TruthParams()
    N = int(round(T_sim / tp.dt))
    out = {}
    for name, u_trim in [("ονομαστικό", ubar),
                         ("με σωστά m, kT", np.array([tp.m * tp.g / tp.kT0, 0, 0, 0]))]:
        sim = TruthSim(tp, seed=11)
        xs, ys, us = run_closed_loop(sim, lambda t, y: u_trim - K @ ominus(y, xbar), xbar, N)
        z = np.array([x.p[2] for x in xs])
        pe = np.array([np.linalg.norm(x.p - xbar.p) for x in xs])
        last = slice(N // 2, None)                    # δεύτερο μισό: «σταθερή κατάσταση»
        out[name] = dict(t=np.arange(N + 1) * tp.dt, z=z, dz=np.mean(z[last] - xbar.p[2]),
                         rms=np.sqrt(np.mean(pe[last] ** 2)), xs=xs)
    if plot_path:
        _plot(out, xbar, plot_path)
    return out


def _plot(out, xbar, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    for name, r in out.items():
        ax[0].plot(r["t"], 100 * (r["z"] - xbar.p[2]), label=f"{name}  (μέσο {100*r['dz']:+.1f} cm)")
        xy = np.array([x.p[:2] - xbar.p[:2] for x in r["xs"]])
        ax[1].plot(r["t"], 100 * np.linalg.norm(xy, axis=1), label=name)
    ax[0].axhline(0, c="k", lw=0.8)
    ax[0].set_ylabel("z − στόχος [cm]")
    ax[0].legend()
    ax[1].set_ylabel("οριζόντιο σφάλμα [cm]")
    ax[1].set_xlabel("t [s]")
    ax[1].legend()
    for a in ax:
        a.grid(alpha=0.3)
    fig.suptitle("Hover LQR στον ground-truth προσομοιωτή (άνεμος, θόρυβος, 20 ms καθυστέρηση)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    e = test_ideal_matches_model_equations()
    print(f"OK  χωρίς διαταραχές = ίδιες εξισώσεις με το model.py   (διαφορά {e:.1e})")
    r = test_rkmk4_fourth_order()
    print(f"OK  RKMK4 4ης τάξης: λόγος σφαλμάτων h / (h/2) = {r:.1f}  (θεωρία: 16)")
    test_R_stays_on_SO3();             print("OK  R στο SO(3) μετά από 30 s")
    ws = test_delay_and_rate_lag()
    print(f"OK  καθυστέρηση + lag: ω(20 ms) = {ws[1]:.3f},  ω(60 ms) = {ws[5]:.3f}  (θεωρία 0, 0.632)")
    a = test_thrust_scale_and_mass()
    print(f"OK  κλίμακα ώσης + μάζα: η «ονομαστική αιώρηση» δίνει a_z = {a:+.2f} m/s²")
    rows = test_battery_thrust()
    print(f"OK  μπαταρία: σε 30 s η τάση {rows[0][1]:.2f} -> {rows[-1][1]:.2f} V και η κλίμακα ώσης "
          f"{rows[0][2]:.3f} -> {rows[-1][2]:.3f}  (ίδια με τον τύπο kT(V))")
    n, wmax = test_gusts()
    print(f"OK  ριπές: {n} ριπές σε 60 s, μέγιστη ταχύτητα {wmax:.2f} m/s")
    test_measurement_noise();          print("OK  θόρυβος μετρήσεων με τη σωστή τυπική απόκλιση")
    test_wind_statistics();            print("OK  άνεμος με τη σωστή ένταση")
    print("--- Επίδειξη: hover LQR του ονομαστικού μοντέλου πάνω στην «αλήθεια» ---")
    out = demo_nominal_lqr_on_truth(plot_path="truth_hover.png")
    for name, r in out.items():
        print(f"    {name:16s}: μέσο σφάλμα ύψους {100*r['dz']:+.1f} cm,  RMS θέσης {100*r['rms']:.1f} cm")
    print("    γράφημα -> truth_hover.png")
