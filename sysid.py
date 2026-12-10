"""
sysid.py — Μέρος Α, Βήμα 7 (Τεστ 4 / Sim2Sim, κομμάτι 2): αναγνώριση παραμέτρων.

ΚΑΝΟΝΑΣ: οι συναρτήσεις αναγνώρισης (ενότητα 2) ΔΕΝ βλέπουν το TruthParams.
Παίρνουν μόνο ό,τι θα είχαμε και στο εργαστήριο:
    * τις εντολές u_k που στείλαμε       (T σε N, ω σε rad/s)
    * τις θορυβώδεις μετρήσεις y_k       (p, R, v από Lighthouse + εκτιμητή)
    * τη μάζα από τη ζυγαριά              (m_scale)

Τι βρίσκουμε (εκφώνηση §3.3):
    Δ        καθυστέρηση ασυρμάτου
    τ_ω      χρονική σταθερά του rate controller
    τ_T      χρονική σταθερά της ώσης
    kT0, sag κλίμακα ώσης και πτώση της με τον χρόνο:   kT(t) = kT0 − sag·t
    D        drag (διαγώνιος, στο body frame)

Ιδέα: ΔΕΝ ψάχνουμε όλα μαζί. Χωρίζουμε σε δύο μικρά προβλήματα:
  (Α) ΠΕΡΙΣΤΡΟΦΗ:  εντολές ω  ->  μετρημένη αλλαγή του R        => Δ, τ_ω
  (Β) ΜΕΤΑΦΟΡΑ:    εντολές T  ->  μετρημένη αλλαγή της v        => τ_T, kT0, sag, D
Και στα δύο: για κάθε υποψήφιο τ η υπόλοιπη εκτίμηση είναι ΓΡΑΜΜΙΚΑ ελάχιστα τετράγωνα,
οπότε κάνουμε αναζήτηση πλέγματος μόνο στα «δύσκολα» (μη γραμμικά) Δ, τ.

Μόνο numpy.
"""
from dataclasses import dataclass, field

import numpy as np

from so3 import Exp, Log
from model import QuadParams, State, E3, hover_point, ominus
from truth_sim import TruthParams, TruthSim


# =============================================================================
# 1. ΠΕΙΡΑΜΑ: πτήση διέγερσης (αυτό είναι το «εργαστήριο» — εδώ ΥΠΑΡΧΕΙ η αλήθεια)
# =============================================================================
def excitation_flight(tp: TruthParams, T_flight=40.0, seed=0, freqs=(0.25, 0.18, 0.30),
                      amps=(0.6, 0.5, 0.25), K=None):
    """
    Το drone πετάει με τον hover LQR του ΟΝΟΜΑΣΤΙΚΟΥ μοντέλου (δεν ξέρουμε ακόμα τίποτα!)
    ακολουθώντας αργές ημιτονοειδείς διαδρομές (-> ταχύτητες για το drag), και πάνω στις
    εντολές προσθέτουμε τυχαία «σκαλοπάτια» (-> διέγερση για τα lags και την καθυστέρηση).
    Επιστρέφει log = {t, u (εντολές που στάλθηκαν), y (μετρήσεις)}.
    """
    from hover_lqr import design_hover_lqr
    prm = QuadParams()
    xbar, ubar = hover_point(prm)
    if K is None:
        K = design_hover_lqr(prm, xbar, ubar)["K"]
    rng = np.random.default_rng(seed + 1000)
    sim = TruthSim(tp, seed=seed)
    dt = tp.dt
    N = int(round(T_flight / dt))

    # τυχαία σκαλοπάτια: κάθε 0.05–0.3 s νέα τιμή
    def steps(n, scale, dims):
        out = np.zeros((n, dims))
        k = 0
        while k < n:
            L = rng.integers(5, 30)
            out[k:k + L] = scale * rng.uniform(-1, 1, dims)
            k += L
        return out
    dT = steps(N, 0.04, 1)[:, 0]          # ±0.04 N
    dW = steps(N, 1.5, 3)                 # ±1.5 rad/s

    f, A = np.asarray(freqs), np.asarray(amps)
    ph = np.array([0.0, 1.0, 2.0])

    def ref(t):
        w = 2 * np.pi * f
        p = xbar.p + A * np.sin(w * t + ph)
        v = A * w * np.cos(w * t + ph)
        return State(p, xbar.R, v)

    y = sim.reset(xbar)
    ts, us, ys = [], [], [y]
    for k in range(N):
        t = k * dt
        u = ubar - K @ ominus(y, ref(t))
        u[0] += dT[k]
        u[1:4] += dW[k]
        u = sim._clip(u)
        y = sim.step(u)
        ts.append(t)
        us.append(u)
        ys.append(y)
    return dict(dt=dt, t=np.array(ts), u=np.array(us), y=ys)


def weigh(tp: TruthParams, rng, sigma=0.0002):
    """Η ζυγαριά: η πραγματική μάζα + μικρό σφάλμα (±0.2 g)."""
    return tp.m + sigma * rng.normal()


# =============================================================================
# 2. ΑΝΑΓΝΩΡΙΣΗ  (από εδώ και κάτω: ΜΟΝΟ log και m_scale)
# =============================================================================
@dataclass
class Identified:
    m: float
    kT0: float
    kT_sag: float
    D: np.ndarray = field(default_factory=lambda: np.zeros((3, 3)))
    tau_w: float = 0.0
    tau_T: float = 0.0
    delay: float = 0.0

    def as_truth_params(self, dt=0.01, substeps=10):
        """Το ΑΝΑΓΝΩΡΙΣΜΕΝΟ μοντέλο ως «προσομοιωτής χωρίς θόρυβο/άνεμο» (για rollouts)."""
        return TruthParams(m=self.m, kT0=self.kT0, kT_sag=self.kT_sag, D=self.D.copy(),
                           tau_w=self.tau_w, tau_T=self.tau_T, delay=self.delay,
                           sigma_p=0.0, sigma_R=0.0, sigma_v=0.0, wind_sigma=0.0,
                           dt=dt, substeps=substeps)


# -----------------------------------------------------------------------------
# 2.1 Ακριβής απόκριση lag + καθυστέρησης σε ένα βήμα ελέγχου
#
#   Η εντολή u_j στέλνεται στο t_j και ΦΤΑΝΕΙ στο t_j + Δ.   Γράφουμε Δ = d·dt + δ, 0 ≤ δ < dt.
#   Στο διάστημα [t_k, t_k+1) ενεργή είναι η u_{k−d−1} για χρόνο δ και μετά η u_{k−d}.
#   Lag 1ης τάξης προς σταθερό στόχο c για χρόνο s (ΑΚΡΙΒΗΣ λύση):
#       x(s)   = c + (x0 − c) e^{−s/τ}
#       ∫ x dt = c s + (x0 − c) τ (1 − e^{−s/τ})
#   Υπολογίζουμε ΤΑΥΤΟΧΡΟΝΑ για πολλά υποψήφια τ (πρώτος άξονας του πίνακα).
# -----------------------------------------------------------------------------
def lag_response(cmd, dt, delay, taus):
    """cmd: (N, n) εντολές.  taus: (M,) υποψήφια τ.
    Επιστρέφει: X (M, N+1, n) τιμή στα t_k,   I (M, N, n) ολοκλήρωμα σε κάθε [t_k, t_k+1)."""
    cmd = np.atleast_2d(cmd.T).T
    N, n = cmd.shape
    taus = np.asarray(taus, float)
    M = len(taus)
    d = int(np.floor(delay / dt + 1e-9))
    delta = delay - d * dt
    s1, s2 = delta, dt - delta

    def c_at(j):                                         # εντολή j (πριν την αρχή: η πρώτη)
        return cmd[max(j, 0)]

    e1 = np.exp(-s1 / taus)[:, None]
    e2 = np.exp(-s2 / taus)[:, None]
    t_ = taus[:, None]
    X = np.zeros((M, N + 1, n))
    I = np.zeros((M, N, n))
    x = np.tile(cmd[0], (M, 1))                          # ξεκινάμε «σταθεροποιημένοι»
    X[:, 0] = x
    for k in range(N):
        c1, c2 = c_at(k - d - 1), c_at(k - d)
        xm = c1 + (x - c1) * e1
        i1 = c1 * s1 + (x - c1) * t_ * (1 - e1)
        x = c2 + (xm - c2) * e2
        i2 = c2 * s2 + (xm - c2) * t_ * (1 - e2)
        X[:, k + 1] = x
        I[:, k] = i1 + i2
    return X, I


def _parabola_refine(xs, J):
    """Ελάχιστο παραβολής από τα 3 σημεία γύρω από το καλύτερο σημείο του πλέγματος."""
    i = int(np.argmin(J))
    if i == 0 or i == len(xs) - 1:
        return xs[i]
    x0, x1, x2 = xs[i - 1:i + 2]
    y0, y1, y2 = J[i - 1:i + 2]
    den = (x0 - x1) * (x0 - x2) * (x1 - x2)
    a = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / den
    b = (x2**2 * (y0 - y1) + x1**2 * (y2 - y0) + x0**2 * (y1 - y2)) / den
    return -b / (2 * a) if a > 0 else xs[i]


# -----------------------------------------------------------------------------
# 2.2 (Α) Περιστροφή:  Δ, τ_ω
#
#   Μέτρηση:     z_k = Log(R_kᵀ R_k+1)          (η στροφή σε ένα βήμα, στο body frame)
#   Πρόβλεψη:    ẑ_k(Δ, τ) = ∫ ω dt  στο [t_k, t_k+1)     (ω = lag(καθυστερημένες εντολές))
#   Κόστος:      J(Δ, τ) = Σ_k ‖z_k − ẑ_k‖²       -> πλέγμα σε Δ (1 ms) × τ (1 ms), παραβολή
# -----------------------------------------------------------------------------
def identify_rates(log, delays=np.arange(0.0, 0.0405, 0.001), taus=np.arange(0.005, 0.1001, 0.001)):
    u, y, dt = log["u"], log["y"], log["dt"]
    z = np.array([Log(y[k].R.T @ y[k + 1].R) for k in range(len(u))])      # (N, 3)
    J = np.zeros((len(delays), len(taus)))
    for i, D_ in enumerate(delays):
        _, I = lag_response(u[:, 1:4], dt, D_, taus)
        J[i] = np.sum((I - z[None]) ** 2, axis=(1, 2))
    i, j = np.unravel_index(np.argmin(J), J.shape)
    delay = delays[i]
    tau = _parabola_refine(taus, J[i])
    return dict(delay=delay, tau_w=tau, J=J, delays=delays, taus=taus)


# -----------------------------------------------------------------------------
# 2.3 (Β) Μεταφορά:  τ_T, kT0, sag, D
#
#   m v̇ = m g + kT(t) T_f(t) R e3 − R D Rᵀ v,      T_f = lag(καθυστερημένη T_cmd; τ_T)
#   Ολοκληρώνουμε σε παράθυρα n βημάτων (0.1 s) για να «σβήσει» ο θόρυβος της v:
#     v_{k+n} − v_k − n dt g  =  (kT0/m) Σ T_f R e3 dt  −  (sag/m) Σ t T_f R e3 dt
#                               − Σ_i (D_ii/m) Σ r_i (r_iᵀ v) dt
#   ΓΡΑΜΜΙΚΟ στα θ = [kT0/m, sag/m, D11/m, D22/m, D33/m] για δοσμένο τ_T  -> ελάχιστα τετράγωνα.
#   (r_i = i-οστή στήλη του R = ο i-οστός άξονας του drone.)
# -----------------------------------------------------------------------------
def identify_translation(log, m_scale, delay, taus=np.arange(0.005, 0.0801, 0.001), n=10):
    u, y, dt = log["u"], log["y"], log["dt"]
    N = len(u)
    g_w = np.array([0.0, 0.0, -9.81])
    Rs = np.array([yy.R for yy in y])                              # (N+1, 3, 3)
    vs = np.array([yy.v for yy in y])                              # (N+1, 3)
    b = 0.5 * (Rs[:-1, :, 2] + Rs[1:, :, 2])                       # R e3 στο μέσο του βήματος
    tmid = (np.arange(N) + 0.5) * dt
    # drag: r_i (r_iᵀ v), μέσος όρος άκρων
    Dreg = np.zeros((N, 3, 3))                                     # [βήμα, άξονας κόσμου, i]
    for i in range(3):
        r = Rs[:, :, i]
        q = r * np.sum(r * vs, axis=1, keepdims=True)
        Dreg[:, :, i] = -0.5 * (q[:-1] + q[1:]) * dt
    # αριστερό μέλος σε παράθυρα
    starts = np.arange(0, N - n + 1)
    Y = (vs[starts + n] - vs[starts]) - n * dt * g_w                 # (W, 3)
    cs = lambda A: np.concatenate([np.zeros((1,) + A.shape[1:]), np.cumsum(A, axis=0)])
    win = lambda A: (lambda C: C[starts + n] - C[starts])(cs(A))      # άθροισμα σε κάθε παράθυρο
    PhiD = win(Dreg)                                                 # (W, 3, 3)

    _, I = lag_response(u[:, 0:1], dt, delay, taus)                  # (M, N, 1): ∫T_f dt
    best = None
    Js = np.zeros(len(taus))
    for j in range(len(taus)):
        F = I[j, :, 0]                                               # ∫ T_f dt σε κάθε βήμα
        P1 = win(F[:, None] * b)                                     # (W, 3)
        P2 = win(-(tmid * F)[:, None] * b)
        A = np.concatenate([P1[..., None], P2[..., None], PhiD], axis=2)   # (W, 3, 5)
        A2, Y2 = A.reshape(-1, 5), Y.reshape(-1)
        th, *_ = np.linalg.lstsq(A2, Y2, rcond=None)
        Js[j] = np.sum((A2 @ th - Y2) ** 2)
    tau_T = _parabola_refine(taus, Js)
    # τελική λύση στο εκλεπτυσμένο τ_T
    _, I = lag_response(u[:, 0:1], dt, delay, [tau_T])
    F = I[0, :, 0]
    A = np.concatenate([win(F[:, None] * b)[..., None], win(-(tmid * F)[:, None] * b)[..., None],
                        PhiD], axis=2)
    th, *_ = np.linalg.lstsq(A.reshape(-1, 5), Y.reshape(-1), rcond=None)
    return dict(tau_T=tau_T, kT0=th[0] * m_scale, kT_sag=th[1] * m_scale,
                D=np.diag(th[2:5] * m_scale), Js=Js, taus=taus)


def identify(log, m_scale):
    """Όλη η αναγνώριση: πρώτα (Α) περιστροφή -> Δ, μετά (Β) μεταφορά με το ίδιο Δ."""
    rot = identify_rates(log)
    tr = identify_translation(log, m_scale, rot["delay"])
    return Identified(m=m_scale, kT0=tr["kT0"], kT_sag=tr["kT_sag"], D=tr["D"],
                      tau_w=rot["tau_w"], tau_T=tr["tau_T"], delay=rot["delay"])


# =============================================================================
# 3. ΕΠΙΚΥΡΩΣΗ σε ΑΛΛΗ πτήση (held-out): open-loop rollouts
#
#   Από μετρημένη κατάσταση y_k, «παίζουμε» τις ΙΔΙΕΣ εντολές για H βήματα στο μοντέλο
#   και συγκρίνουμε τη θέση στο τέλος με τη μέτρηση.  Δύο μοντέλα:
#     * αναγνωρισμένο  (με lag, καθυστέρηση, kT, D)
#     * ονομαστικό     (model.py όπως ήταν: m = 32 g, kT = 1, χωρίς lag/drag)
# =============================================================================
def rollout(log, ident: Identified, k0, H=50):
    """Ένα rollout από τη μέτρηση y[k0] για H βήματα με τις καταγεγραμμένες εντολές.
    Επιστρέφει θέσεις (H+1, 3):  μετρημένες, αναγνωρισμένο μοντέλο, ονομαστικό μοντέλο."""
    from model import step_euler
    u, y, dt = log["u"], log["y"], log["dt"]
    tp_id = ident.as_truth_params(dt=dt)
    # κατάσταση ενεργοποιητών του αναγνωρισμένου μοντέλου τη στιγμή k0 (από τις εντολές)
    Xw, _ = lag_response(u[:k0 + 1, 1:4], dt, ident.delay, [ident.tau_w])
    XT, _ = lag_response(u[:k0 + 1, 0:1], dt, ident.delay, [ident.tau_T])
    sim = TruthSim(tp_id)
    sim.reset(y[k0])
    sim.t = k0 * dt
    sim.w = Xw[0, k0].copy()
    sim.T = tp_id.kT(sim.t) * XT[0, k0, 0]
    sim.history = [(j * dt, u[j]) for j in range(max(0, k0 - 6), k0)]   # εντολές «στον αέρα»
    prm = QuadParams()
    x = y[k0]
    P_meas, P_id, P_nom = [y[k0].p], [sim.p.copy()], [x.p]
    for k in range(k0, k0 + H):
        sim.step(u[k])
        x = step_euler(x, u[k], prm)
        P_meas.append(y[k + 1].p)
        P_id.append(sim.p.copy())
        P_nom.append(x.p)
    return np.array(P_meas), np.array(P_id), np.array(P_nom)


def rollout_errors(log, ident: Identified, H=50, every=100):
    """RMS σφάλμα θέσης στο τέλος κάθε rollout (H βήματα), αναγνωρισμένο vs ονομαστικό."""
    N = len(log["u"])
    e_id, e_nom = [], []
    for k0 in range(every, N - H, every):
        Pm, Pi, Pn = rollout(log, ident, k0, H)
        e_id.append(np.linalg.norm(Pi[-1] - Pm[-1]))
        e_nom.append(np.linalg.norm(Pn[-1] - Pm[-1]))
    return np.sqrt(np.mean(np.square(e_id))), np.sqrt(np.mean(np.square(e_nom)))


def kT_curve_error(ident: Identified, tp: TruthParams, T_flight):
    """Μέγιστο σχετικό σφάλμα της kT(t) σε όλη τη διάρκεια της πτήσης (μόνο για βαθμολόγηση)."""
    t = np.linspace(0, T_flight, 50)
    est, tru = ident.kT0 - ident.kT_sag * t, tp.kT0 - tp.kT_sag * t
    return np.max(np.abs(est - tru) / tru)


def report(ident: Identified, tp: TruthParams = None):
    """Πίνακας: εκτίμηση vs αλήθεια (η αλήθεια μόνο για βαθμολόγηση!)."""
    rows = [("Δ  [ms]", 1e3 * ident.delay, None if tp is None else 1e3 * tp.delay),
            ("τ_ω [ms]", 1e3 * ident.tau_w, None if tp is None else 1e3 * tp.tau_w),
            ("τ_T [ms]", 1e3 * ident.tau_T, None if tp is None else 1e3 * tp.tau_T),
            ("kT0", ident.kT0, None if tp is None else tp.kT0),
            ("sag [1/s]×1e4", 1e4 * ident.kT_sag, None if tp is None else 1e4 * tp.kT_sag),
            ("D_xx [kg/s]×1e3", 1e3 * ident.D[0, 0], None if tp is None else 1e3 * tp.D[0, 0]),
            ("D_yy [kg/s]×1e3", 1e3 * ident.D[1, 1], None if tp is None else 1e3 * tp.D[1, 1]),
            ("D_zz [kg/s]×1e3", 1e3 * ident.D[2, 2], None if tp is None else 1e3 * tp.D[2, 2]),
            ("m (ζυγαριά) [g]", 1e3 * ident.m, None if tp is None else 1e3 * tp.m)]
    lines = []
    for name, est, tru in rows:
        if tru is None:
            lines.append(f"    {name:18s} {est:9.3f}")
        else:
            err = 100 * (est - tru) / tru if tru != 0 else float("nan")
            lines.append(f"    {name:18s} εκτίμηση {est:9.3f}   αλήθεια {tru:9.3f}   ({err:+6.1f} %)")
    return "\n".join(lines)
