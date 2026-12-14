"""
closed_loop.py — Μέρος Α, Βήματα 8–9 (Τεστ 4 / Sim2Sim, κομμάτι 3α):
ο hover LQR χτισμένος με το ΑΝΑΓΝΩΡΙΣΜΕΝΟ μοντέλο, πάνω στον «αληθινό» προσομοιωτή.

Τρία πράγματα αλλάζουν σε σχέση με τον ονομαστικό ελεγκτή:

  1. Σχεδιασμός LQR με τα αναγνωρισμένα m, D           (A, B από το model.py, όπως πριν)
  2. Σωστή ώση:   ο LQR δίνει την ώση που ΘΕΛΟΥΜΕ σε Newton, T_des.
                  Στέλνουμε  T_cmd = T_des / kT(V),   ώστε  kT · T_cmd = T_des.
                  V = μετρημένη τάση μπαταρίας (pm.vbat), φιλτραρισμένη — set_vbat(V) κάθε βήμα.
                  Στην αιώρηση: T_cmd = m g / kT      (αυτό διορθώνει την «πτώση» του βήματος 6)
  3. Αντιστάθμιση καθυστέρησης (εκφώνηση §3.3: «one-step forward prediction»):
                  η εντολή που υπολογίζουμε ΤΩΡΑ φτάνει στο drone σε Δ ≈ 20 ms.
                  Άρα δεν χρησιμοποιούμε τη μέτρηση y(t), αλλά την ΠΡΟΒΛΕΨΗ x̂(t + Δ):
                  ξεκινάμε από y(t) και «παίζουμε» στο αναγνωρισμένο μοντέλο τις εντολές
                  που έχουμε ήδη στείλει και είναι ακόμα «στον αέρα».
"""
from collections import deque

import numpy as np

from so3 import Exp
from model import QuadParams, State, hover_point, ominus
from hover_lqr import design_hover_lqr
from truth_sim import TruthParams, TruthSim, run_closed_loop
from sysid import Identified


# =============================================================================
# 1. Online παρακολούθηση ενός ενεργοποιητή (lag + καθυστέρηση) από τις εντολές μας
#    Ίδιος ακριβής τύπος με το sysid.lag_response, αλλά ένα βήμα τη φορά.
# =============================================================================
class LagTracker:
    def __init__(self, tau, delay, dt, x0, cmd0):
        self.tau, self.dt = tau, dt
        self.d = int(np.floor(delay / dt + 1e-9))
        self.s1 = delay - self.d * dt
        self.s2 = dt - self.s1
        self.x = np.array(x0, float)                    # εκτίμηση της τιμής ΤΩΡΑ (στο t_k)
        self.cmds = deque([np.array(cmd0, float)] * (self.d + 2), maxlen=self.d + 2)

    def _seg(self, x, c, s):
        if s <= 0:
            return x
        if self.tau <= 0:
            return c.copy()
        return c + (x - c) * np.exp(-s / self.tau)

    def advance(self, cmd_k):
        """Στάλθηκε η εντολή u_k: προχωράμε την εκτίμηση από t_k σε t_k+1."""
        self.cmds.append(np.array(cmd_k, float))
        c1, c2 = self.cmds[-(self.d + 2)], self.cmds[-(self.d + 1)]     # u_{k−d−1}, u_{k−d}
        self.x = self._seg(self._seg(self.x, c1, self.s1), c2, self.s2)


# =============================================================================
# 2. Ο ελεγκτής με το αναγνωρισμένο μοντέλο
# =============================================================================
class IdentifiedHoverLQR:
    """
    u = controller(t, y):
        x̂  = πρόβλεψη της κατάστασης τη στιγμή που θα φτάσει η εντολή   (αν compensate)
        u_N = [m g, 0, 0, 0] − K (x̂ ⊖ x_ref(t))       -> ώση σε N + ω
        T_cmd = u_N[0] / kT(t, V)                       -> «μετάφραση» για το drone (V = τάση μπαταρίας)
    """

    def __init__(self, ident: Identified, ref, compensate=True, dt=0.01, max_pos_err=None):
        """max_pos_err [m]: αν δοθεί, το σφάλμα θέσης που «βλέπει» ο LQR κόβεται σε αυτό το μέτρο
        (π.χ. 0.3 m) — ο στόχος δεν «τραβάει» ποτέ το drone πολύ απότομα, ακόμα και αν είναι μακριά.
        Συνιστάται για το πραγματικό drone."""
        self.id, self.ref, self.comp, self.dt = ident, ref, compensate, dt
        self.max_pos_err = max_pos_err
        prm = QuadParams(m=ident.m, D=ident.D.copy(), dt=dt)
        self.prm = prm
        xbar, _ = hover_point(prm)
        self.u_hover = np.array([ident.m * prm.g, 0.0, 0.0, 0.0])          # σε Newton
        self.K = design_hover_lqr(prm, xbar, self.u_hover)["K"]
        T0 = self.u_hover[0] / ident.kT0
        self.trk_w = LagTracker(ident.tau_w, ident.delay, dt, np.zeros(3), np.zeros(3))
        self.trk_T = LagTracker(ident.tau_T, ident.delay, dt, [T0], [T0])
        self.sent = deque(maxlen=8)                                          # (χρόνος, εντολή)
        self.n_pred = int(np.floor(ident.delay / dt + 1e-9))
        self.pred = TruthSim(ident.as_truth_params(dt=dt, substeps=2))
        self.vbat_f = None                                                   # φιλτραρισμένη τάση [V]
        self.vbat_tau = 0.5                                                  # [s] (όπως το SysID: «αργή» τάση)
        self.pred.vbat_override = lambda t: self.vbat_f if self.vbat_f is not None else ident.V_ref

    def set_vbat(self, v):
        """Η μετρημένη τάση μπαταρίας (pm.vbat) — ο βρόχος πτήσης την καλεί σε κάθε βήμα."""
        if v is None or not np.isfinite(v) or v <= 0:
            return
        if self.vbat_f is None:
            self.vbat_f = float(v)
        else:
            a = self.dt / (self.vbat_tau + self.dt)
            self.vbat_f += a * (float(v) - self.vbat_f)

    def kT(self, t):
        return self.id.kT(t, self.vbat_f)

    def predict(self, t, y):
        """x̂(t + Δ): από τη μέτρηση y(t), με τις εντολές που είναι ήδη «στον αέρα»."""
        if self.n_pred == 0 or not self.sent:
            return y
        sim = self.pred
        sim.reset(y)
        sim.t = t
        sim.w = self.trk_w.x.copy()
        sim.T = self.kT(t) * self.trk_T.x[0]
        sim.history = list(self.sent)
        for _ in range(self.n_pred):
            sim.step(self.sent[-1][1])        # (αυτή η «εικονική» εντολή φτάνει μετά το t + Δ)
        return sim.x

    def __call__(self, t, y):
        u = self.compute(t, y)
        self.notify(t, u)
        return u

    def compute(self, t, y):
        """Υπολογίζει την εντολή ΧΩΡΙΣ να την καταγράψει ως σταλμένη."""
        x = self.predict(t, y) if self.comp else y
        e = ominus(x, self.ref(t + (self.n_pred * self.dt if self.comp else 0)))
        if self.max_pos_err is not None:
            n = np.linalg.norm(e[0:3])
            if n > self.max_pos_err:
                e[0:3] *= self.max_pos_err / n
        uN = self.u_hover - self.K @ e
        u = np.array([uN[0] / self.kT(t), *uN[1:4]])
        return np.clip(u, self.prm.u_min, self.prm.u_max)

    def notify(self, t, u):
        """Καταγράφει την εντολή που ΣΤΑΛΘΗΚΕ (για την πρόβλεψη).  Ο βρόχος πτήσης την καλεί
        και όταν η ασφάλεια στέλνει δική της εντολή (π.χ. «τυφλή» κάθοδος)."""
        u = np.asarray(u, float)
        self.sent.append((t, u))
        self.trk_w.advance(u[1:4])
        self.trk_T.advance(u[0:1])

    def hover_cmd(self, t):
        """Η εντολή ώσης που κρατάει το drone στον αέρα:  m g / kT(t)."""
        return self.u_hover[0] / self.kT(t)


class NominalHoverLQR:
    """Ο ελεγκτής του βήματος 5/6: ονομαστικό μοντέλο, χωρίς kT, χωρίς αντιστάθμιση."""

    def __init__(self, ref):
        prm = QuadParams()
        self.prm, self.ref = prm, ref
        xbar, self.ubar = hover_point(prm)
        self.K = design_hover_lqr(prm, xbar, self.ubar)["K"]

    def __call__(self, t, y):
        return self.compute(t, y)

    def compute(self, t, y):
        u = self.ubar - self.K @ ominus(y, self.ref(t))
        return np.clip(u, self.prm.u_min, self.prm.u_max)

    def notify(self, t, u):
        pass

    def hover_cmd(self, t):
        return self.ubar[0]


# =============================================================================
# 3. Σενάρια στον «αληθινό» προσομοιωτή
# =============================================================================
XBAR, _ = hover_point(QuadParams())


def hold_ref(t):
    return XBAR


def step_ref(t, t_step=1.0, dp=(0.5, -0.3, 0.3)):
    """Στο t = 1 s ο στόχος «πηδάει» κατά dp (βήμα θέσης)."""
    if t < t_step:
        return XBAR
    return State(XBAR.p + np.asarray(dp), XBAR.R, np.zeros(3))


def run_scenario(tp: TruthParams, controller, ref, T_sim=6.0, seed=21, kick=None, x0=None):
    """kick = (χρόνος, Δv): «χτύπημα» — απότομη αλλαγή ταχύτητας (εξωτερική διαταραχή)."""
    sim = TruthSim(tp, seed=seed)
    N = int(round(T_sim / tp.dt))
    y = sim.reset(x0 if x0 is not None else XBAR)
    xs, us = [sim.x], []
    for k in range(N):
        t = k * tp.dt
        if kick is not None and abs(t - kick[0]) < 1e-9:
            sim.v = sim.v + np.asarray(kick[1])
        if hasattr(controller, "set_vbat"):
            controller.set_vbat(sim.measure_vbat())
        u = controller(t, y)
        y = sim.step(u)
        xs.append(sim.x)
        us.append(u)
    t = np.arange(N + 1) * tp.dt
    P = np.array([x.p for x in xs])
    Pref = np.array([ref(tt).p for tt in t])
    tilt = np.rad2deg(np.arccos(np.clip([x.R[2, 2] for x in xs], -1, 1)))
    return dict(t=t, P=P, Pref=Pref, err=P - Pref, tilt=tilt, us=np.array(us), xs=xs)


def metrics_hold(r):
    half = len(r["t"]) // 2
    e = r["err"][half:]
    return dict(dz=np.mean(e[:, 2]), rms=np.sqrt(np.mean(np.sum(e**2, axis=1))))


def metrics_step(r, t_step=1.0, tol=0.05):
    """Χρόνος αποκατάστασης (μέσα σε 5 cm και μένει), υπερακόντιση, μέγιστη κλίση."""
    t, e = r["t"], np.linalg.norm(r["err"], axis=1)
    after = t >= t_step
    outside = np.where(after & (e > tol))[0]
    settle = (t[outside[-1]] - t_step + r["t"][1]) if len(outside) else 0.0
    dp = r["Pref"][-1] - r["Pref"][0]
    if np.dot(dp, dp) > 0:
        proj = (r["P"][after] - r["Pref"][0]) @ dp / np.dot(dp, dp)
        overshoot = 100 * max(0.0, proj.max() - 1.0)
    else:
        overshoot = 0.0
    return dict(settle=settle, overshoot=overshoot, max_tilt=r["tilt"].max(),
                final=np.linalg.norm(r["err"][-50:].mean(axis=0)))


def metrics_kick(r, t_kick=1.0, tol=0.05):
    """Μετά από «χτύπημα»: πόσο μακριά πήγε και σε πόσο χρόνο γύρισε (μέσα σε 5 cm)."""
    t, e = r["t"], np.linalg.norm(r["err"], axis=1)
    after = t >= t_kick
    outside = np.where(after & (e > tol))[0]
    recover = (t[outside[-1]] - t_kick + t[1]) if len(outside) else 0.0
    return dict(max_dev=e[after].max(), recover=recover, max_tilt=r["tilt"].max())
