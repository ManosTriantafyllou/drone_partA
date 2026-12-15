"""
pin_sim.py — Ανεξάρτητος «αληθινός» προσομοιωτής με το Pinocchio (Model 1, N = 12).

Το drone είναι ΠΛΗΡΕΣ στερεό σώμα 6-DoF (free-flyer) με:
  • μάζα m και αδράνεια I_b  ->  Newton–Euler από το pinocchio.aba (βαρύτητα, Coriolis, γυροσκοπικός όρος)
  • 4 κινητήρες σε διάταξη X με πίνακα κατανομής (εξ. 4 της εκφώνησης) και lag 1ης τάξης ανά κινητήρα
  • onboard ελεγκτή ρυθμού στα 500 Hz (όπως το firmware):  τ = I·Kω(ω_cmd − ω) + ω × Iω
  • καθυστέρηση ασυρμάτου, μπαταρία/kT(V), drag, άνεμο OU + ριπές, θόρυβο Lighthouse (από το TruthParams)

Ο ΔΙΚΟΣ ΜΑΣ ελεγκτής (Model 2, N = 9) δεν ξέρει τίποτα από αυτά: βλέπει μόνο θορυβώδεις μετρήσεις
και στέλνει (T, ω_cmd) στα 100 Hz — ακριβώς όπως στο πραγματικό Crazyflie.

Η διεπαφή είναι ίδια με το TruthSim (reset / step / measure / measure_vbat / x / _clip),
άρα ο ίδιος κώδικας SysID και ελέγχου τρέχει πάνω του χωρίς αλλαγές.
"""
from dataclasses import dataclass, field, replace

import numpy as np
try:
    import pinocchio as pin
except ImportError:          # macOS: το cmeel.pth μπορεί να μη διαβαστεί -> προσθέτουμε τη διαδρομή εμείς
    import cmeel_pth  # noqa: F401
    import pinocchio as pin

from model import State, E3
from truth_sim import TruthParams


@dataclass
class RigidParams:
    I: np.ndarray = field(default_factory=lambda: np.diag([16.6e-6, 16.6e-6, 29.3e-6]))  # [kg m²]
    arm: float = 0.046          # [m]  απόσταση κινητήρα–κέντρου  (d = a/√2)
    kappa: float = 0.006        # [m]  λόγος ροπής yaw / ώσης έλικα
    f_max: float = 0.16         # [N]  μέγιστη ώση ενός κινητήρα
    tau_m: float = 0.025        # [s]  lag κινητήρα (ώση)
    K_rate: float = 30.0        # [1/s] κέρδος του onboard ελεγκτή ρυθμού
    h: float = 0.001            # [s]  βήμα ολοκλήρωσης φυσικής
    rate_div: int = 2           # ελεγκτής ρυθμού κάθε 2 βήματα = 500 Hz


def allocation(rp: RigidParams):
    d, k = rp.arm / np.sqrt(2), rp.kappa
    return np.array([[1, 1, 1, 1],
                     [-d, -d, d, d],
                     [-d, d, d, -d],
                     [k, -k, k, -k]], float)


def build_model(m, I):
    model = pin.Model()
    jid = model.addJoint(0, pin.JointModelFreeFlyer(), pin.SE3.Identity(), "base")
    model.appendBodyToJoint(jid, pin.Inertia(m, np.zeros(3), I), pin.SE3.Identity())
    model.gravity = pin.Motion(np.array([0, 0, -9.81, 0, 0, 0], float))
    return model


class PinocchioDrone:
    def __init__(self, tp: TruthParams, rp: RigidParams = RigidParams(), seed=0):
        self.tp, self.rp = tp, rp
        self.model = build_model(tp.m, rp.I)
        self.data = self.model.createData()
        self.M = allocation(rp)
        self.Minv = np.linalg.inv(self.M)
        self.rng = np.random.default_rng(seed)
        self.rng_bat = np.random.default_rng(seed + 7_000_001)
        self.rng_gust = np.random.default_rng(seed + 9_000_001)
        self.vbat_override = None

    # ---------------- κατάσταση ----------------
    @property
    def R(self):
        return pin.Quaternion(self.q[6], self.q[3], self.q[4], self.q[5]).toRotationMatrix()

    @property
    def p(self):
        return self.q[0:3].copy()

    @property
    def v(self):                      # ταχύτητα στον ΚΟΣΜΟ (το pinocchio κρατά την τοπική)
        return self.R @ self.vel[0:3]

    @property
    def w(self):
        return self.vel[3:6].copy()

    @property
    def x(self) -> State:
        return State(self.p, self.R, self.v)

    @property
    def T(self):
        return float(self.f.sum())

    def quat_wxyz(self):
        return np.array([self.q[6], self.q[3], self.q[4], self.q[5]])

    # ---------------- μπαταρία (ίδιο μοντέλο με το TruthSim) ----------------
    def vbat_true(self, t=None, T=None):
        t = self.t if t is None else t
        return self.tp.vbat(t, self.T if T is None else T)

    def measure_vbat(self):
        return self.vbat_true() + self.tp.sigma_vbat * self.rng_bat.normal()

    def _clip(self, u):
        tp = self.tp
        lo = np.array([tp.T_min, -tp.w_max, -tp.w_max, -tp.w_max])
        hi = np.array([tp.T_max, tp.w_max, tp.w_max, tp.w_max])
        return np.clip(np.asarray(u, float), lo, hi)

    def reset(self, x0: State, u_init=None):
        tp = self.tp
        self.t = 0.0
        quat = pin.Quaternion(x0.R)
        self.q = np.concatenate([x0.p, [quat.x, quat.y, quat.z, quat.w]])
        self.vel = np.concatenate([x0.R.T @ x0.v, np.zeros(3)])
        self.f = np.full(4, tp.m * tp.g / 4)
        kT = tp.kT(0.0, self.vbat_true(0.0, tp.m * tp.g))
        if u_init is None:
            u_init = np.array([tp.m * tp.g / kT, 0, 0, 0])
        self.history = [(-1e9, self._clip(u_init))]
        self.wind_ou = np.zeros(3)
        self.wind = np.zeros(3)
        self.gusts = []
        self.f_cmd = self.f.copy()
        self.n = 0
        return self.measure()

    def _cmd_at(self, t):
        t_arr = t - self.tp.delay + 1e-9
        for ts, u in reversed(self.history):
            if ts <= t_arr:
                return u
        return self.history[0][1]

    _update_wind = None   # ορίζεται παρακάτω (ίδιο με TruthSim)

    def _rate_controller(self, u_c):
        """Firmware 500 Hz:  ώση = kT(V)·T_cmd,  ροπή = I Kω (ω_cmd − ω) + ω × I ω,  mixer -> f_i."""
        rp, tp = self.rp, self.tp
        T_des = tp.kT(self.t, self.vbat_true()) * u_c[0]
        w = self.w
        I = rp.I
        tau = I @ (rp.K_rate * (u_c[1:4] - w)) + np.cross(w, I @ w)
        self.f_cmd = np.clip(self.Minv @ np.concatenate([[T_des], tau]), 0.0, rp.f_max)

    def _physics(self, h):
        tp, rp = self.tp, self.rp
        self.f += (self.f_cmd - self.f) * (1 - np.exp(-h / rp.tau_m))       # lag κινητήρων (ακριβές)
        wrench = self.M @ self.f                                             # [T, τx, τy, τz]
        R = self.R
        v_rel_b = self.vel[0:3] - R.T @ self.wind
        F_b = np.array([0, 0, wrench[0]]) - tp.D @ v_rel_b
        fext = pin.StdVec_Force()
        fext.append(pin.Force.Zero())
        fext.append(pin.Force(F_b, wrench[1:4]))
        a = pin.aba(self.model, self.data, self.q, self.vel, np.zeros(6), fext)
        self.vel = self.vel + h * a                                          # ημι-άρρητος Euler
        self.q = pin.integrate(self.model, self.q, self.vel * h)             # πάνω στο SE(3)

    def step(self, u_cmd):
        tp, rp = self.tp, self.rp
        self.history.append((self.t, self._clip(u_cmd)))
        self.history = self.history[-50:]
        self._update_wind()
        n_sub = int(round(tp.dt / rp.h))
        t0 = self.t
        for i in range(n_sub):
            self.t = t0 + i * rp.h
            if self.n % rp.rate_div == 0:
                self._rate_controller(self._cmd_at(self.t))
            self._physics(rp.h)
            self.n += 1
        self.t = t0 + tp.dt
        return self.measure()

    def measure(self) -> State:
        from so3 import Exp
        tp, rng = self.tp, self.rng
        return State(self.p + tp.sigma_p * rng.normal(size=3),
                     self.R @ Exp(tp.sigma_R * rng.normal(size=3)),
                     self.v + tp.sigma_v * rng.normal(size=3))


from truth_sim import TruthSim as _TS   # noqa: E402
PinocchioDrone._update_wind = _TS._update_wind
