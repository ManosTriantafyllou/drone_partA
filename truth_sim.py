"""
truth_sim.py — Μέρος Α, Βήμα 6 (Τεστ 4 / Sim2Sim, κομμάτι 1):
ο «αληθινός» (ground-truth) προσομοιωτής του Crazyflie.

Εκφώνηση §3.3: «perturbed high-fidelity 6-DoF ground-truth simulator»:
    * fine-step Lie-group RK4
    * μάζα μετατοπισμένη έως ±15%
    * σφάλμα κλίμακας ώσης / πτώση τάσης μπαταρίας (battery sag)
    * αεροδυναμικό drag
    * καθυστέρηση 1ης τάξης στους ενεργοποιητές (ω και T)
    * θόρυβος μετρήσεων Lighthouse
    * καθυστέρηση ασυρμάτου 15–30 ms
    * ριπές ανέμου (§5)

Ο ελεγκτής ΔΕΝ βλέπει τίποτα από αυτά: στέλνει u_cmd = [T, ωx, ωy, ωz] και παίρνει πίσω
θορυβώδεις μετρήσεις — ακριβώς όπως με το πραγματικό drone.

Συνεχής δυναμική (η «αλήθεια»):
    ṗ = v
    v̇ = g_w + (T/m) R e3 − (1/m) R D Rᵀ (v − w_wind)           (drag ως προς τον ΑΕΡΑ)
    Ṙ = R ω^                                                    (ω = η ΠΡΑΓΜΑΤΙΚΗ ω, όχι η εντολή)
    τ_ω ω̇ = ω_cmd(t − Δ) − ω                                    (lag + καθυστέρηση Δ)
    τ_T Ṫ  = k_T(t, V) T_cmd(t − Δ) − T                         (lag + κλίμακα ώσης)
    k_T(t, V) = k_T0 (V / V_ref)^n  +  k_V (V − V_ref)  −  sag · t
                                   (η ώση πέφτει όταν πέφτει η ΤΑΣΗ της μπαταρίας, n ≈ 2)
    V(t) = V_oc0 − r_V · t − R_load · T                         (μπαταρία: αδειάζει με τον χρόνο
                                                                 και «βουλιάζει» με το φορτίο)
Άνεμος = ομαλός (Ornstein–Uhlenbeck) + ΑΠΟΤΟΜΕΣ ριπές 1−cos σε τυχαίες στιγμές (gust_rate > 0).

Ολοκλήρωση: RKMK4 (Runge–Kutta–Munthe-Kaas) με λεπτό βήμα h = dt / substeps.
    Γράφουμε R(t) = R0 Exp(θ(t)),  θ(0) = 0.  Τότε  θ̇ = Jr(θ)⁻¹ ω   (Διάλ. 6–7)
    και τρέχουμε ΚΛΑΣΙΚΟ RK4 στα (p, v, θ, ω, T) — όλα διανύσματα!
    Στο τέλος:  R(h) = R0 Exp(θ(h))  ->  ο R μένει ΑΚΡΙΒΩΣ στο SO(3), ακρίβεια 4ης τάξης.
"""
from dataclasses import dataclass, field, replace

import numpy as np

from so3 import Exp, Jr_inv
from model import QuadParams, State, E3


# =============================================================================
# 1. Οι «κρυφές» παράμετροι της αλήθειας
# =============================================================================
@dataclass
class TruthParams:
    # --- φυσική (ΚΡΥΦΗ — αυτά θα ψάξει το SysID) -----------------------------
    m: float = 0.0355              # [kg]   +11% από το ονομαστικό 0.032
    kT0: float = 0.93              # [-]    T_πραγματική = kT · T_εντολή  στην τάση V_ref
    kT_sag: float = 0.0            # [1/s]  (παλιό μοντέλο) πτώση του kT ανά δευτερόλεπτο
    kT_exp: float = 2.0            # [-]    kT ∝ (V/V_ref)^n   (ώση ~ τάση² για DC μοτέρ)
    kT_V: float = 0.0              # [1/V]  επιπλέον ΓΡΑΜΜΙΚΟΣ όρος (έτσι γράφεται το αναγνωρισμένο)
    V_ref: float = 3.8             # [V]    τάση αναφοράς για το kT0
    # --- μπαταρία LiPo 1S -----------------------------------------------------
    vbat_oc0: float = 4.11         # [V]    τάση «χωρίς φορτίο» στην αρχή της πτήσης
    vbat_rate: float = 0.0015      # [V/s]  πόσο αδειάζει (≈ 0.6 V σε 7 λεπτά πτήσης)
    vbat_load: float = 0.9         # [V/N]  «βύθισμα» της τάσης ανά N ώσης (εσωτερική αντίσταση)
    sigma_vbat: float = 0.01       # [V]    θόρυβος μέτρησης pm.vbat
    D: np.ndarray = field(default_factory=lambda: np.diag([0.010, 0.011, 0.018]))  # [kg/s]
    tau_w: float = 0.040           # [s]    χρονική σταθερά του rate controller
    tau_T: float = 0.025           # [s]    χρονική σταθερά της ώσης
    delay: float = 0.020           # [s]    καθυστέρηση ασυρμάτου (15–30 ms)
    # --- θόρυβος μετρήσεων (Lighthouse + εκτιμητής του Crazyflie) -------------
    sigma_p: float = 0.002         # [m]
    sigma_R: float = np.deg2rad(0.5)   # [rad]
    sigma_v: float = 0.02          # [m/s]
    # --- άνεμος: διαδικασία Ornstein–Uhlenbeck --------------------------------
    wind_sigma: float = 0.3        # [m/s]  τυπική ένταση ριπών
    wind_tau: float = 1.0          # [s]    πόσο «κρατάει» μια ριπή
    # --- απότομες ριπές (1 − cos) σε τυχαίες στιγμές ---------------------------
    gust_rate: float = 0.0         # [1/s]  μέσος αριθμός ριπών ανά δευτερόλεπτο (0 = καμία)
    gust_amp: float = 1.0          # [m/s]  μέγιστη ταχύτητα ριπής (οριζόντια κυρίως)
    gust_dur: float = 0.6          # [s]    διάρκεια μιας ριπής
    # --- γνωστά (ίδια με το model.py) -----------------------------------------
    g: float = 9.81
    T_min: float = 0.0
    T_max: float = 0.55
    w_max: float = 6.0
    dt: float = 0.01               # [s]    περίοδος ελέγχου (100 Hz)
    substeps: int = 10             # λεπτό βήμα h = 1 ms

    @classmethod
    def ideal(cls, prm: QuadParams, substeps=10):
        """Χωρίς ΚΑΜΙΑ διαταραχή: ίδιο με το model.py (για έλεγχο συνέπειας)."""
        return cls(m=prm.m, kT0=1.0, kT_sag=0.0, kT_exp=0.0, kT_V=0.0, vbat_rate=0.0, vbat_load=0.0,
                   sigma_vbat=0.0, gust_rate=0.0,
                   D=prm.D.copy(), tau_w=0.0, tau_T=0.0,
                   delay=0.0, sigma_p=0.0, sigma_R=0.0, sigma_v=0.0, wind_sigma=0.0,
                   g=prm.g, T_min=prm.T_min, T_max=prm.T_max, w_max=prm.w_max,
                   dt=prm.dt, substeps=substeps)

    @classmethod
    def random(cls, prm: QuadParams, rng):
        """Τυχαίο «drone» μέσα στα όρια της εκφώνησης."""
        return cls(m=prm.m * rng.uniform(0.85, 1.15),
                   kT0=rng.uniform(0.85, 1.0),
                   kT_exp=rng.uniform(1.5, 2.5),
                   vbat_oc0=rng.uniform(4.0, 4.2),
                   vbat_rate=rng.uniform(0.001, 0.003),
                   D=np.diag(rng.uniform(0.005, 0.02, 3)),
                   tau_w=rng.uniform(0.02, 0.06),
                   tau_T=rng.uniform(0.01, 0.04),
                   delay=rng.uniform(0.015, 0.030),
                   g=prm.g, T_min=prm.T_min, T_max=prm.T_max, w_max=prm.w_max, dt=prm.dt)

    def kT(self, t, V=None):
        """Κλίμακα ώσης τη στιγμή t με τάση μπαταρίας V (αν V = None: V = V_ref)."""
        V = self.V_ref if V is None else V
        return self.kT0 * (V / self.V_ref) ** self.kT_exp + self.kT_V * (V - self.V_ref) - self.kT_sag * t

    def vbat(self, t, T):
        """Τάση μπαταρίας (χωρίς θόρυβο) τη στιγμή t όταν η πραγματική ώση είναι T [N]."""
        return self.vbat_oc0 - self.vbat_rate * t - self.vbat_load * T


# =============================================================================
# 2. Ο προσομοιωτής
# =============================================================================
class TruthSim:
    """
    Χρήση:
        sim = TruthSim(TruthParams(), seed=0)
        y = sim.reset(x0)                 # y = θορυβώδης μέτρηση (State)
        for k in range(N):
            u = controller(y)
            y = sim.step(u)               # προχωράει dt, επιστρέφει νέα μέτρηση
        sim.x  -> η ΠΡΑΓΜΑΤΙΚΗ κατάσταση (μόνο για αξιολόγηση, όχι για τον ελεγκτή!)
    """

    def __init__(self, tp: TruthParams, seed=0):
        self.tp = tp
        self.rng = np.random.default_rng(seed)
        self.rng_bat = np.random.default_rng(seed + 7_000_001)     # χωριστά: δεν αλλάζουν οι
        self.rng_gust = np.random.default_rng(seed + 9_000_001)    # υπόλοιπες τυχαίες ακολουθίες
        self.vbat_override = None    # συνάρτηση t -> V  (π.χ. μετρημένη τάση σε rollouts/πρόβλεψη)

    # -------------------------------------------------------------------------
    def reset(self, x0: State, u_init=None):
        """Ξεκινά από x0. Οι ενεργοποιητές ξεκινούν «ήδη σταθεροποιημένοι» στο u_init
        (default: η ώση που κρατάει το ΠΡΑΓΜΑΤΙΚΟ drone στον αέρα, ω = 0)."""
        tp = self.tp
        self.t = 0.0
        kT_start = self.kT_now(0.0, tp.m * tp.g)        # kT στην τάση της αιώρησης
        if u_init is None:
            u_init = np.array([tp.m * tp.g / kT_start, 0.0, 0.0, 0.0])
        u_init = self._clip(u_init)
        self.p, self.R, self.v = x0.p.copy(), x0.R.copy(), x0.v.copy()
        self.w = u_init[1:4].copy()                 # πραγματική γωνιακή ταχύτητα
        self.T = kT_start * u_init[0]               # πραγματική ώση [N]
        self.wind = np.zeros(3)
        self.wind_ou = np.zeros(3)
        self.gusts = []                             # (t0, διάνυσμα πλάτους)
        self.history = [(-1e9, u_init)]             # (χρόνος αποστολής, εντολή)
        return self.measure()

    @property
    def x(self) -> State:
        return State(self.p.copy(), self.R.copy(), self.v.copy())

    # -------------------------------------------------------------------------
    def vbat_true(self, t=None, T=None):
        """Πραγματική τάση μπαταρίας (χωρίς θόρυβο)."""
        t = self.t if t is None else t
        if self.vbat_override is not None:
            return float(self.vbat_override(t))
        return self.tp.vbat(t, self.T if T is None else T)

    def kT_now(self, t, T=None):
        return self.tp.kT(t, self.vbat_true(t, T))

    def measure_vbat(self):
        """Μέτρηση pm.vbat (με θόρυβο)."""
        return self.vbat_true() + self.tp.sigma_vbat * self.rng_bat.normal()

    # -------------------------------------------------------------------------
    def _clip(self, u):
        tp = self.tp
        lo = np.array([tp.T_min, -tp.w_max, -tp.w_max, -tp.w_max])
        hi = np.array([tp.T_max, tp.w_max, tp.w_max, tp.w_max])
        return np.clip(np.asarray(u, float), lo, hi)

    def _cmd_at(self, t):
        """Η εντολή που «φτάνει» στο drone τη στιγμή t: η τελευταία που στάλθηκε ως t − Δ."""
        t_arr = t - self.tp.delay + 1e-9
        for ts, u in reversed(self.history):
            if ts <= t_arr:
                return u
        return self.history[0][1]

    # -------------------------------------------------------------------------
    def _deriv(self, R0, z, u_c, t):
        """z = (p, v, θ, ω, T).  Επιστρέφει dz/dt.  R = R0 Exp(θ)."""
        tp = self.tp
        p, v, th, w, T = z
        R = R0 @ Exp(th)
        v_rel = v - self.wind
        dp = v
        dv = (np.array([0.0, 0.0, -tp.g]) + (T / tp.m) * (R @ E3)
              - (R @ tp.D @ R.T @ v_rel) / tp.m)
        dth = Jr_inv(th) @ w
        dw = (u_c[1:4] - w) / tp.tau_w if tp.tau_w > 0 else np.zeros(3)
        dT = (self.kT_now(t, T) * u_c[0] - T) / tp.tau_T if tp.tau_T > 0 else 0.0   # V από την ΤΡΕΧΟΥΣΑ ώση
        return dp, dv, dth, dw, dT

    def _rkmk4(self, h, u_c, t):
        """Ένα λεπτό βήμα RKMK4 μήκους h, με σταθερή εντολή u_c."""
        tp = self.tp
        if tp.tau_w <= 0:                       # ιδανικός ενεργοποιητής: ω = εντολή αμέσως
            self.w = u_c[1:4].copy()
        if tp.tau_T <= 0:
            self.T = self.kT_now(t) * u_c[0]          # (η τάση από την ώση του προηγούμενου βήματος)
        R0 = self.R
        z0 = (self.p, self.v, np.zeros(3), self.w, self.T)

        def add(z, k, c):
            return tuple(zi + c * ki for zi, ki in zip(z, k))

        k1 = self._deriv(R0, z0, u_c, t)
        k2 = self._deriv(R0, add(z0, k1, h / 2), u_c, t + h / 2)
        k3 = self._deriv(R0, add(z0, k2, h / 2), u_c, t + h / 2)
        k4 = self._deriv(R0, add(z0, k3, h), u_c, t + h)
        z1 = tuple(z0[i] + (h / 6) * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) for i in range(5))
        self.p, self.v, th, self.w, self.T = z1
        self.R = R0 @ Exp(th)                   # πίσω στο SO(3) — ακριβώς

    def _update_wind(self):
        """Άνεμος = ομαλό μέρος + ριπές.
        Ομαλό (Ornstein–Uhlenbeck): w ← a·w + σ·√(1 − a²)·N(0, I),   a = exp(−dt/τ).
        Ριπές: με πιθανότητα gust_rate·dt ξεκινά νέα ριπή, προφίλ 1 − cos διάρκειας gust_dur:
               w_g(t) = A · ½ (1 − cos(2π (t − t0) / gust_dur)),   A = τυχαία κατεύθυνση × gust_amp
               (κυρίως οριζόντια — εκεί «σπρώχνει» ο άνεμος σε κλειστό χώρο)."""
        tp = self.tp
        if tp.wind_sigma > 0:
            a = np.exp(-tp.dt / tp.wind_tau)
            self.wind_ou = a * self.wind_ou + tp.wind_sigma * np.sqrt(1 - a * a) * self.rng.normal(size=3)
        w = self.wind_ou.copy()
        if tp.gust_rate > 0:
            if self.rng_gust.uniform() < tp.gust_rate * tp.dt:
                d = self.rng_gust.normal(size=3) * np.array([1.0, 1.0, 0.3])
                self.gusts.append((self.t, tp.gust_amp * d / np.linalg.norm(d)))
            self.gusts = [(t0, A) for (t0, A) in self.gusts if self.t - t0 < tp.gust_dur]
            for t0, A in self.gusts:
                w += A * 0.5 * (1 - np.cos(2 * np.pi * (self.t - t0) / tp.gust_dur))
        self.wind = w

    # -------------------------------------------------------------------------
    def step(self, u_cmd):
        """Στέλνει την εντολή, προχωράει dt, επιστρέφει νέα θορυβώδη μέτρηση."""
        tp = self.tp
        self.history.append((self.t, self._clip(u_cmd)))
        if len(self.history) > 50:
            self.history = self.history[-50:]
        self._update_wind()
        h = tp.dt / tp.substeps
        for i in range(tp.substeps):
            ts = self.t + i * h
            self._rkmk4(h, self._cmd_at(ts), ts)
        self.t += tp.dt
        return self.measure()

    def measure(self) -> State:
        """Lighthouse + εκτιμητής:  p + n_p,   R·Exp(n_R),   v + n_v."""
        tp, rng = self.tp, self.rng
        return State(self.p + tp.sigma_p * rng.normal(size=3),
                     self.R @ Exp(tp.sigma_R * rng.normal(size=3)),
                     self.v + tp.sigma_v * rng.normal(size=3))


# =============================================================================
# 3. Βοηθητικό: κλειστός βρόχος με ελεγκτή που βλέπει ΜΟΝΟ μετρήσεις
# =============================================================================
def run_closed_loop(sim: TruthSim, controller, x0: State, N, u_init=None):
    """controller(t, y) -> u.   Επιστρέφει (αληθινές καταστάσεις, μετρήσεις, εντολές)."""
    y = sim.reset(x0, u_init)
    xs, ys, us = [sim.x], [y], []
    for k in range(N):
        u = np.asarray(controller(k * sim.tp.dt, y), float)
        y = sim.step(u)
        xs.append(sim.x)
        ys.append(y)
        us.append(sim._clip(u))
    return xs, ys, np.array(us)
