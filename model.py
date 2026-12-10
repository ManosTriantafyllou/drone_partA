"""
model.py — Μέρος Α, Βήματα 3–4: το κοινό μοντέλο του Crazyflie 2.1, Model 2 (N = 9).

Εκφώνηση, εξ. (5)  — collective thrust + body rates:
    ṗ_w = v_w
    v̇_w = g_w + (T/m) R e3 − (1/m) R D Rᵀ v_w
    Ṙ   = R ω^                                  (ω = ω_cmd, στο body frame)
    T_min ≤ T ≤ T_max,    |ω_i| ≤ ω_max

Συμβάσεις (ΙΔΙΕΣ για όλη την ομάδα):
    World: z προς τα πάνω,  g_w = (0, 0, −g).
    Body:  x μπροστά, y αριστερά, z πάνω (FLU).
    R = R_wb : body -> world   (οι στήλες του R = οι άξονες του drone στον κόσμο).
    Κατάσταση  x = (p, R, v)        p, v στον κόσμο           (3 + 9 + 3 αριθμοί)
    Σφάλμα     Δx = x ⊖ x̄ = [δp, δϕ, δv] ∈ R⁹                 (N = 9)
    Είσοδος    u = [T, ωx, ωy, ωz] ∈ R⁴     T σε N, ω σε rad/s

Μόνο numpy.
"""
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

from so3 import hat, Exp, Log, Jr

E3 = np.array([0.0, 0.0, 1.0])                         # e3 = (0, 0, 1)
NX, NU = 9, 4                                          # διαστάσεις σφάλματος / εισόδου
IP, IR, IV = slice(0, 3), slice(3, 6), slice(6, 9)     # θέσεις [δp | δϕ | δv] μέσα στο Δx


# =============================================================================
# 1. Παράμετροι
# =============================================================================
@dataclass
class QuadParams:
    m: float = 0.032        # [kg]   μάζα (εκφώνηση: 27–34 g)          -> ΘΑ ΤΗ ΖΥΓΙΣΟΥΜΕ
    g: float = 9.81         # [m/s²]
    D: np.ndarray = field(default_factory=lambda: np.zeros((3, 3)))
                            # [kg/s] πίνακας drag στο body frame     -> SysID (αρχικά 0)
    T_min: float = 0.0      # [N]
    T_max: float = 0.55     # [N]    PLACEHOLDER                        -> καλιμπράρισμα ώσης
    w_max: float = 6.0      # [rad/s] PLACEHOLDER όριο ανά άξονα
    dt: float = 0.01        # [s]    100 Hz

    @property
    def g_w(self):
        return np.array([0.0, 0.0, -self.g])

    @property
    def T_hover(self):
        return self.m * self.g          # ώση αιώρησης: T = m g ≈ 0.314 N

    @property
    def u_min(self):
        return np.array([self.T_min, -self.w_max, -self.w_max, -self.w_max])

    @property
    def u_max(self):
        return np.array([self.T_max, self.w_max, self.w_max, self.w_max])


def saturate(u, prm: QuadParams):
    """Κόβει την είσοδο στα όρια:  T_min ≤ T ≤ T_max,  |ω_i| ≤ ω_max."""
    return np.clip(np.asarray(u, float), prm.u_min, prm.u_max)


# =============================================================================
# 2. Κατάσταση και ⊕ / ⊖ πάνω στο  R³ × SO(3) × R³
#    p και v: κανονική πρόσθεση/αφαίρεση.   R: τα ⊕ / ⊖ του so3.py.
# =============================================================================
class State(NamedTuple):
    p: np.ndarray    # θέση [m]          (world)
    R: np.ndarray    # R_wb              (3×3)
    v: np.ndarray    # ταχύτητα [m/s]    (world)


def oplus(x: State, dx) -> State:
    """x ⊕ Δx = (p + δp,   R·Exp(δϕ),   v + δv)"""
    dx = np.asarray(dx, float)
    return State(x.p + dx[IP], x.R @ Exp(dx[IR]), x.v + dx[IV])


def ominus(x: State, xbar: State) -> np.ndarray:
    """x ⊖ x̄ = [p − p̄,   Log(R̄ᵀ R),   v − v̄]  ∈ R⁹"""
    return np.concatenate([x.p - xbar.p, Log(xbar.R.T @ x.R), x.v - xbar.v])


def hover_point(prm: QuadParams, p=(0.0, 0.0, 1.0), yaw=0.0):
    """Σημείο ισορροπίας (αιώρηση):  R = στροφή yaw γύρω από z,  v = 0,  T = m g,  ω = 0."""
    xbar = State(np.asarray(p, float), Exp(np.array([0.0, 0.0, yaw])), np.zeros(3))
    ubar = np.array([prm.T_hover, 0.0, 0.0, 0.0])
    return xbar, ubar


# =============================================================================
# 3. Συνεχής δυναμική  (εξ. 5)
# =============================================================================
def accel(R, v, T, prm: QuadParams):
    """v̇ = g_w  +  (T/m) R e3  −  (1/m) R D Rᵀ v
              βαρύτητα   ώση κατά τον     drag: η v πάει στο body (Rᵀv),
                         άξονα z του      πολλαπλασιάζεται με D,
                         drone (R e3)     και γυρνάει στον κόσμο (R ·)"""
    return prm.g_w + (T / prm.m) * (R @ E3) - (R @ prm.D @ R.T @ v) / prm.m


def f_cont(x: State, u, prm: QuadParams):
    """Δεξί μέλος της ΣΔΕ:  (ṗ, ω, v̇).   Η Ṙ = R ω^ περιγράφεται από την ω."""
    T, w = u[0], np.asarray(u[1:4], float)
    return x.v, w, accel(x.R, x.v, T, prm)


# =============================================================================
# 4. Διακριτοποίηση: semi-implicit Euler (Διάλεξη 1), zero-order hold στο u
#
#     v_{k+1} = v_k + dt · v̇(R_k, v_k, T_k)        1) πρώτα η ταχύτητα
#     p_{k+1} = p_k + dt · v_{k+1}                 2) η θέση με τη ΝΕΑ ταχύτητα
#     R_{k+1} = R_k · Exp(dt · ω_k)  = R_k ⊕ dt ω   3) ο προσανατολισμός με Exp
#
#   Το 3) είναι ΑΚΡΙΒΕΣ για σταθερή ω μέσα στο βήμα, και ο R μένει πάντα στο SO(3).
# =============================================================================
def step_euler(x: State, u, prm: QuadParams, dt=None) -> State:
    dt = prm.dt if dt is None else dt
    T, w = u[0], np.asarray(u[1:4], float)
    v1 = x.v + dt * accel(x.R, x.v, T, prm)
    p1 = x.p + dt * v1
    R1 = x.R @ Exp(dt * w)
    return State(p1, R1, v1)


# =============================================================================
# 5. Βρόχος προσομοίωσης
# =============================================================================
def simulate(controller, x0: State, prm: QuadParams, N, step=step_euler, clip=True):
    """controller(t, x) -> u.   Τρέχει N βήματα.
    Επιστρέφει: λίστα καταστάσεων [x0, ..., xN] και πίνακα εισόδων (N × 4)."""
    xs, us = [x0], []
    x = x0
    for k in range(N):
        u = np.asarray(controller(k * prm.dt, x), float)
        if clip:
            u = saturate(u, prm)
        x = step(x, u, prm)
        xs.append(x)
        us.append(u)
    return xs, np.array(us)


# =============================================================================
#                       ΒΗΜΑ 4: ΓΡΑΜΜΙΚΟΠΟΙΗΣΗ (Διάλεξη 7)
#
#   Γύρω από ένα (x̄, ū):    x_{k+1} ⊖ x̄_{k+1}  ≈  A Δx_k + B Δu_k
#   με  Δx = x ⊖ x̄ = [δp, δϕ, δv] ∈ R⁹   και   Δu = u − ū ∈ R⁴.
# =============================================================================

# -----------------------------------------------------------------------------
# 6. Αναλυτικά Jacobians του step_euler
#
#   Παράγωγοι της επιτάχυνσης a(R, v, T)   (δεξιά διαταραχή R -> R Exp(δϕ) ≈ R (I + δϕ^)):
#     G = ∂a/∂δϕ = −(T/m) R e3^  +  (1/m) R [ (D v_b)^ − D v_b^ ],     v_b = Rᵀ v
#         ∂a/∂v  = −(1/m) R D Rᵀ
#     h = ∂a/∂T  =  (1/m) R e3
#
#   Από τις τρεις γραμμές του step_euler:
#     v⁺ = v + dt a        ->  δv⁺ = dt G δϕ + V δv + dt h δT,        V = I − (dt/m) R D Rᵀ
#     p⁺ = p + dt v⁺       ->  δp⁺ = δp + dt δv⁺
#     R⁺ = R Exp(dt ω)     ->  δϕ⁺ = Exp(dt ω)ᵀ δϕ + dt Jr(dt ω) δω
#
#         ┌ I   dt²G   dt V ┐          ┌ dt² h      0        ┐
#     A = │ 0   Exp(dtω)ᵀ 0 │      B = │ 0      dt Jr(dt ω)  │
#         └ 0   dt G    V   ┘          └ dt h       0        ┘
# -----------------------------------------------------------------------------
def jacobians(x: State, u, prm: QuadParams, dt=None):
    dt = prm.dt if dt is None else dt
    T, w = u[0], np.asarray(u[1:4], float)
    R, v, m, D = x.R, x.v, prm.m, prm.D
    vb = R.T @ v                                     # ταχύτητα στο body frame
    I3 = np.eye(3)

    G = -(T / m) * R @ hat(E3) + (R @ (hat(D @ vb) - D @ hat(vb))) / m   # ∂a/∂δϕ
    V = I3 - dt * (R @ D @ R.T) / m                                     # ∂v⁺/∂v
    h = (R @ E3) / m                                                     # ∂a/∂T

    A = np.zeros((NX, NX))
    B = np.zeros((NX, NU))

    # γραμμή v:   δv⁺ = dt G δϕ + V δv + dt h δT
    A[IV, IR] = dt * G
    A[IV, IV] = V
    B[IV, 0] = dt * h

    # γραμμή p:   δp⁺ = δp + dt δv⁺
    A[IP, IP] = I3
    A[IP, IR] = dt * A[IV, IR]
    A[IP, IV] = dt * A[IV, IV]
    B[IP, 0] = dt * B[IV, 0]

    # γραμμή R:   δϕ⁺ = Exp(dt ω)ᵀ δϕ + dt Jr(dt ω) δω
    A[IR, IR] = Exp(dt * w).T
    B[IR, 1:4] = dt * Jr(dt * w)
    return A, B


# -----------------------------------------------------------------------------
# 7. Jacobians με κεντρικές πεπερασμένες διαφορές ΠΑΝΩ στο manifold
#    (δουλεύει για ΟΠΟΙΟΔΗΠΟΤΕ step — δεν ξέρει τίποτα για τη φυσική)
#
#    στήλη i του A  ≈  [ f(x ⊕ ε eᵢ, u) ⊖ f̄  −  f(x ⊕ (−ε eᵢ), u) ⊖ f̄ ] / (2ε)
#    στήλη j του B  ≈  [ f(x, u + ε eⱼ) ⊖ f̄  −  f(x, u − ε eⱼ) ⊖ f̄ ] / (2ε)
#    όπου f̄ = f(x, u).
# -----------------------------------------------------------------------------
def numerical_jacobians(step, x: State, u, prm: QuadParams, eps=1e-6):
    u = np.asarray(u, float)
    fbar = step(x, u, prm)
    A = np.zeros((NX, NX))
    B = np.zeros((NX, NU))
    for i in range(NX):
        e = np.zeros(NX)
        e[i] = eps
        A[:, i] = (ominus(step(oplus(x, e), u, prm), fbar)
                   - ominus(step(oplus(x, -e), u, prm), fbar)) / (2 * eps)
    for j in range(NU):
        e = np.zeros(NU)
        e[j] = eps
        B[:, j] = (ominus(step(x, u + e, prm), fbar)
                   - ominus(step(x, u - e, prm), fbar)) / (2 * eps)
    return A, B


def rel_err(M_an, M_fd):
    """Σχετικό σφάλμα ‖M_an − M_fd‖ / ‖M_fd‖  (με κάτω όριο 1 στον παρονομαστή)."""
    return np.linalg.norm(M_an - M_fd) / max(np.linalg.norm(M_fd), 1.0)
