"""
hover_lqr.py — Μέρος Α, Βήμα 5: ΤΕΣΤ 3 της εκφώνησης — LQR αιώρησης.

  1. Γραμμικοποίηση στην αιώρηση:   (A, B) = jacobians(x̄, ū)          (Βήμα 4)
  2. Έλεγχος ελεγξιμότητας:          rank [B, AB, ..., A⁸B] = 9
  3. LQR άπειρου ορίζοντα (Διάλεξη 4) — αναδρομή Riccati μέχρι να συγκλίνει:
         K = (R + BᵀPB)⁻¹ BᵀPA
         P ← Q + Aᵀ P (A − B K)
  4. Ελεγκτής:   u = clip( ū − K (x ⊖ x̄),  u_min, u_max )
  5. Προσομοίωση στο ΜΗ ΓΡΑΜΜΙΚΟ μοντέλο (step_euler) από μακρινή αρχική κατάσταση.

Τρέξτε:   python hover_lqr.py      -> τυπώνει αποτελέσματα και σώζει το hover_lqr.png
"""
import numpy as np

from model import (QuadParams, NX, NU, hover_point, jacobians, oplus, ominus,
                   simulate, step_euler)


# -----------------------------------------------------------------------------
# Ελεγξιμότητα
# -----------------------------------------------------------------------------
def controllability_rank(A, B):
    """rank [B, AB, A²B, ..., A^{n−1}B]."""
    n = A.shape[0]
    blocks, M = [], B
    for _ in range(n):
        blocks.append(M)
        M = A @ M
    return np.linalg.matrix_rank(np.hstack(blocks))


# -----------------------------------------------------------------------------
# LQR άπειρου ορίζοντα με αναδρομή Riccati (Διάλεξη 4)
#   Τρέχουμε τη γνωστή αναδρομή του πεπερασμένου ορίζοντα «προς τα πίσω» ώσπου
#   το P να σταματήσει να αλλάζει: αυτό το σταθερό P είναι η λύση της DARE.
# -----------------------------------------------------------------------------
def dlqr(A, B, Q, R, tol=1e-10, max_iter=100_000):
    P = Q.copy()
    for it in range(max_iter):
        K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
        P_new = Q + A.T @ P @ (A - B @ K)
        P_new = 0.5 * (P_new + P_new.T)                  # κρατάμε το P συμμετρικό
        if np.max(np.abs(P_new - P)) < tol * max(1.0, np.max(np.abs(P))):
            P = P_new
            K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
            return K, P, it + 1
        P = P_new
    raise RuntimeError("η αναδρομή Riccati δεν συνέκλινε")


# -----------------------------------------------------------------------------
# Βάρη Bryson:   Q_ii = 1 / (μέγιστο αποδεκτό σφάλμα_i)²,   R_jj = 1 / (μέγιστη απόκλιση εισόδου_j)²
# -----------------------------------------------------------------------------
MAX_DX = [0.1] * 3 + [0.3] * 3 + [0.5] * 3        # [m]  [rad]  [m/s]
MAX_DU = [0.1, 2.0, 2.0, 2.0]                     # [N]  [rad/s] ×3


def bryson(max_dx=MAX_DX, max_du=MAX_DU):
    return np.diag(1.0 / np.asarray(max_dx) ** 2), np.diag(1.0 / np.asarray(max_du) ** 2)


def design_hover_lqr(prm, xbar, ubar):
    A, B = jacobians(xbar, ubar, prm)
    Q, R = bryson()
    K, P, iters = dlqr(A, B, Q, R)
    rho = max(abs(np.linalg.eigvals(A - B @ K)))      # φασματική ακτίνα κλειστού βρόχου
    return dict(A=A, B=B, Q=Q, R=R, K=K, P=P, iters=iters, rho=rho,
                rank=controllability_rank(A, B))


def make_controller(K, xbar, ubar):
    """u = ū − K (x ⊖ x̄)     (το simulate κάνει μετά το clip στα όρια)"""
    def ctrl(t, x):
        return ubar - K @ ominus(x, xbar)
    return ctrl


# -----------------------------------------------------------------------------
def demo_dx():
    """Αρχική απόκλιση: (0.5, −0.3, 0.2) m μακριά και γερμένο 30° (roll + pitch)."""
    dx = np.zeros(NX)
    dx[0:3] = [0.5, -0.3, 0.2]
    dx[3:6] = np.deg2rad(30.0) * np.array([1.0, 1.0, 0.0]) / np.sqrt(2)
    return dx


def run(x0_dx, T_sim=4.0, prm=None):
    prm = prm or QuadParams()
    xbar, ubar = hover_point(prm, p=(0.0, 0.0, 1.0))
    d = design_hover_lqr(prm, xbar, ubar)
    x0 = oplus(xbar, x0_dx)
    N = int(round(T_sim / prm.dt))
    xs, us = simulate(make_controller(d["K"], xbar, ubar), x0, prm, N, step=step_euler)
    err = np.array([ominus(x, xbar) for x in xs])
    t = np.arange(N + 1) * prm.dt
    sat = (np.abs(us - prm.u_min) < 1e-12) | (np.abs(us - prm.u_max) < 1e-12)
    tilt = [np.rad2deg(np.arccos(np.clip(x.R[2, 2], -1, 1))) for x in xs]   # γωνία του R e3 με το z
    d.update(prm=prm, t=t, xs=xs, us=us, err=err,
             final_pos_err=np.linalg.norm(err[-1, 0:3]),
             final_att_err_deg=np.rad2deg(np.linalg.norm(err[-1, 3:6])),
             min_alt=min(x.p[2] for x in xs), max_tilt_deg=max(tilt),
             sat_frac=np.mean(np.any(sat, axis=1)))
    return d


def plot(r, path="hover_lqr.png"):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("    (δεν βρέθηκε matplotlib — παραλείπεται το γράφημα)")
        return None
    t, err, us, prm = r["t"], r["err"], r["us"], r["prm"]
    fig, ax = plt.subplots(4, 1, figsize=(8, 9.5), sharex=True)
    for i, lab in enumerate(["x", "y", "z"]):
        ax[0].plot(t, err[:, i], label=lab)
    ax[0].set_ylabel("θέση − στόχος [m]")
    ax[0].legend(loc="upper right")
    ax[1].plot(t, np.rad2deg(np.linalg.norm(err[:, 3:6], axis=1)), color="C3")
    ax[1].set_ylabel("‖R ⊖ R̄‖ [deg]")
    ax[2].step(t[:-1], us[:, 0], where="post", color="C4", label="T")
    ax[2].axhline(prm.T_max, ls="--", c="k", lw=0.8, label="T_max")
    ax[2].axhline(prm.T_hover, ls=":", c="gray", lw=0.8, label="mg")
    ax[2].set_ylabel("ώση T [N]")
    ax[2].legend(loc="upper right")
    for j, lab in enumerate(["ωx", "ωy", "ωz"]):
        ax[3].step(t[:-1], us[:, 1 + j], where="post", label=lab)
    ax[3].axhline(prm.w_max, ls="--", c="k", lw=0.8)
    ax[3].axhline(-prm.w_max, ls="--", c="k", lw=0.8)
    ax[3].set_ylabel("ω_cmd [rad/s]")
    ax[3].set_xlabel("t [s]")
    ax[3].legend(loc="upper right", ncol=3)
    for a in ax:
        a.grid(alpha=0.3)
    fig.suptitle("Hover LQR (Model 2): επαναφορά από (0.5, −0.3, 0.2) m και κλίση 30°")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


if __name__ == "__main__":
    r = run(demo_dx())
    print(f"ελεγξιμότητα: rank            = {r['rank']} / {NX}")
    print(f"Riccati: συνέκλινε σε         {r['iters']} επαναλήψεις")
    print(f"K: {NU}×{NX},   ρ(A − BK)          = {r['rho']:.4f}   (< 1  =>  ευσταθής)")
    print(f"τελικό σφάλμα θέσης (4 s)     = {r['final_pos_err']:.1e} m")
    print(f"τελικό σφάλμα προσανατολισμού = {r['final_att_err_deg']:.1e} deg")
    print(f"ελάχιστο ύψος                 = {r['min_alt']:.3f} m   (στόχος 1.0 m)")
    print(f"μέγιστη κλίση                 = {r['max_tilt_deg']:.1f} deg")
    print(f"βήματα με κορεσμό εισόδου     = {100 * r['sat_frac']:.1f} %")
    p = plot(r)
    if p:
        print(f"γράφημα -> {p}")
