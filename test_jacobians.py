"""
test_jacobians.py — Μέρος Α, Βήμα 4: ΤΕΣΤ 2 της εκφώνησης.

  Τα αναλυτικά A, B (jacobians) πρέπει να συμπίπτουν με τις πεπερασμένες
  διαφορές πάνω στο manifold (numerical_jacobians): σχετικό σφάλμα < 1e-6.

  Ελέγχουμε (α) στην αιώρηση  και  (β) σε ΤΥΧΑΙΕΣ καταστάσεις με drag,
  γιατί κάποια λάθη «κρύβονται» στην αιώρηση (ω = 0, v = 0, R = I).

Τρέξτε:   python test_jacobians.py        ή     python -m pytest -q test_jacobians.py
"""
import numpy as np

from so3 import Exp
from model import (QuadParams, State, NX, oplus, ominus, hover_point,
                   step_euler, jacobians, numerical_jacobians, rel_err)

rng = np.random.default_rng(2)


def random_state(tilt=0.8):
    phi = rng.normal(size=3)
    phi *= tilt / np.linalg.norm(phi)
    return State(rng.uniform(-1, 1, 3), Exp(phi), rng.normal(size=3))


def random_input(prm):
    return np.array([rng.uniform(0.5, 1.5) * prm.T_hover, *rng.uniform(-3, 3, 3)])


def params_with_drag():
    prm = QuadParams()
    # γεμάτος (όχι διαγώνιος) D, ώστε να «δουλεύει» ΚΑΘΕ όρος του τύπου
    prm.D = np.diag([0.008, 0.009, 0.015]) + 1e-3 * rng.normal(size=(3, 3))
    return prm


# -----------------------------------------------------------------------------
def test_jacobians_at_hover():
    """(α) Στην αιώρηση — εκεί που θα σχεδιάσουμε το LQR."""
    prm = QuadParams()
    xbar, ubar = hover_point(prm, yaw=0.4)
    A, B = jacobians(xbar, ubar, prm)
    A_fd, B_fd = numerical_jacobians(step_euler, xbar, ubar, prm)
    eA, eB = rel_err(A, A_fd), rel_err(B, B_fd)
    assert eA < 1e-6 and eB < 1e-6, (eA, eB)
    return max(eA, eB)


def test_jacobians_random_states():
    """(β) 200 τυχαίες καταστάσεις/είσοδοι, με drag — εκεί που θα δουλέψει το TVLQR."""
    worst = 0.0
    for _ in range(200):
        prm = params_with_drag()
        x, u = random_state(), random_input(prm)
        A, B = jacobians(x, u, prm)
        A_fd, B_fd = numerical_jacobians(step_euler, x, u, prm)
        e = max(rel_err(A, A_fd), rel_err(B, B_fd))
        worst = max(worst, e)
        assert e < 1e-6, e
    return worst


def test_linear_prediction():
    """Τι ΣΗΜΑΙΝΟΥΝ τα A, B: για μικρή διαταραχή, το γραμμικό μοντέλο προβλέπει
       το επόμενο βήμα με σφάλμα ~ (μέγεθος διαταραχής)²."""
    prm = params_with_drag()
    x, u = random_state(), random_input(prm)
    A, B = jacobians(x, u, prm)
    fbar = step_euler(x, u, prm)
    errs = []
    for s in [1e-2, 1e-3]:
        dx, du = s * rng.normal(size=NX), s * rng.normal(size=4)
        true = ominus(step_euler(oplus(x, dx), u + du, prm), fbar)   # τι έγινε στ' αλήθεια
        pred = A @ dx + B @ du                                       # τι λέει το γραμμικό
        errs.append(np.linalg.norm(true - pred) / s**2)
    # σφάλμα/s² ≈ σταθερό  =>  το σφάλμα είναι 2ης τάξης
    assert errs[1] < 2 * errs[0] + 1e-9
    return errs


def buggy_demo():
    """Επίδειξη (όχι τεστ): «σπάμε» ένα πρόσημο και βλέπουμε το τεστ να αποτυγχάνει."""
    prm = QuadParams()
    xbar, ubar = hover_point(prm)
    A, B = jacobians(xbar, ubar, prm)
    A_bad = A.copy()
    A_bad[6:9, 3:6] *= -1                       # λάθος πρόσημο στο ∂v⁺/∂δϕ
    A_fd, _ = numerical_jacobians(step_euler, xbar, ubar, prm)
    return rel_err(A_bad, A_fd)


if __name__ == "__main__":
    e = test_jacobians_at_hover()
    print(f"OK  τεστ 2 (α) αιώρηση:              σχετικό σφάλμα {e:.1e}  (< 1e-6)")
    e = test_jacobians_random_states()
    print(f"OK  τεστ 2 (β) 200 τυχαίες + drag:   χειρότερο σφάλμα {e:.1e}  (< 1e-6)")
    e1, e2 = test_linear_prediction()
    print(f"OK  γραμμική πρόβλεψη: σφάλμα/ε² = {e1:.3f} (ε=1e-2), {e2:.3f} (ε=1e-3)  -> 2ης τάξης")
    print(f"    (επίδειξη: με λάθος πρόσημο στο ∂v⁺/∂δϕ το σφάλμα γίνεται {buggy_demo():.1e} -> ΑΠΟΤΥΧΙΑ)")
