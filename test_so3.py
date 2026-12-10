"""
test_so3.py — Μέρος Α, Βήματα 1–2: τα manifold unit tests του PDF (§5).
  Βήμα 1: hat/vee, Exp, Log      Βήμα 2: ⊕, ⊖, Jr, Jr_inv

Τρέξτε:   python test_so3.py        ή     python -m pytest -q test_so3.py
"""
import numpy as np

from so3 import hat, vee, Exp, Log, oplus, ominus, Jr, Jr_inv

rng = np.random.default_rng(0)

# Γωνίες που καλύπτουν ΚΑΙ τις τρεις «δύσκολες» περιοχές:
#   πολύ μικρές (αιώρηση) · κανονικές · κοντά στο π (σχεδόν ανάποδα)
ANGLES = [0.0, 1e-12, 1e-8, 1e-5, 1e-3, 0.1, 1.0, 2.5, 3.0,
          np.pi - 1e-2, np.pi - 1e-4, np.pi - 1e-7]


def random_axis():
    a = rng.normal(size=3)
    return a / np.linalg.norm(a)


def test_hat_vee():
    """hat/vee αντίστροφα, και hat(a) @ b == a × b."""
    for _ in range(100):
        a, b = rng.normal(size=3), rng.normal(size=3)
        assert np.allclose(vee(hat(a)), a)
        assert np.allclose(hat(a) @ b, np.cross(a, b))


def test_exp_gives_rotation():
    """R = Exp(φ) πρέπει να είναι πίνακας στροφής: RᵀR = I και det R = 1."""
    for th in ANGLES:
        for _ in range(50):
            R = Exp(th * random_axis())
            assert np.linalg.norm(R.T @ R - np.eye(3)) < 1e-12      # ορθογωνιότητα
            assert abs(np.linalg.det(R) - 1.0) < 1e-12              # det = +1


def test_log_exp_roundtrip():
    """Log(Exp(φ)) = φ   για ‖φ‖ ≤ π, σε όλες τις περιοχές γωνιών."""
    worst = 0.0
    for th in ANGLES:
        for _ in range(50):
            phi = th * random_axis()
            back = Log(Exp(phi))
            assert np.all(np.isfinite(back)), f"nan/inf στο θ = {th}"
            err = np.linalg.norm(back - phi) / max(th, 1e-300)   # ΣΧΕΤΙΚΟ σφάλμα
            if th == 0.0:
                err = np.linalg.norm(back)                       # στο 0: απόλυτο
            worst = max(worst, err)
            assert err < 1e-8, f"θ = {th}: σφάλμα {err:.2e}"
    return worst


def test_exp_log_roundtrip():
    """Και ανάποδα: Exp(Log(R)) = R για τυχαίους πίνακες στροφής."""
    for _ in range(500):
        R = Exp(rng.uniform(0, np.pi) * random_axis())
        assert np.linalg.norm(Exp(Log(R)) - R) < 1e-12


def test_beyond_pi_wraps():
    """Για ‖φ‖ > π το Log δίνει τη ΣΥΝΤΟΜΟΤΕΡΗ στροφή: 4 rad γύρω από z -> 4 − 2π."""
    back = Log(Exp(np.array([0.0, 0.0, 4.0])))
    assert np.allclose(back, [0.0, 0.0, 4.0 - 2 * np.pi])


# =============================================================================
#                                 ΒΗΜΑ 2
# =============================================================================
def random_rotation():
    return Exp(rng.uniform(0, np.pi) * random_axis())


def test_oplus_ominus():
    """(R ⊕ δϕ) ⊖ R = δϕ   και   R1 ⊕ (R2 ⊖ R1) = R2."""
    for _ in range(500):
        R1, R2 = random_rotation(), random_rotation()
        dphi = rng.uniform(0, 3.0) * random_axis()          # ‖δϕ‖ < π
        assert np.linalg.norm(ominus(oplus(R1, dphi), R1) - dphi) < 1e-10
        assert np.linalg.norm(oplus(R1, ominus(R2, R1)) - R2) < 1e-10
        assert np.linalg.norm(ominus(R1, R1)) < 1e-12        # απόσταση από τον εαυτό του = 0


def test_Jr_finite_differences():
    """Jr με κεντρικές πεπερασμένες διαφορές ΠΑΝΩ στο manifold:
         στήλη i του Jr(φ)  ≈  [ Exp(φ + ε eᵢ) ⊖ Exp(φ − ε eᵢ) ] / (2ε)
       (Η ίδια ιδέα θα ελέγξει τα A, B του μοντέλου στο τεστ 2.)"""
    eps = 1e-6
    worst = 0.0
    for th in [0.0, 1e-8, 1e-4, 1e-3, 0.1, 1.0, 2.0, 3.0]:
        for _ in range(30):
            phi = th * random_axis()
            J_num = np.zeros((3, 3))
            for i in range(3):
                e = np.zeros(3); e[i] = eps
                J_num[:, i] = ominus(Exp(phi + e), Exp(phi - e)) / (2 * eps)
            err = np.linalg.norm(Jr(phi) - J_num) / np.linalg.norm(J_num)
            worst = max(worst, err)
            assert err < 1e-6, f"θ = {th}: σφάλμα {err:.2e}"
    return worst


def test_Jr_inv():
    """Jr_inv(φ) · Jr(φ) = I  (για ‖φ‖ ≤ π, όπου υπάρχει ο αντίστροφος)."""
    worst = 0.0
    for th in ANGLES:
        for _ in range(30):
            phi = th * random_axis()
            err = np.linalg.norm(Jr_inv(phi) @ Jr(phi) - np.eye(3))
            worst = max(worst, err)
            assert err < 1e-9, f"θ = {th}: σφάλμα {err:.2e}"
    return worst


def test_Jr_small_angle():
    """Για φ → 0:  Jr → I  και  Jr_inv → I  (χωρίς nan από 0/0)."""
    for th in [0.0, 1e-12, 1e-8]:
        phi = th * random_axis()
        assert np.allclose(Jr(phi), np.eye(3), atol=1e-8)
        assert np.allclose(Jr_inv(phi), np.eye(3), atol=1e-8)


if __name__ == "__main__":
    test_hat_vee();            print("OK  hat / vee")
    test_exp_gives_rotation(); print("OK  Exp δίνει πίνακα στροφής (RᵀR = I, det R = 1)")
    w = test_log_exp_roundtrip(); print(f"OK  Log(Exp(φ)) = φ      (χειρότερο σχετικό σφάλμα {w:.1e})")
    test_exp_log_roundtrip();  print("OK  Exp(Log(R)) = R")
    test_beyond_pi_wraps();    print("OK  πέρα από το π: συντομότερη στροφή")
    print("--- Βήμα 2 ---")
    test_oplus_ominus();       print("OK  (R ⊕ δϕ) ⊖ R = δϕ   και   R1 ⊕ (R2 ⊖ R1) = R2")
    w = test_Jr_finite_differences(); print(f"OK  Jr = πεπερασμένες διαφορές (χειρότερο σχετικό σφάλμα {w:.1e})")
    w = test_Jr_inv();         print(f"OK  Jr_inv · Jr = I          (χειρότερο σφάλμα {w:.1e})")
    test_Jr_small_angle();     print("OK  Jr, Jr_inv → I για φ → 0")
