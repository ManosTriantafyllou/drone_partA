"""
test_hover_lqr.py — Μέρος Α, Βήμα 5: ΤΕΣΤ 3 της εκφώνησης (LQR αιώρησης).

Τρέξτε:   python test_hover_lqr.py        ή     python -m pytest -q test_hover_lqr.py
"""
import numpy as np

from model import QuadParams, NX, hover_point, jacobians
from hover_lqr import controllability_rank, dlqr, bryson, run, demo_dx


def test_controllable():
    """Στην αιώρηση το (A, B) είναι ελέγξιμο: rank = 9."""
    prm = QuadParams()
    A, B = jacobians(*hover_point(prm), prm)
    assert controllability_rank(A, B) == NX


def test_riccati_is_fixed_point():
    """Το P που βρήκαμε ικανοποιεί την DARE:  P = Q + AᵀP(A − BK),  και είναι θετικά ορισμένο."""
    prm = QuadParams()
    A, B = jacobians(*hover_point(prm), prm)
    Q, R = bryson()
    K, P, _ = dlqr(A, B, Q, R)
    residual = P - (Q + A.T @ P @ (A - B @ K))
    assert np.linalg.norm(residual) < 1e-6 * np.linalg.norm(P)
    assert np.all(np.linalg.eigvalsh(P) > 0)
    try:                                              # προαιρετικός έλεγχος με scipy, αν υπάρχει
        from scipy.linalg import solve_discrete_are
        assert np.allclose(P, solve_discrete_are(A, B, Q, R), rtol=1e-6)
    except ImportError:
        pass


def test_closed_loop_stable():
    """Όλες οι ιδιοτιμές του A − BK μέσα στον μοναδιαίο κύκλο."""
    r = run(np.zeros(NX), T_sim=0.1)
    assert r["rho"] < 1.0


def test_recovers_from_far_away():
    """ΤΕΣΤ 3: από 0.5 m μακριά και 30° κλίση, στο ΜΗ γραμμικό μοντέλο,
       επιστρέφει στον στόχο μέσα σε 4 s χωρίς να «πέσει»."""
    r = run(demo_dx(), T_sim=4.0)
    assert r["final_pos_err"] < 1e-3
    assert r["final_att_err_deg"] < 0.1
    assert r["min_alt"] > 0.5
    return r


if __name__ == "__main__":
    test_controllable();             print("OK  ελέγξιμο στην αιώρηση (rank 9)")
    test_riccati_is_fixed_point();   print("OK  το P λύνει την εξίσωση Riccati και είναι θετικά ορισμένο")
    test_closed_loop_stable();       print("OK  ρ(A − BK) < 1: ευσταθής κλειστός βρόχος")
    r = test_recovers_from_far_away()
    print(f"OK  τεστ 3: επαναφορά από 0.5 m / 30°  ->  σφάλμα θέσης {r['final_pos_err']:.1e} m μετά από 4 s")
