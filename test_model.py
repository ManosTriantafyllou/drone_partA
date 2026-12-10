"""
test_model.py — Μέρος Α, Βήμα 3: έλεγχοι του model.py (Model 2).

  * ⊕ / ⊖ της κατάστασης
  * τεστ 1β, 1γ ΜΕΣΑ στην προσομοίωση: ο R μένει πίνακας στροφής μετά από 10 000 βήματα
  * έλεγχοι φυσικής: αιώρηση, ελεύθερη πτώση, κλίση -> οριζόντια επιτάχυνση, yaw, drag, όρια

Τρέξτε:   python test_model.py        ή     python -m pytest -q test_model.py
"""
import numpy as np

from so3 import hat, Exp
from model import (QuadParams, State, NX, E3, oplus, ominus, hover_point,
                   accel, step_euler, simulate, saturate)

rng = np.random.default_rng(1)


def random_state(tilt=0.6):
    phi = rng.normal(size=3)
    phi *= tilt / np.linalg.norm(phi)
    return State(rng.uniform(-1, 1, 3), Exp(phi), rng.normal(size=3))


def params_with_drag():
    prm = QuadParams()
    prm.D = np.diag([0.008, 0.009, 0.015])          # τυπική τάξη μεγέθους, για να «δουλεύει» ο όρος
    return prm


# -----------------------------------------------------------------------------
def test_state_oplus_ominus():
    """(x ⊕ Δx) ⊖ x = Δx   για κάθε κατάσταση και κάθε (όχι τεράστιο) Δx ∈ R⁹."""
    for _ in range(200):
        x, dx = random_state(2.0), rng.normal(scale=0.5, size=NX)
        assert np.linalg.norm(ominus(oplus(x, dx), x) - dx) < 1e-10


# -----------------------------------------------------------------------------
def test_R_stays_on_SO3_in_simulation():
    """Τεστ 1β + 1γ στην προσομοίωση: 10 000 βήματα (100 s) με τυχαίες ω."""
    prm = QuadParams()
    x = State(np.zeros(3), np.eye(3), np.zeros(3))
    for _ in range(10_000):
        u = np.array([prm.T_hover, *rng.uniform(-3, 3, 3)])
        x = step_euler(x, u, prm)
    orth = np.linalg.norm(x.R.T @ x.R - np.eye(3))
    det = abs(np.linalg.det(x.R) - 1.0)
    assert orth < 1e-10 and det < 1e-10
    return orth, det


def naive_euler_drift():
    """Σύγκριση (όχι τεστ): R_{k+1} = R_k + dt R_k ω^   — ο «αφελής» Euler."""
    prm = QuadParams()
    R = np.eye(3)
    for _ in range(10_000):
        w = rng.uniform(-3, 3, 3)
        R = R + prm.dt * R @ hat(w)
    return np.linalg.norm(R.T @ R - np.eye(3))


# -----------------------------------------------------------------------------
def test_hover_is_equilibrium():
    """Στην αιώρηση (T = mg, ω = 0, v = 0) το drone ΔΕΝ κινείται — με drag και yaw."""
    prm = params_with_drag()
    xbar, ubar = hover_point(prm, p=(0.2, -0.3, 1.0), yaw=0.7)
    x = xbar
    for _ in range(1000):
        x = step_euler(x, ubar, prm)
    assert np.linalg.norm(ominus(x, xbar)) < 1e-12


# -----------------------------------------------------------------------------
def test_free_fall():
    """T = 0: πέφτει με g.  Ο semi-implicit Euler δίνει ΑΚΡΙΒΩΣ:
         v_N = −g N dt ,     z_N = z0 − g dt² N(N+1)/2
       (η συνεχής λύση z0 − ½ g t² διαφέρει κατά ½ g dt t: σφάλμα 1ης τάξης στο dt)."""
    prm = QuadParams()
    z0, N, dt = 2.0, 50, prm.dt
    x = State(np.array([0.0, 0.0, z0]), np.eye(3), np.zeros(3))
    for _ in range(N):
        x = step_euler(x, np.zeros(4), prm)
    assert np.isclose(x.v[2], -prm.g * N * dt)
    assert np.isclose(x.p[2], z0 - prm.g * dt**2 * N * (N + 1) / 2)
    t = N * dt
    gap = abs(x.p[2] - (z0 - 0.5 * prm.g * t**2))
    assert np.isclose(gap, 0.5 * prm.g * dt * t)
    return gap


# -----------------------------------------------------------------------------
def test_tilt_gives_horizontal_accel():
    """Κλίση α γύρω από τον άξονα y και T = mg / cosα:
         R e3 = (sinα, 0, cosα)  ->  a = (g tanα, 0, 0)
       (κρατάει ύψος, επιταχύνει προς τα εμπρός — η αλυσίδα R -> κλίση -> επιτάχυνση)."""
    prm = QuadParams()
    for alpha in [0.05, 0.2, 0.5]:
        R = Exp(np.array([0.0, alpha, 0.0]))
        a = accel(R, np.zeros(3), prm.T_hover / np.cos(alpha), prm)
        assert np.allclose(a, [prm.g * np.tan(alpha), 0.0, 0.0], atol=1e-12)


def test_roll_sign():
    """Κλίση γύρω από τον x κατά +α (FLU):  R e3 = (0, −sinα, cosα)  ->  a_y < 0."""
    prm = QuadParams()
    R = Exp(np.array([0.2, 0.0, 0.0]))
    a = accel(R, np.zeros(3), prm.T_hover / np.cos(0.2), prm)
    assert a[1] < 0 and abs(a[0]) < 1e-12 and abs(a[2]) < 1e-12


# -----------------------------------------------------------------------------
def test_pure_yaw_does_not_move():
    """ω = (0, 0, ω_z), T = mg: γυρίζει γύρω από τον εαυτό του, R e3 μένει e3, δεν μετακινείται."""
    prm = QuadParams()
    xbar, _ = hover_point(prm)
    x = xbar
    for _ in range(500):
        x = step_euler(x, np.array([prm.T_hover, 0.0, 0.0, 2.0]), prm)
    assert np.allclose(x.R @ E3, E3, atol=1e-12)
    assert np.allclose(x.p, xbar.p, atol=1e-12) and np.allclose(x.v, 0.0, atol=1e-12)
    assert np.isclose(np.arctan2(x.R[1, 0], x.R[0, 0]), np.angle(np.exp(1j * 2.0 * 5.0)))


# -----------------------------------------------------------------------------
def test_drag_opposes_motion():
    """Επίπεδο drone (R = I), T = mg, ταχύτητα v:  a = −D v / m  (φρενάρει).
       Με yaw ψ ο D «γυρίζει» μαζί του: a = −R D Rᵀ v / m."""
    prm = params_with_drag()
    v = np.array([1.0, -0.5, 0.3])
    a = accel(np.eye(3), v, prm.T_hover, prm)
    assert np.allclose(a, -prm.D @ v / prm.m, atol=1e-12)
    assert a @ v < 0                                       # αντίθετα στην κίνηση
    R = Exp(np.array([0.0, 0.0, 0.9]))
    a2 = accel(R, v, prm.T_hover, prm)
    assert np.allclose(a2, -R @ prm.D @ R.T @ v / prm.m, atol=1e-12)


# -----------------------------------------------------------------------------
def test_saturation():
    """Τα όρια εισόδου κόβονται σωστά και το simulate τα εφαρμόζει."""
    prm = QuadParams()
    u = saturate([1.0, 10.0, -10.0, 0.5], prm)
    assert np.allclose(u, [prm.T_max, prm.w_max, -prm.w_max, 0.5])
    xbar, _ = hover_point(prm)
    _, us = simulate(lambda t, x: [-1.0, 0.0, 0.0, 99.0], xbar, prm, N=10)
    assert np.all(us[:, 0] == prm.T_min) and np.all(us[:, 3] == prm.w_max)


# -----------------------------------------------------------------------------
if __name__ == "__main__":
    test_state_oplus_ominus();          print("OK  (x ⊕ Δx) ⊖ x = Δx   στην κατάσταση (p, R, v)")
    orth, det = test_R_stays_on_SO3_in_simulation()
    print(f"OK  1β/1γ μετά από 10 000 βήματα:  |RᵀR − I| = {orth:.1e},  |det R − 1| = {det:.1e}")
    print(f"    (σύγκριση: αφελής Euler R + dt·Rω^ ->  |RᵀR − I| = {naive_euler_drift():.1e})")
    test_hover_is_equilibrium();        print("OK  αιώρηση = ισορροπία (με drag και yaw)")
    gap = test_free_fall();             print(f"OK  ελεύθερη πτώση (απόκλιση από ½gt² μετά από 0.5 s: {gap*1000:.1f} mm = ½·g·dt·t)")
    test_tilt_gives_horizontal_accel(); print("OK  κλίση α  ->  a = (g·tanα, 0, 0)")
    test_roll_sign();                   print("OK  πρόσημο roll (FLU)")
    test_pure_yaw_does_not_move();      print("OK  καθαρό yaw: δεν μετακινείται")
    test_drag_opposes_motion();         print("OK  drag = −R D Rᵀ v / m, φρενάρει")
    test_saturation();                  print("OK  όρια εισόδου")
