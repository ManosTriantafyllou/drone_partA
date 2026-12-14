"""
ground_check.py — Μέρος Α, Βήμα 9: έλεγχοι στο ΕΔΑΦΟΣ, με τα μοτέρ ΣΒΗΣΤΑ.

    python ground_check.py frames          # κρατάτε το drone στο χέρι και το κινείτε
    python ground_check.py shadow          # ο ελεγκτής τρέχει, οι εντολές ΜΟΝΟ τυπώνονται
    python ground_check.py frames --sim    # ίδια έξοδος από την προσομοίωση (για να δείτε τι περιμένετε)

FRAMES — τι πρέπει να δείτε (σύμβαση: κόσμος z πάνω, σώμα x μπροστά / y αριστερά / z πάνω):
    κινείτε το drone ΜΠΡΟΣΤΑ (εκεί που «κοιτάει» το x του κόσμου)  ->  x αυξάνεται
    το σηκώνετε                                                    ->  z αυξάνεται
    γέρνετε τη ΜΥΤΗ ΚΑΤΩ                                           ->  pitch ΘΕΤΙΚΟ
    γέρνετε προς τα ΔΕΞΙΑ (κατεβαίνει η δεξιά πλευρά)              ->  roll  ΘΕΤΙΚΟ
    το στρίβετε ΑΡΙΣΤΕΡΑ (αντίθετα από τους δείκτες, από πάνω)    ->  yaw   αυξάνεται
SHADOW — με το drone στο χέρι στο ύψος-στόχο (1 m):
    το ΚΑΤΕΒΑΖΕΤΕ          ->  T αυξάνεται
    γέρνετε τη μύτη κάτω   ->  ωy ΑΡΝΗΤΙΚΟ (ο ελεγκτής «θέλει» να σηκώσει τη μύτη)
Αν κάτι από αυτά είναι ανάποδα: ΣΤΑΜΑΤΗΣΤΕ — λάθος frame ή πρόσημο. Μην πετάξετε.
"""
import argparse
import time

import numpy as np

from so3 import R_to_rpy_deg
from model import QuadParams, hover_point
from safety import SafetyMonitor


def frames(drone, seconds):
    drone.connect()
    print("   t      x      y      z   |  roll  pitch    yaw  |  vbat  έγκυρο")
    t_end = time.perf_counter() + seconds
    try:
        while time.perf_counter() < t_end:
            r = drone.read()
            rp = R_to_rpy_deg(r.x.R)
            print(f"{r.t:5.1f}  {r.x.p[0]:+.2f}  {r.x.p[1]:+.2f}  {r.x.p[2]:+.2f}  | "
                  f"{rp[0]:+5.1f} {rp[1]:+6.1f} {rp[2]:+6.1f}  | {r.vbat:.2f}  {'ναι' if r.valid else 'ΟΧΙ'}")
            if drone.realtime:
                time.sleep(0.2)
            else:
                for _ in range(20):
                    drone.send([drone.tp.m * drone.tp.g / drone.tp.kT0, 0, 0, 0])
    finally:
        drone.close()


def shadow(drone, controller, seconds):
    safety = SafetyMonitor()
    drone.connect()
    r = drone.read()
    print("preflight:", safety.preflight(r) or "OK")
    print("   t   |  T_cmd [N]    ωx     ωy     ωz  [rad/s] | ασφάλεια")
    t_end = time.perf_counter() + seconds
    k = 0
    try:
        while time.perf_counter() < t_end:
            r = drone.read()
            act = safety.check(r, drone.dt)
            u = controller(r.t, r.x)
            if not drone.realtime:
                drone.send(u)
            if k % 20 == 0:
                print(f"{r.t:5.1f} |  {u[0]:.3f}   {u[1]:+6.2f} {u[2]:+6.2f} {u[3]:+6.2f}        | {act}")
            k += 1
            if drone.realtime:
                time.sleep(drone.dt)
    finally:
        drone.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["frames", "shadow"])
    ap.add_argument("--sim", action="store_true", help="προσομοίωση αντί για πραγματικό drone")
    ap.add_argument("--seconds", type=float, default=30.0)
    a = ap.parse_args()
    if a.sim:
        from drone_interface import SimDrone
        drone = SimDrone()
        secs = min(a.seconds, 3.0)
    else:
        from crazyflie_drone import CrazyflieDrone
        drone = CrazyflieDrone(shadow=True)          # ΠΟΤΕ δεν στέλνει εντολές στα μοτέρ
        secs = a.seconds
    if a.mode == "frames":
        frames(drone, secs)
    else:
        from closed_loop import NominalHoverLQR
        xbar, _ = hover_point(QuadParams())
        shadow(drone, NominalHoverLQR(lambda t: xbar), secs)
