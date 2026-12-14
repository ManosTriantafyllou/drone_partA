"""
fly.py — Μέρος Α: ΠΤΗΣΕΙΣ από το laptop (πραγματικό drone ή προσομοίωση).

    python fly.py hover            απογείωση από το πάτωμα -> αιώρηση 10 s στο 1 m -> προσγείωση
    python fly.py step             αιώρηση -> βήμα 0.2 m στο x -> πίσω   (πείραμα «hover + step»)
    python fly.py sysid            πτήση διέγερσης 40 s για SysID (μικρά πλάτη)
    προσθέστε  --sim               για να τρέξει στον truth_sim αντί για το πραγματικό drone

Άλλες επιλογές:  --height 1.0  --time 10  --dx 0.2  --nominal  --uri radio://0/80/2M/E7E7E7E7E7

Ελεγκτής: hover LQR με τις παραμέτρους του params.json (από το identify_from_log.py).
Αν δεν υπάρχει params.json -> «ονομαστική εκτίμηση» (μάζα 32 g, kT = 1): στην πρώτη πτήση
το drone θα «κάθεται» λίγο χαμηλότερα — αναμενόμενο, το διορθώνει το SysID.

ΑΣΦΑΛΕΙΑ (πραγματικό drone):  kill-switch = πλήκτρο «k» ή ΚΕΝΟ ή Ctrl+C
                              geofence, μπαταρία, χάσιμο Lighthouse: αυτόματα (safety.py)
Κάθε πτήση γράφεται στο logs/ (για SysID και γραφήματα: plot_log.py).
"""
import argparse
import os
import sys

import numpy as np

from model import QuadParams, State
from closed_loop import IdentifiedHoverLQR
from safety import SafetyMonitor, KillSwitch
from flight_logger import FlightLogger
from flight import run_flight, MissionRef, step_mission, sinus_mission, ExcitationController
from params_store import load_ident, nominal_guess, DEFAULT_PATH

HERE = os.path.dirname(os.path.abspath(__file__))


def build(args):
    ident, src = (None, "") if args.nominal else load_ident(args.params)
    if ident is None:
        ident, src = nominal_guess(args.mass / 1000.0), f"ονομαστική εκτίμηση (m = {args.mass:.1f} g, kT = 1)"

    if args.mode == "hover":
        mission, t_mission = None, args.time
    elif args.mode == "step":
        mission, t_mission = step_mission(dx=(args.dx, 0.0, 0.0), t_hold=3.0), 9.0
    else:
        mission, t_mission = sinus_mission(amps=(args.amp, 0.8 * args.amp, 0.5 * args.amp)), args.time
    mref = MissionRef(h=args.height, climb=0.3, hold=2.0, mission=mission)
    T = mref.duration(t_mission)

    def make_ctrl(ref):
        c = IdentifiedHoverLQR(ident, ref, compensate=ident.delay > 0, max_pos_err=0.3)
        if args.mode == "sysid":
            c = ExcitationController(c, seed=args.seed, dT=0.03, dW=1.2, ramp=2.0, t_start=mref.t_mission)
        return c
    return ident, src, mref, T, make_ctrl


def main(argv=None):
    ap = argparse.ArgumentParser(description="Πτήσεις Crazyflie (Μέρος Α)")
    ap.add_argument("mode", choices=["hover", "step", "sysid"])
    ap.add_argument("--sim", action="store_true", help="προσομοίωση (truth_sim) αντί για drone")
    ap.add_argument("--height", type=float, default=1.0)
    ap.add_argument("--time", type=float, default=None, help="διάρκεια αποστολής [s]")
    ap.add_argument("--dx", type=float, default=0.2, help="μέγεθος βήματος [m] (step)")
    ap.add_argument("--amp", type=float, default=0.3, help="πλάτος διαδρομών [m] (sysid)")
    ap.add_argument("--mass", type=float, default=32.0, help="μάζα από ζυγαριά [g] (χωρίς params.json)")
    ap.add_argument("--nominal", action="store_true", help="αγνόησε το params.json")
    ap.add_argument("--uri", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--params", default=DEFAULT_PATH, help="αρχείο παραμέτρων (από identify_from_log.py)")
    args = ap.parse_args(argv)
    if args.time is None:
        args.time = 40.0 if args.mode == "sysid" else 10.0

    ident, src, mref, T, make_ctrl = build(args)
    safety = SafetyMonitor(kill=KillSwitch())
    logger = FlightLogger(0.01, note=f"{args.mode}{'_sim' if args.sim else ''}")

    if args.sim:
        from truth_sim import TruthParams
        from drone_interface import SimDrone
        drone = SimDrone(TruthParams(), x0=State(np.array([0.0, 0.0, 0.0]), np.eye(3), np.zeros(3)),
                         seed=args.seed)
    else:
        from crazyflie_drone import CrazyflieDrone
        drone = CrazyflieDrone(cfg={"uri": args.uri} if args.uri else None)

    print(f"Αποστολή: {args.mode}, ύψος {args.height} m, συνολικά ~{T:.0f} s "
          f"({'ΠΡΟΣΟΜΟΙΩΣΗ' if args.sim else 'ΠΡΑΓΜΑΤΙΚΟ DRONE'})")
    print(f"Παράμετροι: {src}")
    print(f"Geofence: x [{safety.fence.lo[0]:.2f}, {safety.fence.hi[0]:.2f}]  "
          f"y [{safety.fence.lo[1]:.2f}, {safety.fence.hi[1]:.2f}]  z ≤ {safety.fence.hi[2]:.2f} m")
    if not args.sim:
        print("\n  KILL-SWITCH: πλήκτρο «k» ή ΚΕΝΟ (ή Ctrl+C).  Δίχτυ κλειστό; Γυαλιά; Κανείς μέσα;")
        try:
            input("  Πάτα Enter για ΑΠΟΓΕΙΩΣΗ (Ctrl+C για ακύρωση) ... ")
        except (KeyboardInterrupt, EOFError):
            print("\nΑκύρωση.")
            return None
        safety.kill.start_keyboard()

    out = run_flight(drone, make_ctrl, mref, T, safety, logger=logger)
    path = logger.save(folder=os.path.join(HERE, "logs")) if len(logger) else None

    lg = out["logger"]
    if len(lg):
        P = np.array(lg.p)
        t = np.array(lg.t)
        hov = (t > mref.t_mission) & (t < mref.t_mission + min(T - mref.t_mission, 10.0))
        if hov.any() and args.mode == "hover":
            dz = P[hov, 2] - mref.h
            print(f"Αιώρηση: μέσο σφάλμα ύψους {100 * dz.mean():+.1f} cm, "
                  f"οριζόντια απόκλιση έως {100 * np.max(np.linalg.norm(P[hov, :2] - mref.hover.p[:2], axis=1)):.1f} cm")
    print(f"Αποτέλεσμα: {out['result']}")
    for e in out["events"]:
        print(f"   [{e[0]:6.2f} s] {e[1]}: {e[2]}")
    if path:
        print(f"Log: {os.path.relpath(path, HERE)}")
    return dict(out, path=path, mission=mref)


if __name__ == "__main__":
    main()
