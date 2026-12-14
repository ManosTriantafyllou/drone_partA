"""
identify_from_log.py — SysID από ΠΡΑΓΜΑΤΙΚΑ (ή προσομοιωμένα) logs πτήσης.

    python identify_from_log.py logs/2027-01-08_14-32-05_sysid.npz --mass 34.6
    python identify_from_log.py logs/<sysid>.npz --mass 34.6 --heldout logs/<άλλη_πτήση>.npz

  --mass     η μάζα από τη ζυγαριά σε γραμμάρια (με μπαταρία, deck, guards)
  --heldout  ΑΛΛΗ πτήση για έλεγχο: open-loop πρόβλεψη 0.5 s, αναγνωρισμένο vs ονομαστικό
Γράφει το params.json, που το διαβάζει μετά αυτόματα το fly.py.
"""
import argparse

import numpy as np

from flight_logger import load_log
from sysid import identify, identify_rates, report, rollout_errors
from params_store import save_ident, DEFAULT_PATH


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--mass", type=float, required=True, help="μάζα από ζυγαριά [g]")
    ap.add_argument("--heldout", default=None)
    ap.add_argument("--out", default=DEFAULT_PATH)
    a = ap.parse_args(argv)

    log = load_log(a.log)
    n = len(log["u"])
    print(f"Log: {a.log}  ->  {n} βήματα ({n * log['dt']:.1f} s) σε πτήση πάνω από 0.3 m")
    if n < 1500:
        print("ΠΡΟΣΟΧΗ: λιγότερο από 15 s δεδομένων — η εκτίμηση θα είναι αβέβαιη.")
    ident = identify(log, a.mass / 1000.0)
    print(report(ident))
    # Έλεγχος λογικότητας: η εκφώνηση λέει καθυστέρηση ασυρμάτου 15–30 ms.  Αν το Δ βγει ~0 ή στο
    # άκρο του πλέγματος, συνήθως η διέγερση δεν ήταν αρκετή για να ξεχωρίσει καθυστέρηση από lag.
    rot = identify_rates(log)
    edge_d = ident.delay < 0.005 or ident.delay >= rot["delays"][-1] - 1e-9
    edge_t = ident.tau_w <= rot["taus"][0] + 1e-9 or ident.tau_w >= rot["taus"][-1] - 1e-9
    if edge_d or edge_t:
        print("ΠΡΟΣΟΧΗ: το Δ ή το τ_ω βγήκε στο άκρο / κοντά στο 0 -> πιθανότατα η διέγερση δεν ήταν")
        print("         αρκετή για να ξεχωρίσουν η καθυστέρηση από το lag.  Κάντε πτήση SysID με πιο")
        print("         απότομα σκαλοπάτια στην ω ή μεγαλύτερη διάρκεια, και ελέγξτε με --heldout.")
    print(f"    ώση αιώρησης (εντολή) = m g / kT0 = {ident.m * 9.81 / ident.kT0:.3f} N")
    if a.heldout:
        e_id, e_nom = rollout_errors(load_log(a.heldout), ident)
        print(f"Held-out ({a.heldout}): σφάλμα θέσης μετά από 0.5 s open-loop")
        print(f"    αναγνωρισμένο {100 * e_id:.1f} cm   vs   ονομαστικό {100 * e_nom:.1f} cm")
    path = save_ident(ident, a.out, source=a.log)
    print(f"Αποθηκεύτηκε: {path}")
    return ident


if __name__ == "__main__":
    main()
