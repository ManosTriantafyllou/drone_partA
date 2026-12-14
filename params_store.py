"""
params_store.py — αποθήκευση / φόρτωση των αναγνωρισμένων παραμέτρων (params.json).

Το identify_from_log.py ΓΡΑΦΕΙ το params.json, το fly.py το ΔΙΑΒΑΖΕΙ.
Αν δεν υπάρχει ακόμα (πρώτη πτήση, πριν το SysID): «ονομαστική εκτίμηση».
"""
import json
import os
import time

import numpy as np

from sysid import Identified

DEFAULT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "params.json")


def nominal_guess(m=0.032):
    """Πριν το SysID: μάζα από τη ζυγαριά, kT = 1 (σε κάθε τάση), χωρίς drag / lag / καθυστέρηση."""
    return Identified(m=m, kT0=1.0, kT_sag=0.0, D=np.zeros((3, 3)), tau_w=0.0, tau_T=0.0, delay=0.0)


def save_ident(ident: Identified, path=DEFAULT_PATH, source=""):
    d = dict(m=ident.m, kT0=ident.kT0, kT_sag=ident.kT_sag, D_diag=np.diag(ident.D).tolist(),
             tau_w=ident.tau_w, tau_T=ident.tau_T, delay=ident.delay,
             kT_V=ident.kT_V, V_ref=ident.V_ref,
             source=source, saved=time.strftime("%Y-%m-%d %H:%M:%S"))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=2, ensure_ascii=False)
    return path


def load_ident(path=DEFAULT_PATH):
    """Επιστρέφει (Identified, περιγραφή) ή (None, '') αν δεν υπάρχει αρχείο."""
    if not os.path.exists(path):
        return None, ""
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    ident = Identified(m=d["m"], kT0=d["kT0"], kT_sag=d["kT_sag"], D=np.diag(d["D_diag"]),
                       tau_w=d["tau_w"], tau_T=d["tau_T"], delay=d["delay"],
                       kT_V=d.get("kT_V", 0.0), V_ref=d.get("V_ref", 3.8))     # (παλιά αρχεία: χωρίς τάση)
    return ident, f"{os.path.basename(path)} ({d.get('saved', '')}, από {d.get('source', '?')})"
