"""
flight_logger.py — Μέρος Α, Βήμα 9: καταγραφή πτήσης σε αρχείο.

Κάθε βήμα k καταγράφουμε:  τη μέτρηση y_k (p, R, v), την εντολή u_k που στάλθηκε,
την τάση μπαταρίας, αν η μέτρηση ήταν έγκυρη, και την κατάσταση λειτουργίας (FLY / LAND / BLIND).

Αποθήκευση:   .npz (numpy) — ένα αρχείο ανά πτήση, π.χ. logs/2027-01-08_14-32-05_sysid.npz
Ανάγνωση:     load_log(path) -> {dt, t, u, y}   ΑΚΡΙΒΩΣ η μορφή που περιμένει το sysid.identify()
"""
import os
import time

import numpy as np

from model import State


class FlightLogger:
    def __init__(self, dt, note=""):
        self.dt, self.note = dt, note
        self.t, self.u, self.p, self.R, self.v = [], [], [], [], []
        self.vbat, self.valid, self.mode = [], [], []
        self._final = None

    def append(self, r, u, mode):
        """Μέτρηση r (Reading) τη στιγμή t_k και η εντολή u_k που στάλθηκε τότε."""
        self.t.append(r.t)
        self.u.append(np.asarray(u, float))
        self.p.append(r.x.p)
        self.R.append(r.x.R)
        self.v.append(r.x.v)
        self.vbat.append(r.vbat)
        self.valid.append(r.valid)
        self.mode.append(mode)

    def finish(self, r):
        """Η τελευταία μέτρηση (μετά την τελευταία εντολή)."""
        self._final = r

    def __len__(self):
        return len(self.t)

    def save(self, path=None, folder="logs"):
        if path is None:
            os.makedirs(folder, exist_ok=True)
            stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
            path = os.path.join(folder, f"{stamp}{'_' + self.note if self.note else ''}.npz")
        P, Rm, V = list(self.p), list(self.R), list(self.v)
        if self._final is not None:
            P.append(self._final.x.p)
            Rm.append(self._final.x.R)
            V.append(self._final.x.v)
        np.savez_compressed(path, dt=self.dt, note=self.note, t=np.array(self.t), u=np.array(self.u),
                            p=np.array(P), R=np.array(Rm), v=np.array(V), vbat=np.array(self.vbat),
                            valid=np.array(self.valid), mode=np.array(self.mode))
        return path


def load_log(path, only_mode="FLY", min_z=0.3):
    """
    Διαβάζει ένα .npz και επιστρέφει το λεξικό που περιμένει το sysid:
        {dt, t (N,), u (N, 4), y (N+1 μετρήσεις ως State), vbat, valid, mode}
    only_mode: κρατάει το ΜΕΓΑΛΥΤΕΡΟ συνεχές κομμάτι με αυτό το mode και έγκυρες μετρήσεις
               (το SysID δεν πρέπει να δει προσγείωση, «τυφλές» στιγμές κ.λπ.).
    min_z:     ... και ύψος > min_z (όχι το πάτωμα, όχι το «ground effect» κοντά σε αυτό).
    """
    d = np.load(path, allow_pickle=False)
    t, u, P, Rm, V = d["t"], d["u"], d["p"], d["R"], d["v"]
    mode, valid = d["mode"], d["valid"]
    N = len(t)
    keep = np.ones(N, bool) if only_mode is None else (mode == only_mode) & valid
    if min_z is not None:
        keep &= P[:N, 2] > min_z
    # μεγαλύτερο συνεχές κομμάτι
    best, cur = (0, 0), None
    for k in range(N + 1):
        if k < N and keep[k]:
            cur = k if cur is None else cur
        elif cur is not None:
            if k - cur > best[1] - best[0]:
                best = (cur, k)
            cur = None
    a, b = best
    y = [State(P[k], Rm[k], V[k]) for k in range(a, min(b + 1, len(P)))]
    return dict(dt=float(d["dt"]), t=t[a:b], u=u[a:b], y=y, vbat=d["vbat"][a:b],
                valid=valid[a:b], mode=mode[a:b], note=str(d["note"]))
