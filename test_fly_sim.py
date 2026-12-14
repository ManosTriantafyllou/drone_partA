"""
test_fly_sim.py — ΟΛΗ η διαδικασία του εργαστηρίου, στην προσομοίωση, με τα ΙΔΙΑ scripts:

    fly.py hover   (χωρίς params.json)      -> το drone «κάθεται» χαμηλά
    fly.py sysid   ×2                        -> logs
    identify_from_log.py  (+ held-out)       -> params.json
    fly.py hover   (με params.json)          -> σωστό ύψος
    fly.py step                              -> βήμα θέσης

Τρέξτε:   python test_fly_sim.py        (~1–2 λεπτά)
"""
import contextlib
import io
import os
import tempfile

import numpy as np

import fly
import identify_from_log


def quiet(f, *a):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        r = f(*a)
    return r, buf.getvalue()


def hover_dz(out):
    t, P = np.array(out["logger"].t), np.array(out["logger"].p)
    m = out["mission"]
    sel = (t > m.t_mission + 1) & (t < m.t_mission + 9)
    return P[sel, 2].mean() - m.h


def main():
    params = os.path.join(tempfile.mkdtemp(), "params.json")
    o, _ = quiet(fly.main, ["hover", "--sim", "--params", params, "--mass", "35.5"])
    assert o["result"] == "LANDED"
    dz0 = hover_dz(o)
    print(f"OK  1. hover χωρίς SysID (μάζα από ζυγαριά, kT = 1): {o['result']}, μέσο σφάλμα ύψους {100 * dz0:+.1f} cm")
    o1, _ = quiet(fly.main, ["sysid", "--sim", "--params", params, "--mass", "35.5", "--seed", "0"])
    o2, _ = quiet(fly.main, ["sysid", "--sim", "--params", params, "--mass", "35.5", "--seed", "5"])
    assert o1["result"] == o2["result"] == "LANDED"
    print(f"OK  2. δύο πτήσεις SysID: {os.path.basename(o1['path'])}, {os.path.basename(o2['path'])}")
    ident, txt = quiet(identify_from_log.main, [o1["path"], "--mass", "35.5", "--heldout", o2["path"],
                                                "--out", params])
    print("OK  3. identify_from_log.py:")
    print("\n".join("      " + l for l in txt.strip().splitlines()[1:]))
    assert abs(ident.delay - 0.020) < 0.0015 and "ΠΡΟΣΟΧΗ" not in txt
    o, txt = quiet(fly.main, ["hover", "--sim", "--params", params])
    dz1 = hover_dz(o)
    assert o["result"] == "LANDED" and abs(dz1) < 0.01 and abs(dz0) > 2 * abs(dz1) + 0.01
    print(f"OK  4. hover ΜΕ params.json: μέσο σφάλμα ύψους {100 * dz1:+.1f} cm  (ήταν {100 * dz0:+.1f} cm)")
    o, _ = quiet(fly.main, ["step", "--sim", "--params", params])
    assert o["result"] == "LANDED"
    print(f"OK  5. step: {o['result']}")


if __name__ == "__main__":
    main()
