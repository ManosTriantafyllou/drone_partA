"""
preflight_check.py — έλεγχος ΠΡΙΝ την πτήση.  ΔΕΝ γυρίζει ΚΑΝΕΝΑ μοτέρ (μόνο διαβάζει).

    python preflight_check.py                 # scan στη διεύθυνση E7E7E7E7E7
    python preflight_check.py radio://0/80/2M/E7E7E7E7E7    # συγκεκριμένο URI

Ελέγχει με τη σειρά:
  1. Crazyradio στο laptop
  2. Scan -> URI του drone
  3. Σύνδεση: firmware, εκτιμητής, decks (Lighthouse;)
  4. Μπαταρία
  5. Θέση από το Lighthouse για 3 s (αλλάζει; είναι λογική;)
"""
import sys
import time

OK, BAD, WARN = "✓", "✗", "!"
report = []


def head(t):
    print("\n" + "=" * 64 + f"\n {t}\n" + "=" * 64, flush=True)


def note(mark, text):
    print(f"  {mark} {text}", flush=True)
    report.append((mark, text))


def main():
    try:
        import cflib.crtp
        from cflib.crazyflie import Crazyflie
        from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
        from cflib.crazyflie.log import LogConfig
        from cflib.crazyflie.syncLogger import SyncLogger
    except Exception as e:
        note(BAD, f"Δεν φορτώνει το cflib ({e}). Τρέχεις με τον interpreter του .venv;")
        return
    cflib.crtp.init_drivers()

    # ------------------------------------------------------------------ 1
    head("1. Crazyradio")
    devs = None
    try:
        from cflib.drivers.crazyradio import _find_devices
        devs = _find_devices()
    except Exception as e:
        print(f"  (δεν μπόρεσα να ρωτήσω το USB απευθείας: {e.__class__.__name__})")
    if devs is not None:
        if len(devs) == 0:
            note(BAD, "Δεν βρέθηκε Crazyradio. Βάλ' το στο hub (ή σε άλλη θύρα) και ξανατρέξε.")
            return
        note(OK, f"Βρέθηκε Crazyradio ({len(devs)} συσκευή)")

    # ------------------------------------------------------------------ 2
    head("2. Scan για drones")
    uri = sys.argv[1] if len(sys.argv) > 1 else None
    if uri:
        note(OK, f"Χρησιμοποιώ το URI που έδωσες: {uri}")
    else:
        try:
            found = cflib.crtp.scan_interfaces()
        except Exception as e:
            note(BAD, f"Το scan απέτυχε: {e}")
            return
        uris = [f[0] for f in found if str(f[0]).startswith("radio")]
        if not uris:
            note(BAD, "Δεν βρέθηκε drone. Είναι αναμμένο (ON/OFF, LED αναβοσβήνει) με μπαταρία;")
            print("     Αν το εργαστήριο έχει άλλη διεύθυνση, τρέξε: python preflight_check.py <URI>")
            return
        for u in uris:
            print(f"     βρέθηκε: {u}")
        uri = uris[0]
        note(OK, f"URI του drone: {uri}")

    # ------------------------------------------------------------------ 3
    head("3. Σύνδεση")
    try:
        with SyncCrazyflie(uri, cf=Crazyflie(rw_cache="./cache")) as scf:
            cf = scf.cf
            note(OK, "Συνδέθηκε")

            def param(name):
                try:
                    return cf.param.get_value(name)
                except Exception:
                    return None

            r0, r1, mod = param("firmware.revision0"), param("firmware.revision1"), param("firmware.modified")
            if r0 is not None:
                print(f"     firmware revision: {int(r0):08x}{int(r1 or 0):04x}  modified={mod}")
            est = param("stabilizer.estimator")
            print(f"     stabilizer.estimator = {est}  (2 = Kalman)")

            decks = {"deck.bcLighthouse4": "Lighthouse", "deck.bcFlow2": "Flow v2",
                     "deck.bcZRanger2": "Z-ranger v2", "deck.bcAI": "AI deck"}
            lh = None
            for name, label in decks.items():
                v = param(name)
                if v is not None and str(v) not in ("0", "0.0"):
                    print(f"     deck: {label}")
                if name == "deck.bcLighthouse4":
                    lh = v
            if lh is None:
                note(WARN, "Δεν μπόρεσα να διαβάσω αν υπάρχει Lighthouse deck")
            elif str(lh) in ("0", "0.0"):
                note(BAD, "ΔΕΝ υπάρχει Lighthouse deck -> χωρίς θέση. ΜΗΝ πετάξεις με fly.py.")
            else:
                note(OK, "Lighthouse deck: υπάρχει")

            # ---------------------------------------------------------- 4 + 5
            head("4-5. Μπαταρία και θέση (3 s, κράτα το drone ακίνητο ή κούνησέ το λίγο)")
            toc = cf.log.toc
            want = ["pm.vbat", "stateEstimate.x", "stateEstimate.y", "stateEstimate.z",
                    "lighthouse.bsActive"]
            have = [v for v in want if toc.get_element_by_complete_name(v) is not None]
            lg = LogConfig(name="pre", period_in_ms=100)
            for v in have:
                lg.add_variable(v)
            rows = []
            with SyncLogger(scf, lg) as logger:
                t0 = time.time()
                for entry in logger:
                    d = entry[1]
                    rows.append(d)
                    if len(rows) % 5 == 1:
                        bs = d.get("lighthouse.bsActive")
                        bs_txt = f"  base stations ενεργές: {bin(int(bs)).count('1')}" if bs is not None else ""
                        print(f"     vbat={d.get('pm.vbat', float('nan')):.2f} V   "
                              f"x={d.get('stateEstimate.x', 0):+.2f}  y={d.get('stateEstimate.y', 0):+.2f}  "
                              f"z={d.get('stateEstimate.z', 0):+.2f}{bs_txt}", flush=True)
                    if time.time() - t0 > 3.0:
                        break

            vb = [r["pm.vbat"] for r in rows if "pm.vbat" in r]
            if vb:
                v = sum(vb) / len(vb)
                if v >= 3.9:
                    note(OK, f"Μπαταρία {v:.2f} V")
                elif v >= 3.5:
                    note(WARN, f"Μπαταρία {v:.2f} V — φόρτισε πριν την πτήση (θέλουμε > 3.9 V)")
                else:
                    note(BAD, f"Μπαταρία {v:.2f} V — πολύ χαμηλή (ή το drone είναι στο USB χωρίς μπαταρία)")

            if "lighthouse.bsActive" in have and rows:
                n = max(bin(int(r.get("lighthouse.bsActive", 0))).count("1") for r in rows)
                (note(OK, f"Βλέπει {n} base stations") if n >= 2
                 else note(BAD, f"Βλέπει {n} base stations -> χωρίς αξιόπιστη θέση"))

            if rows and "stateEstimate.x" in have:
                import math
                xs = [(r["stateEstimate.x"], r["stateEstimate.y"], r["stateEstimate.z"]) for r in rows]
                spread = max(math.dist(a, xs[0]) for a in xs)
                if all(abs(c) < 1e-3 for c in xs[-1]):
                    note(WARN, "Η θέση είναι ακριβώς (0,0,0): μάλλον δεν υπάρχει μέτρηση θέσης (Lighthouse)")
                else:
                    note(OK, f"Θέση τώρα: ({xs[-1][0]:+.2f}, {xs[-1][1]:+.2f}, {xs[-1][2]:+.2f}) m,"
                             f" μετακίνηση σε 3 s: {100 * spread:.1f} cm")
    except Exception as e:
        note(BAD, f"Η σύνδεση απέτυχε: {e}. Είναι ανοιχτό το cfclient; (κλείσ' το — ένα πρόγραμμα τη φορά)")


if __name__ == "__main__":
    print("preflight_check — ΜΟΝΟ ανάγνωση, κανένα μοτέρ δεν γυρίζει.")
    main()
    head("ΣΥΝΟΨΗ")
    for m, t in report:
        print(f"  {m} {t}")
    bad = any(m == BAD for m, _ in report)
    print("\n  -> " + ("ΥΠΑΡΧΕΙ ΠΡΟΒΛΗΜΑ: μην πετάξεις ακόμα." if bad else
                       "Όλα εντάξει για το επόμενο βήμα: python ground_check.py frames"))
