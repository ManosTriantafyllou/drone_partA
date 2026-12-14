"""
identify_from_log.py — SysID από ΠΡΑΓΜΑΤΙΚΑ (ή προσομοιωμένα) logs πτήσης + γραφήματα επαλήθευσης.

    python identify_from_log.py logs/<sysid>.npz --mass 34.6
    python identify_from_log.py logs/<sysid>.npz --mass 34.6 --heldout logs/<άλλη_πτήση>.npz
    python identify_from_log.py logs/<sysid>.npz --mass 34.6 --heldout logs/<άλλη>.npz \
                                --calib logs/<μισή_μπαταρία>.npz logs/<χαμηλή_μπαταρία>.npz

  --mass     η μάζα από τη ζυγαριά σε γραμμάρια (με μπαταρία, deck, guards)
  --heldout  ΑΛΛΗ πτήση (ή πτήσεις) για έλεγχο: open-loop πρόβλεψη 0.5 s, αναγνωρισμένο vs ονομαστικό
  --calib    επιπλέον πτήσεις σε ΑΛΛΑ επίπεδα μπαταρίας για τη βαθμονόμηση ώσης–τάσης kT(V)
             (όλες οι πτήσεις — κύρια, held-out, calib — μπαίνουν στη βαθμονόμηση)
  --fig      πού να σωθεί το γράφημα (default: δίπλα στο log, sysid_<όνομα>.png)

Γράφει το params.json, που το διαβάζει μετά αυτόματα το fly.py.

Το γράφημα επαλήθευσης έχει 6 μέρη:
  (α) κόστος J(Δ, τ_ω)        — πόσο «καθαρό» είναι το ελάχιστο της περιστροφής
  (β) κόστος J(τ_T)           — το ίδιο για τη μεταφορά
  (γ) βαθμονόμηση kT(V)       — σημεία (V, kT) από παράθυρα 1 s και η ευθεία
  (δ, ε) open-loop πρόβλεψη 1 s στη held-out πτήση (x και z): μέτρηση / αναγνωρισμένο / ονομαστικό
  (στ) σφάλμα θέσης μετά από 0.5 s σε ΟΛΑ τα παράθυρα της held-out πτήσης
"""
import argparse
import os

import numpy as np

from flight_logger import load_log
from sysid import (identify, identify_rates, identify_translation, report, rollout, rollout_errors,
                   calibrate_kT_V, kT_points, smooth_vbat)
from params_store import save_ident, DEFAULT_PATH


def rollout_series(log, ident, H=50, every=50):
    """Σφάλμα θέσης στο τέλος κάθε open-loop rollout (H βήματα): (χρόνοι, αναγν., ονομ.)."""
    N = len(log["u"])
    ts, ei, en = [], [], []
    for k0 in range(every, N - H, every):
        Pm, Pi, Pn = rollout(log, ident, k0, H)
        ts.append(k0 * log["dt"])
        ei.append(np.linalg.norm(Pi[-1] - Pm[-1]))
        en.append(np.linalg.norm(Pn[-1] - Pm[-1]))
    return np.array(ts), np.array(ei), np.array(en)


def plot_validation(log, ident, path, heldout=None, cal_pts=None, title=""):
    """Το γράφημα επαλήθευσης (6 μέρη) — βλ. την αρχή του αρχείου."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    val = heldout if heldout is not None else log
    val_name = "held-out πτήση" if heldout is not None else "ΙΔΙΑ πτήση (δώστε --heldout!)"
    fig = plt.figure(figsize=(15, 8))

    # (α) J(Δ, τ_ω)
    rot = identify_rates(log)
    ax = fig.add_subplot(2, 3, 1)
    Jn = np.log10(rot["J"] / rot["J"].min())
    cs = ax.contourf(1e3 * rot["taus"], 1e3 * rot["delays"], Jn, levels=20, cmap="viridis")
    ax.plot(1e3 * ident.tau_w, 1e3 * ident.delay, "wx", ms=10, mew=2, label="εκτίμηση")
    ax.set_xlabel("τ_ω [ms]")
    ax.set_ylabel("Δ [ms]")
    ax.set_title("(α) κόστος log₁₀ J(Δ, τ_ω) / J_min")
    ax.legend(loc="upper right", fontsize=8)
    fig.colorbar(cs, ax=ax)

    # (β) J(τ_T)
    tr = identify_translation(log, ident.m, ident.delay)
    ax = fig.add_subplot(2, 3, 2)
    ax.plot(1e3 * tr["taus"], tr["Js"] / tr["Js"].min())
    ax.axvline(1e3 * ident.tau_T, c="k", ls=":", label=f"εκτίμηση {1e3 * ident.tau_T:.1f} ms")
    ax.set_xlabel("τ_T [ms]")
    ax.set_ylabel("J / J_min")
    ax.set_title("(β) κόστος μεταφοράς ως προς τ_T")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    # (γ) βαθμονόμηση ώσης–τάσης
    ax = fig.add_subplot(2, 3, 3)
    Vp, kp = cal_pts if cal_pts is not None else kT_points(log, ident)
    if len(Vp):
        ax.plot(Vp, kp, "k.", ms=4, label="σημεία (παράθυρα 1 s)")
        Vg = np.linspace(min(Vp.min(), ident.V_ref) - 0.03, max(Vp.max(), ident.V_ref) + 0.03, 50)
        ax.plot(Vg, [ident.kT(0, v) for v in Vg], "C1", lw=2,
                label=f"kT(V) = {ident.kT0:.3f} + {ident.kT_V:.3f}·(V − {ident.V_ref:.2f})")
    ax.set_xlabel("τάση μπαταρίας V [V]")
    ax.set_ylabel("kT = T_πραγμ. / T_εντολή")
    ax.set_title("(γ) βαθμονόμηση ώσης ως προς την τάση")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    # (δ, ε) ένα rollout 1 s
    N = len(val["u"])
    H = min(100, N // 3)
    k0 = N // 2
    Pm, Pi, Pn = rollout(val, ident, k0, H)
    t = np.arange(H + 1) * val["dt"]
    for j, (lab, idx) in enumerate([("x", 0), ("z", 2)]):
        ax = fig.add_subplot(2, 3, 4 + j)
        ax.plot(t, Pm[:, idx], "k.", ms=3, label=f"μέτρηση ({val_name})")
        ax.plot(t, Pi[:, idx], "C1", lw=2, label="αναγνωρισμένο μοντέλο")
        ax.plot(t, Pn[:, idx], "C0--", lw=2, label="ονομαστικό μοντέλο")
        ax.set_xlabel(f"t [s] από t₀ = {k0 * val['dt']:.1f} s")
        ax.set_ylabel(f"{lab} [m]")
        ax.set_title(f"({'δ' if j == 0 else 'ε'}) open-loop πρόβλεψη 1 s: {lab}")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    # (στ) σφάλμα 0.5 s σε όλα τα παράθυρα
    ts, ei, en = rollout_series(val, ident)
    ax = fig.add_subplot(2, 3, 6)
    ax.plot(ts, 100 * en, "C0.", ms=5, label=f"ονομαστικό (RMS {100 * np.sqrt(np.mean(en**2)):.1f} cm)")
    ax.plot(ts, 100 * ei, "C1.", ms=5, label=f"αναγνωρισμένο (RMS {100 * np.sqrt(np.mean(ei**2)):.1f} cm)")
    ax.set_xlabel("t₀ [s] (αρχή κάθε rollout)")
    ax.set_ylabel("σφάλμα θέσης μετά από 0.5 s [cm]")
    ax.set_title(f"(στ) open-loop σφάλμα σε όλη τη {val_name}")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--mass", type=float, required=True, help="μάζα από ζυγαριά [g]")
    ap.add_argument("--heldout", nargs="*", default=[])
    ap.add_argument("--calib", nargs="*", default=[], help="πτήσεις σε άλλα επίπεδα μπαταρίας")
    ap.add_argument("--out", default=DEFAULT_PATH)
    ap.add_argument("--fig", default=None)
    ap.add_argument("--no-plot", action="store_true")
    a = ap.parse_args(argv)

    log = load_log(a.log)
    n = len(log["u"])
    print(f"Log: {a.log}  ->  {n} βήματα ({n * log['dt']:.1f} s) σε πτήση πάνω από 0.3 m")
    if n < 1500:
        print("ΠΡΟΣΟΧΗ: λιγότερο από 15 s δεδομένων — η εκτίμηση θα είναι αβέβαιη.")
    ident = identify(log, a.mass / 1000.0)

    # --- βαθμονόμηση ώσης–τάσης από όλες τις πτήσεις ---------------------------
    held = [load_log(p) for p in a.heldout]
    calib = [load_log(p) for p in a.calib]
    all_logs = [log] + held + calib
    cal_pts = None
    if len(all_logs) > 1:
        cal, Vc, kc = calibrate_kT_V(all_logs, ident)
        span = np.ptp(Vc) if len(Vc) else 0.0
        if span >= 0.15:
            ident, cal_pts = cal, (Vc, kc)
            print(f"Βαθμονόμηση ώσης–τάσης από {len(all_logs)} πτήσεις (εύρος τάσης {span:.2f} V): "
                  f"kT(V) = {ident.kT0:.3f} + {ident.kT_V:.3f}·(V − {ident.V_ref:.2f})")
        else:
            cal_pts = (Vc, kc)
            print(f"(Βαθμονόμηση kT(V): οι πτήσεις έχουν μικρό εύρος τάσης {span:.2f} V — κρατάω την εκτίμηση "
                  f"της κύριας πτήσης.  Για καλή κλίση: πτήσεις με γεμάτη / μισή / χαμηλή μπαταρία, --calib.)")
    vb = log.get("vbat")
    if vb is not None and len(vb) and np.ptp(smooth_vbat(vb)) < 0.15 and cal_pts is None:
        print("Σημείωση: σε μία πτήση η τάση αλλάζει λίγο -> το kT στην τάση της πτήσης είναι αξιόπιστο,")
        print("          η ΚΛΙΣΗ dkT/dV όχι.  Προσθέστε --calib με πτήσεις σε άλλα επίπεδα μπαταρίας.")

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
    print(f"    ώση αιώρησης (εντολή) = m g / kT(V_ref) = {ident.m * 9.81 / ident.kT0:.3f} N "
          f"στα {ident.V_ref:.2f} V")
    for p, lg in zip(a.heldout, held):
        e_id, e_nom = rollout_errors(lg, ident)
        print(f"Held-out ({p}): σφάλμα θέσης μετά από 0.5 s open-loop")
        print(f"    αναγνωρισμένο {100 * e_id:.1f} cm   vs   ονομαστικό {100 * e_nom:.1f} cm")
    path = save_ident(ident, a.out, source=a.log)
    print(f"Αποθηκεύτηκε: {path}")

    if not a.no_plot:
        try:
            fig = a.fig or os.path.join(os.path.dirname(os.path.abspath(a.log)),
                                        "sysid_" + os.path.basename(a.log).replace(".npz", ".png"))
            plot_validation(log, ident, fig, heldout=held[0] if held else None, cal_pts=cal_pts,
                            title=f"SysID: {os.path.basename(a.log)}"
                                  + (f"   |   held-out: {os.path.basename(a.heldout[0])}" if held else ""))
            print(f"Γράφημα επαλήθευσης: {fig}")
        except ImportError:
            print("(χωρίς matplotlib: δεν φτιάχτηκε γράφημα)")
    return ident


if __name__ == "__main__":
    main()
