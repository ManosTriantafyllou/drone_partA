"""
evaluate_flights.py — αξιολόγηση ΠΟΛΛΩΝ πτήσεων (π.χ. οι 5 πτήσεις της αναφοράς).

    python evaluate_flights.py logs/a.npz logs/b.npz logs/c.npz ...
    python evaluate_flights.py logs/*.npz --names hover1 hover2 step1 step2 sysid --out eval

Για κάθε πτήση (μόνο το κομμάτι FLY, μετά την απογείωση):
    RMSE θέσης       sqrt(mean ‖p − p_ref‖²)                [cm]   (+ ανά άξονα x, y, z)
    μέγιστο σφάλμα θέσης                                      [cm]
    σφάλμα στάσης    ‖Log(R_refᵀ R)‖                         [deg]  (RMSE και μέγιστο)
    μέγιστη κλίση    arccos(R₃₃)                              [deg]
    χρόνος υπολογισμού του ελεγκτή (μέσος, 95 %, μέγιστος)     [ms]   (πόσο «χωράει» στα 10 ms)
    τάση μπαταρίας αρχή → τέλος, βήματα BLIND, διάρκεια

Βγάζει:
    <out>_flights.png   μία γραμμή ανά πτήση: θέση vs στόχος (x, y, z) | σφάλματα | χρόνος υπολογισμού
    <out>_summary.png   σύγκριση όλων των πτήσεων (ραβδογράμματα)
    <out>.csv           ο πίνακας με όλους τους αριθμούς (για την αναφορά)

Τα logs πρέπει να έχουν στόχο (p_ref, R_ref) — όλα όσα γράφει ο logger από εδώ και πέρα.
Παλιά logs χωρίς στόχο: δίνονται μόνο κλίση, χρόνος, μπαταρία.
"""
import argparse
import csv
import os

import numpy as np

from so3 import Log
from flight_logger import load_flight


def eval_start(d, t_from=None):
    """Από πού ξεκινά η αξιολόγηση: μετά την απογείωση (όταν ο στόχος φτάσει για πρώτη φορά
    στο ύψος πτήσης) — ή από t_from [s] αν δοθεί."""
    t = d["t"]
    if t_from is not None:
        return int(np.searchsorted(t, t_from))
    if not d["has_ref"]:
        return 0
    z = d["p_ref"][:, 2]
    ok = np.isfinite(z) & (d["mode"] == "FLY")            # (η προσγείωση ξεκινά από το τρέχον ύψος)
    if not ok.any():
        return 0
    zmax = np.max(z[ok])
    return int(np.argmax(ok & (z >= zmax - 1e-6)))


def evaluate(d, t_from=None):
    """Μετρικές μίας πτήσης (λεξικό) + οι χρονοσειρές για τα γραφήματα."""
    t, mode = d["t"], d["mode"]
    k0 = eval_start(d, t_from)
    sel = np.zeros(len(t), bool)
    sel[k0:] = True
    sel &= (mode == "FLY") & d["valid"]
    P, R = d["p"], d["R"]
    tilt = np.degrees(np.arccos(np.clip(R[:, 2, 2], -1, 1)))
    out = dict(duration=float(t[-1] - t[0]) if len(t) else 0.0,
               n_eval=int(sel.sum()), t_eval=float(sel.sum() * d["dt"]),
               tilt_max=float(tilt[sel].max()) if sel.any() else np.nan,
               vbat_start=float(d["vbat"][0]) if len(t) else np.nan,
               vbat_end=float(d["vbat"][-1]) if len(t) else np.nan,
               blind_steps=int(np.sum(mode == "BLIND")),
               landed=bool(len(mode) and mode[-1] == "LAND"))
    tc = d["t_comp"][np.isfinite(d["t_comp"])] * 1e3
    out.update(tcomp_mean=float(tc.mean()) if len(tc) else np.nan,
               tcomp_p95=float(np.percentile(tc, 95)) if len(tc) else np.nan,
               tcomp_max=float(tc.max()) if len(tc) else np.nan)
    series = dict(t=t, sel=sel, tilt=tilt, k0=k0)
    if d["has_ref"] and sel.any():
        e = P - d["p_ref"]
        en = np.linalg.norm(e, axis=1)
        ea = np.array([np.degrees(np.linalg.norm(Log(Rr.T @ Rm))) if np.all(np.isfinite(Rr)) else np.nan
                       for Rr, Rm in zip(d["R_ref"], R)])
        es = e[sel]
        out.update(rmse_pos=float(100 * np.sqrt(np.mean(np.sum(es**2, axis=1)))),
                   rmse_x=float(100 * np.sqrt(np.mean(es[:, 0]**2))),
                   rmse_y=float(100 * np.sqrt(np.mean(es[:, 1]**2))),
                   rmse_z=float(100 * np.sqrt(np.mean(es[:, 2]**2))),
                   max_pos=float(100 * en[sel].max()),
                   rmse_att=float(np.sqrt(np.nanmean(ea[sel]**2))),
                   max_att=float(np.nanmax(ea[sel])))
        series.update(e=e, en=en, ea=ea)
    else:
        out.update(rmse_pos=np.nan, rmse_x=np.nan, rmse_y=np.nan, rmse_z=np.nan, max_pos=np.nan,
                   rmse_att=np.nan, max_att=np.nan)
    return out, series


COLUMNS = [("rmse_pos", "RMSE θέσης [cm]"), ("rmse_x", "RMSE x"), ("rmse_y", "RMSE y"),
           ("rmse_z", "RMSE z"), ("max_pos", "μέγ. σφάλμα θέσης [cm]"),
           ("rmse_att", "RMSE ‖Log(R_refᵀR)‖ [deg]"), ("max_att", "μέγ. σφάλμα στάσης [deg]"),
           ("tilt_max", "μέγ. κλίση [deg]"), ("tcomp_mean", "t_comp μέσος [ms]"),
           ("tcomp_p95", "t_comp 95% [ms]"), ("tcomp_max", "t_comp μέγ. [ms]"),
           ("vbat_start", "V αρχή [V]"), ("vbat_end", "V τέλος [V]"), ("blind_steps", "βήματα BLIND"),
           ("t_eval", "χρόνος αξιολόγησης [s]")]


def print_table(names, results):
    w = max(len(n) for n in names) + 2
    head = ["RMSE θέσης", "x", "y", "z", "μέγ.", "RMSE στάσης", "μέγ.", "κλίση", "t_comp μ/95%/μέγ", "V αρχή→τέλος"]
    print(f"{'πτήση':{w}s} " + " | ".join(head))
    print(f"{'':{w}s} " + "   [cm]      [cm]  [cm]  [cm]  [cm]   [deg]      [deg]  [deg]     [ms]")
    for n, r in zip(names, results):
        print(f"{n:{w}s} {r['rmse_pos']:7.2f}   {r['rmse_x']:5.2f} {r['rmse_y']:5.2f} {r['rmse_z']:5.2f} "
              f"{r['max_pos']:6.1f}   {r['rmse_att']:6.2f}   {r['max_att']:6.1f}  {r['tilt_max']:5.1f}   "
              f"{r['tcomp_mean']:.2f}/{r['tcomp_p95']:.2f}/{r['tcomp_max']:.2f}   "
              f"{r['vbat_start']:.2f}→{r['vbat_end']:.2f}")


def write_csv(path, names, files, results):
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["πτήση", "αρχείο"] + [lab for _, lab in COLUMNS])
        for n, fn, r in zip(names, files, results):
            wr.writerow([n, os.path.basename(fn)] + [f"{r[k]:.4g}" for k, _ in COLUMNS])
    return path


def plot_flights(path, names, data, series, results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(data)
    fig, axes = plt.subplots(n, 3, figsize=(16, 3.1 * n), squeeze=False)
    for i, (nm, d, s, r) in enumerate(zip(names, data, series, results)):
        t, sel = s["t"], s["sel"]
        # θέση vs στόχος
        ax = axes[i, 0]
        for j, lab in enumerate("xyz"):
            ax.plot(t, d["p"][:, j], f"C{j}", lw=1.3, label=lab)
            if d["has_ref"]:
                ax.plot(t, d["p_ref"][:, j], f"C{j}--", lw=1.0, alpha=0.8)
        if sel.any():
            ax.axvspan(t[sel][0], t[sel][-1], color="0.85", alpha=0.4, zorder=0)
        ax.set_ylabel("θέση [m]")
        ax.set_title(f"{nm}: θέση (—) και στόχος (--)", fontsize=10)
        ax.legend(ncol=3, fontsize=8, loc="upper right")
        ax.grid(alpha=0.3)
        # σφάλματα
        ax = axes[i, 1]
        if "en" in s:
            ax.plot(t, 100 * s["en"], "k", lw=1.2, label=f"‖p − p_ref‖ (RMSE {r['rmse_pos']:.1f} cm)")
            ax.set_ylabel("σφάλμα θέσης [cm]")
            ax2 = ax.twinx()
            ax2.plot(t, s["ea"], "C3", lw=1.0, alpha=0.8, label=f"‖Log(R_refᵀR)‖ (RMSE {r['rmse_att']:.1f}°)")
            ax2.set_ylabel("σφάλμα στάσης [deg]", color="C3")
            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = ax2.get_legend_handles_labels()
            ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper right")
        else:
            ax.plot(t, s["tilt"], "C3", label="κλίση [deg]")
            ax.set_title("(παλιό log: χωρίς στόχο)", fontsize=9)
            ax.legend(fontsize=8)
        if sel.any():
            ax.axvspan(t[sel][0], t[sel][-1], color="0.85", alpha=0.4, zorder=0)
        ax.set_title(f"{nm}: σφάλματα (γκρι = διάστημα αξιολόγησης)", fontsize=10)
        ax.grid(alpha=0.3)
        # χρόνος υπολογισμού
        ax = axes[i, 2]
        tc = d["t_comp"] * 1e3
        ax.plot(t, tc, "C2.", ms=2)
        ax.axhline(10.0, c="r", ls="--", lw=1, label="περίοδος ελέγχου 10 ms")
        ax.set_ylabel("t_comp [ms]")
        ax.set_title(f"{nm}: χρόνος υπολογισμού (μέσος {r['tcomp_mean']:.2f} ms)", fontsize=10)
        ax.set_yscale("log")
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(alpha=0.3, which="both")
    for ax in axes[-1]:
        ax.set_xlabel("t [s]")
    fig.tight_layout()
    fig.savefig(path, dpi=95)
    plt.close(fig)
    return path


def plot_summary(path, names, results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = np.arange(len(names))
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    w = 0.2
    for j, (k, lab) in enumerate([("rmse_x", "x"), ("rmse_y", "y"), ("rmse_z", "z"), ("rmse_pos", "3D")]):
        ax[0].bar(x + (j - 1.5) * w, [r[k] for r in results], w, label=lab)
    ax[0].set_ylabel("RMSE θέσης [cm]")
    ax[0].set_title("Σφάλμα θέσης ανά πτήση")
    ax[0].legend(fontsize=8)
    ax[1].bar(x - 0.15, [r["rmse_att"] for r in results], 0.3, label="RMSE")
    ax[1].bar(x + 0.15, [r["max_att"] for r in results], 0.3, label="μέγιστο")
    ax[1].set_ylabel("‖Log(R_refᵀR)‖ [deg]")
    ax[1].set_title("Σφάλμα στάσης ανά πτήση")
    ax[1].legend(fontsize=8)
    ax[2].bar(x - 0.2, [r["tcomp_mean"] for r in results], 0.2, label="μέσος")
    ax[2].bar(x, [r["tcomp_p95"] for r in results], 0.2, label="95 %")
    ax[2].bar(x + 0.2, [r["tcomp_max"] for r in results], 0.2, label="μέγιστος")
    ax[2].axhline(10.0, c="r", ls="--", lw=1, label="10 ms")
    ax[2].set_yscale("log")
    ax[2].set_ylabel("t_comp [ms]")
    ax[2].set_title("Χρόνος υπολογισμού του ελεγκτή")
    ax[2].legend(fontsize=8)
    for a in ax:
        a.set_xticks(x)
        a.set_xticklabels(names, rotation=20, fontsize=9)
        a.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description="Αξιολόγηση πτήσεων (RMSE, σφάλμα στάσης, χρόνος υπολογισμού)")
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--names", nargs="*", default=None, help="ονόματα πτήσεων για τα γραφήματα")
    ap.add_argument("--out", default=None, help="πρόθεμα αρχείων εξόδου (default: logs/eval)")
    ap.add_argument("--from-time", type=float, default=None,
                    help="αξιολόγηση από αυτόν τον χρόνο [s] (default: μετά την απογείωση)")
    ap.add_argument("--no-plot", action="store_true")
    a = ap.parse_args(argv)

    names = a.names if a.names else [os.path.basename(p).replace(".npz", "") for p in a.logs]
    if len(names) != len(a.logs):
        ap.error("--names: πρέπει να είναι όσα και τα logs")
    data = [load_flight(p) for p in a.logs]
    for nm, d in zip(names, data):
        if not d["has_ref"]:
            print(f"ΠΡΟΣΟΧΗ: το {nm} είναι παλιό log χωρίς στόχο -> χωρίς RMSE / σφάλμα στάσης.")
    ev = [evaluate(d, a.from_time) for d in data]
    results, series = [e[0] for e in ev], [e[1] for e in ev]
    print_table(names, results)

    out = a.out or os.path.join(os.path.dirname(os.path.abspath(a.logs[0])), "eval")
    files = dict(csv=write_csv(out + ".csv", names, a.logs, results))
    if not a.no_plot:
        try:
            files["flights"] = plot_flights(out + "_flights.png", names, data, series, results)
            files["summary"] = plot_summary(out + "_summary.png", names, results)
        except ImportError:
            print("(χωρίς matplotlib: μόνο ο πίνακας και το csv)")
    for k, v in files.items():
        print(f"-> {v}")
    return results, files


if __name__ == "__main__":
    main()
