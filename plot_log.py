"""
plot_log.py — γράφημα μιας πτήσης από το logs/ (για γρήγορο έλεγχο).
Για σύγκριση ΠΟΛΛΩΝ πτήσεων με RMSE / σφάλμα στάσης / χρόνο υπολογισμού: evaluate_flights.py

    python plot_log.py logs/2027-01-08_14-32-05_hover.npz      -> το ίδιο όνομα με .png
"""
import sys

import numpy as np


def plot(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from so3 import R_to_rpy_deg
    d = np.load(path)
    t, P, R, u, vb, mode = d["t"], d["p"][: len(d["t"])], d["R"][: len(d["t"])], d["u"], d["vbat"], d["mode"]
    rpy = np.array([R_to_rpy_deg(r) for r in R])
    fig, ax = plt.subplots(5, 1, figsize=(9, 11), sharex=True)
    for j, lab in enumerate("xyz"):
        ax[0].plot(t, P[:, j], f"C{j}", label=lab)
        if "p_ref" in d.files and np.isfinite(d["p_ref"][:, j]).any():
            ax[0].plot(t, d["p_ref"][:, j], f"C{j}--", lw=1, alpha=0.8)
    ax[0].set_ylabel("θέση [m]  (-- στόχος)")
    for j, lab in enumerate(["roll", "pitch", "yaw"]):
        ax[1].plot(t, rpy[:, j], label=lab)
    ax[1].set_ylabel("γωνίες [deg]")
    ax[2].plot(t, u[:, 0], "C4", label="T_cmd")
    ax[2].set_ylabel("εντολή T [N]")
    for j, lab in enumerate(["ωx", "ωy", "ωz"]):
        ax[3].plot(t, u[:, 1 + j], label=lab)
    ax[3].set_ylabel("εντολή ω [rad/s]")
    ax[4].plot(t, vb, "k")
    ax[4].set_ylabel("μπαταρία [V]")
    ax[4].set_xlabel("t [s]")
    for k, m in enumerate(["LAND", "BLIND"]):
        idx = np.where(mode == m)[0]
        if len(idx):
            for a in ax:
                a.axvspan(t[idx[0]], t[idx[-1]], color=f"C{k + 1}", alpha=0.08)
    for a in ax[:4]:
        a.legend(loc="upper right", ncol=3, fontsize=8)
    for a in ax:
        a.grid(alpha=0.3)
    fig.suptitle(str(d["note"]) + "  —  " + path.split("/")[-1])
    fig.tight_layout()
    out = path.replace(".npz", ".png")
    fig.savefig(out, dpi=100)
    plt.close(fig)
    return out


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print("->", plot(p))
