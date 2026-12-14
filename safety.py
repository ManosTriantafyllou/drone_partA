"""
safety.py — Μέρος Α, Βήμα 9: στρώμα ασφαλείας (εκφώνηση, «Track B Safety Rules»).

  (1) Lighthouse: όχι απογείωση χωρίς έγκυρη θέση· αν χαθεί εν πτήσει -> «τυφλή» κάθοδος / σβήσιμο
  (2) Geofence 0.4 m μέσα από το δίχτυ και το ταβάνι  +  kill-switch με ΕΝΑ πλήκτρο
  (4) Μπαταρία: προσγείωση όταν πέσει η τάση
  + κλίση > 70° (το drone «αναποδογυρίζει») -> σβήσιμο

Ο SafetyMonitor ΔΕΝ ελέγχει το drone: απλώς αποφασίζει ΤΙ πρέπει να γίνει
(OK / LAND / BLIND / KILL) και ο βρόχος πτήσης (flight.py) το εκτελεί.
"""
import sys
import threading
from dataclasses import dataclass, field

import numpy as np

# -----------------------------------------------------------------------------
# Το κλουβί.  ΠΡΟΣΩΡΙΝΟ: από τις θέσεις των 4 base stations του lighthouse_config.yaml
# (γωνίες, ύψος ~2.11 m).  ΑΝΤΙΚΑΤΑΣΤΗΣΤΕ με τις επίσημες συντεταγμένες του κλουβιού από το LAR!
# -----------------------------------------------------------------------------
BASE_STATIONS = np.array([[-1.739, 2.049, 2.117],
                          [1.675, 2.087, 2.108],
                          [1.712, -1.771, 2.111],
                          [-1.710, -1.806, 2.108]])
CAGE_LO = np.array([BASE_STATIONS[:, 0].min(), BASE_STATIONS[:, 1].min(), 0.0])
CAGE_HI = np.array([BASE_STATIONS[:, 0].max(), BASE_STATIONS[:, 1].max(), BASE_STATIONS[:, 2].min()])
MARGIN = 0.4                                         # [m] εκφώνηση: τουλάχιστον 0.4 m


@dataclass
class Geofence:
    cage_lo: np.ndarray = field(default_factory=lambda: CAGE_LO.copy())
    cage_hi: np.ndarray = field(default_factory=lambda: CAGE_HI.copy())
    margin: float = MARGIN

    @property
    def lo(self):                                    # εσωτερικό «κουτί»  (χωρίς όριο στο πάτωμα)
        lo = self.cage_lo + self.margin
        lo[2] = -np.inf
        return lo

    @property
    def hi(self):
        return self.cage_hi - self.margin

    def outside_by(self, p):
        """Πόσο έξω από το εσωτερικό κουτί είναι το p  (0 = μέσα)."""
        return float(np.linalg.norm(np.maximum(0, self.lo - p) + np.maximum(0, p - self.hi)))

    def clamp(self, p):
        """Το πλησιέστερο σημείο ΜΕΣΑ στο κουτί."""
        return np.minimum(np.maximum(p, self.lo), self.hi)


# -----------------------------------------------------------------------------
# Kill-switch: ένα πλήκτρο (default «k» ή κενό) -> αμέσως σβήσιμο μοτέρ.
#   Και το Ctrl+C σβήνει τα μοτέρ (το πιάνει το flight.py).
# -----------------------------------------------------------------------------
class KillSwitch:
    def __init__(self):
        self.triggered = False
        self.reason = ""

    def trigger(self, reason="kill-switch"):
        self.triggered = True
        self.reason = reason

    def start_keyboard(self, keys="k "):
        """Νήμα που διαβάζει ΕΝΑ πλήκτρο (χωρίς Enter) από το τερματικό (Windows / macOS / Linux)."""
        def worker():
            try:
                import msvcrt                         # Windows
                while not self.triggered:
                    if msvcrt.kbhit():
                        ch = msvcrt.getwch()
                        if ch in keys:
                            self.trigger(f"πλήκτρο '{ch}'")
                    else:
                        import time
                        time.sleep(0.01)
                return
            except ImportError:
                pass
            try:
                import termios
                import tty
                fd = sys.stdin.fileno()
                old = termios.tcgetattr(fd)
                try:
                    tty.setcbreak(fd)
                    while not self.triggered:
                        ch = sys.stdin.read(1)
                        if ch in keys:
                            self.trigger(f"πλήκτρο '{ch}'")
                finally:
                    termios.tcsetattr(fd, termios.TCSADRAIN, old)
            except Exception:                         # αν δεν υπάρχει τερματικό: Enter αντί για ένα πλήκτρο
                while not self.triggered:
                    sys.stdin.readline()
                    self.trigger("Enter")
        threading.Thread(target=worker, daemon=True).start()


# -----------------------------------------------------------------------------
@dataclass
class SafetyConfig:
    vbat_land: float = 3.30        # [V]  κάτω από αυτό (φιλτραρισμένο) -> προσγείωση
    vbat_tau: float = 1.0          # [s]  φίλτρο τάσης (η τάση «βουτάει» στιγμιαία όταν τραβάμε ρεύμα)
    t_blind: float = 0.10          # [s]  χωρίς έγκυρη μέτρηση για τόσο -> «τυφλή» κάθοδος
    t_kill: float = 0.50           # [s]  χωρίς έγκυρη μέτρηση για τόσο -> σβήσιμο
    max_tilt_deg: float = 70.0     # [deg] αναποδογύρισμα -> σβήσιμο
    kill_beyond: float = 0.30      # [m]  αν βγει τόσο έξω από το κουτί (κοντά στο δίχτυ) -> σβήσιμο


class SafetyMonitor:
    OK, LAND, BLIND, KILL = "OK", "LAND", "BLIND", "KILL"

    def __init__(self, fence: Geofence = None, cfg: SafetyConfig = None, kill: KillSwitch = None):
        self.fence = fence or Geofence()
        self.cfg = cfg or SafetyConfig()
        self.kill = kill or KillSwitch()
        self._vbat_f = None
        self.events = []                              # (t, απόφαση, αιτία)

    def _log(self, t, action, why):
        if not self.events or self.events[-1][1:] != (action, why):
            self.events.append((t, action, why))

    def preflight(self, r) -> str:
        """Πριν την απογείωση: έγκυρη θέση, μέσα στο κουτί, μπαταρία εντάξει.  '' = όλα καλά."""
        if not r.valid:
            return "δεν υπάρχει έγκυρη θέση από το Lighthouse"
        if self.fence.outside_by(r.x.p) > 0:
            return f"το drone είναι έξω από το geofence: p = {np.round(r.x.p, 2)}"
        if r.vbat < self.cfg.vbat_land + 0.2:
            return f"χαμηλή μπαταρία: {r.vbat:.2f} V"
        return ""

    def check(self, r, dt) -> str:
        cfg = self.cfg
        # μπαταρία (χαμηλοπερατό φίλτρο 1ης τάξης)
        a = np.exp(-dt / cfg.vbat_tau)
        self._vbat_f = r.vbat if self._vbat_f is None else a * self._vbat_f + (1 - a) * r.vbat

        if self.kill.triggered:
            self._log(r.t, self.KILL, self.kill.reason)
            return self.KILL
        if r.age > cfg.t_kill:
            self._log(r.t, self.KILL, f"χωρίς μέτρηση για {r.age:.2f} s")
            return self.KILL
        tilt = np.rad2deg(np.arccos(np.clip(r.x.R[2, 2], -1, 1)))
        if tilt > cfg.max_tilt_deg:
            self._log(r.t, self.KILL, f"κλίση {tilt:.0f}°")
            return self.KILL
        out = self.fence.outside_by(r.x.p)
        if out > cfg.kill_beyond:
            self._log(r.t, self.KILL, f"{out:.2f} m έξω από το geofence")
            return self.KILL
        if r.age > cfg.t_blind:
            self._log(r.t, self.BLIND, f"χωρίς μέτρηση για {r.age:.2f} s")
            return self.BLIND
        if out > 0:
            self._log(r.t, self.LAND, f"geofence: {out:.2f} m έξω")
            return self.LAND
        if self._vbat_f < cfg.vbat_land:
            self._log(r.t, self.LAND, f"μπαταρία {self._vbat_f:.2f} V")
            return self.LAND
        return self.OK
