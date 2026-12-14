"""
drone_interface.py — Μέρος Α, Βήμα 9: ΚΟΙΝΟ interface για προσομοίωση και πραγματικό drone.

Ο ελεγκτής, η ασφάλεια και το logging μιλάνε ΜΟΝΟ με αυτό:

    drone.connect()
    r = drone.read()     -> Reading(t, x, vbat, valid)    (x = State(p, R, v), μετρημένη)
    drone.send(u)        -> u = [T_cmd (N), ωx, ωy, ωz (rad/s)]
    drone.stop()         -> ΣΒΗΣΙΜΟ μοτέρ ΑΜΕΣΩΣ (kill)
    drone.close()

Υλοποιήσεις:
    SimDrone        (εδώ)               -> τρέχει τον truth_sim.py
    CrazyflieDrone  (crazyflie_drone.py) -> το πραγματικό Crazyflie μέσω cflib

Έτσι ό,τι δοκιμάστηκε στην προσομοίωση είναι ΑΚΡΙΒΩΣ ο κώδικας που θα πετάξει.
"""
from dataclasses import dataclass

import numpy as np

from model import State
from truth_sim import TruthParams, TruthSim


@dataclass
class Reading:
    t: float              # [s] χρόνος της μέτρησης (από την αρχή της πτήσης)
    x: State              # μετρημένη κατάσταση (p, R, v)
    vbat: float           # [V] τάση μπαταρίας
    valid: bool = True    # False = η μέτρηση είναι «μπαγιάτικη» (χάθηκε το Lighthouse / ο ασύρματος)
    age: float = 0.0      # [s] πόσο παλιά είναι η τελευταία έγκυρη μέτρηση


class DroneInterface:
    """Αφηρημένη κλάση: κάθε υλοποίηση συμπληρώνει αυτές τις μεθόδους."""
    dt: float = 0.01
    realtime: bool = False      # True: ο βρόχος πρέπει να περιμένει τον πραγματικό χρόνο

    def connect(self):
        pass

    def read(self) -> Reading:
        raise NotImplementedError

    def send(self, u):
        raise NotImplementedError

    def stop(self):
        raise NotImplementedError

    def close(self):
        pass


# =============================================================================
# Προσομοίωση: ο truth_sim πίσω από το ίδιο interface
# =============================================================================
class SimDrone(DroneInterface):
    """
    Επιπλέον «βλάβες» για να δοκιμάσουμε την ασφάλεια:
      dropout = (t_start, t_end): χάνεται το Lighthouse (η read() δίνει valid = False)
      vbat0, vbat_rate          : αν δοθεί vbat0: «ψεύτικη» μπαταρία που αδειάζει γραμμικά [V], [V/s]
                                  (για τα τεστ ασφάλειας).  Αλλιώς (None): η μπαταρία του truth_sim
                                  (αδειάζει + «βουλιάζει» με την ώση, και επηρεάζει την ώση: kT(V)).
    Αν stop(): τα μοτέρ σβήνουν (T = 0) και το drone πέφτει μέχρι το πάτωμα.
    """

    def __init__(self, tp: TruthParams = None, x0: State = None, seed=0,
                 dropout=None, vbat0=None, vbat_rate=0.004):
        self.tp = tp or TruthParams()
        self.sim = TruthSim(self.tp, seed=seed)
        self.dt = self.tp.dt
        self.x0 = x0
        self.dropout, self.vbat0, self.vbat_rate = dropout, vbat0, vbat_rate
        self.stopped = False
        self._last_valid = None

    def connect(self):
        from model import hover_point, QuadParams
        x0 = self.x0 if self.x0 is not None else hover_point(QuadParams())[0]
        self._y = self.sim.reset(x0)
        self._last_valid = (0.0, self._y)

    @property
    def t(self):
        return self.sim.t

    def _vbat(self):
        if self.vbat0 is None:
            return self.sim.measure_vbat()
        return self.vbat0 - self.vbat_rate * self.t

    def read(self) -> Reading:
        t = self.t
        lost = self.dropout is not None and self.dropout[0] <= t < self.dropout[1]
        if not lost:
            self._last_valid = (t, self._y)
        t_v, y_v = self._last_valid
        return Reading(t=t, x=y_v, vbat=self._vbat(), valid=not lost, age=t - t_v)

    def send(self, u):
        if self.stopped:
            u = np.array([0.0, 0.0, 0.0, 0.0])
        self._y = self.sim.step(u)
        if self.sim.p[2] < 0.0:                     # το πάτωμα: σταματάει εκεί
            self.sim.p[2] = 0.0
            self.sim.v = np.zeros(3)

    def stop(self):
        self.stopped = True

    @property
    def true_state(self) -> State:
        """Η ΑΛΗΘΙΝΗ κατάσταση — μόνο για αξιολόγηση στα τεστ (το πραγματικό drone δεν την έχει)."""
        return self.sim.x
