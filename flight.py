"""
flight.py — Μέρος Α, Βήμα 9: ο βρόχος πτήσης (ΙΔΙΟΣ για προσομοίωση και πραγματικό drone).

Σε κάθε βήμα (100 Hz):
    1. r = drone.read()                    μέτρηση
    2. απόφαση = safety.check(r)           OK / LAND / BLIND / KILL
    3. u = controller(t, x)                ή εντολή ασφαλείας
    4. drone.send(u);  logger.append(r, u, mode, στόχος ref(t), χρόνος υπολογισμού)
    5. (πραγματικό drone) αναμονή μέχρι το επόμενο «τικ»

Καταστάσεις λειτουργίας (mode):
    FLY     κανονική πτήση: ο ελεγκτής ακολουθεί τον στόχο
    LAND    ελεγχόμενη προσγείωση: ο στόχος γίνεται «κατέβα κάθετα» από το πλησιέστερο σημείο
            μέσα στο geofence (0.3 m/s).  Όταν z < 8 cm -> σβήσιμο μοτέρ.
    BLIND   χάθηκε η μέτρηση: επίπεδο drone (ω = 0) και ώση λίγο κάτω από την αιώρηση
            -> αργή κάθοδος.  Αν επανέλθει η μέτρηση -> LAND.  Αν όχι σε 0.5 s -> KILL.
    KILL    σβήσιμο μοτέρ ΑΜΕΣΩΣ (kill-switch, Ctrl+C, αναποδογύρισμα, κοντά στο δίχτυ)
Στο τέλος της αποστολής (χρόνος T) γίνεται αυτόματα LAND.
"""
import time

import numpy as np

from model import State
from safety import SafetyMonitor
from flight_logger import FlightLogger


class MutableRef:
    """Ο στόχος του ελεγκτή.  Η ασφάλεια μπορεί να τον «γυρίσει» σε προσγείωση."""

    def __init__(self, base, land_speed=0.3, z_ground=0.0):
        self.base, self.land_speed, self.z_ground = base, land_speed, z_ground
        self.landing = None

    def start_landing(self, t0, p_now, fence):
        target_xy = fence.clamp(np.asarray(p_now, float))[:2]
        self.landing = (t0, target_xy, float(p_now[2]))

    def __call__(self, t):
        if self.landing is None:
            return self.base(t)
        t0, xy, z0 = self.landing
        z = max(z0 - self.land_speed * (t - t0), self.z_ground)
        vz = -self.land_speed if z > self.z_ground else 0.0
        return State(np.array([xy[0], xy[1], z]), self.base(t0).R, np.array([0.0, 0.0, vz]))


def run_flight(drone, make_controller, base_ref, T, safety: SafetyMonitor = None,
               logger: FlightLogger = None, blind_thrust=0.85, max_land_time=10.0,
               z_landed=0.08, verbose=True, on_step=None):
    """
    make_controller(ref) -> controller(t, x)   (π.χ. lambda ref: IdentifiedHoverLQR(ident, ref))
    base_ref: συνάρτηση t -> State,  Ή  MissionRef (φτιάχνει τον στόχο από την ΑΡΧΙΚΗ μέτρηση,
              π.χ. «απογείωση από εκεί που βρίσκεσαι»).
    on_step(t, drone): προαιρετικό — για τεστ (π.χ. πάτημα kill-switch σε δοσμένο χρόνο).
    Επιστρέφει dict με την τελική κατάσταση, τα γεγονότα ασφαλείας και τον logger.
    """
    safety = SafetyMonitor() if safety is None else safety
    dt = drone.dt
    logger = FlightLogger(dt) if logger is None else logger
    say = print if verbose else (lambda *a, **k: None)

    drone.connect()
    r = drone.read()
    why = safety.preflight(r)
    if why:
        drone.stop()
        drone.close()
        say(f"[ΑΚΥΡΩΣΗ] {why}")
        return dict(result="ABORTED", reason=why, events=safety.events, logger=logger)
    if isinstance(base_ref, MissionRef):
        base_ref = base_ref.build(r)
    ref = MutableRef(base_ref)
    ctrl = make_controller(ref)

    mode, result = "FLY", None
    n_max = int(round((T + max_land_time) / dt))
    overruns = 0
    t_next = time.perf_counter()
    try:
        for k in range(n_max):
            r = drone.read()
            t = r.t
            if on_step is not None:
                on_step(t, drone)
            action = safety.check(r, dt)

            if action == SafetyMonitor.KILL:
                drone.stop()
                result = f"KILLED: {safety.events[-1][2]}"
                break
            if mode == "FLY" and (action == SafetyMonitor.LAND or t >= T):
                mode = "LAND"
                ref.start_landing(t, r.x.p, safety.fence)
                say(f"[{t:6.2f} s] προσγείωση ({'τέλος αποστολής' if t >= T else safety.events[-1][2]})")

            t_comp = np.nan
            if hasattr(ctrl, "set_vbat"):
                ctrl.set_vbat(r.vbat)                 # kT(V): η ώση διορθώνεται με την τάση μπαταρίας
            if action == SafetyMonitor.BLIND:
                u = np.array([blind_thrust * ctrl.hover_cmd(t), 0.0, 0.0, 0.0])
                ctrl.notify(t, u)
                step_mode = "BLIND"
                if mode == "FLY":
                    mode = "LAND"                 # αφού χάθηκε η μέτρηση, μετά προσγειωνόμαστε
                    ref.start_landing(t, r.x.p, safety.fence)
                    say(f"[{t:6.2f} s] χάθηκε η μέτρηση -> τυφλή κάθοδος, μετά προσγείωση")
            else:
                if mode == "LAND" and ref.landing is not None and r.x.p[2] < z_landed:
                    drone.stop()
                    result = "LANDED"
                    break
                tc0 = time.perf_counter()
                u = ctrl(t, r.x)
                t_comp = time.perf_counter() - tc0
                step_mode = mode

            drone.send(u)
            logger.append(r, u, step_mode, ref=ref(t), t_comp=t_comp)

            if drone.realtime:
                t_next += dt
                wait = t_next - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
                else:
                    overruns += 1
        else:
            drone.stop()
            result = "TIMEOUT (δεν προσγειώθηκε εγκαίρως -> σβήσιμο)"
    except KeyboardInterrupt:
        drone.stop()
        result = "KILLED: Ctrl+C"
    except Exception as e:                        # ΟΠΟΙΟΔΗΠΟΤΕ σφάλμα στον κώδικα -> σβήσιμο
        drone.stop()
        result = f"KILLED: σφάλμα {type(e).__name__}: {e}"
        raise
    finally:
        try:
            logger.finish(drone.read())
        except Exception:
            pass
        drone.close()
    say(f"[τέλος] {result}" + (f"   (καθυστερήσεις βρόχου: {overruns})" if drone.realtime else ""))
    return dict(result=result, events=safety.events, logger=logger, overruns=overruns)


# =============================================================================
# Αποστολές που ξεκινούν από το ΠΑΤΩΜΑ: απογείωση -> αποστολή -> (αυτόματη) προσγείωση
# =============================================================================
class MissionRef:
    """
    Ο στόχος φτιάχνεται από την ΠΡΩΤΗ μέτρηση r0 (εκεί που βρίσκεται το drone στο πάτωμα):
      [0, t_up)            απογείωση: κάθετα πάνω με climb [m/s] μέχρι το ύψος h
      [t_up, t_up + hold)  αιώρηση στο (x0, y0, h)
      [t_up + hold, ...)   mission(τ, hover_state), τ = χρόνος από την αρχή της αποστολής
    Ο προσανατολισμός-στόχος κρατάει το ΑΡΧΙΚΟ yaw (το drone δεν γυρίζει).
    """

    def __init__(self, h=1.0, climb=0.3, hold=2.0, mission=None):
        self.h, self.climb, self.hold, self.mission = h, climb, hold, mission
        self.t_up = None

    def build(self, r0):
        from so3 import Exp
        R0 = r0.x.R
        yaw0 = np.arctan2(R0[1, 0], R0[0, 0])
        Rref = Exp(np.array([0.0, 0.0, yaw0]))
        p0 = r0.x.p.copy()
        z0 = p0[2]
        self.t_up = max(self.h - z0, 0.0) / self.climb
        hover = State(np.array([p0[0], p0[1], self.h]), Rref, np.zeros(3))
        self.hover = hover
        t_mission = self.t_up + self.hold

        def ref(t):
            if t < self.t_up:
                return State(np.array([p0[0], p0[1], z0 + self.climb * t]), Rref,
                             np.array([0.0, 0.0, self.climb]))
            if t < t_mission or self.mission is None:
                return hover
            return self.mission(t - t_mission, hover)
        self.t_mission = t_mission
        return ref

    def duration(self, mission_time):
        """Συνολικός χρόνος T για το run_flight (η απογείωση υπολογίζεται από ύψος 0)."""
        return self.h / self.climb + self.hold + mission_time


def step_mission(dx=(0.2, 0.0, 0.0), t_hold=3.0):
    """Βήμα θέσης dx, αναμονή, επιστροφή, αναμονή (υποχρεωτικό πείραμα «hover + step»)."""
    dx = np.asarray(dx, float)

    def m(tau, hover):
        on = t_hold <= tau < 2 * t_hold
        return State(hover.p + (dx if on else 0.0), hover.R, np.zeros(3))
    return m


def sinus_mission(amps=(0.3, 0.25, 0.15), freqs=(0.25, 0.18, 0.30), ramp=2.0):
    """Αργές ημιτονοειδείς διαδρομές γύρω από το σημείο αιώρησης (για το SysID του drag)."""
    A, f = np.asarray(amps), np.asarray(freqs)
    ph = np.array([0.0, 1.0, 2.0])

    def m(tau, hover):
        s = min(1.0, tau / ramp) if ramp > 0 else 1.0
        w = 2 * np.pi * f
        return State(hover.p + s * A * np.sin(w * tau + ph), hover.R, s * A * w * np.cos(w * tau + ph))
    return m


# =============================================================================
# Πτήση διέγερσης για SysID (ίδια ιδέα με το sysid.excitation_flight, μέσα από το interface)
# =============================================================================
def sinus_ref(center, amps=(0.3, 0.25, 0.15), freqs=(0.25, 0.18, 0.30), R=None):
    """Αργές ημιτονοειδείς διαδρομές γύρω από το center (για να «φανεί» το drag)."""
    from so3 import Exp
    c, A, f = np.asarray(center, float), np.asarray(amps), np.asarray(freqs)
    R = Exp(np.zeros(3)) if R is None else R
    ph = np.array([0.0, 1.0, 2.0])

    def ref(t):
        w = 2 * np.pi * f
        return State(c + A * np.sin(w * t + ph), R, A * w * np.cos(w * t + ph))
    return ref


class ExcitationController:
    """Πάνω στον ελεγκτή προσθέτει τυχαία «σκαλοπάτια» (για lags και καθυστέρηση).
    Μικρά πλάτη για τις πρώτες πραγματικές πτήσεις!"""

    def __init__(self, base, seed=0, dT=0.03, dW=1.0, ramp=2.0, t_start=0.0):
        self.base, self.dT, self.dW, self.ramp, self.t_start = base, dT, dW, ramp, t_start
        self.rng = np.random.default_rng(seed)
        self._left, self._cur = 0, np.zeros(4)

    def __call__(self, t, x):
        u = self.base.compute(t, x)
        if self._left <= 0:
            self._left = self.rng.integers(5, 30)
            self._cur = np.r_[self.dT * self.rng.uniform(-1, 1), self.dW * self.rng.uniform(-1, 1, 3)]
        self._left -= 1
        tt = t - self.t_start                       # πριν το t_start: καθόλου διέγερση
        s = 0.0 if tt < 0 else (1.0 if self.ramp <= 0 else min(1.0, tt / self.ramp))
        u = np.clip(u + s * self._cur, self.base.prm.u_min, self.base.prm.u_max)
        self.base.notify(t, u)                      # η πρόβλεψη πρέπει να ξέρει τι ΣΤΑΛΘΗΚΕ
        return u

    def notify(self, t, u):
        self.base.notify(t, u)

    def set_vbat(self, v):
        if hasattr(self.base, "set_vbat"):
            self.base.set_vbat(v)

    def hover_cmd(self, t):
        return self.base.hover_cmd(t)
