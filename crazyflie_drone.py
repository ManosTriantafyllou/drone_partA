"""
crazyflie_drone.py — Μέρος Α, Βήμα 9: το ΠΡΑΓΜΑΤΙΚΟ Crazyflie πίσω από το κοινό interface.

    pip install cflib            (+ Crazyradio PA στο USB)

⚠  ΔΕΝ έχει δοκιμαστεί σε πραγματικό drone (μόνο με «ψεύτικο» cflib: test_crazyflie_fake.py).
   Τα ονόματα παραμέτρων/μεταβλητών και τα πρόσημα ελέγχθηκαν στον κώδικα του firmware (✔ παρακάτω).
   Ό,τι εξαρτάται από το LAR είναι στο LAB_CONFIG, σημειωμένο «ΕΠΙΒΕΒΑΙΩΣΤΕ».
   Πριν από ΟΠΟΙΑΔΗΠΟΤΕ πτήση: ground_check.py (frames με το χέρι + shadow mode, μοτέρ σβηστά).

   Ασφάλεια ΚΑΙ στο firmware: αν σταματήσουν να έρχονται εντολές (π.χ. «κόλλησε» το laptop),
   μετά από 0.5 s το drone ισιώνει και μετά από 2 s σβήνει τα μοτέρ (supervisor.c).

Τι κάνει:
  read():  θέση, ταχύτητα, quaternion -> R, τάση μπαταρίας, από τον εκτιμητή του Crazyflie
           (logging στα 100 Hz, σε δύο «πακέτα» γιατί κάθε πακέτο χωράει έως 26 bytes)
  send(u): u = [T_cmd (N), ωx, ωy, ωz (rad/s)]  ->  εντολή ώσης (0–65535) + ρυθμοί (deg/s)
  stop():  σβήσιμο μοτέρ
  shadow=True: διαβάζει κανονικά αλλά ΔΕΝ στέλνει τίποτα στα μοτέρ (για έλεγχο στο έδαφος)
"""
import threading
import time

import numpy as np

from so3 import quat_to_R
from model import State
from drone_interface import DroneInterface, Reading

# =============================================================================
# ΟΛΑ όσα εξαρτώνται από το εργαστήριο, σε ΕΝΑ σημείο
#   ✔ = επιβεβαιωμένο στον κώδικα του firmware της Bitcraze (crazyflie-firmware, Δεκ. 2026)
#       και του cflib 0.1.34.   ΕΠΙΒΕΒΑΙΩΣΤΕ = εξαρτάται από το drone / το LAR.
# =============================================================================
LAB_CONFIG = dict(
    uri="radio://0/80/2M/E7E7E7E7E7",         # ΕΠΙΒΕΒΑΙΩΣΤΕ: το URI του drone σας (από το LAR / cfclient)
    # --- ανάγνωση κατάστασης -----------------------------------------------------------
    # ✔ stabilizer.c: LOG_GROUP stateEstimate {x,y,z,vx,vy,vz,...,qx,qy,qz,qw}
    # ✔ pm_stm32f4.c: LOG pm.vbat
    log_pos_vel=["stateEstimate.x", "stateEstimate.y", "stateEstimate.z",
                 "stateEstimate.vx", "stateEstimate.vy", "stateEstimate.vz"],
    log_quat_bat=["stateEstimate.qw", "stateEstimate.qx", "stateEstimate.qy", "stateEstimate.qz",
                  "pm.vbat"],
    log_period_ms=10,
    # --- αποστολή εντολών: ώση + ΡΥΘΜΟΙ (Model 2) --------------------------------------
    # ✔ crtp_commander_rpyt.c: param group «flightmode», RATE = 0, ANGLE = 1
    # ✔ stabilizer.c: param stabilizer.controller (1 = PID).  Το rate mode του RPYT setpoint
    #   δουλεύει με τον PID controller (controller_pid.c), γι' αυτό τον ορίζουμε ρητά.
    params={"stabilizer.controller": 1,
            "flightmode.stabModeRoll": 0, "flightmode.stabModePitch": 0, "flightmode.stabModeYaw": 0},
    # Πρόσημα — ✔ από τον κώδικα (σύμβαση μας: σώμα x μπροστά, y αριστερά, z πάνω, rad/s):
    #   roll : firmware συγκρίνει με gyro.x                          -> +ωx
    #   pitch: το cflib στέλνει −pitch και το firmware συγκρίνει
    #          με −gyro.y  (controller_pid.c)                        -> +ωy
    #   yaw  : το firmware κάνει attitudeRate.yaw = −yaw
    #          (crtp_commander_rpyt.c), yaw θετικό = αριστερόστροφα  -> −ωz
    sign_roll=+1, sign_pitch=+1, sign_yaw=-1,
    # --- Ώση: Newton -> εντολή 0..65535 -------------------------------------------------
    # Το firmware δίνει την ίδια βασική εντολή (PWM) και στα 4 μοτέρ.  Ώση ΑΝΑ μοτέρ
    # (Förster 2015, Crazyflie 2.0):  f(pwm) = a·pwm² + b·pwm + c   [N]
    # ΑΡΧΙΚΗ τιμή — θα την διορθώσει το καλιμπράρισμα ώσης / το kT του SysID.
    thrust_poly=(2.130295e-11, 1.032633e-6, 5.484560e-4),
    thrust_cmd_max=60000,                        # όριο ασφαλείας (το cflib λέει «60000 = full power»)
)


def thrust_newton_to_cmd(T, cfg=LAB_CONFIG):
    """Συνολική ώση T [N] -> εντολή PWM (λύση της a·p² + b·p + c = T/4)."""
    a, b, c = cfg["thrust_poly"]
    f = max(float(T), 0.0) / 4.0
    if f <= c:
        return 0
    p = (-b + np.sqrt(b * b - 4 * a * (c - f))) / (2 * a)
    return int(np.clip(p, 0, cfg["thrust_cmd_max"]))


def thrust_cmd_to_newton(cmd, cfg=LAB_CONFIG):
    a, b, c = cfg["thrust_poly"]
    return 4.0 * (a * cmd * cmd + b * cmd + c) if cmd > 0 else 0.0


class CrazyflieDrone(DroneInterface):
    realtime = True

    def __init__(self, cfg=None, shadow=False, dt=0.01):
        self.cfg = dict(LAB_CONFIG, **(cfg or {}))
        self.shadow, self.dt = shadow, dt
        self._lock = threading.Lock()
        self._pv = None          # (χρόνος λήψης, [x y z vx vy vz])
        self._qb = None          # (χρόνος λήψης, [qw qx qy qz vbat])
        self._t0 = None
        self._last = None
        self._stopped = False
        self.scf = None

    # -------------------------------------------------------------------------
    def connect(self):
        import cflib.crtp
        from cflib.crazyflie import Crazyflie
        from cflib.crazyflie.log import LogConfig
        from cflib.crazyflie.syncCrazyflie import SyncCrazyflie

        cflib.crtp.init_drivers()
        self.scf = SyncCrazyflie(self.cfg["uri"], cf=Crazyflie(rw_cache="./cache"))
        self.scf.open_link()
        cf = self.scf.cf

        def make(name, vars_, slot):
            lg = LogConfig(name=name, period_in_ms=self.cfg["log_period_ms"])
            for v in vars_:
                lg.add_variable(v, "float")
            try:
                cf.log.add_config(lg)
            except KeyError as e:
                raise RuntimeError(f"Το firmware δεν έχει τη μεταβλητή {e} — ελέγξτε το LAB_CONFIG.")

            def cb(ts, data, logconf):
                with self._lock:
                    setattr(self, slot, (time.perf_counter(), np.array([data[v] for v in vars_])))
            lg.data_received_cb.add_callback(cb)
            lg.start()
            return lg

        self._logs = [make("pos_vel", self.cfg["log_pos_vel"], "_pv"),
                      make("quat_bat", self.cfg["log_quat_bat"], "_qb")]

        if not self.shadow:
            for name, val in self.cfg["params"].items():
                try:
                    cf.param.set_value(name, val)
                except Exception as e:
                    self.close()
                    raise RuntimeError(f"Δεν μπόρεσα να ορίσω την παράμετρο {name}: {e}\n"
                                       "-> ρωτήστε στο LAR αν το firmware τους έχει αυτή την παράμετρο.")
            time.sleep(0.2)                                  # να «πιάσουν» οι παράμετροι
            if hasattr(cf, "platform") and hasattr(cf.platform, "send_arming_request"):
                cf.platform.send_arming_request(True)        # νεότερα firmware θέλουν «όπλιση»
            cf.commander.send_setpoint(0, 0, 0, 0)           # ξεκλείδωμα ώσης (thrust lock)

        t_wait = time.perf_counter() + 2.0                   # περιμένουμε πρώτες μετρήσεις
        while (self._pv is None or self._qb is None) and time.perf_counter() < t_wait:
            time.sleep(0.01)
        self._t0 = time.perf_counter()

    # -------------------------------------------------------------------------
    def read(self) -> Reading:
        now = time.perf_counter()
        t = now - self._t0
        with self._lock:
            pv, qb = self._pv, self._qb
        if pv is None or qb is None:
            x = State(np.zeros(3), np.eye(3), np.zeros(3))
            return Reading(t=t, x=x, vbat=0.0, valid=False, age=np.inf)
        age = now - min(pv[0], qb[0])
        q = qb[1][:4]
        x = State(pv[1][:3].copy(), quat_to_R(q), pv[1][3:6].copy())
        fresh = age <= 2.5 * self.dt
        return Reading(t=t, x=x, vbat=float(qb[1][4]), valid=fresh, age=age)

    def send(self, u):
        self._last = u
        if self.shadow or self._stopped:
            return
        c = self.cfg
        T, w = float(u[0]), np.rad2deg(np.asarray(u[1:4], float))
        self.scf.cf.commander.send_setpoint(c["sign_roll"] * w[0], c["sign_pitch"] * w[1],
                                            c["sign_yaw"] * w[2], thrust_newton_to_cmd(T, c))

    def stop(self):
        self._stopped = True
        if self.scf is not None and not self.shadow:
            try:
                self.scf.cf.commander.send_stop_setpoint()
            except Exception:
                pass

    def close(self):
        if self.scf is None:
            return
        try:
            self.stop()
            for lg in getattr(self, "_logs", []):
                lg.stop()
        finally:
            self.scf.close_link()
            self.scf = None
