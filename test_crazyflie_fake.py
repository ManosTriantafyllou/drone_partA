"""
test_crazyflie_fake.py — έλεγχος του crazyflie_drone.py ΧΩΡΙΣ drone, με «ψεύτικο» cflib.

Το ψεύτικο cflib έχει ΑΚΡΙΒΩΣ τις συναρτήσεις που χρησιμοποιούμε από το πραγματικό (0.1.34) και
μιμείται τις συμβάσεις του firmware της Bitcraze (όπως τις διαβάσαμε στον κώδικά του):
    cflib:   send_setpoint στέλνει  −pitch
    firmware (rate mode): rateDesired.roll = roll,  rateDesired.pitch = pitch (σύγκριση με −gyro.y),
                          attitudeRate.yaw = −yaw,  thrust: PWM ίδιο σε 4 μοτέρ
    log:     stateEstimate.{x..vz, qw..qz}, pm.vbat
Πίσω από το ψεύτικο firmware τρέχει ο truth_sim (σε πραγματικό χρόνο, 100 Hz).

  1. Μονάδες: σωστά ονόματα παραμέτρων, ξεκλείδωμα ώσης, όπλιση, μετατροπή εντολών (πρόσημα!),
     quaternion -> R, «μπαγιάτικη» μέτρηση, σβήσιμο.
  2. ΟΛΟΚΛΗΡΗ πτήση με το fly.py μέσα από τη ΓΕΦΥΡΑ (απογείωση -> αιώρηση -> προσγείωση).
     Αν κάποιο πρόσημο ήταν λάθος, το drone θα έφευγε και θα το έπιανε η ασφάλεια.

Τρέξτε:   python test_crazyflie_fake.py        (~25 s: η πτήση τρέχει σε πραγματικό χρόνο)
"""
import sys
import threading
import time
import types

import numpy as np

from so3 import Exp, R_to_quat
from model import State
from truth_sim import TruthParams, TruthSim

CALLS = []          # (όνομα, ορίσματα) — ό,τι «έστειλε» η γέφυρα


# =============================================================================
# Ψεύτικο cflib + ψεύτικο firmware
# =============================================================================
class FakeFirmware:
    """Μετατρέπει τις εντολές ΟΠΩΣ το firmware και τρέχει τον truth_sim."""

    def __init__(self, x0, physics=True):
        from crazyflie_drone import thrust_cmd_to_newton
        self.to_N = thrust_cmd_to_newton
        self.tp = TruthParams(delay=0.0)            # η καθυστέρηση ασυρμάτου είναι «αληθινή» εδώ
        self.sim = TruthSim(self.tp, seed=1)
        self.sim.reset(x0, np.array([self.tp.m * self.tp.g / self.tp.kT0, 0, 0, 0]))
        self.params = {}
        self.thrust_locked = True
        self.u = np.zeros(4)
        self.stopped = False
        self.physics = physics
        self.lock = threading.Lock()

    def setpoint(self, roll, pitch_sent, yawrate, thrust):
        # ό,τι φτάνει στο firmware: το cflib έχει ήδη αλλάξει το πρόσημο του pitch
        rate_mode = all(self.params.get(f"flightmode.stabMode{a}") == 0 for a in ("Roll", "Pitch"))
        assert rate_mode and self.params.get("stabilizer.controller") == 1, "δεν είναι σε rate mode / PID"
        if thrust == 0:
            self.thrust_locked = False
        T = 0.0 if (self.thrust_locked or thrust < 1000) else self.to_N(thrust)
        wx = np.radians(roll)                         # rateDesired.roll  vs  gyro.x
        wy = np.radians(-pitch_sent)                  # rateDesired.pitch = pitch_sent, ελέγχεται με −gyro.y  ->  ωy = −pitch_sent
        wz = np.radians(-yawrate)                     # attitudeRate.yaw = −yaw, yaw αριστερόστροφα
        with self.lock:
            self.u = np.array([T / self.sim.tp.kT0 if T > 0 else 0.0, wx, wy, wz])

    def step(self):
        with self.lock:
            u = np.zeros(4) if self.stopped else self.u.copy()
        self.sim.step(u)
        if self.sim.p[2] < 0:
            self.sim.p[2] = 0.0
            self.sim.v = np.zeros(3)
        y = self.sim.measure()
        q = R_to_quat(y.R)                            # (w, x, y, z)
        return {"stateEstimate.x": y.p[0], "stateEstimate.y": y.p[1], "stateEstimate.z": y.p[2],
                "stateEstimate.vx": y.v[0], "stateEstimate.vy": y.v[1], "stateEstimate.vz": y.v[2],
                "stateEstimate.qw": q[0], "stateEstimate.qx": q[1], "stateEstimate.qy": q[2],
                "stateEstimate.qz": q[3], "pm.vbat": self.sim.measure_vbat()}


FW = None
KNOWN_VARS = {"stateEstimate.x", "stateEstimate.y", "stateEstimate.z", "stateEstimate.vx",
              "stateEstimate.vy", "stateEstimate.vz", "stateEstimate.qw", "stateEstimate.qx",
              "stateEstimate.qy", "stateEstimate.qz", "pm.vbat"}


def install_fake_cflib():
    class Caller:
        def __init__(self):
            self.cbs = []

        def add_callback(self, cb):
            self.cbs.append(cb)

    class LogConfig:
        def __init__(self, name, period_in_ms):
            self.name, self.period, self.vars = name, period_in_ms, []
            self.data_received_cb = Caller()

        def add_variable(self, name, fetch_as=None):
            self.vars.append(name)

        def start(self):
            CALLS.append(("log.start", self.name))

        def stop(self):
            pass

    class Log:
        def __init__(self):
            self.configs = []

        def add_config(self, lg):
            missing = [v for v in lg.vars if v not in KNOWN_VARS]
            if missing:
                raise KeyError(missing[0])
            self.configs.append(lg)

    class Param:
        def set_value(self, name, value):
            CALLS.append(("param", name, value))
            FW.params[name] = int(value)

    class Commander:
        def send_setpoint(self, roll, pitch, yawrate, thrust):
            if not (0 <= thrust <= 0xFFFF) or not isinstance(thrust, int):
                raise ValueError("thrust")
            CALLS.append(("setpoint", roll, pitch, yawrate, thrust))
            FW.setpoint(roll, -pitch, yawrate, thrust)          # ← το cflib στέλνει −pitch

        def send_stop_setpoint(self):
            CALLS.append(("stop",))
            FW.stopped = True

    class Platform:
        def send_arming_request(self, do_arm):
            CALLS.append(("arm", do_arm))

    class Crazyflie:
        def __init__(self, rw_cache=None):
            self.log, self.param, self.commander, self.platform = Log(), Param(), Commander(), Platform()

    class SyncCrazyflie:
        def __init__(self, uri, cf=None):
            self.uri, self.cf = uri, cf
            self._run = False

        def open_link(self):
            CALLS.append(("open", self.uri))
            self._run = True

            def loop():                                   # «firmware»: 100 Hz physics + logging
                t_next = time.perf_counter()
                while self._run:
                    data = FW.step()
                    for lg in self.cf.log.configs:
                        d = {v: data[v] for v in lg.vars}
                        for cb in lg.data_received_cb.cbs:
                            cb(0, d, lg)
                    t_next += 0.01
                    time.sleep(max(0.0, t_next - time.perf_counter()))
            threading.Thread(target=loop, daemon=True).start()

        def close_link(self):
            self._run = False
            CALLS.append(("close",))

    cflib = types.ModuleType("cflib")
    crtp = types.ModuleType("cflib.crtp")
    crtp.init_drivers = lambda: None
    cfmod = types.ModuleType("cflib.crazyflie")
    cfmod.Crazyflie = Crazyflie
    logmod = types.ModuleType("cflib.crazyflie.log")
    logmod.LogConfig = LogConfig
    syncmod = types.ModuleType("cflib.crazyflie.syncCrazyflie")
    syncmod.SyncCrazyflie = SyncCrazyflie
    cflib.crtp, cflib.crazyflie = crtp, cfmod
    sys.modules.update({"cflib": cflib, "cflib.crtp": crtp, "cflib.crazyflie": cfmod,
                        "cflib.crazyflie.log": logmod, "cflib.crazyflie.syncCrazyflie": syncmod})


# =============================================================================
def test_units():
    global FW
    from crazyflie_drone import CrazyflieDrone, thrust_newton_to_cmd
    R0 = Exp(np.array([0.0, 0.0, np.radians(30)]))
    FW = FakeFirmware(State(np.array([0.1, -0.2, 0.0]), R0, np.zeros(3)), physics=True)
    CALLS.clear()
    d = CrazyflieDrone()
    d.connect()
    names = {c[1]: c[2] for c in CALLS if c[0] == "param"}
    assert names == {"stabilizer.controller": 1, "flightmode.stabModeRoll": 0,
                     "flightmode.stabModePitch": 0, "flightmode.stabModeYaw": 0}, names
    assert ("arm", True) in CALLS
    assert ("setpoint", 0, 0, 0, 0) in CALLS                       # ξεκλείδωμα ώσης
    time.sleep(0.05)
    r = d.read()
    assert r.valid and r.age < 0.03
    assert np.allclose(r.x.R, R0, atol=0.05) and np.allclose(r.x.p, [0.1, -0.2, 0.0], atol=0.02)
    CALLS.clear()
    d.send([0.314, 0.1, 0.2, 0.3])
    sp = [c for c in CALLS if c[0] == "setpoint"][-1]
    assert np.allclose(sp[1:4], np.degrees([0.1, 0.2, -0.3])) and sp[4] == thrust_newton_to_cmd(0.314)
    assert np.allclose(FW.u[1:], [0.1, 0.2, 0.3])                 # το «firmware» κατάλαβε τη σωστή ω
    d.stop()
    assert ("stop",) in CALLS
    d.close()
    time.sleep(0.05)
    return sp


def test_stale():
    """Αν σταματήσουν τα logs: valid = False και η ηλικία μεγαλώνει."""
    global FW
    from crazyflie_drone import CrazyflieDrone
    FW = FakeFirmware(State(np.zeros(3), np.eye(3), np.zeros(3)))
    d = CrazyflieDrone()
    d.connect()
    d.scf._run = False                                            # «χάθηκε» ο ασύρματος
    time.sleep(0.15)
    r = d.read()
    d.close()
    assert not r.valid and r.age > 0.1
    return r.age


def test_missing_variable():
    global FW
    from crazyflie_drone import CrazyflieDrone
    FW = FakeFirmware(State(np.zeros(3), np.eye(3), np.zeros(3)))
    d = CrazyflieDrone(cfg={"log_quat_bat": ["stateEstimate.qw", "stateEstimate.qx", "stateEstimate.qy",
                                             "stateEstimate.qz", "pm.batteryVoltage"]})
    try:
        d.connect()
    except RuntimeError as e:
        return str(e)
    raise AssertionError("έπρεπε να αποτύχει")


def test_full_flight():
    """fly.py hover μέσα από τη γέφυρα + ψεύτικο firmware, σε πραγματικό χρόνο."""
    global FW
    import builtins
    import fly
    FW = FakeFirmware(State(np.array([0.2, 0.1, 0.0]), Exp(np.array([0, 0, 0.5])), np.zeros(3)))
    real_input = builtins.input
    builtins.input = lambda *a: ""                                # «Enter»
    fly.KillSwitch.start_keyboard = lambda self, keys="k ": None  # όχι πληκτρολόγιο στο τεστ
    try:
        out = fly.main(["hover", "--time", "5", "--nominal", "--mass", "35.5"])
    finally:
        builtins.input = real_input
    assert out["result"] == "LANDED", out["result"]
    P = np.array(out["logger"].p)
    assert P[:, 2].max() > 0.9 and np.max(np.abs(P[:, :2] - [0.2, 0.1]), axis=0).max() < 0.15
    return out


if __name__ == "__main__":
    install_fake_cflib()
    sp = test_units()
    print(f"OK  γέφυρα: παράμετροι rate mode/PID, όπλιση, ξεκλείδωμα, quaternion -> R")
    print(f"OK  εντολή [0.314 N, 0.1, 0.2, 0.3 rad/s] -> send_setpoint(roll={sp[1]:.2f}, pitch={sp[2]:.2f}, "
          f"yawrate={sp[3]:.2f} deg/s, thrust={sp[4]})")
    print(f"OK  «μπαγιάτικη» μέτρηση μετά από {test_stale():.2f} s -> valid = False")
    print(f"OK  λάθος όνομα μεταβλητής -> «{test_missing_variable()}»")
    print("... ολόκληρη πτήση (fly.py hover) μέσα από τη γέφυρα, σε πραγματικό χρόνο ...")
    out = test_full_flight()
    print(f"OK  πτήση μέσα από τη γέφυρα: {out['result']}, βήματα με καθυστέρηση βρόχου: {out['overruns']}")
