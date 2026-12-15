"""
run_pin_viewer.py — Ένα κλικ στο ▶ του VS Code:
  1. εγκαθιστά το Pinocchio (πακέτο «pin») στο ίδιο Python, αν λείπει
  2. τρέχει το pin_demo.py  (πτήση διέγερσης -> SysID -> LQR -> 4 σενάρια)  -> pin_viewer/pin_demo.json
  3. ανοίγει την 3D αναπαραγωγή στον browser  (http://localhost:8765)
Σταμάτημα: κουμπί ■ (Stop) στο terminal του VS Code.
"""
import functools
import http.server
import os
import subprocess
import sys
import threading
import time
import webbrowser

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path.insert(0, HERE)

def _import_pin():
    try:
        import pinocchio  # noqa: F401
    except ImportError:
        import cmeel_pth  # noqa: F401   (macOS: το cmeel.pth μπορεί να μη διαβαστεί)
        import pinocchio  # noqa: F401


try:
    _import_pin()
except ImportError:
    import traceback
    traceback.print_exc()
    if os.environ.get("PIN_INSTALL_TRIED"):
        sys.exit("\nΤο Pinocchio εγκαταστάθηκε αλλά δεν φορτώνει — δες το σφάλμα παραπάνω.")
    print("Εγκατάσταση Pinocchio (pip install pin) ...", flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "pin"])
    os.environ["PIN_INSTALL_TRIED"] = "1"
    os.execv(sys.executable, [sys.executable, os.path.abspath(__file__)])   # μία φορά, για να «δει» το νέο πακέτο
import pinocchio as pin
print("Pinocchio", pin.__version__, flush=True)

t0 = time.time()
subprocess.check_call([sys.executable, "pin_demo.py"], cwd=HERE)
os.replace(os.path.join(HERE, "pin_demo.json"), os.path.join(HERE, "pin_viewer", "pin_demo.json"))
print(f"Προσομοίωση έτοιμη σε {time.time() - t0:.0f} s", flush=True)

PORT = 8765
handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=os.path.join(HERE, "pin_viewer"))
handler.log_message = lambda *a: None
srv = http.server.ThreadingHTTPServer(("127.0.0.1", PORT), handler)
threading.Timer(0.5, lambda: webbrowser.open(f"http://localhost:{PORT}/#step")).start()
print(f"3D αναπαραγωγή: http://localhost:{PORT}   (Stop ■ για τερματισμό)", flush=True)
srv.serve_forever()
