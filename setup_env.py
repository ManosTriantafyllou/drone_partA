"""
setup_env.py — στήνει το περιβάλλον Python για το project (μία φορά ανά υπολογιστή).

    python setup_env.py

Τι κάνει:
  1. Φτιάχνει ένα ΞΕΧΩΡΙΣΤΟ virtual environment στον φάκελο .venv (δίπλα σε αυτό το αρχείο),
     ώστε οι βιβλιοθήκες του drone να μην «μπλέκονται» με άλλα projects.
  2. Εγκαθιστά:
       cflib       — το Python API της Bitcraze για το Crazyflie (ασύρματος, logging, εντολές)
       cfclient    — το γραφικό εργαλείο της Bitcraze (firmware, Lighthouse, έλεγχοι)
       numpy, scipy, matplotlib, pytest
  3. Ελέγχει ότι όλα «φορτώνουν» και ψάχνει για Crazyradio στο USB.

Μετά: στο VS Code ανοίξτε τον φάκελο drone_partA (File -> Open Folder) και διαλέξτε τον interpreter
       .venv  (κάτω δεξιά, εκεί που γράφει την έκδοση Python).
Windows: για το Crazyradio χρειάζεται και USB driver (Zadig) — δείτε τις οδηγίες της Bitcraze.
"""
import os
import subprocess
import sys
import venv

HERE = os.path.dirname(os.path.abspath(__file__))
VENV = os.path.join(HERE, ".venv")
PY = os.path.join(VENV, "Scripts", "python.exe") if os.name == "nt" else os.path.join(VENV, "bin", "python")
PACKAGES = ["cflib", "cfclient", "numpy", "scipy", "matplotlib", "pytest"]


def run(cmd):
    print("\n$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main():
    if sys.version_info < (3, 10):
        sys.exit(f"Χρειάζεται Python ≥ 3.10 (το cflib το απαιτεί). Αυτή είναι {sys.version.split()[0]}.")
    if not os.path.exists(PY):
        print(f"1) Δημιουργία virtual environment στο {VENV}")
        venv.EnvBuilder(with_pip=True).create(VENV)
    else:
        print(f"1) Υπάρχει ήδη virtual environment στο {VENV}")

    print("2) Εγκατάσταση βιβλιοθηκών (μπορεί να πάρει λίγα λεπτά)")
    run([PY, "-m", "pip", "install", "--upgrade", "pip"])
    run([PY, "-m", "pip", "install", *PACKAGES])

    print("\n3) Έλεγχος")
    check = r"""
import importlib, sys
print("Python", sys.version.split()[0])
for m in ["numpy", "scipy", "matplotlib", "cflib", "cfclient"]:
    mod = importlib.import_module(m)
    print(f"  OK  {m:11s} {getattr(mod, '__version__', '')}")
import cflib.crtp
cflib.crtp.init_drivers()
found = cflib.crtp.scan_interfaces()
print("  Crazyflie που βρέθηκαν:", [f[0] for f in found] if found else
      "κανένα (λογικό αν δεν είναι συνδεδεμένο Crazyradio ή αναμμένο drone)")
"""
    run([PY, "-c", check])
    print("\nΈτοιμο. Στο VS Code: κάνε κλικ στην έκδοση Python κάτω δεξιά και διάλεξε το '.venv'.")
    print("Το γραφικό εργαλείο ανοίγει με:", os.path.join(os.path.dirname(PY), "cfclient"))
    if os.name == "nt":
        print("Windows: αν δεν βρίσκεται το Crazyradio, εγκαταστήστε τον USB driver με το Zadig.")


if __name__ == "__main__":
    main()
