# Crazyflie — Μέρος Α (Model 2): από την προσομοίωση στο πραγματικό drone

## 1. Εγκατάσταση (μία φορά ανά laptop)

```
python setup_env.py
```
Φτιάχνει το `.venv` με `cflib`, `cfclient`, `numpy`, `scipy`, `matplotlib`, `pytest`.
Στο VS Code ανοίξτε τον φάκελο `drone_partA` και διαλέξτε τον interpreter `.venv` (κάτω δεξιά).
**Windows:** για το Crazyradio χρειάζεται USB driver (Zadig) — οδηγίες της Bitcraze.

## 2. Έλεγχος ότι όλα δουλεύουν (χωρίς drone)

| Εντολή | Τι ελέγχει |
|---|---|
| `python test_so3.py`, `test_model.py`, `test_jacobians.py`, `test_hover_lqr.py` | Φάση 0 (τεστ 1–3) |
| `python test_truth_sim.py`, `test_sysid.py`, `test_closed_loop.py` | Sim2Sim (τεστ 4) |
| `python test_flight_sim.py` | ασφάλεια + logging |
| `python test_crazyflie_fake.py` | η γέφυρα με «ψεύτικο» cflib/firmware (πρόσημα!) |
| `python test_fly_sim.py` | όλη η διαδικασία του εργαστηρίου, στην προσομοίωση |
| `python test_evaluate_flights.py` | αξιολόγηση πτήσεων (RMSE, σφάλμα στάσης, χρόνος υπολογισμού) |

Κάθε `fly.py` εντολή τρέχει και στην προσομοίωση με `--sim`.

## 3. Πριν το εργαστήριο

* `crazyflie_drone.py` → `LAB_CONFIG`: **URI** του drone σας.
* `safety.py` → `CAGE_LO`, `CAGE_HI`: οι **επίσημες** συντεταγμένες του κλουβιού (τώρα: από τις base stations).
* Ζύγισμα drone (με μπαταρία, Lighthouse deck, guards) → γραμμάρια για το `--mass`.

## 4. Στο εργαστήριο — με αυτή τη σειρά

0. **Έλεγχος σύνδεσης** (μοτέρ σβηστά): `python preflight_check.py` — Crazyradio, scan/URI, firmware,
   Lighthouse deck, μπαταρία, θέση.  Μόνο ανάγνωση.  (Κλείστε το cfclient πριν: ένα πρόγραμμα τη φορά.)
1. **cfclient** (`cfclient` στο τερματικό): σύνδεση, firmware, φόρτωση `lighthouse_config.yaml`,
   έλεγχος ότι το drone «βλέπει» τις base stations.
2. **Frames με το χέρι** (μοτέρ σβηστά): `python ground_check.py frames` — δείτε τι πρέπει να αλλάζει.
3. **Shadow mode** (μοτέρ σβηστά): `python ground_check.py shadow`.
4. **Πρώτη πτήση**: `python fly.py hover --mass <γραμμάρια>` — 10 s στο 1 m, χέρι στο kill-switch.
   (Χωρίς SysID το drone «κάθεται» λίγο χαμηλά: αναμενόμενο.)
5. **Δύο πτήσεις SysID**: `python fly.py sysid --mass <g>` και `python fly.py sysid --mass <g> --seed 5`
6. **SysID**: `python identify_from_log.py logs/<1η>.npz --mass <g> --heldout logs/<2η>.npz` → `params.json`
   και γράφημα επαλήθευσης `logs/sysid_<1η>.png` (κόστη, kT(V), open-loop πρόβλεψη στη held-out πτήση).
   **Βαθμονόμηση ώσης–τάσης kT(V):** κάντε πτήσεις `sysid` και με μισή / χαμηλή μπαταρία και δώστε τες
   με `--calib logs/<μισή>.npz logs/<χαμηλή>.npz` — σε μία πτήση η τάση αλλάζει λίγο και η κλίση
   dkT/dV βγαίνει αβέβαιη (στην προσομοίωση: +53 % από 1 πτήση, −2 % από 3 πτήσεις).
7. **Hover + step με τις νέες παραμέτρους**: `python fly.py hover`, `python fly.py step`
8. **Αξιολόγηση όλων των πτήσεων**: `python evaluate_flights.py logs/a.npz logs/b.npz ... --names ...`
   → πίνακας + `logs/eval.csv` + `logs/eval_flights.png` (θέση vs στόχος, σφάλματα, χρόνος) +
   `logs/eval_summary.png`.  Γρήγορο γράφημα μίας πτήσης: `python plot_log.py logs/<πτήση>.npz`

## 5. Τι γράφει κάθε log (`logs/*.npz`)

Σε κάθε βήμα 10 ms: χρόνος, μέτρηση (p, R, v), εντολή u, τάση μπαταρίας, valid, mode,
**στόχος** (p_ref, R_ref, v_ref) και **χρόνος υπολογισμού** του ελεγκτή (t_comp).
Παλιά logs (χωρίς στόχο) διαβάζονται κανονικά.

## 6. Ώση και μπαταρία

Ο ελεγκτής στέλνει `T_cmd = T_επιθυμητή / kT(V)`, με V τη μετρημένη τάση (pm.vbat, φιλτραρισμένη).
`kT(V) = kT0 + kV·(V − V_ref)` βγαίνει από το SysID.  Ο προσομοιωτής έχει μπαταρία που αδειάζει
και «βουλιάζει» με το φορτίο, kT ∝ (V/V_ref)², και (προαιρετικά) απότομες ριπές ανέμου
(`TruthParams(gust_rate=..., gust_amp=...)`).

**Kill-switch:** πλήκτρο `k` ή ΚΕΝΟ ή Ctrl+C.  Αυτόματα: geofence (0.4 m), μπαταρία < 3.3 V,
χάσιμο Lighthouse, κλίση > 70°.  Και το firmware: χωρίς εντολές 0.5 s → ισιώνει, 2 s → σβήνει.
