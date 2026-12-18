import os
import re
import json
import math
import warnings
import numpy as np
import requests
import cfgrib
import time
from datetime import datetime, timezone, timedelta

warnings.filterwarnings("ignore", category=FutureWarning)

# ==========================================================
# BLOC 1 : TES RÉGLAGES (CLÉ API + ZONE LA RÉUNION)
# ==========================================================
API_KEY = os.environ.get("METEOFRANCE_API_KEY", "")
if not API_KEY:
    raise Exception("Clé API manquante ! Configure le secret METEOFRANCE_API_KEY sur GitHub.")

# Boîte géographique englobant toute l'île de La Réunion
LAT_MIN, LAT_MAX = -21.45, -20.80
LON_MIN, LON_MAX = 55.15, 55.90

MAX_ECHEANCES = 24
FICHIER_SORTIE = "arome-reunion-grille.json"
FICHIER_TEMP_GRIB = "temp_arome_reunion.grib2"

# ==========================================================
# FONCTION UTILITAIRE : CALCUL DU POINT DE ROSÉE (MAGNUS)
# ==========================================================
def calculer_point_de_rosee_grille(temp_c_arr, hum_arr):
    # Évite les erreurs sur valeurs nulles ou <= 0
    hum_safe = np.clip(hum_arr, 1.0, 100.0)
    a, b = 17.27, 237.7
    alpha = ((a * temp_c_arr) / (b + temp_c_arr)) + np.log(hum_safe / 100.0)
    return (b * alpha) / (a - alpha)

# ==========================================================
# BLOC 2 : DÉCOUPE DE LA GRILLE LA RÉUNION (SP1 & SP2)
# ==========================================================
def extraire_grille_reunion(chemin_grib):
    datasets = cfgrib.open_datasets(chemin_grib, backend_kwargs={"indexpath": ""})
    lats_out = None
    lons_out = None
    grille = {}

    for ds in datasets:
        if "latitude" not in ds.coords or "longitude" not in ds.coords:
            continue

        lat_vals = ds["latitude"].values
        lon_vals = ds["longitude"].values
        lat_slice = slice(LAT_MIN, LAT_MAX) if lat_vals[0] < lat_vals[-1] else slice(LAT_MAX, LAT_MIN)
        lon_slice = slice(LON_MIN, LON_MAX) if lon_vals[0] < lon_vals[-1] else slice(LON_MAX, LON_MIN)

        sub = ds.sel(latitude=lat_slice, longitude=lon_slice)
        if lats_out is None:
            lats_out = [round(float(x), 3) for x in sub["latitude"].values]
            lons_out = [round(float(x), 3) for x in sub["longitude"].values]

        # Température 2m (°C)
        if "t2m" in sub.data_vars:
            t_c = sub["t2m"].values - 273.15
            grille["t"] = np.round(t_c, 1).tolist()

        # Humidité relative 2m (%)
        if "r2" in sub.data_vars:
            r_pct = sub["r2"].values
            grille["h"] = np.round(r_pct).astype(int).tolist()

        # Vent moyen 10m (km/h)
        if "si10" in sub.data_vars:
            grille["v"] = np.round(sub["si10"].values * 3.6, 1).tolist()
        elif "u10" in sub.data_vars and "v10" in sub.data_vars:
            u = sub["u10"].values
            v = sub["v10"].values
            grille["v"] = np.round(np.sqrt(u**2 + v**2) * 3.6, 1).tolist()

        # Direction du vent 10m (degrés)
        if "wdir10" in sub.data_vars:
            grille["wdir"] = np.round(sub["wdir10"].values).astype(int).tolist()

        # Rafales de vent 10m (km/h)
        if "fg10" in sub.data_vars:
            grille["raf"] = np.round(sub["fg10"].values * 3.6, 1).tolist()

        # Pluie cumulée (tp) -> stockée en kg/m² (= mm)
        if "tp" in sub.data_vars:
            grille["tp_cumul"] = np.round(sub["tp"].values, 2).tolist()

        # Nuages totaux (NEBUL) dans SP1
        if "tcc" in sub.data_vars:
            val = sub["tcc"].values
            pct = val * 100 if np.nanmax(val) <= 1.0 else val
            grille["n"] = np.round(pct).astype(int).tolist()
        elif "unknown" in sub.data_vars:
            val = sub["unknown"].values
            pct = val * 100 if np.nanmax(val) <= 1.0 else val
            grille["n"] = np.round(pct).astype(int).tolist()

        # Nuages détaillés (bas / moyens / hauts) dans SP2
        for cle_grib, cle_json in [("lcc", "nb"), ("mcc", "nm"), ("hcc", "nh")]:
            if cle_grib in sub.data_vars:
                val = sub[cle_grib].values
                pct = val * 100 if np.nanmax(val) <= 1.0 else val
                grille[cle_json] = np.round(pct).astype(int).tolist()

    # Calcul du point de rosée si T° et Humidité sont présents
    if "t" in grille and "h" in grille:
        t_arr = np.array(grille["t"], dtype=float)
        h_arr = np.array(grille["h"], dtype=float)
        td_arr = calculer_point_de_rosee_grille(t_arr, h_arr)
        grille["td"] = np.round(td_arr, 1).tolist()

    return lats_out, lons_out, grille

# ==========================================================
# BLOC 3 : TÉLÉCHARGEMENT (SP1 + SP2) & CRÉATION DU JSON
# ==========================================================
def telecharger_grib_avec_retry(url_dl, headers, chemin_sortie):
    import time
    for essai in range(3):
        try:
            r = requests.get(url_dl, headers=headers, stream=True, timeout=30)
            if r.status_code == 200:
                with open(chemin_sortie, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
                return True
        except requests.RequestException:
            time.sleep(2)
    return False

def requete_avec_retry(url, headers, max_essais=3, delai=15):
    """Tente une requête GET jusqu'à 3 fois en cas d'erreur serveur (500, 502, 503, 504) ou de coupure."""
    import time
    for essai in range(1, max_essais + 1):
        try:
            r = requests.get(url, headers=headers, timeout=60)
            r.raise_for_status()
            return r
        except requests.exceptions.RequestException as e:
            if essai == max_essais:
                raise
            print(f"⚠️ Erreur ({e}). Nouvelle tentative {essai + 1}/{max_essais} dans {delai}s...")
            time.sleep(delai)


def executer():
    import time
    headers = {"apikey": API_KEY}
    base_url = "https://public-api.meteofrance.fr/previnum/DPPaquetAROME-OM/v1/models/AROME-OM-INDIEN/grids/0.025/packages"

    print("1/3 - Recherche du run SP1 & SP2 (AROME-OM-INDIEN 0.025)...")
    r_info_sp1 = requete_avec_retry(f"{base_url}/SP1", headers=headers)
    links_sp1 = r_info_sp1.json().get("links", [])
    liens_runs_sp1 = [l.get("href") for l in links_sp1 if l.get("rel", "").endswith("/data") or l.get("rel") == "data"]
    if not liens_runs_sp1:
        raise Exception("Aucun run trouvé pour SP1.")

    # Dernier run disponible
    url_run_sp1 = liens_runs_sp1[-1]
    url_run_sp1 = url_run_sp1.replace("/DPPaquetAROME-OM/models/", "/DPPaquetAROME-OM/v1/models/")

    match_ref = re.search(r"referencetime=([^&]+)", url_run_sp1)
    ref_time_str = match_ref.group(1) if match_ref else datetime.now(timezone.utc).isoformat()
    ref_time_dt = datetime.fromisoformat(ref_time_str.replace("Z", "+00:00"))

    # Liste des échéances SP1
    r_run_sp1 = requests.get(url_run_sp1, headers=headers)
    r_run_sp1.raise_for_status()
    liens_ech_sp1 = [
        l.get("href") for l in r_run_sp1.json().get("links", [])
        if l.get("rel", "").endswith("/data") or l.get("rel") == "data" or "productOrien" in l.get("href", "") or "format=grib2" in l.get("href", "")
    ]

    # Liste des échéances SP2 pour le MÊME referencetime
    url_run_sp2 = f"{base_url}/SP2?&referencetime={ref_time_str}"
    r_run_sp2 = requests.get(url_run_sp2, headers=headers)
    liens_ech_sp2 = []
    if r_run_sp2.status_code == 200:
        liens_ech_sp2 = [
            l.get("href") for l in r_run_sp2.json().get("links", [])
            if l.get("rel", "").endswith("/data") or l.get("rel") == "data" or "productOrien" in l.get("href", "") or "format=grib2" in l.get("href", "")
        ]

    print(f"2/3 - Run du {ref_time_str}. Découpe SP1 + SP2 sur {min(MAX_ECHEANCES, len(liens_ech_sp1))} échéances...")
    lats_ref, lons_ref = None, None
    heures_data = []
    tp_precedent = None

    for i, url_dl_sp1 in enumerate(liens_ech_sp1[:MAX_ECHEANCES]):
        url_dl_sp1 = url_dl_sp1.replace("/DPPaquetAROME-OM/models/", "/DPPaquetAROME-OM/v1/models/")
        if not telecharger_grib_avec_retry(url_dl_sp1, headers, FICHIER_TEMP_GRIB):
            print(f"  [!] SP1 +{i}h ignorée")
            continue

        try:
            lats, lons, grille = extraire_grille_reunion(FICHIER_TEMP_GRIB)
            if lats_ref is None:
                lats_ref, lons_ref = lats, lons

            # Conversion du cumul de pluie 'tp' en pluie HORAIRE (mm/h)
            if "tp_cumul" in grille:
                arr_cur = np.array(grille.pop("tp_cumul"), dtype=float)
                pluie_h = np.maximum(0.0, arr_cur if tp_precedent is None else (arr_cur - tp_precedent))
                tp_precedent = arr_cur
                grille["p"] = np.round(pluie_h, 1).tolist()

            # Ajout des nuages bas/moyens/hauts depuis SP2 (si disponibles pour cette échéance)
            if i < len(liens_ech_sp2):
                url_dl_sp2 = liens_ech_sp2[i].replace("/DPPaquetAROME-OM/models/", "/DPPaquetAROME-OM/v1/models/")
                time.sleep(0.2)
                if telecharger_grib_avec_retry(url_dl_sp2, headers, FICHIER_TEMP_GRIB):
                    _, _, grille_sp2 = extraire_grille_reunion(FICHIER_TEMP_GRIB)
                    for k in ["nb", "nm", "nh"]:
                        if k in grille_sp2:
                            grille[k] = grille_sp2[k]

            heure_valide = ref_time_dt + timedelta(hours=i)
            heures_data.append({
                "idx": i,
                "dt": heure_valide.isoformat(),
                "g": grille
            })
            print(f"  [OK] +{i}h (SP1 + SP2)")
        except Exception as e:
            print(f"  [!] Erreur décodage échéance {i} : {e}")

        time.sleep(0.25)

    resultat = {
        "modele": "AROME-OM-INDIEN 0.025 (SP1+SP2)",
        "run_reference": ref_time_str,
        "date_recuperation": datetime.now(timezone.utc).isoformat(),
        "mis_a_jour": datetime.now(timezone.utc).isoformat(),
        "lats": lats_ref,
        "lons": lons_ref,
        "heures": heures_data
    }

    with open(FICHIER_SORTIE, "w", encoding="utf-8") as f:
        json.dump(resultat, f, separators=(",", ":"), ensure_ascii=False)

    taille_ko = os.path.getsize(FICHIER_SORTIE) / 1024
    print(f"\n✅ 3/3 - Terminé ! '{FICHIER_SORTIE}' créé ({taille_ko:.0f} Ko) avec nuages bas/moyens/hauts.")
# ==========================================================
# BLOC 4 : DÉMARRAGE DU SCRIPT
# ==========================================================
if __name__ == "__main__":
    try:
        executer()
    except Exception as e:
        print(f"\n❌ Erreur : {e}")
    finally:
        if os.path.exists(FICHIER_TEMP_GRIB):
            os.remove(FICHIER_TEMP_GRIB)