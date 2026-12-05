"""Plain-French explanation of ONE prediction, built from its local SHAP factors.
Rule-based (no LLM): deterministic, free, works offline. An LLM layer can later rephrase this text."""
import re

SENSOR_NAMES = {
    "sensor_1": "T2 (température d'entrée)", "sensor_2": "T24 (température sortie compresseur BP)",
    "sensor_3": "T30 (température sortie compresseur HP)", "sensor_4": "T50 (température sortie turbine BP)",
    "sensor_7": "P30 (pression sortie compresseur HP)", "sensor_8": "Nf (vitesse de soufflante)",
    "sensor_9": "Nc (vitesse du cœur)", "sensor_11": "Ps30 (pression statique compresseur HP)",
    "sensor_12": "phi (ratio débit carburant / Ps30)", "sensor_13": "NRf (vitesse soufflante corrigée)",
    "sensor_14": "NRc (vitesse cœur corrigée)", "sensor_15": "BPR (taux de dilution)",
    "sensor_17": "htBleed (enthalpie de prélèvement)", "sensor_20": "W31 (débit de refroidissement turbine HP)",
    "sensor_21": "W32 (débit de refroidissement turbine BP)",
}
LEVEL_FR = {"green": "Normal", "orange": "À surveiller", "red": "Maintenance requise"}
ACTION = {
    "green": "Aucune action immédiate n'est suggérée ; poursuivre le suivi habituel.",
    "orange": "Il est conseillé de planifier une inspection dans les prochains cycles.",
    "red": "Il est conseillé de prévoir une intervention de maintenance rapidement.",
}
_PAT = re.compile(r"^(sensor_\d+|setting_\d)(?:_(mean|std|slope)_(\d+))?$")


def describe_feature(name: str) -> tuple[str, str]:
    """Return (long French label, short label for charts)."""
    if name == "cycle":
        return "l'âge du moteur (numéro de cycle)", "âge (cycle)"
    m = _PAT.match(name)
    if not m:
        return name, name
    base, stat, w = m.groups()
    if base.startswith("setting_"):
        k = base[-1]
        long, short = f"le réglage opérationnel {k}", f"réglage {k}"
    else:
        long = SENSOR_NAMES.get(base, base)
        short = long.split(" ")[0] if base in SENSOR_NAMES else base
    if stat is None:
        return f"{long}, valeur actuelle", f"{short} · actuel"
    what = {"mean": "moyenne", "std": "variabilité", "slope": "évolution"}[stat]
    return f"{long}, {what} sur {w} cycles", f"{short} · {what} {w}"


def enrich(factors: list[dict]) -> list[dict]:
    out = []
    for f in factors:
        long, short = describe_feature(f["feature"])
        out.append({**f, "label": long, "short": short})
    return out


def build_text(res: dict, factors: list[dict], horizon: int, rmse: float | None = None) -> list[str]:
    paras = [
        f"Le moteur est classé « {LEVEL_FR[res['risk_level']]} » : sa durée de vie restante est estimée à "
        f"{res['rul_cycles']:.0f} cycles et la probabilité de panne dans les {horizon} prochains cycles est de "
        f"{res['failure_probability'] * 100:.0f} %."
    ]
    top = []
    for f in enrich(factors)[:3]:
        verb = "raccourcit" if f["contribution"] < 0 else "rallonge"
        top.append(f"{f['label']} ({verb} la durée de vie estimée d'environ {abs(f['contribution']):.0f} cycles)")
    if top:
        paras.append("Les signaux qui pèsent le plus dans cette estimation : " + " ; ".join(top) + ".")
    if rmse is not None:
        paras.append(f"À titre indicatif, l'erreur typique du modèle sur les moteurs de test est d'environ ±{rmse:.0f} cycles.")
    if "warning" in res:
        paras.append("Moins de 30 cycles ont été fournis : cette prédiction est moins fiable.")
    paras.append(ACTION[res["risk_level"]] + " Outil d'aide à la décision : la décision finale revient au technicien.")
    return paras