"""Optional Gemini layer: rephrases the rule-based explanation in smoother French.

Safety design: the model only receives facts already computed by our pipeline, and its answer is
REJECTED if it contains a number that is not in those facts. Any failure (no key, network, quota,
rejected output) returns None and the caller keeps the rule-based text. The key stays server-side.
"""
import json
import os
import re

MODEL_DEFAULT = "gemini-3-flash-preview"  # override with GEMINI_MODEL (model names change often)

SYSTEM = (
    "Tu es un assistant de maintenance industrielle. Tu reformules en français clair, pour un technicien, "
    "l'explication d'une prédiction de panne de moteur. Règles strictes : utilise UNIQUEMENT les faits fournis ; "
    "n'invente aucun chiffre, aucune cause, aucune pièce ; ne présente jamais la prédiction comme une certitude ; "
    "mentionne la marge d'erreur si elle est fournie ; 3 à 5 phrases, sans titre ni liste ; "
    "termine en rappelant que la décision finale revient au technicien."
)
_NUM = re.compile(r"(?<![\w.])\d+(?:[.,]\d+)?(?!\w)")


def is_configured() -> bool:
    return bool(os.getenv("GEMINI_API_KEY"))


def facts(res: dict, factors: list[dict], horizon: int, rmse: float | None) -> dict:
    from src.models.narrative import LEVEL_FR, enrich

    return {
        "niveau_de_risque": LEVEL_FR[res["risk_level"]],
        "duree_de_vie_restante_cycles": round(res["rul_cycles"]),
        "probabilite_de_panne_pourcent": round(res["failure_probability"] * 100),
        "horizon_de_panne_cycles": horizon,
        "erreur_typique_du_modele_cycles": None if rmse is None else round(rmse),
        "signaux_principaux": [
            {"signal": f["label"], "effet": "raccourcit" if f["contribution"] < 0 else "rallonge",
             "effet_en_cycles": round(abs(f["contribution"]))}
            for f in enrich(factors)[:3]
        ],
    }


def _allowed_numbers(f: dict) -> list[float]:
    nums = [f["duree_de_vie_restante_cycles"], f["probabilite_de_panne_pourcent"], f["horizon_de_panne_cycles"],
            60, 125, 30]
    if f["erreur_typique_du_modele_cycles"] is not None:
        nums.append(f["erreur_typique_du_modele_cycles"])
    for s in f["signaux_principaux"]:
        nums.append(s["effet_en_cycles"])
        nums += [int(n) for n in re.findall(r"(?<![A-Za-z])\d+(?= cycles)", s["signal"])]
    return nums


def numbers_ok(text: str, f: dict) -> bool:
    """True if every standalone number in `text` is a small count (1-5) or matches a known fact."""
    allowed = _allowed_numbers(f)
    for m in _NUM.findall(text):
        n = float(m.replace(",", "."))
        if n.is_integer() and 1 <= n <= 5:
            continue
        if not any(abs(n - a) <= 0.5 for a in allowed):
            return False
    return True


def _generate(prompt: str) -> str:
    from google import genai
    from google.genai import types

    client = genai.Client()  # reads GEMINI_API_KEY from the environment
    r = client.models.generate_content(
        model=os.getenv("GEMINI_MODEL", MODEL_DEFAULT), contents=prompt,
        config=types.GenerateContentConfig(system_instruction=SYSTEM, temperature=0.2, max_output_tokens=1024,
                                           http_options=types.HttpOptions(timeout=15000)),
    )
    return r.text or ""


def rephrase(res: dict, factors: list[dict], horizon: int, rmse: float | None = None) -> tuple[str | None, str]:
    """Return (text or None, status) with status in {"ok", "no_key", "error", "rejected"}."""
    if not is_configured():
        return None, "no_key"
    f = facts(res, factors, horizon, rmse)
    try:
        text = _generate("Faits (JSON) :\n" + json.dumps(f, ensure_ascii=False)).strip()
    except Exception:  # noqa: BLE001 - network, quota, invalid key...: never break the app
        return None, "error"
    if not text or not numbers_ok(text, f):
        return None, "rejected"
    return text, "ok"