"""Constantes et chemins de l'atelier MoE."""
from pathlib import Path

HERE = Path(__file__).parent
DATA_DIR = HERE / "data"
TOKENIZER_DEFAULT = HERE / "comparaison" / "tokenizer_bpe.json"
RESULTATS = HERE / "resultats"
ESSAIS = HERE / "essais"

WIKIPEDIA = "Wikipédia français fourni"
IMPORT = "Importer des fichiers"
HUGGINGFACE = "Hugging Face"

MODE_GUI = "avec"
EXTENSIONS = {".txt", ".jsonl"}
PAD, BOS, UNK, EOS = 0, 1, 2, 3
IMG = "[IMG]"


WIDTH, CONTEXT, VOCAB_SIZE = 80, 128, 512
LAYERS, EXPERTS, TOP_K = 4, 4, 2

MODES = ("sans", "avec", "predit")
TITRES = {
    "sans": "Sans contexte direct",
    "avec": "Avec contexte direct",
    "predit": "Brouillon prédit",
}


CHAMPS_REPARTITION = ("couches_etages", "experts_etages", "top_k_etages")


def repartition_etages(layers, etages, experts, top_k, couches_etages=None, experts_etages=None, top_k_etages=None):
    """Résout le profil par étage, avec la répartition historique par défaut."""
    if etages < 1:
        raise ValueError("Il faut au moins un étage.")
    base, reste = divmod(layers, etages)
    couches = tuple(couches_etages) if couches_etages is not None else tuple(
        base + int(i < reste) for i in range(etages))
    experts_par_etage = tuple(experts_etages) if experts_etages is not None else (experts,) * etages
    if len(couches) != etages or any(type(n) is not int or n < 1 for n in couches):
        raise ValueError("Indique un nombre positif de couches pour chacun des étages.")
    if len(experts_par_etage) != etages or any(type(n) is not int or n < 0 for n in experts_par_etage):
        raise ValueError("Indique un nombre d’experts positif ou nul pour chacun des étages.")
    seuils = tuple(top_k_etages) if top_k_etages is not None else (top_k,) * etages
    if len(seuils) != etages or any(type(k) is not int or k < 1 or (n and k > n)
                                    for n, k in zip(experts_par_etage, seuils)):
        raise ValueError("Le top-k doit être positif et inférieur ou égal au nombre d’experts de chaque étage MoE.")
    return couches, experts_par_etage, seuils


def champs_repartition(objet):
    """Métadonnées facultatives, absentes des configurations uniformes historiques."""
    lire = objet.get if isinstance(objet, dict) else lambda k: getattr(objet, k, None)
    return {k: valeur for k in CHAMPS_REPARTITION if (valeur := lire(k)) is not None}


def memoire_disponible(proc=Path("/proc"), cgroups=Path("/sys/fs/cgroup")):
    """Budget conservateur en octets, incluant la limite souple du conteneur et le cache facturé."""
    import sys
    if sys.platform == "win32" and proc == Path("/proc"):
        import psutil
        ram = psutil.virtual_memory()
        return dict(total=ram.total, libre=ram.available, conteneur=False)
    try:
        champs = dict(l.split(":", 1) for l in (proc / "meminfo").read_text().splitlines())
        total, libre = (int(champs[n].split()[0])*1024 for n in ("MemTotal", "MemAvailable"))
    except (OSError, KeyError, ValueError):
        return dict(total=None, libre=None, conteneur=False)
    hote = total
    try:
        groupes = (proc / "self/cgroup").read_text().splitlines()
    except OSError:
        groupes = []
    for racine, compte, limites in (
        (cgroups / "memory", "memory.usage_in_bytes", ("memory.limit_in_bytes", "memory.soft_limit_in_bytes")),
        (cgroups, "memory.current", ("memory.max", "memory.high")),
    ):
        chemins = {racine}
        for ligne in groupes:
            _, controleurs, relatif = ligne.split(":", 2)
            if (not controleurs or "memory" in controleurs.split(",")) and ".." not in Path(relatif).parts:
                chemin = racine / relatif.lstrip("/")
                while chemin != racine:
                    chemins.add(chemin)
                    chemin = chemin.parent
        for chemin in chemins:
            try:
                usage = int((chemin / compte).read_text())
            except (OSError, ValueError):
                continue
            for nom in limites:
                try:
                    plafond = int((chemin / nom).read_text())
                except (OSError, ValueError):
                    continue
                if 0 < plafond < hote:
                    total = min(total, plafond)
                    libre = min(libre, max(0, plafond - usage))
    return dict(total=total, libre=libre, conteneur=total < hote)

CHAMPS_LARGEURS = ("largeurs_experts", "largeurs_partages")


def champs_largeurs(objet):
    lire = objet.get if isinstance(objet, dict) else lambda k: getattr(objet, k, None)
    return {k: lire(k) for k in CHAMPS_LARGEURS if lire(k)}


def dimensions_experts(width, etages, largeurs_experts=None, largeurs_partages=None):
    """Une valeur commune ou une par étage. Zéro reprend le multiplicateur historique."""
    def resoudre(valeurs, facteur):
        if valeurs is None:
            valeurs = [0]
        if len(valeurs) not in (1, etages) or any(type(v) is not int or not 0 <= v <= 65536 for v in valeurs):
            raise ValueError("Largeurs des experts entre 0 et 65 536, une valeur commune ou une par étage.")
        return tuple(v or facteur * width for v in valeurs) * (etages if len(valeurs) == 1 else 1)
    return resoudre(largeurs_experts, 3), resoudre(largeurs_partages, 2)
