"""Choix par opération et par forme, isolé pour chaque modèle."""

import hashlib
import json
import os
from pathlib import Path
from statistics import median

import torch

OPTIONS = ("lion4", "experts", "routage", "rope", "entropie", "pages")
MODES = ("standard", "optimise", "adaptatif", "experimental")


def verifier_options(config):
    if not isinstance(config, dict) or set(config) - {"mode", "operations", "ordonnanceur"}:
        raise ValueError("Options de kernels inconnues.")
    if config.get("mode", "standard") not in MODES:
        raise ValueError("Mode de kernels inconnu.")
    ops = config.get("operations", list(OPTIONS))
    if not isinstance(ops, list) or any(k not in OPTIONS for k in ops):
        raise ValueError("Opération CUDA inconnue.")
    if type(config.get("ordonnanceur", False)) is not bool:
        raise ValueError("Ordonnanceur invalide.")


def installer(model, config, device, opt=None):
    config = config or {}
    verifier_options(config)
    model.kernels_config = config
    if config.get("mode", "standard") == "standard" or torch.device(device).type != "cuda":
        return None
    if torch.cuda.get_device_capability(device)[0] < 8:
        print("GPU antérieur à Ampere, calcul standard.", flush=True)
        return None
    try:
        import kernels_cuda
    except (ImportError, OSError) as exc:
        print(f"Triton indisponible, calcul standard ({exc}).", flush=True)
        return None
    pilote = Pilote(config, device, kernels_cuda)
    for i, etage in enumerate(model.etages):
        for module in etage.modules():
            if hasattr(module, "qkv") or hasattr(module, "routeur"):
                module.pilote = pilote
                module.numero = i
        model.normes_sortie[i].pilote = pilote
        model.normes_sortie[i].numero = i
    if opt is not None:
        for composant in getattr(opt, "opts", [opt]):
            composant.pilote = pilote
    return pilote


def chrono(f):
    durees = []
    for _ in range(3):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(4):
            f()
        b.record()
        b.synchronize()
        durees.append(a.elapsed_time(b) / 4)
    return median(durees)


class Pilote:
    def __init__(self, config, device, cuda):
        import triton

        self.cuda = cuda
        self.mode = config["mode"]
        self.ops = set(config.get("operations", OPTIONS))
        self.choix = {}
        self.mesures = {}
        self.erreurs = {}

        self.device = device
        self.dossier = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "syncro" / "kernels"
        self.signature = str(
            (
                torch.cuda.get_device_name(device),
                torch.cuda.get_device_capability(device),
                torch.__version__,
                torch.version.cuda,
                triton.__version__,
                hashlib.sha256(Path(cuda.__file__).read_bytes() + Path(__file__).read_bytes()).hexdigest(),
            )
        )
        self.evenements = {}
        self.temps = {}
        self.charges = {}
        self.contributions = {}
        self.utilises = set()
        self.appels = {}
        self.paquets = 0

    def actif(self, nom, x):
        actif = nom in self.ops and x.is_cuda and nom not in self.erreurs
        return actif

    def compter(self, nom):
        self.utilises.add(nom)
        self.appels[nom] = self.appels.get(nom, 0) + 1

    def echec(self, nom, exc):
        self.erreurs[nom] = str(exc)[:180]
        print(f"Kernel {nom} désactivé · {self.erreurs[nom]}", flush=True)

    def decider(self, nom, cle, fonctions):
        key = (nom, *cle)
        if key in self.choix:
            return self.choix[key]
        fichier = self.dossier / (hashlib.sha256((self.signature + str(key)).encode()).hexdigest() + ".json")
        if self.mode == "adaptatif":
            try:
                mesure = json.loads(fichier.read_text())
                if mesure["choix"] in fonctions and set(mesure["ms"]) == set(fonctions):
                    self.mesures[key] = mesure
                    self.choix[key] = mesure["choix"]
                    return mesure["choix"]
            except (OSError, ValueError, TypeError, KeyError):
                pass
        with (
            torch.no_grad(),
            torch.autocast("cuda", enabled=torch.is_autocast_enabled("cuda"), cache_enabled=False),
        ):
            sorties = [f() for f in fonctions.values()]
            for sortie in sorties[1:]:
                torch.testing.assert_close(sortie, sorties[0], rtol=0.02, atol=0.002, check_stride=False)
            del sorties
            ms = {k: chrono(f) for k, f in fonctions.items()}
        meilleur = min(ms, key=ms.get)
        if "torch" in ms and ms[meilleur] >= ms["torch"] * 0.97:
            meilleur = "torch"
        mesure = dict(choix=meilleur, ms=ms)
        self.mesures[key] = mesure
        self.choix[key] = meilleur
        try:
            self.dossier.mkdir(exist_ok=True, parents=True)
            tmp = fichier.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_text(json.dumps(mesure))
            tmp.replace(fichier)
        except OSError:
            pass
        return meilleur

    def executer(self, nom, cle, reference, variante):
        if nom in self.erreurs:
            return reference()
        try:
            if self.mode == "optimise":
                resultat = variante()
                self.compter(nom)
                return resultat
            choix = self.decider(nom, cle, {"torch": reference, "triton": variante})
            if choix == "triton":
                resultat = variante()
                self.compter(nom)
                return resultat
        except (RuntimeError, AssertionError, ValueError, ImportError) as exc:
            self.echec(nom, exc)
        return reference()

    def lion(self, p, g, m, s, lr):
        # Les essais écrivent uniquement dans des copies. Les poids réels avancent une fois.
        r = 4
        if self.mode != "optimise":
            cle = (p.numel(), str(p.dtype))
            key = ("lion4", *cle)
            if key in self.choix:
                r = int(self.choix[key])
            else:

                def essai(r):
                    def run():
                        pp, mm, ss = p.clone(), m.clone(), s.clone()
                        self.cuda.lion4(pp, g, mm, ss, lr, r)
                        return pp, mm, ss

                    return run

                # La calibration compare trois copies du moment, sans risquer de saturer la carte.
                if torch.cuda.mem_get_info(p.device)[0] > p.numel() * 24:
                    try:
                        r = int(self.decider("lion4", cle, {str(n): essai(n) for n in (1, 4, 8)}))
                    except torch.OutOfMemoryError:
                        self.choix[key] = "4"
                else:
                    self.choix[key] = "4"
        self.cuda.lion4(p, g, m, s, lr, r)
        self.compter("lion4")

    def nouveau_paquet(self):
        # Ne jamais changer le graphe entre le forward et le recalcul du backward.
        self.paquets += 1
        if self.mode == "experimental" and self.paquets % 64 == 0 and self.choix:
            self.choix.pop(next(iter(self.choix)))

    def observer(self, i, indices, n):
        if self.paquets % 8 == 1 and i not in self.contributions:
            compte = torch.zeros(n, device=indices.device, dtype=torch.int32)
            ids = indices.flatten()
            compte.scatter_add_(0, ids, torch.ones_like(ids, dtype=torch.int32))
            self.contributions[i] = compte

    def marquer(self, etage):
        if len(self.evenements.get(etage, [])) == 2:
            a, b = self.evenements.pop(etage)
            if b.query():
                self.temps[etage] = round(a.elapsed_time(b), 3)
        evt = torch.cuda.Event(enable_timing=True)
        evt.record()
        self.evenements.setdefault(etage, []).append(evt)

    def bilan(self):
        for i, evts in self.evenements.items():
            if len(evts) == 2 and evts[-1].query():
                self.temps[i] = round(evts[0].elapsed_time(evts[1]), 3)
        for i in list(self.contributions):
            evts = self.evenements.get(i, [])
            if len(evts) == 2 and evts[-1].query():
                compte = self.contributions.pop(i).tolist()
                self.charges[i] = [round(100 * x / max(1, sum(compte)), 1) for x in compte]
        return dict(
            mode=self.mode,
            operations=sorted(self.utilises),
            appels=self.appels.copy(),
            charges=self.charges.copy(),
            erreurs=self.erreurs.copy(),
            etages_ms=self.temps.copy(),
            mesures=[dict(operation=k[0], forme=str(k[1:]), **v) for k, v in self.mesures.items()][-64:],
        )


def ajuster_tampon(suivi, plafond, attente, duree, device):
    """La file change de profondeur sans changer les lots ni le calendrier des gradients."""
    file = suivi.file
    if file is None:
        return
    from config import memoire_disponible

    ram = memoire_disponible()["libre"]
    libre, total = torch.cuda.mem_get_info(device)
    pression = (ram is not None and ram < 512 * 2**20) or libre < total * 0.08
    taille = file.maxsize
    if pression:
        taille = max(1, taille // 2)
    elif attente > max(0.001, duree * 0.04):
        taille = min(plafond, taille + max(1, taille // 2))
    elif file.qsize() >= taille and attente < 0.001:
        taille = max(2, taille - 1)
    if hasattr(suivi, "file_cuda"):
        cible = 1 if pression else min(4, max(1, taille // 2))
        with suivi.file_cuda.not_full:
            suivi.file_cuda.maxsize = cible
            suivi.file_cuda.not_full.notify_all()
        suivi.etat["anticipation_cuda"] = cible
    with file.not_full:
        file.maxsize = min(plafond, taille)
        file.not_full.notify_all()


class MesureKernels:
    """Compare des paquets de même taille, hors première compilation et validation."""
    def __init__(self, mode):
        self.mode = mode
        self.series = {}
        self.chauffe = True

    def ajouter(self, taille, tokens, secondes, mode):
        if mode != self.mode:
            self.mode, self.chauffe = mode, True
            self.series = {k:v for k,v in self.series.items() if k[0]=="standard" and mode!="standard"}
        if self.chauffe:
            self.chauffe = False
        elif secondes > 0 and tokens > 0:
            serie = self.series.setdefault((mode, taille), [])
            serie.append(tokens / secondes)
            del serie[:-20]
        actuelle = self.series.get((mode, taille), [])
        base = self.series.get(("standard", taille), [])
        resultat = dict(mode=mode, nombre=len(actuelle), references=len(base))
        if len(actuelle)>=3:
            resultat["debit"] = median(actuelle)
        if len(base)>=3 and len(actuelle)>=3 and mode!="standard":
            ref, vitesse = median(base), median(actuelle)
            resultat.update(reference=ref, gain=100*(vitesse/ref-1),
                            secondes_million=1e6*(1/ref-1/vitesse))
        return resultat


class CommandeKernels:
    def __init__(self, suivi, pilote, config, possible=True):
        self.suivi = suivi
        self.possible = possible
        self.fichier = Path(suivi.chemin).with_suffix(".kernels") if suivi.chemin else None
        self.config = dict(config or {})
        self.mesure = MesureKernels(pilote.mode if pilote else "standard")
        self.etat = dict(mode=self.mesure.mode, possible=possible,
                         demande=self.config.get("mode","standard"))
        suivi.etat["pilotage"] = self.etat.copy()

    def lire(self, pilote, model, device, opt=None):
        if not self.possible or not self.fichier or not self.fichier.is_file():
            return pilote
        try:
            demande = json.loads(self.fichier.read_text(encoding="utf-8"))
            if demande["id"] == self.etat.get("id"):
                return pilote
            mode = demande["mode"]
            config = dict(self.config, mode=mode)
            verifier_options(config)
            self.etat.update(id=demande["id"], demande=mode)
            if mode != self.etat["mode"]:
                torch.cuda.synchronize(device)
                nouveau = installer(model, config, device, opt)
                if nouveau is None and mode!="standard":
                    model.kernels_config = self.config
                    self.etat["erreur"] = True
                    return pilote
                if nouveau is None:
                    for module in model.modules():
                        if getattr(module,"pilote",None) is pilote:
                            module.pilote = None
                    if opt is not None:
                        for composant in getattr(opt,"opts",[opt]):
                            composant.pilote = None
                pilote = nouveau
                self.etat = dict(id=demande["id"], mode=mode, demande=mode, possible=True)
                self.suivi.etat["kernels"] = None
                print(f"Kernels · {mode}",flush=True)
            self.config = config
            self.etat.pop("erreur",None)
        except (OSError,ValueError,KeyError,RuntimeError,ImportError) as exc:
            self.etat["erreur"] = True
            print(f"Kernels · changement impossible · {exc}",flush=True)
        finally:
            self.suivi.etat["pilotage"] = self.etat.copy()
        return pilote

    def relever(self, taille, tokens, secondes):
        for cle in ("debit","gain","reference","secondes_million"):
            self.etat.pop(cle,None)
        self.etat.update(self.mesure.ajouter(taille,tokens,secondes,self.etat["mode"]))
        self.suivi.etat["pilotage"] = self.etat.copy()

    def reference_pages(self, dossier, pas, taille, actif):
        # Reprise dans le même dossier et sur le même étage. Ne lire que la fin du journal.
        if self.mesure.mode=="standard":
            return
        try:
            with (dossier/"entrainement.log").open("rb") as f:
                f.seek(max(0,f.seek(0,2)-262144))
                lignes=f.read().decode(errors="replace").splitlines()
        except OSError:
            return
        vitesses=[]
        for ligne in reversed(lignes):
            if " {" not in ligne:
                continue
            try:
                r=json.loads(ligne.split(" ",1)[1])
                if "tokens_paquet" not in r or r["step"]>pas:
                    continue
                if r.get("etage_actif")!=actif or r["step"]!=pas:
                    break
                pas-=taille
                if r.get("kernels") or (r.get("pilotage") or {}).get("mode","standard")!="standard":
                    if vitesses:
                        break
                    continue
                if not r.get("perte_temoin") and r["secondes"]>0 and r["tokens_paquet"]>0:
                    vitesses.append(r["tokens_paquet"]/r["secondes"])
                if len(vitesses)==20:
                    break
            except (ValueError,KeyError,TypeError):
                continue
        if vitesses:
            self.mesure.series["standard",taille]=vitesses[::-1]
            self.etat["historique"]=True
