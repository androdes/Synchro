"""Transport HTTP asynchrone (chevauchement calcul / réseau) et assemblage des étages."""
import io
import os
import queue
import shutil
import threading
from urllib.request import Request, urlopen

import torch


def encoder(objet):
    flux = io.BytesIO()
    torch.save(objet, flux)
    return flux.getvalue()


def decoder(payload):
    return torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)


def ouvrir_reponse(url, action, objet):
    entetes = {"Content-Type": "application/octet-stream"}
    jeton = os.environ.get("SYNCRO_WORKER_TOKEN")
    if jeton:
        entetes["Authorization"] = f"Bearer {jeton}"
    requete = Request(f"{url.rstrip('/')}/{action}", data=encoder(objet), headers=entetes)
    return urlopen(requete, timeout=600)


def appeler(url, action, objet):
    with ouvrir_reponse(url, action, objet) as reponse:
        return decoder(reponse.read())


def telecharger_eclat(url, info, chemin):
    with ouvrir_reponse(url, "eclat", info) as reponse, chemin.open("wb") as sortie:
        shutil.copyfileobj(reponse, sortie, length=1024**2)


def poids_legacy(ckpt, i):
    return {champ: {nom[len(prefixe):]: t for nom, t in ckpt["state"].items()
                    if nom.startswith(prefixe)}
            for champ, prefixe in (("bloc", f"etages.{i}."), ("norme", f"normes_sortie.{i}."))}


def optim_legacy(ckpt, prefixes):
    optim = ckpt.get("opt_state")
    if not optim:
        return None
    ids = optim["param_groups"][0]["params"]
    ids_locaux = [j for nom, j in zip(ckpt["state"], ids, strict=True)
                  if nom.startswith(prefixes)]
    # Ordre local explicite : bloc puis norme (idem pour l’étage 0 avant la norme).
    return {"state": {j: optim["state"][a] for j, a in enumerate(ids_locaux) if a in optim["state"]},
            "param_groups": [dict(optim["param_groups"][0], params=list(range(len(ids_locaux))))]}


class PipelineDistant:
    def __init__(self, urls, run, args, model, step, reprise=None, max_en_vol=2):
        self.urls, self.run = urls, run
        self.model = model
        self.file = queue.Queue(maxsize=max_en_vol)
        self.erreur = None
        self.params_distants = 0
        for i in reversed(range(1, args.etages)):
            p = {
                "run": run, "etage": i, "step": step, "seed": args.seed + i,
                "layers": model.couches_etages[i], "width": args.width, "experts": model.experts_etages[i],
                "largeur_expert": model.largeurs_experts[i], "largeur_partage": model.largeurs_partages[i],
                "top_k": model.top_k_etages[i], "direct": model.contexte_direct, "adam8bit": args.adam8bit,
                "compile": getattr(args, "compile", False),
                "gradient_checkpointing": getattr(args, "gradient_checkpointing", False),
                "partage": getattr(args, "partage", False),
                "geler_llm": getattr(args, "geler_llm", False),
                "suivant": urls[i] if i < len(urls) else None,
            }
            if reprise and reprise.get("format"):
                p["reprise"] = reprise["eclats"][i]
            elif reprise:
                p.update(poids_legacy(reprise, i))
                p["optim"] = optim_legacy(reprise, (f"etages.{i}.", f"normes_sortie.{i}."))
                p["optim_type"] = reprise.get("optim_type", "AdamW")
            recu = appeler(urls[i - 1], "initialiser", p)
            if (recu["etage"], recu["step"]) != (i, step):
                raise RuntimeError("Initialisation des workers désynchronisée.")
            if p["geler_llm"] and not recu.get("geler_llm"):
                raise RuntimeError(f"Mets à jour le worker {i} pour activer --geler-llm.")
            self.params_distants += recu["params"]
        self.thread = threading.Thread(target=self._boucle_envoi, daemon=True)
        self.thread.start()

    def _boucle_envoi(self):
        while True:
            tache = self.file.get()
            try:
                if tache is None:
                    return
                if self.erreur is None:
                    charge, attendu = tache
                    recu = appeler(self.urls[0], "paquet", charge)
                    if recu["step"] != attendu:
                        raise RuntimeError("Le pipeline n’a pas confirmé le dernier pas du paquet.")
            except Exception as exc:
                self.erreur = exc
            finally:
                self.file.task_done()

    def _verifier_erreur(self):
        if self.erreur is not None:
            raise RuntimeError(f"Erreur pipeline distant : {self.erreur}") from self.erreur

    def paquet(self, step, lots, lrs):
        self._verifier_erreur()
        charge = {"run": self.run, "step": step, "lots": lots, "lrs": lrs,
                  "vocab": self.model.token.weight.detach().to(device="cpu", dtype=torch.bfloat16, copy=True)}
        self.file.put((charge, step + len(lots)))

    def synchroniser(self):
        self.file.join()
        self._verifier_erreur()

    def fermer(self):
        self.file.put(None)
        self.thread.join()

    def valider(self, charge):
        return appeler(self.urls[0], "valider", dict(charge, run=self.run))

    def sauvegarder(self, step):
        self.synchroniser()
        eclats = []
        for i, url in enumerate(self.urls, 1):
            snap = appeler(url, "snapshot", {"run": self.run, "step": step})
            if (snap["etage"], snap["step"]) != (i, step):
                raise RuntimeError("Les workers ne sont pas au même pas.")
            eclats.append(dict(snap, url=url))
        return eclats
