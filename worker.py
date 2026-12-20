"""Worker HTTP d'un étage Syncro, avec loss locale et relais optionnel."""
import argparse
import hmac
import ipaddress
import json
import os
import re
import shutil
from tempfile import TemporaryFile
from threading import Lock
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import torch
from torch import nn

from config import PAD
from modele import Bloc, Experts, Modele, compiler_etages, entrainer_etage
from optimiseurs import adamw, type_optim, verifier_optim
from sauvegarde import ecrire_atomique
from transport_etages import appeler, decoder, encoder
from controleur_sortie import observer
from validation import entropie_supervisee, supervision


class Worker:
    def __init__(self, args):
        self.args = args
        self.device = torch.device(args.device)
        self.run = None

    def etat(self):
        libre = total = None
        if self.device.type == "cuda":
            try:
                libre, total = torch.cuda.mem_get_info(self.device)
            except RuntimeError:
                pass
        return dict(etage=self.args.etage, step=self.step if self.run is not None else None,
                    device=str(self.device), vram_libre=libre, vram_totale=total)

    def initialiser(self, p):
        if p["etage"] != self.args.etage:
            raise ValueError("Index d’étage incompatible.")
        self.run = None
        self.vocab_validation = None
        self.opt = self.params = self.bloc = self.norme = None
        torch.manual_seed(p.get("seed", 19))
        with torch.device(self.device):
            self.bloc = nn.Sequential(*(Bloc(p["width"], p["experts"], p["top_k"], partage=p.get("partage", False), largeur_expert=p.get("largeur_expert"), largeur_partage=p.get("largeur_partage"))
                                        for _ in range(p["layers"])))
            self.norme = nn.LayerNorm(p["width"])
            self.bloc.apply(Modele.initialiser)
        self.params = [*self.bloc.parameters(), *self.norme.parameters()]
        self.opt = adamw(self.params, self.device, self.args.adam8bit or p.get("adam8bit", False))
        etat = p
        if "reprise" in p:
            etat = torch.load(self.chemin_eclat(p["reprise"]), map_location="cpu", weights_only=True, mmap=os.name != "nt")
            if (etat["etage"], etat["step"]) != (self.args.etage, p["step"]):
                raise ValueError("Éclat de reprise désynchronisé.")
        if "bloc" in etat:
            self.bloc.load_state_dict(etat["bloc"])
            self.norme.load_state_dict(etat["norme"])
        if etat.get("optim"):
            verifier_optim(self.opt, etat.get("optim_type", "AdamW"))
            self.opt.load_state_dict(etat["optim"])
        self.geler_llm = p.get("geler_llm", False)
        for parametre in self.params:
            parametre.requires_grad_(not self.geler_llm)
        self.suivant = self.args.suivant or p["suivant"]
        self.direct = p["direct"]
        self.gradient_checkpointing = self.args.gradient_checkpointing or p.get("gradient_checkpointing", False)
        compiler_etages((self.bloc,), self.device, getattr(self.args, "compile", False) or p.get("compile", False))
        self.step, self.run = p["step"], p["run"]
        return {"step": self.step, "etage": self.args.etage, "params": sum(p.numel() for p in self.params),
                "geler_llm": self.geler_llm}

    def paquet(self, p):
        if p["step"] != self.step or not p["lots"] or len(p["lots"]) != len(p["lrs"]):
            raise ValueError("Paquet hors séquence.")
        vocab = p["vocab"].to(self.device, dtype=torch.float32)
        routeurs = [m for m in self.bloc.modules() if isinstance(m, Experts)]
        suites = []
        # An interrupted or failed packet must be restarted from a checkpoint.
        for (h, contexte, y), lr in zip(p["lots"], p["lrs"], strict=True):
            for groupe in self.opt.param_groups:
                groupe["lr"] = lr
            if not self.geler_llm:
                selection = supervision(y, self.device)
            h, y = h.to(self.device, dtype=torch.float32), y.to(self.device)
            if self.direct:
                h = h + .5 * contexte.to(self.device, dtype=h.dtype)
            for routeur in routeurs:
                routeur.actifs = y != PAD
            self.opt.zero_grad(set_to_none=True)
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                if self.geler_llm:
                    sortie = self.bloc(h)
                else:
                    sortie, perte_routage = entrainer_etage(self.bloc, h, self.gradient_checkpointing)
                    loss = entropie_supervisee(sortie, selection, self.norme, vocab) + .01 * perte_routage
            if not self.geler_llm:
                loss.backward()
                self.opt.step()
            if self.suivant:
                suites.append((sortie.detach().to(device="cpu", dtype=torch.bfloat16), contexte, y.cpu()))
            self.step += 1
        if self.suivant:
            recu = appeler(self.suivant, "paquet", dict(p, lots=suites))
            if recu["step"] != self.step:
                raise RuntimeError("Le worker suivant n’a pas confirmé le paquet.")
        return {"step": self.step}

    @torch.inference_mode()
    def valider(self, p):
        if p["step"] != self.step:
            raise ValueError("Validation désynchronisée.")
        if "vocab" in p:
            self.vocab_validation = p["vocab"].to(self.device, dtype=torch.float32)
        selection = supervision(p["y"], self.device)
        h, y = p["h"].to(self.device, dtype=torch.float32), p["y"].to(self.device)
        if self.direct:
            h = h + .5 * p["contexte"].to(self.device, dtype=h.dtype)
        routeur = next(
            (m for m in reversed(list(self.bloc.modules())) if isinstance(m, Experts)), None)
        if routeur is not None:
            routeur.observe = True
        charge = None
        try:
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                sortie = self.bloc(h)
                if "sonde" in p:
                    sonde = observer(sortie, y, self.norme, self.vocab_validation, p["sonde"])
                else:
                    perte = entropie_supervisee(
                        sortie, selection, self.norme, self.vocab_validation, "sum").item()
            if routeur is not None:
                charge = torch.bincount(routeur.routes[y != PAD].flatten(), minlength=len(routeur.experts)).tolist()
        finally:
            if routeur is not None:
                routeur.observe, routeur.routes = False, None
            if p["fin"]:
                self.vocab_validation = None
        if self.suivant:
            suite = appeler(self.suivant, "valider", dict(p, h=sortie.to(device="cpu", dtype=torch.bfloat16)))
            if "sonde" in p:
                return dict(sondes=[sonde, *suite.get("sondes", [])])
            charges = suite.get("charges_etages", [None] * (len(suite["pertes"]) - 1) + [suite["charge"]])
            return dict(pertes=[perte, *suite["pertes"]], charge=suite["charge"], charges_etages=[charge, *charges])
        if "sonde" in p:
            return dict(sondes=[sonde])
        return dict(pertes=[perte], charge=charge, charges_etages=[charge])

    def snapshot(self, p):
        if p["step"] != self.step:
            raise ValueError("Étape de sauvegarde désynchronisée.")
        info = dict(etage=self.args.etage, step=self.step, run=self.run,
                    path=f"{self.run}/{self.step}/etage_{self.args.etage}.pt")
        chemin = self.chemin_eclat(info)
        if not chemin.exists():
            ecrire_atomique(chemin, dict(info, bloc=self.bloc.state_dict(), norme=self.norme.state_dict(),
                                         optim=self.opt.state_dict(), optim_type=type_optim(self.opt)))
        return info

    def chemin_eclat(self, p):
        run, step = p["run"], p["step"]
        if not re.fullmatch(r"[a-f0-9]{32}", run) or type(step) is not int or step < 0:
            raise ValueError("Identifiant d’éclat invalide.")
        return self.args.out / run / str(step) / f"etage_{self.args.etage}.pt"

    def traiter(self, action, p):
        if action == "/initialiser":
            return self.initialiser(p)
        if self.run is None or p["run"] != self.run:
            raise ValueError("Run inconnu.")
        if action == "/paquet":
            try:
                return self.paquet(p)
            except Exception:
                self.run = None
                raise
        if action == "/valider":
            return self.valider(p)
        if action == "/snapshot":
            return self.snapshot(p)
        raise ValueError("Route inconnue.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--etage", type=int, required=True)
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--suivant")
    parser.add_argument("--compile", action="store_true", help="Compile les blocs sur CUDA avec torch.compile")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--adam8bit", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    secret = os.environ.get("SYNCRO_WORKER_TOKEN", "")
    if args.etage < 1:
        parser.error("L’étage 0 appartient au maître.")
    if not ipaddress.ip_address(args.host).is_loopback and not secret:
        parser.error("SYNCRO_WORKER_TOKEN est requis hors loopback.")
    if args.suivant and urlparse(args.suivant).scheme not in ("http", "https"):
        parser.error("URL du worker suivant invalide.")
    torch.set_num_threads(2)
    worker = Worker(args)

    verrou_calcul = Lock()

    class Handler(BaseHTTPRequestHandler):
        def autorise(self):
            if secret and not hmac.compare_digest(self.headers.get("Authorization", "").encode(),
                                                  f"Bearer {secret}".encode()):
                self.send_error(401)
                return False
            return True

        def do_GET(self):
            if not self.autorise():
                return
            if self.path != "/etat":
                self.send_error(404)
                return
            resultat = json.dumps(worker.etat()).encode()
            self.entetes(len(resultat), "application/json")
            try:
                self.wfile.write(resultat)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_POST(self):
            if not self.autorise():
                return
            try:
                taille = int(self.headers.get("Content-Length", "0"))
                if not 0 < taille <= 512 * 1024**2:
                    self.send_error(413)
                    return
                self.connection.settimeout(600)
                with verrou_calcul:
                    donnees = decoder(self.rfile.read(taille))
                    if self.path == "/eclat":
                        etat = torch.load(worker.chemin_eclat(donnees), map_location="cpu",
                                          weights_only=True, mmap=os.name != "nt")
                        with TemporaryFile(dir=worker.args.out) as flux:
                            torch.save({k: etat[k] for k in ("etage", "step", "bloc", "norme")}, flux)
                            self.entetes(flux.tell())
                            flux.seek(0)
                            shutil.copyfileobj(flux, self.wfile, length=1024**2)
                        return
                    resultat = encoder(worker.traiter(self.path, donnees))
            except Exception as exc:
                self.log_error("%s", str(exc))
                self.send_error(400, "Requête du worker refusée")
                return
            self.entetes(len(resultat))
            self.wfile.write(resultat)

        def entetes(self, taille, type_contenu="application/octet-stream"):
            self.send_response(200)
            self.send_header("Content-Type", type_contenu)
            self.send_header("Content-Length", str(taille))
            self.end_headers()

    with ThreadingHTTPServer((args.host, args.port), Handler) as serveur:
        print(f"Worker étage {args.etage} sur {args.host}:{args.port}", flush=True)
        serveur.serve_forever()


if __name__ == "__main__":
    main()
