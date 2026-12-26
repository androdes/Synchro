"""Cycle de vie du sous-processus d'entraînement et instantanés de son état."""
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import time
import subprocess
import threading
from uuid import uuid4


def chemin_token_hf():
    return Path(os.getenv("XDG_CONFIG_HOME") or Path.home() / ".config") / "syncro" / "hf_token"


def enregistrer_token_hf(token):
    chemin = chemin_token_hf()
    if token is None:
        chemin.unlink(missing_ok=True)
        return
    chemin.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=chemin.parent, delete=False) as fichier:
        temporaire = Path(fichier.name)
        try:
            fichier.write(token.encode("ascii"))
            fichier.close()
            temporaire.replace(chemin)
        finally:
            temporaire.unlink(missing_ok=True)


def environnement_run(direct=None):
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    if direct is not None:
        env["SYNCRO_DIRECT"] = str(direct.resolve())
    try:
        env["HF_TOKEN"] = chemin_token_hf().read_text(encoding="ascii").strip()
    except FileNotFoundError:
        pass  # Conserver les identifiants HF déjà configurés sur la machine.
    return env


class ControleurRun:
    def __init__(self):
        self._verrou = threading.Lock()
        self._run = None

    def demarrer(self, preparer, **metadonnees):
        with self._verrou:
            if self._run is not None and self._run["process"].poll() is None:
                raise RuntimeError("Un entraînement est déjà en cours.")
            commande, dossier = preparer()
            journal = dossier / "entrainement.log"
            ancien = journal.read_text(encoding="utf-8", errors="replace") if journal.is_file() else ""
            saves_precedentes = sum(l.startswith("SAUVEGARDE ") for l in ancien.splitlines())
            identifiant = uuid4().hex
            direct = dossier / f".direct-{identifiant}.json"
            with journal.open("a", encoding="utf-8") as flux:
                process = subprocess.Popen(commande, stdout=flux, stderr=subprocess.STDOUT,
                                           env=dict(environnement_run(direct), SYNCRO_AUXILIAIRE=metadonnees.get("auxiliaire","cpu")))
            self._run = dict(metadonnees, id=identifiant, fichier_direct=direct, process=process, dossier=dossier,
                             journal=journal, stop=False, nb_saves=0, saves_precedentes=saves_precedentes, mtime=None, contenu="")

    def kernels(self, identifiant, mode):
        from sauvegarde import ecrire_atomique
        from pilotage import verifier_options
        verifier_options({"mode":mode})
        with self._verrou:
            r = self._run
            if not r or r["id"]!=identifiant or r["stop"] or r["process"].poll() is not None:
                raise RuntimeError("Run terminé ou différent.")
            cible = r["fichier_direct"].with_suffix(".kernels")
            demande = dict(mode=mode,id=uuid4().hex)
            ecrire_atomique(cible,demande,json_format=True)
            return demande

    def arreter(self, identifiant=None):
        with self._verrou:
            run = self._run
            if run is None or (identifiant is not None and run["id"] != identifiant) or run["process"].poll() is not None:
                return False
            if not run["stop"]:
                try:
                    if os.name == "nt":
                        run["fichier_direct"].with_suffix(".stop").touch()
                    else:
                        run["process"].terminate()
                except ProcessLookupError:
                    return False
                run["stop"] = True
            return True

    def etat(self):
        with self._verrou:
            run = self._run
            if run is None:
                return None
            code = run["process"].poll()
            try:
                mtime = run["journal"].stat().st_mtime_ns
                if mtime != run["mtime"]:
                    contenu = run["journal"].read_text(encoding="utf-8", errors="replace")
                    run.update(mtime=mtime, contenu=contenu,
                               nb_saves=max(0, sum(l.startswith("SAUVEGARDE ") for l in contenu.splitlines())
                                            - run["saves_precedentes"]))
            except FileNotFoundError:
                if code is not None and not run["dossier"].exists():
                    self._run = None
                    return None
                run["mtime"] = None
            direct = None
            try:
                if code is None:
                    direct = json.loads(run["fichier_direct"].read_text(encoding="utf-8"))
                else:
                    run["fichier_direct"].unlink(missing_ok=True)
                    run["fichier_direct"].with_suffix(".kernels").unlink(missing_ok=True)
                    run["fichier_direct"].with_suffix(".stop").unlink(missing_ok=True)
            except (OSError, ValueError):
                pass
            return {k: v for k, v in run.items() if k not in ("process", "fichier_direct")} | {
                "code": code, "direct": direct}


class SuiviDirect:
    """Progression indépendante des points de validation et de leur historique."""
    def __init__(self, step, objectif, phase, debut_phase, sauvegardes):
        self.chemin = os.environ.get("SYNCRO_DIRECT")
        self.sauvegardes = sauvegardes
        self.file = None
        self.fin = threading.Event()
        self.debut = self.reference = time.monotonic()
        self.depart = step
        self.etat = dict(step=step, objectif=objectif, etage_actif=phase, debut_phase=debut_phase,
                         activite="Initialisation", attente=0., vitesse=None, eta=None)
        self.thread = threading.Thread(target=self.publier, name="syncro-direct", daemon=True)

    def actualiser(self, activite, **valeurs):
        self.etat.update(activite=activite, depuis=time.monotonic(), **valeurs)

    def avancer(self, step, tokens, attente, lr):
        maintenant = time.monotonic()
        dt = max(.001, maintenant - self.reference)
        vitesse = tokens / dt
        precedent = self.etat["vitesse"]
        if precedent is not None:
            vitesse = .3*vitesse + .7*precedent
        self.reference = maintenant
        self.etat.update(step=step, vitesse=vitesse, lr_effectif=lr,
                         attente=self.etat["attente"]+attente, attente_lot=attente,
                         eta=(self.etat["objectif"]-step)*(maintenant-self.debut)/max(1, step-self.depart))

    def publier(self):
        from sauvegarde import ecrire_atomique
        from pathlib import Path
        while not self.fin.is_set():
            instant = time.monotonic()
            etat = self.etat.copy()
            file = self.file
            futur = self.sauvegardes.future
            etat.update(duree_activite=instant-etat.pop("depuis", self.debut),
                        tampon=file.qsize() if file is not None else None,
                        capacite=file.maxsize if file is not None else None,
                        ecriture=futur is not None and not futur.done(),
                        secondes_disque=self.sauvegardes.duree, secondes_copie=self.sauvegardes.copie)
            try:
                ecrire_atomique(Path(self.chemin), etat, json_format=True)
            except OSError:
                pass
            self.fin.wait(1)

    def demarrer(self):
        if self.chemin:
            self.thread.start()

    def fermer(self):
        self.fin.set()
        if self.thread.is_alive():
            self.thread.join()
