"""Lance le binaire Ollama modifié et son moteur Syncro sur un socket privé."""
import os
from pathlib import Path
import signal
import socket
import subprocess
from tempfile import TemporaryDirectory
import threading
import time

import torch
import uvicorn

from api_inference import creer_app_inference, identifiant_modele
from config import HERE


def lancer_ollama_local(run, port, racine, etat):
    if not 1 <= port <= 65535:
        raise ValueError("Le port doit être compris entre 1 et 65535.")
    travail = HERE / ".ollama-syncro"
    binaire = travail / "bin" / "ollama-syncro"
    if not binaire.is_file():
        raise FileNotFoundError("Compile Ollama avec bash ollama_local/compiler.sh.")
    app = creer_app_inference(run, "cpu", racine)
    torch.set_num_threads(min(torch.get_num_threads(), 2))
    etat = Path(etat or travail / "etat").expanduser().resolve()
    etat.mkdir(mode=0o700, parents=True, exist_ok=True)

    def interrompre(_signal, _frame):
        raise KeyboardInterrupt

    signal_precedent = signal.signal(signal.SIGTERM, interrompre)
    try:
        with TemporaryDirectory(prefix="syncro-ollama-") as tmp, socket.socket(socket.AF_UNIX) as ecoute:
            adresse = str(Path(tmp) / "inference.sock")
            ecoute.bind(adresse)
            ecoute.listen()
            serveur = uvicorn.Server(uvicorn.Config(app, access_log=False, lifespan="off"))
            moteur = threading.Thread(target=serveur.run, kwargs={"sockets": [ecoute]}, daemon=True)
            moteur.start()
            processus = None
            try:
                for _ in range(100):
                    if serveur.started or not moteur.is_alive():
                        break
                    time.sleep(.025)
                if not serveur.started:
                    raise RuntimeError("Le moteur Syncro n’a pas démarré.")
                env = {k: v for k, v in os.environ.items() if not k.startswith("OLLAMA_")}
                env.update(
                    GIN_MODE="release", HOME=str(etat), XDG_CONFIG_HOME=str(etat / "config"),
                    XDG_DATA_HOME=str(etat / "data"), XDG_CACHE_HOME=str(etat / "cache"),
                    OLLAMA_SYNCRO_SOCKET=adresse, OLLAMA_HOST=f"127.0.0.1:{port}",
                    OLLAMA_MODELS=str(etat / "models"), OLLAMA_NO_CLOUD="1", OLLAMA_VULKAN="0",
                    CUDA_VISIBLE_DEVICES="-1", HIP_VISIBLE_DEVICES="-1", ROCR_VISIBLE_DEVICES="-1",
                )
                print(f"Ollama Syncro · http://127.0.0.1:{port} · CPU", flush=True)
                if run is not None:
                    chemin = Path(run).expanduser()
                    if not chemin.exists():
                        chemin = Path(racine).expanduser() / chemin
                    print(f"Modèle · {identifiant_modele(chemin.resolve())}:latest", flush=True)
                processus = subprocess.Popen([str(binaire), "serve"], env=env, start_new_session=True)
                code = processus.wait()
                if code:
                    raise RuntimeError(f"Ollama s’est arrêté avec le code {code}.")
            finally:
                if processus is not None and processus.poll() is None:
                    processus.terminate()
                    try:
                        processus.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        processus.kill()
                        processus.wait()
                serveur.should_exit = True
                moteur.join(timeout=5)
    except KeyboardInterrupt:
        pass
    finally:
        signal.signal(signal.SIGTERM, signal_precedent)
