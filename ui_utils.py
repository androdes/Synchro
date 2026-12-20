"""Utilitaires graphiques et surveillance système pour l'interface Gradio."""
import json
import subprocess
import time
from functools import lru_cache
from html import escape

from matplotlib.figure import Figure

from config import MODES, memoire_disponible

def axes_sombres(largeur=5):
    figure = Figure(figsize=(largeur, 3.0), facecolor="#191822", layout="constrained")
    axe = figure.subplots(subplot_kw={"facecolor": "#191822"})
    axe.tick_params(colors="#b9b0cb", labelsize=8, length=0)
    axe.xaxis.label.set_color("#b9b0cb")
    axe.yaxis.label.set_color("#b9b0cb")
    for bordure in axe.spines.values():
        bordure.set_visible(False)
    axe.grid(axis="y", alpha=.28, color="#716787")
    axe.set_axisbelow(True)
    return figure, axe

def figure_live(mesures):
    figure, axe = axes_sombres()
    for lignes in mesures.values():
        xs = [r["step"] for r in lignes]
        axe.plot(xs, [r["bloc_a_bpb"] for r in lignes], color="#88ddc3", linestyle="--", label="Étage A")
        axe.plot(xs, [r["validation_bpb"] for r in lignes], color="#c5a5ff", label="Étage B")
    axe.set(xlabel="Pas d’entraînement", ylabel="Bits par octet")
    if axe.lines:
        axe.legend(frameon=False, labelcolor="#d5cbe6", fontsize=8)
    return figure

def figure_experts(charge):
    figure, axe = axes_sombres(4.5)
    if charge:
        axe.bar(range(len(charge)), charge, color="#76ccb5", width=.8)
        axe.axhline(100 / len(charge), color="#d5b8f5", linewidth=1, linestyle="--")
        axe.set(xlabel="Expert · dernière couche", ylabel="% des sélections")
    else:
        axe.set_xticks([])
        axe.set_yticks([])
        axe.text(.5, .5, "En attente de mesures MoE", color="#b9b0cb",
                 ha="center", va="center", transform=axe.transAxes)
    return figure

@lru_cache(maxsize=2)
def ressources(_, a_cuda):
    ram = ("—", "")
    mem = memoire_disponible()
    if mem["libre"] is not None:
        ram = (f"{mem['libre'] / 2**30:.1f} Gio", f"{mem['total'] / 2**30:.1f} Gio au total")
    gpu = ("—", "")
    if a_cuda:
        try:
            valeur = subprocess.check_output(
                ["nvidia-smi", "-i", "0", "--query-gpu=memory.free,memory.total",
                 "--format=csv,noheader,nounits"], text=True, timeout=1.5, stderr=subprocess.DEVNULL
            )
            libre, total = map(float, valeur.strip().split(","))
            gpu = (f"{libre / 1024:.2f} Gio", f"{total / 1024:.2f} Gio au total")
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    return gpu, ram

def cartes(r=None, actif=False, a_cuda=False):
    gpu, ram = ressources(int(time.monotonic() // 5), a_cuda)
    if actif and r and r["seconds"] > 0:
        debit = f"{r['octets'] / r['seconds']:,.0f} octets/s".replace(",", " ")
        note_debit = f"~{r['octets'] / (2.7 * r['seconds']):,.0f} tok/s".replace(",", " ")
    else:
        debit = "—" if actif else "À l’arrêt"
        note_debit = ""
    eta = ""
    if actif and r and r.get("objectif") and r["step"] > 0 and r["seconds"] > 0:
        restant = max(0, int(r["seconds"] * (r["objectif"] - r["step"]) / r["step"]))
        h, m = divmod(restant // 60, 60)
        eta = f" · ETA ~{h}h{m:02d}" if h else f" · ETA ~{max(1, m)} min"

    items = [
        ("Pas relevé", str(r["step"]) if r else "—",
         f"Objectif {r['objectif']}{eta}" if r and r.get("objectif") else ""),
        ("Loss de validation", f"{r['validation_bpb']:.4f}" if r else "—", "Bits par octet · étage B"),
        ("Débit", debit, note_debit),
        ("VRAM libre", *gpu), ("RAM disponible", *ram),
    ]

    return '<div class="cartes">' + "".join(
        f'<div class="carte"><small>{escape(label)}</small><strong>{escape(valeur)}</strong>'
        f'<small>{escape(note)}</small></div>' for label, valeur, note in items
    ) + "</div>"

def cartes_workers(etats):
    if not etats:
        return ""
    cartes_distantes = []
    for index, etat in enumerate(etats, 1):
        etage = etat.get("etage", index)
        statut = etat["statut"]
        infos = []
        if statut == "En ligne":
            pas = etat.get("pas")
            infos.append(f"Pas {pas:,}" if type(pas) is int else "En attente d’un run")
            libre, total = etat.get("vram_libre"), etat.get("vram_totale")
            if type(libre) is int and type(total) is int:
                infos.append(f"{libre / 1024**3:.1f} / {total / 1024**3:.1f} Gio de VRAM libre")
            elif etat.get("device") == "cpu":
                infos.append("CPU")
            else:
                infos.append("VRAM indisponible")
            if etage != index:
                infos.append(f"Attendu à l’étage {index} dans la liste")
        couleur = "#72d9ad" if statut == "En ligne" else "#ffb8ad"
        cartes_distantes.append(
            f'<div class="carte"><small>Worker · étage {escape(str(etage))}</small>'
            f'<strong style="color:{couleur}">{escape(statut)}</strong>'
            f'<small style="overflow-wrap:anywhere">{escape(etat["url"])}</small>'
            f'<div>{escape(" · ".join(infos))}</div></div>'
        )
    return '<div class="cartes">' + "".join(cartes_distantes) + "</div>"


def journal_lisible(contenu):
    lignes = []
    for ligne in contenu.splitlines()[-12:]:
        mode, _, data = ligne.partition(" ")
        if mode in MODES and data.startswith("{"):
            try:
                r = json.loads(data)
                if r.get("etage_actif", -1) >= 0:
                    lignes.append(f"Pas {r['step']:,} · BPB étage {r['etage_actif']} {r['validation_bpb']:.4f}")
                    continue
                lignes.append(f"Pas {r['step']:,} · loss A {r['bloc_a_bpb']:.4f} · "
                              f"loss B {r['validation_bpb']:.4f}".replace(",", " "))
                continue
            except (json.JSONDecodeError, KeyError):
                pass
        if ligne.startswith("SAUVEGARDE "):
            lignes.append(f"Checkpoint sauvegardé au pas {ligne.split()[-1]}.")
        elif ligne == "TERMINE":
            lignes.append("Entraînement terminé.")
        elif ligne == "ARRET":
            lignes.append("Entraînement arrêté.")
        else:
            lignes.append(ligne)
    return "\n".join(lignes)
