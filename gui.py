"""Interface web Gradio principale de l'atelier MoE."""
from pathlib import Path
import gradio as gr
import torch
from tokenizers import Tokenizer

from config import ESSAIS, MODE_GUI, TOKENIZER_DEFAULT, VOCAB_SIZE
from controleur_run import ControleurRun
from evaluation import lire_resultats
from gui_actions import etats_workers, lister_essais
from gui_runner import actualiser_etat, arreter_entrainement, demarrer_entrainement
from gui_tabs import construire_onglets
from ui_utils import cartes, cartes_workers, journal_lisible

CSS = """
:root { color-scheme: dark; }
body, .gradio-container { background: #101117 !important; color: #f0eef7 !important; }
.gradio-container { max-width: 1440px !important; padding: 22px clamp(16px, 3vw, 40px) !important; }
.hero { border: 1px solid #373349; border-radius: 22px; padding: 28px clamp(20px, 4vw, 48px);
        background: radial-gradient(ellipse at 99% 0%, #38285c, transparent 75%), #1a1924; }
.hero h1 { margin: 0 0 8px; font-size: clamp(2.4rem, 6vw, 4.5rem); letter-spacing: -.065em; }
.hero h1 span { color: #c8b3ff; }
.hero p, .carte small { color: #c1b6d2; }
.etat { margin-top: 16px; }
.cartes { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 165px), 1fr)); gap: 10px; }
.carte { padding: 14px 16px; border: 1px solid #373349; border-radius: 14px; background: #191822; }
.carte strong, .carte small { display: block; }
.carte strong { font-size: 1.35rem; margin: 5px 0; color: #f0eef7; }
.journal textarea { background: #13121b !important; color: #d7cde9 !important; font: 12px/1.6 ui-monospace, monospace !important; }
"""


def lancer_interface(dossier, port, script_app):
    torch.set_num_threads(2)
    dossier = dossier.resolve()
    ESSAIS.mkdir(parents=True, exist_ok=True)
    controleur = ControleurRun()
    vocab = (Tokenizer.from_file(str(TOKENIZER_DEFAULT)).get_vocab_size()
             if TOKENIZER_DEFAULT.is_file() else VOCAB_SIZE)
    a_cuda = torch.cuda.is_available()
    appareils = ["cuda", "cpu"] if a_cuda else ["cpu"]

    choix_initiaux = lister_essais(dossier)
    essais = [valeur for _, valeur in choix_initiaux if valeur != str(dossier)]
    modele_initial = essais[0] if essais else choix_initiaux[0][1] if choix_initiaux else None
    modele_ref = lire_resultats(Path(modele_initial)).get(MODE_GUI, {}) if modele_initial else {}
    historique = modele_ref.get("history", [])
    reference = historique[-1] if historique else None
    hist_log = Path(modele_initial) / "entrainement.log" if modele_initial else None
    journal_init = journal_lisible(hist_log.read_text(encoding="utf-8", errors="replace")) if hist_log and hist_log.is_file() else ""

    with gr.Blocks(title="Générateur français · Modèles MoE") as demo:
        gr.HTML('<header class="hero"><h1>Générateur <span>français</span></h1>'
                '<p>Création et entraînement de modèles Transformer · MoE configurable</p></header>')
        statut = gr.Markdown("**Au repos**", elem_classes=["etat"])
        indicateurs = gr.HTML(cartes(reference, a_cuda=a_cuda))
        indicateurs_workers = gr.HTML()
        empreinte = gr.State(None)
        lancement, stop, inputs_train, courbe_live, courbe_routage, logs, selection, selection_chat, reprise, workers = construire_onglets(
            dossier, script_app, vocab, appareils, choix_initiaux, modele_initial, historique, reference, journal_init
        )
        lancement.click(lambda *a: demarrer_entrainement(controleur, script_app, dossier, appareils, *a), inputs_train, statut, concurrency_id="controle_entrainement")
        stop.click(lambda: arreter_entrainement(controleur), outputs=statut, concurrency_id="controle_entrainement")
        gr.Timer(1.5).tick(lambda emp: actualiser_etat(controleur, emp, reference, dossier, a_cuda), empreinte,
                           [statut, indicateurs, courbe_live, courbe_routage, logs, empreinte, selection, selection_chat, reprise])

        def actualiser_workers(texte):
            try:
                return cartes_workers(etats_workers(texte))
            except ValueError:
                return '<div class="carte">Vérifie les URLs des workers distants.</div>'

        workers.change(actualiser_workers, workers, indicateurs_workers, api_name=False, trigger_mode="always_last")
        gr.Timer(4).tick(actualiser_workers, workers, indicateurs_workers, api_name=False, trigger_mode="once")

    theme = gr.themes.Base(primary_hue="violet", neutral_hue="slate").set(
        body_background_fill="#101117", body_text_color="#f0eef7", block_background_fill="#191822",
        block_border_color="#373349", block_label_text_color="#c1b6d2", input_background_fill="#16151e",
        input_border_color="#373349", background_fill_primary="#191822", background_fill_secondary="#252232",
        border_color_primary="#373349", body_text_color_subdued="#b5aec6", slider_color="#aa8af4",
        checkbox_label_background_fill="#242332", checkbox_label_background_fill_hover="#2d2a3e",
        checkbox_label_background_fill_selected="#32274b", checkbox_label_text_color="#e8e2f1",
        checkbox_label_text_color_selected="#f0e5ff", checkbox_label_border_color="#373349",
        checkbox_label_border_color_selected="#9474cc",
        button_secondary_background_fill="#242332", button_secondary_background_fill_hover="#2d2a3e",
        button_secondary_text_color="#e8e2f1", button_secondary_border_color="#373349",
        table_text_color="#f0eef7", table_text_color_dark="#f0eef7",
        table_border_color="#373349", table_border_color_dark="#373349",
        table_even_background_fill="#1e1c29", table_even_background_fill_dark="#1e1c29",
        table_odd_background_fill="#191822", table_odd_background_fill_dark="#191822",
        table_row_focus="#302841", table_row_focus_dark="#302841",
    )

    demo.launch(server_name="127.0.0.1", server_port=port, css=CSS, theme=theme)
