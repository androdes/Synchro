"""Construction des onglets Entraînement, Génération, Chat, Routage."""
import gradio as gr

from config import CONTEXT, EXPERTS, HUGGINGFACE, IMPORT, LAYERS, MODE_GUI, TOP_K, VOCAB_SIZE, WIDTH
from evaluation import continuer, mode_modele, repondre_conversation
from gui_actions import (
    calculer_taille, choix_reprise, sources_disponibles,
    detecter_hf, inspecter_routage, profil_sft, verifier_chemin_essai
)
from ui_utils import figure_experts, figure_live
from sauvegarde import metadata
from profils import PENSE_BETE, PROFILS

def construire_onglets(dossier, script_app, vocab, appareils, choix_initiaux, modele_initial, historique, reference, journal_init):
    with gr.Tabs():
        with gr.Tab("Entraînement"):
            with gr.Row():
                courbe_live = gr.Plot(figure_live({MODE_GUI: historique} if historique else {}), label="Entropie croisée")
                courbe_routage = gr.Plot(figure_experts(reference.get("charge_experts") if reference else None), label="Activation des experts")
                logs = gr.Textbox(value=journal_init, label="Journal du run", lines=9, max_lines=9, interactive=False, elem_classes=["journal"])
            reprise = gr.Dropdown(choices=choix_reprise(dossier), value="", label="Base d’entraînement (nouveau modèle ou prolongation d’un existant)")
            finetune = gr.Checkbox(label="Nouveau fine-tuning (réinitialiser l’optimiseur et les pas)",
                                    value=False, visible=False)
            with gr.Row():
                profil = gr.Dropdown(choices=list(PROFILS.keys()), value="Personnalisé", label="Profil préconfiguré (1 clic)", scale=2)
                with gr.Accordion("Guide & Pense-bête", open=False):
                    gr.Markdown(PENSE_BETE)
            source = gr.Radio(choices=sources_disponibles(), value=HUGGINGFACE, label="Dataset")
            with gr.Group(visible=True) as zone_hf:
                with gr.Row():
                    hf_dataset = gr.Textbox(label="Dataset ou mélange Hugging Face", value="wikimedia/wikipedia", scale=4)
                    detection = gr.Button("Détecter", scale=1)
                with gr.Row():
                    hf_config = gr.Dropdown(label="Configuration", allow_custom_value=True)
                    hf_colonne = gr.Dropdown(label="Colonne texte", choices=["text"], value="text", allow_custom_value=True)
            with gr.Group(visible=False) as zone_import:
                with gr.Row():
                    fichier_train = gr.File(label="Fichier d’entraînement", file_types=[".txt", ".jsonl"], type="filepath")
                    fichier_val = gr.File(label="Fichier de validation (facultatif)", file_types=[".txt", ".jsonl"], type="filepath")
            with gr.Row():
                couches = gr.Slider(2, 64, value=LAYERS, step=1, label="Couches Transformer")
                etages = gr.Slider(1, 16, value=2, step=1, label="Étages locaux (blocs)")
                largeur = gr.Slider(4, 1536, value=WIDTH, step=4, label="Largeur du modèle")
                experts = gr.Slider(0, 64, value=EXPERTS, step=1, label="Experts par couche (0 = dense)")
                top_k = gr.Slider(1, 64, value=TOP_K, step=1, label="Experts activés")
                pas = gr.Number(value=2000, minimum=1, precision=0, label="Pas")
            with gr.Row():
                vision = gr.Checkbox(label="Vision (--vision)")
                geler_llm = gr.Checkbox(label="Alignement du projecteur (--geler-llm)")
            dimensions = gr.Markdown(calculer_taille(vocab, VOCAB_SIZE, WIDTH, CONTEXT, LAYERS, 2, EXPERTS, TOP_K, HUGGINGFACE))
            with gr.Accordion("Réglages avancés", open=False):
                workers = gr.Textbox(label="Workers distants (URLs séparées par des virgules)",
                                     placeholder="http://127.0.0.1:8001, http://127.0.0.1:8002",
                                     info="Dans l’ordre des étages à partir de 1.")
                with gr.Row():
                    vocab_size = gr.Slider(512, 32768, value=VOCAB_SIZE, step=256, label="Taille du vocabulaire BPE")
                    contexte = gr.Slider(8, 2048, value=CONTEXT, step=8, label="Contexte en tokens")
                    appareil = gr.Radio(choices=appareils, value=appareils[0], label="Périphérique")
                    batch = gr.Number(value=32, minimum=1, precision=0, label="Taille du batch")
                with gr.Row():
                    partage = gr.Checkbox(value=True, label="Expert partagé")
                    gradient_checkpointing = gr.Checkbox(value=False, label="Gradient checkpointing",
                                                         info="Réduit la mémoire des activations en recalculant les blocs.")
                    adam8bit = gr.Checkbox(value=False, label="AdamW 8 bits sur CUDA")
                    offload = gr.Checkbox(value=False, label="Décharger en RAM entre étages (pour modèles > 12 Go VRAM)")
                    lr = gr.Number(value=3e-4, label="Taux d’apprentissage")
                    refresh = gr.Number(value=20, minimum=1, precision=0, label="Rafraîchir tous les N pas")
                    validation = gr.Number(value=100, minimum=1, precision=0, label="Valider tous les N pas")
                    graine_train = gr.Number(value=19, precision=0, label="Graine")
                with gr.Group(visible=True) as options_hf:
                    with gr.Row():
                        hf_split = gr.Dropdown(label="Partition Hugging Face", choices=["train"], value="train", allow_custom_value=True)
                        hf_rows = gr.Number(value=2000, minimum=0, precision=0, label="Lignes Hugging Face (0 = illimité en streaming)")
                    streaming = gr.Checkbox(value=False, label="Lire le corpus en streaming")
                with gr.Group(visible=False) as options_import:
                    champ = gr.Textbox(label="Champ texte des fichiers JSONL", value="text")

            def appliquer_profil(nom):
                p = PROFILS.get(nom)
                if not p:
                    return (gr.skip(),) * 22
                return (p["couches"], p["etages"], p["largeur"], p["experts"], p["top_k"], p["pas"],
                        p["vocab"], p["contexte"], p["batch"], p["offload"], p["lr"], p["refresh"], p["report"], p["hf_rows"],
                        p.get("hf_dataset", gr.skip()), p.get("hf_config", gr.skip()), p.get("hf_colonne", gr.skip()),
                        p.get("streaming", gr.skip()), p.get("partage", gr.skip()), p.get("adam8bit", gr.skip()),
                        HUGGINGFACE if "hf_dataset" in p else gr.skip(), "train" if "hf_dataset" in p else gr.skip())

            def changer_reprise(rep_val, v_sz, larg, ctx, prof, n_et, nb_exp, k, src):
                if not rep_val:
                    return (*([gr.update(interactive=True)] * 7), gr.update(value=True, interactive=True), gr.update(value=False), calculer_taille(vocab, v_sz, larg, ctx, prof, n_et, nb_exp, k, src, ""))
                ckpt = metadata(rep_val, MODE_GUI)
                n_prof, n_et_c = ckpt.get("layers", LAYERS), ckpt.get("etages", 2)
                n_larg, n_exp = ckpt.get("width", WIDTH), ckpt.get("experts", EXPERTS)
                n_k, n_ctx, n_voc = ckpt.get("top_k", TOP_K), ckpt.get("contexte", CONTEXT), ckpt.get("vocab", VOCAB_SIZE)
                return (gr.update(value=n_prof, interactive=False), gr.update(value=n_et_c, interactive=False),
                        gr.update(value=n_larg, interactive=False), gr.update(value=n_exp, interactive=False),
                        gr.update(value=n_k, interactive=False), gr.update(value=n_ctx, interactive=True),
                        gr.update(value=n_voc, interactive=False),
                        gr.update(value=ckpt.get("partage", False), interactive=False), gr.update(value=ckpt.get("vision", False)), calculer_taille(vocab, n_voc, n_larg, n_ctx, n_prof, n_et_c, n_exp, n_k, src, rep_val))

            def changer_source(choix, v_sz, larg, ctx, prof, n_et, nb_exp, k, rep_val, partage_actif):
                imp, hf = (choix == IMPORT), (choix == HUGGINGFACE)
                return (gr.update(visible=hf), gr.update(visible=imp), gr.update(visible=hf),
                        gr.update(visible=imp), calculer_taille(vocab, v_sz, larg, ctx, prof, n_et, nb_exp, k, choix, rep_val, partage_actif))

            profil.change(appliquer_profil, [profil], [couches, etages, largeur, experts, top_k, pas,
                          vocab_size, contexte, batch, offload, lr, refresh, validation, hf_rows,
                          hf_dataset, hf_config, hf_colonne, streaming, partage, adam8bit, source, hf_split])
            reprise.change(changer_reprise, [reprise, vocab_size, largeur, contexte, couches, etages, experts, top_k, source],
                           [couches, etages, largeur, experts, top_k, contexte, vocab_size, partage, vision, dimensions])
            reprise.change(lambda base, nom: gr.update(visible=bool(base), value=bool(base) and profil_sft(nom)),
                           [reprise, profil], finetune, api_name=False)
            profil.change(lambda nom, base: True if base and profil_sft(nom) else gr.skip(),
                          [profil, reprise], finetune, api_name=False)
            source.change(changer_source, [source, vocab_size, largeur, contexte, couches, etages, experts, top_k, reprise, partage],
                          [zone_hf, zone_import, options_hf, options_import, dimensions])
            detection.click(detecter_hf, [hf_dataset, hf_config], [hf_config, hf_colonne, hf_split])
            hf_config.input(detecter_hf, [hf_dataset, hf_config], [hf_config, hf_colonne, hf_split])
            with gr.Row():
                lancement = gr.Button("Créer et entraîner le modèle", variant="primary")
                stop = gr.Button("Arrêter et sauvegarder", variant="stop")
            for ctrl in (vocab_size, largeur, contexte, couches, etages, experts, top_k, partage):
                ctrl.change(lambda v, l, c, p, et, e, k, s, r, a: calculer_taille(vocab, v, l, c, p, et, e, k, s, r, a),
                            [vocab_size, largeur, contexte, couches, etages, experts, top_k, source, reprise, partage], dimensions)
        with gr.Tab("Génération"):
            selection = gr.Dropdown(choices=choix_initiaux, value=modele_initial, allow_custom_value=True, label="Modèle")
            image_generation = gr.Image(type="pil", label="Image (facultative)")
            entree = gr.Textbox(label="Début du texte", value="La France est un pays", lines=2)
            with gr.Accordion("Réglages de génération", open=False):
                with gr.Row():
                    longueur = gr.Slider(32, 512, value=200, step=1, label="Caractères à générer")
                    temperature = gr.Slider(0.2, 1.25, value=0.65, step=0.05, label="Température")
            action = gr.Button("Générer", variant="primary")
            sortie = gr.Textbox(label="Continuation", lines=8, interactive=False)
            def generer(sel, prompt, limite, temp, image):
                chemin = verifier_chemin_essai(sel, dossier)
                return continuer(chemin, mode_modele(chemin), prompt, int(limite), float(temp), 123, image=image)

            action.click(generer, [selection, entree, longueur, temperature, image_generation], sortie)

        with gr.Tab("Chat"):
            selection_chat = gr.Dropdown(choices=choix_initiaux, value=modele_initial,
                                         allow_custom_value=True, label="Modèle")
            selection.input(lambda valeur: valeur, selection, selection_chat, api_name=False)
            selection_chat.input(lambda valeur: valeur, selection_chat, selection, api_name=False)
            image_chat = gr.Image(type="pil", label="Image de la conversation (facultative)")
            chatbot = gr.Chatbot(height=360, label="Conversation (format Anthropic)")
            with gr.Row():
                msg_chat = gr.Textbox(placeholder="Pose ta question à l'assistant...", show_label=False, scale=5)
                envoyer_chat = gr.Button("Envoyer", variant="primary", scale=1)
                effacer_chat = gr.Button("Effacer", scale=1)

            def repondre_chat(sel, msg, hist, temp, image):
                if not msg or not msg.strip():
                    return "", hist
                hist = list(hist or [])
                chemin = verifier_chemin_essai(sel, dossier)
                rep = repondre_conversation(chemin, mode_modele(chemin), msg.strip(), hist, 800, float(temp), 123, image)
                hist.extend([{"role": "user", "content": msg.strip()}, {"role": "assistant", "content": rep}])
                return "", hist

            envoyer_chat.click(repondre_chat, [selection_chat, msg_chat, chatbot, temperature, image_chat], [msg_chat, chatbot])
            msg_chat.submit(repondre_chat, [selection_chat, msg_chat, chatbot, temperature, image_chat], [msg_chat, chatbot])
            effacer_chat.click(lambda: ([], None), None, [chatbot, image_chat])

        with gr.Tab("Routage"):
            texte_routage = gr.Textbox(label="Texte à inspecter", value="La France est un pays.", lines=2)
            analyser = gr.Button("Afficher les experts sélectionnés")
            resultat_routage = gr.Dataframe(headers=["Position", "Token", "Experts choisis"], datatype=["number", "str", "str"], interactive=False, label="Dernière couche du modèle sélectionné")
            analyser.click(lambda s, t: inspecter_routage(s, t, dossier), [selection, texte_routage], resultat_routage)

    inputs_train = [reprise, largeur, contexte, couches, etages, experts, top_k, vocab_size, offload, pas, batch, lr,
                    refresh, validation, graine_train, appareil, source, fichier_train, fichier_val, champ,
                    hf_dataset, hf_config, hf_colonne, hf_split, hf_rows, adam8bit, streaming, partage, gradient_checkpointing, vision, geler_llm, workers, finetune]
    return lancement, stop, inputs_train, courbe_live, courbe_routage, logs, selection, selection_chat, reprise, workers
