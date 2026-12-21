"""Synchro Studio · Gradio demo."""
import json
from pathlib import Path
try:
    import spaces
except ImportError:
    spaces = None
import gradio as gr
import torch
from huggingface_hub import snapshot_download
from runtime import charger, repondre

cfg = json.loads(Path(__file__).with_name("space.json").read_text())
repo = cfg["model"]
torch.set_num_threads(2)
dossier = snapshot_download(repo, revision=cfg["revision"], token=False,
                            allow_patterns=["model.safetensors", "tokenizer_bpe.json"])
modele, tok = charger(dossier, cfg["architecture"])


def calcul(message, history, mode, length, temperature, top_p, seed):
    try:
        return repondre(modele, tok, message, history, mode == "Assistant", length,
                        temperature, top_p, seed) or "∅ · Fin de séquence / End of sequence"
    except ValueError as exc:
        raise gr.Error(str(exc)) from None


if spaces is not None and torch.cuda.is_available():
    modele.to("cuda")

    @spaces.GPU(duration=30)
    def chat(message, history, mode, length, temperature, top_p, seed):
        return calcul(message, history, mode, length, temperature, top_p, seed)
else:
    chat = calcul

with gr.Blocks(title=repo.split("/")[-1]) as demo:
    gr.Markdown(f"""# {repo.split('/')[-1]}
[Model / Modèle](https://huggingface.co/{repo})  ·  [Built with Synchro Studio](https://github.com/androdes/Synchro)
 · {modele.nb_etages} stages · {modele.contexte} tokens

**Assistant** garde les échanges récents. **Complétion** poursuit uniquement ton dernier texte.
Ce modèle expérimental peut se tromper ou répéter une réponse.

**Assistant** uses recent turns. **Completion** continues only your latest text.
This experimental model may make mistakes or repeat itself.""")
    mode = gr.Radio(["Assistant", "Complétion / Completion"], value=cfg["mode"], label="Mode")
    with gr.Accordion("Réglages / Settings", open=False):
        length = gr.Slider(1, min(256, modele.contexte-1), value=cfg["maximum"], step=1,
                           label="Longueur maximale / Maximum new tokens")
        temp = gr.Slider(0, 1.5, value=cfg["temperature"], step=.05,
                         label="Température / Temperature · 0 = déterministe / deterministic")
        top = gr.Slider(.05, 1, value=cfg["top_p"], step=.05, label="Top-P · diversité / diversity")
        seed = gr.Number(value=-1, precision=0, label="Graine / Seed · −1 = aléatoire / random")
    bot = gr.Chatbot(height=360, render_markdown=False)
    mode.change(lambda: [], outputs=bot, queue=False)
    gr.ChatInterface(chat, chatbot=bot, additional_inputs=[mode, length, temp, top, seed],
                     concurrency_limit=1, api_name="chat", save_history=False)
if __name__ == "__main__":
    demo.queue(max_size=12).launch()
