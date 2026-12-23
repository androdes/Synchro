<div align="center">

# Synchro

**Give everyone the means to build their own AI and the freedom to build together what no one could build alone.**

You choose the training data, keep the model weights, and decide who to work with.

[Try the live femto demo](https://huggingface.co/spaces/Androde/synchro)

[Get started](#get-started) · [First experiment](#your-first-experiment) · [Hardware](#what-can-my-computer-handle) · [Documentation](#go-deeper) · [Français](README.fr.md)

</div>

![Synchro Studio showing a local GPU memory estimate and the choices to train, collaborate or try a model](docs/studio-en.png)

Start on your own computer with a few texts you know well. Train one stage, give it a sentence to finish, then add a second stage and compare their answers.

**Synchro Studio** runs in your browser. You choose the text, design the model, train it, and try the result in the same workspace. Start with a tiny experiment on one computer or share the work with friends.

## What can you build?

- **Your own coding assistant.** Train on examples from your project, then ask for a test case or a review of a pasted diff in [OpenCode](#use-your-model-in-opencode).
- **A storyteller.** Train on stories you have permission to use. Give two checkpoints the same opening line and see which one keeps track of the characters.
- **A model that grows with you.** Start with one stage, freeze it, and train the next. Run a joint training pass later to help the stages work together.
- **A mixture of experts on a single GPU.** Keep compressed experts in RAM or on disk. Synchro moves small groups onto the GPU as it needs them.
- **A shared project.** Create a project before you have a model. With **Synchro Relay**, contributors can train separate stages from a shared BF16 or INT4 checkpoint. The coordinator brings the stages back together for a joint training pass, then rotates assignments for the next round.

## Get started

### Windows 10 and 11 · native x64

1. Install [Python 3.12 for Windows](https://www.python.org/downloads/windows/) with the Python launcher. Python 3.11 also works.
2. Choose **Code → Download ZIP**, extract the folder to a short writable path such as `C:\Synchro` and double-click **Synchro.cmd**.
3. Leave the console open. Studio opens in your browser when ready. Double-click the same file next time.

The first run installs dependencies in a local virtual environment. The launcher selects NVIDIA CUDA 12.6 when it finds `nvidia-smi`, otherwise CPU. In PowerShell, use `.\Synchro.cmd --device cpu` for CPU or `.\Synchro.cmd --device cuda` after updating NVIDIA drivers. The choice is saved. Use `--update` to reinstall dependencies or `--port 7865` if the default port is busy.

Use **Stop** in Studio and wait for the checkpoint before closing the console. For CLI examples use `.\venv\Scripts\python.exe`. The Windows CI exercises CPU paths. NVIDIA performance, optional Triton kernels and custom runtimes need separate hardware checks.

### Linux

On Linux, install **Python 3.11 or newer** and Bash. Download this repository using **Code → Download ZIP** and extract it, or clone it with Git. Open a terminal in the project folder and run

```bash
bash install.sh
```

The installer creates a virtual environment, installs PyTorch and the project dependencies, then starts Studio. The first install downloads packages and can take several minutes.

**[Open Studio in English](http://127.0.0.1:7861/?lang=en#accueil)** · [Ouvrir en français](http://127.0.0.1:7861/?lang=fr#accueil)

Use the **EN / FR** selector to switch languages. Next time, start Studio from the project folder with

```bash
venv/bin/python app.py studio
```

## Your first experiment

1. On **Home**, choose **Quick test**. Studio prepares a small training run and opens the review screen.
2. Check the data source and the memory estimate. If the source is on Hugging Face, keep your internet connection available. Select **Start training**.
3. Open **Telemetry**. Watch how many tokens the model reads each second and whether its predictions improve on held-out text.
4. Once a checkpoint is saved, select it under **Active model**. Open **Playground**, choose **Raw completion**, and try a sentence from the language of your dataset.

> Lina promised not to wake her brother. When she got home late, she opened the door and

A tiny test checks that training, saving and generation work. Expect rough text. For a more revealing experiment, keep the same prompt and sampling settings as you train. Does the model remember the promise? Change *brother* to *dog* and see what changes.

### Does your model follow the story?

Open **Test bench** and run the French comprehension test. Change one clue and the right answer flips. See which stages fix a mistake and whether an arbiter helps. **Evaluation** compares complete results on five axes. **Telemetry** can track checkpoints every 500 or 2,000 steps while Studio is open. Results stay in this browser. Check free generation separately, especially when a chat repeats itself.

## What can my computer handle?

Start on **Home**. The first estimate explores how large a paged mixture-of-experts model could fit on your machine. The second shows what your current training plan needs. The two numbers answer different questions.

| If you want to… | Start here |
| --- | --- |
| Check your setup | Try a small model on CPU or an NVIDIA GPU. |
| Fit more parameters | Try paged INT4 experts. Shared weights, activations and working buffers still need room on the GPU. |
| Find a practical training speed | Run a few steps and check tokens per second. Moving experts from disk can dominate training time. |
| Use a second computer | Open **Collaborate** and share a private invitation or transfer a work kit. |

A bigger model can take much longer to train. Leave disk space for your dataset and checkpoints, and measure throughput before committing to a long run.

## Use your model in OpenCode

1. Select a standard checkpoint in **Playground**. Open **Connect a coding assistant** and choose **OpenAI compatible**.
2. Copy the generated JSON into your [OpenCode provider configuration](https://opencode.ai/docs/providers/). Merge it with any existing settings. Keep Studio running.
3. Pick the Synchro model in OpenCode and paste a function. Try *“Which edge case would break this function? Write a failing test.”*

Text is the default. To try function calls, enable the OpenCode tool option before copying the configuration. The standard Chat Completions endpoint checks one function name and its JSON arguments per turn. Your agent runs the tool. Require confirmation and restrict file and shell access. Tool use depends on model training and context size. Paged INT4 models use the built-in Playground. [Claude Code](https://code.claude.com/docs/en/llm-gateway) does not officially support third-party models.

## Build a model together

Open **Collaborate → Synchro Hub** to find public GitHub issues seeking volunteers. Search by repository or filter by corpus work, INT4 stages or evaluation. Listings are snapshots. Check the author and ask to join before exchanging a private invitation.

1. **Coordinate.** Create a project and split work into tasks. You can start with text collection before attaching a model. Review the public draft and post it yourself in a repository with Issues enabled. Keep credentials, paths and private data out of the title and summary. Update or close the issue when the work changes.
2. **Connect privately.** Start `venv/bin/python app.py collab-relais --port 7862` on the coordinator. Forward only that relay through a private tunnel. **Never expose Studio on port 7861.** A volunteer with SSH access can run `ssh -N -L 7862:127.0.0.1:7862 user@host` and enter `http://127.0.0.1:7862` and the privately shared project token in their own Studio.
3. **Volunteer.** Reserve a task, inspect the kit and approve it. Start the queue explicitly and keep the tab open. Tasks run one at a time and send their results back. Stop after the current task or resume a paused queue. Release unused reservations before closing the tab.
4. **Review and integrate.** Check results against a held-out set and keep an independent copy of the base. Try a small round with trusted contributors first. Checksums detect corruption. They cannot establish who created a kit or whether a contribution improves a model.

Only share artifacts you have permission to redistribute. Evaluation kits can include the entire checkpoint directory. Use a clean copy. For large transfers, agree on file exchange first. The browser buffers kits and network returns are limited to 1.6 GB.

## Bring your own data

Use **Corpus Builder** to prepare and filter text, or choose a Hugging Face dataset. Keep some documents aside for evaluation. Studio runs locally. Dataset downloads and any external model service you configure use the network.

**Reuse a dataset or share your own.** Open Corpus Builder, pick a saved version and check the training and validation counts. You can also import a Synchro Parquet dataset by its Hugging Face repository ID.

To share a copy, review the source licenses, add credits and preview the English dataset card. The four ratings are compatible, conditional, uncertain and incompatible. Physical exports accept only reviewed compatible or conditional sources. Check redistribution rights yourself, including the underlying texts. Uploads require a write token and start in a new private repository. Public visibility is opt-in. If the connection drops, select the same prepared version and repository to resume.

**Share a recipe instead of text.** Choose **Reproducible recipe** to publish document references, exact fingerprints, scores and split order without distributing the original text. Check that sharing these references is permitted. To rebuild, open **My datasets**, enter the repository ID and enable reconstruction. The reader needs access to the original sources, network bandwidth and temporary disk space. If the source changed or the scan limit is too low, Synchro stops without adding an incomplete dataset.

Already have a Synchro checkpoint? Place its folder under `essais/` and reload Studio. For compatible models, **Publish** offers export options including GGUF for the custom `ollama-syncro` runtime. Check compatibility before exporting. A GGUF file alone does not guarantee support in stock Ollama.

## Go deeper

Switch to **Expert mode** to explore dense and sparse models, routing, context length, fine-tuning, and how gradients travel between stages. Synchro is experimental. The technical references below are currently in French.

| Guide | What you’ll find |
| --- | --- |
| [Technical guide](README.fr.md) | CLI examples, optional dependencies and collaboration |
| [Architecture](ARCHITECTURE.md) | How stages communicate and how training works |
| [Feature catalog](CAPABILITIES.md) | Studio controls, HTTP endpoints and CLI flags generated from the source |
| [Genesis experiment](docs/genesis/protocole.md) | A reproducible plan for exploring a 7B model |
| [Model card](MODEL_CARD.md) | A template for recording what you trained and measured |

Found an issue? Include the steps to reproduce it, the selected training mode, your hardware and a short error excerpt. Remove tokens, private paths and dataset samples before sharing.

### Does your model follow a conversation?

In **Data**, choose a ready local SFT corpus or create one. During local masked fine-tuning across all stages without offload, **Telemetry → Conversational relevance** shows how often the last stage changes its preferred answer when the prompt changes. Inspect four short French replies at each validation. A lower validation loss can coexist with poor follow-up answers. These fixed checks are diagnostic and only validation BPB controls early stopping.
