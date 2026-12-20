"""Profils préconfigurés et pense-bête pour l'interface Syncro."""

PROFILS = {
    "Personnalisé": None,
    "1. Test rapide (2M · vérification technique)": dict(
        couches=4, etages=2, largeur=128, experts=4, top_k=2, pas=500,
        vocab=2048, contexte=256, batch=32, offload=False, lr=3e-4, refresh=20, report=100, hf_rows=2000
    ),
    "2. Léger FR (35M · RTX 3060 rapide)": dict(
        couches=8, etages=2, largeur=256, experts=8, top_k=2, pas=15000,
        vocab=8192, contexte=512, batch=48, offload=False, lr=3e-4, refresh=20, report=500, hf_rows=30000
    ),
    "3. Moyen FR (120M · bonne cohérence)": dict(
        couches=12, etages=4, largeur=384, experts=8, top_k=2, pas=30000,
        vocab=16384, contexte=1024, batch=16, offload=False, lr=3e-4, refresh=25, report=500, hf_rows=80000
    ),
    "4. Grand FR (600M · GPU ou Offload RAM)": dict(
        couches=16, etages=4, largeur=640, experts=16, top_k=2, pas=50000,
        vocab=32768, contexte=1024, batch=8, offload=True, lr=2e-4, refresh=50, report=1000, hf_rows=150000
    ),
    "5. SFT Assistant style Claude (reprise courte)": dict(
        couches=12, etages=4, largeur=384, experts=8, top_k=2, pas=3000,
        vocab=16384, contexte=1024, batch=32, offload=False, lr=1e-4, refresh=20, report=250, hf_rows=15000
    ),
    "Pré-entraînement Bilingue FR + Code + EN": dict(
        couches=12, etages=4, largeur=384, experts=8, top_k=2, pas=30000,
        vocab=32768, contexte=1024, batch=16, offload=False, lr=3e-4, refresh=20, report=500,
        hf_rows=0, streaming=True, partage=True, adam8bit=True,
        hf_dataset="HuggingFaceFW/fineweb-2:fra_Latn:text=0.40, "
                   "codeparrot/github-code-clean:all-all:code=0.25, "
                   "HuggingFaceFW/fineweb-edu:sample-10BT:text=0.20, "
                   "wikimedia/wikipedia:20231101.fr:text=0.15",
        hf_config=None, hf_colonne="text",
    ),
    "SFT Assistant Dev FR/Code (conversationnel)": dict(
        couches=12, etages=4, largeur=384, experts=8, top_k=2, pas=3000,
        vocab=32768, contexte=1024, batch=16, offload=False, lr=1e-4, refresh=20, report=250,
        hf_rows=0, streaming=True, partage=True, adam8bit=True,
        hf_dataset="FreedomIntelligence/alpaca-gpt4-french:default:conversations=0.40, "
                   "ise-uiuc/Magicoder-OSS-Instruct-75K:default:problem=0.40, "
                   "OpenAssistant/oasst1:default:conversations=0.20",
        hf_config=None, hf_colonne="text",
    ),
}

PENSE_BETE = """### Pense-bête rapide
* **Vocabulaire BPE vs Largeur :** `width 128` → vocab `2 048` · `width 256` → `8 192` · `width 384–512` → `16 384` · `width 640+` → `32 768`.
* **Volume de texte (Wikipédia FR) :** ~700 tokens/article. Vise environ `2 000` lignes par tranche de `1 000` pas (`30 000 pas` ≈ `60 000 à 80 000 lignes`).
* **Fine-tuning Assistant (SFT) :** Reprends un modèle pré-entraîné, passe sur `FreedomIntelligence/alpaca-gpt4-french` (colonne `conversations`), baisse le **taux d'apprentissage à `0.0001`** et limite à **`2 500 – 3 000 pas`**.
* **Réseau distant :** Utilise `refresh = 50` ou `100` pour masquer la latence internet entre ton PC et le worker distant."""
