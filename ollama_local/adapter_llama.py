"""Enregistre le graphe Syncro dans la révision llama.cpp utilisée par Ollama."""
from pathlib import Path
import shutil
import sys


def ajouter(source, fichier, repere, ajout, *, avant=True):
    chemin = source / "src" / fichier
    texte = chemin.read_text(encoding="utf-8")
    if ajout in texte:
        return
    if texte.count(repere) != 1:
        raise ValueError(f"{chemin}: point d’intégration inattendu")
    remplacement = ajout + repere if avant else repere + ajout
    chemin.write_text(texte.replace(repere, remplacement, 1), encoding="utf-8")


def adapter(source):
    ajouter(source, "llama-arch.h", "    LLM_ARCH_PHI2,\n", "    LLM_ARCH_SYNCRO,\n")
    ajouter(source, "llama-arch.cpp", '    { LLM_ARCH_PHI2,', '    { LLM_ARCH_SYNCRO,           "syncro"           },\n')
    ajouter(source, "llama-hparams.h", "struct llama_hparams {\n",
            "    uint32_t syncro_stages = 1;\n    bool syncro_direct_context = false;\n"
            "    bool syncro_shared_expert = false;\n", avant=False)
    ajouter(source, "llama-model.h", "    struct ggml_tensor * ffn_up_shexp       = nullptr;\n",
            "    struct ggml_tensor * syncro_up_shexp_b = nullptr;\n"
            "    struct ggml_tensor * syncro_down_shexp_b = nullptr;\n", avant=False)
    ajouter(source, "llama-model-loader.cpp",
            "    template bool llama_model_loader::get_key<bool>       (enum llm_kv",
            "    template bool llama_model_loader::get_key<bool>(const std::string &, bool &, bool);\n")
    ajouter(source, "llama-model.cpp", "        case LLM_ARCH_PHI2:\n            return new llama_model_phi2(params);",
            "        case LLM_ARCH_SYNCRO:\n            return new llama_model_syncro(params);\n")
    ajouter(source, "llama-model.cpp", "        case LLM_ARCH_PHI2:\n        case LLM_ARCH_PHI3:",
            "        case LLM_ARCH_SYNCRO: // Syncro rotates across half-heads.\n")
    ajouter(source, "llama-graph.cpp", "            case LLM_FFN_SWIGLU_OAI_MOE:\n",
            '            case LLM_FFN_GELU_ERF:\n'
            '                GGML_ASSERT(!has_gate);\n'
            '                cur = ggml_gelu_erf(ctx0, cur);\n'
            '                cb(cur, "ffn_moe_gelu_erf", il);\n'
            '                break;\n')
    chemin = source / "src/models/models.h"
    texte = chemin.read_text(encoding="utf-8")
    a = texte.index("struct llama_model_phi2 :")
    b = texte.index("struct llama_model_phi3 :", a)
    ajouter(source, "models/models.h", "struct llama_model_phi2 :", texte[a:b].replace("phi2", "syncro"))
    graphe = Path(__file__).with_name("syncro_graph.cpp")
    destination = source / "src/models/syncro.cpp"
    if not destination.is_file() or destination.read_bytes() != graphe.read_bytes():
        shutil.copyfile(graphe, destination)


if __name__ == "__main__":
    adapter(Path(sys.argv[1]))
