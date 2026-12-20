"""Applique l’adaptateur à la version Ollama épinglée, avant compilation."""
from pathlib import Path
import shutil
import sys


def adapter(source):
    routes = source / "server" / "routes.go"
    texte = routes.read_text(encoding="utf-8")
    modifications = (
        ("type Server struct {", "type Server struct {\n\tsyncro *syncroBackend"),
        (
            "func (s *Server) GenerateRoutes() (http.Handler, error) {",
            "func (s *Server) GenerateRoutes() (http.Handler, error) {\n"
            "\tvar err error\n"
            "\ts.syncro, err = newSyncroBackend()\n"
            "\tif err != nil {\n\t\treturn nil, err\n\t}",
        ),
        ("allowedHostsMiddleware(s.addr),", "allowedHostsMiddleware(s.addr),\n\t\ts.syncro.handle,"),
        (
            "c.JSON(http.StatusOK, api.ListResponse{Models: models})",
            "models = append(models, s.syncro.models(c.Request.Context())...)\n\t"
            "c.JSON(http.StatusOK, api.ListResponse{Models: models})",
        ),
        (
            "c.JSON(http.StatusOK, api.ProcessResponse{Models: models})",
            "models = append(models, s.syncro.loaded(c.Request.Context())...)\n\t"
            "c.JSON(http.StatusOK, api.ProcessResponse{Models: models})",
        ),
    )
    for original, modifie in modifications:
        if " ".join(modifie.split()) in " ".join(texte.split()):
            continue
        if texte.count(original) != 1:
            raise ValueError(f"Source Ollama inattendue pour {original!r}")
        texte = texte.replace(original, modifie, 1)
    routes.write_text(texte, encoding="utf-8")
    shutil.copyfile(Path(__file__).with_name("syncro_backend.go"), routes.with_name("syncro_backend.go"))


def precision_native(source):
    chemin = source / "llm" / "llama_server.go"
    texte = chemin.read_text(encoding="utf-8")
    initial = """	// KV cache type
	if launch.kvCacheType != "" {
		params = append(params, "--cache-type-k", launch.kvCacheType, "--cache-type-v", launch.kvCacheType)
	}

	params = appendFlashAttentionArgs(params, launch.gpus)"""
    adapte = """	if launch.modelArch == "syncro" {
		// Match the F32 KV cache and standard attention of the Syncro checkpoint.
		params = append(params, "--cache-type-k", "f32", "--cache-type-v", "f32", "--flash-attn", "off")
	} else {
		if launch.kvCacheType != "" {
			params = append(params, "--cache-type-k", launch.kvCacheType, "--cache-type-v", launch.kvCacheType)
		}
		params = appendFlashAttentionArgs(params, launch.gpus)
	}"""
    if adapte in texte:
        return
    if texte.count(initial) != 1:
        raise ValueError(f"{chemin}: point d’intégration de Syncro inattendu")
    chemin.write_text(texte.replace(initial, adapte, 1), encoding="utf-8")


if __name__ == "__main__":
    source = Path(sys.argv[1])
    adapter(source)
    precision_native(source)
