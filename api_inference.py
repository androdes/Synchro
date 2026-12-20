"""Interfaces HTTP d’inférence textuelle OpenAI et Ollama."""
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
import logging
from pathlib import Path
import time
from typing import Literal
from uuid import uuid4

import anyio
from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.routing import APIRoute
from pydantic import BaseModel, Field, field_validator
from starlette.middleware.cors import CORSMiddleware
from tokenizers.decoders import DecodeStream
import torch

from outils_chat import Appel, Outil, PlanOutils, historique
from config import ESSAIS
from evaluation import charger_inference, mode_modele, runs_essais
from modeling_syncro import ARRETS_CHAT, EOS, iterer_jetons, jetons_prompt
from sauvegarde import chemin_checkpoint, metadata

ROUTES_OLLAMA = {"/api/tags", "/api/ps", "/api/show", "/api/chat", "/api/generate", "/api/version"}
TEMPLATE = '''{{ range .Messages }}{{ if eq .Role "system" }}System: {{ .Content }}{{ else if eq .Role "user" }}

Human: {{ .Content }}{{ else if eq .Role "assistant" }}

Assistant: {{ .Content }}{{ end }}{{ end }}

Assistant:'''


def route_inference(path):
    return path.startswith("/v1/") or path in ROUTES_OLLAMA


class CorsInference:
    def __init__(self, app):
        self.app = app
        self.cors = CORSMiddleware(app, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

    async def __call__(self, scope, receive, send):
        app = self.cors if scope["type"] == "http" and route_inference(scope["path"]) else self.app
        await app(scope, receive, send)


def erreur_api(openai, message, statut):
    if not openai:
        return {"error": message}
    code = "model_not_found" if statut == 404 else None
    return {"error": dict(message=message, type="server_error" if statut >= 500 else "invalid_request_error",
                          param=None, code=code)}


class RouteInference(APIRoute):
    def get_route_handler(self):
        route = super().get_route_handler()

        async def handler(request: Request):
            try:
                return await route(request)
            except RequestValidationError as exc:
                champ = ".".join(map(str, exc.errors()[0]["loc"][1:]))
                statut, message = 400, f"Champ invalide : {champ or 'requête'}."
            except HTTPException as exc:
                statut, message = exc.status_code, exc.detail
            except Exception:
                logging.getLogger(__name__).exception("Erreur d’inférence")
                statut, message = 500, "Erreur locale d’inférence."
            return JSONResponse(erreur_api(request.url.path.startswith("/v1/"), message, statut), status_code=statut)

        return handler


class PartieTexte(BaseModel):
    type: Literal["text"]
    text: str


class Message(BaseModel):
    role: Literal["system", "developer", "user", "assistant"]
    content: str | list[PartieTexte]
    images: list | None = None

    def texte(self):
        if self.images:
            raise HTTPException(400, "Cette interface accepte uniquement du texte.")
        return self.content if isinstance(self.content, str) else "".join(p.text for p in self.content)


class Parametres(BaseModel):
    temperature: float = Field(default=.65, ge=0, le=2)
    top_p: float = Field(default=1., gt=0, le=1)
    seed: int | None = Field(default=None, ge=-(2**63), le=2**63-1)


class RequeteOpenAI(Parametres):
    model: str | None = None
    max_tokens: int | None = Field(default=None, ge=1)
    max_completion_tokens: int | None = Field(default=None, ge=1)
    repetition_penalty: float = Field(default=1., gt=0, le=10)
    stop: str | list[str] | None = None
    stream: bool = False
    stream_options: dict | None = None
    n: Literal[1] = 1
    tools: list | None = None

    def options(self):
        if self.tools:
            raise HTTPException(400, "Les appels d’outils ne sont pas pris en charge.")
        return dict(maximum=self.max_completion_tokens or self.max_tokens or 256, temperature=self.temperature,
                    top_p=self.top_p, repetition_penalty=self.repetition_penalty, seed=self.seed)


class TourOpenAI(Message):
    role: Literal["system", "developer", "user", "assistant", "tool"]
    content: str | list[PartieTexte] | None = None
    tool_calls: list[Appel] | None = None
    tool_call_id: str | None = None

    def texte(self):
        return "" if self.content is None else super().texte()


class ChatOpenAI(RequeteOpenAI):
    tools: list[Outil] | None = Field(default=None, max_length=128)
    tool_choice: Literal["none", "auto", "required"] | dict | None = None
    messages: list[TourOpenAI] = Field(min_length=1)


class CompletionOpenAI(RequeteOpenAI):
    prompt: str


class OptionsOllama(Parametres):
    num_predict: int = Field(default=256, ge=-2)
    repeat_penalty: float = Field(default=1., gt=0, le=10)
    stop: str | list[str] | None = None

    def options(self):
        return dict(maximum=self.num_predict, temperature=self.temperature, top_p=self.top_p,
                    repetition_penalty=self.repeat_penalty, seed=self.seed)


class RequeteOllama(BaseModel):
    model: str | None = None
    stream: bool = True
    options: OptionsOllama = Field(default_factory=OptionsOllama)
    format: str | dict | None = None

    @field_validator("options", mode="before")
    @classmethod
    def normaliser_options(cls, valeur):
        return {} if valeur is None else valeur


class ChatOllama(RequeteOllama):
    messages: list[Message] = Field(min_length=1)
    tools: list | None = None


class GenerationOllama(RequeteOllama):
    prompt: str = ""
    keep_alive: str | int | None = None
    system: str = ""
    raw: bool = False
    images: list | None = None


class ShowOllama(BaseModel):
    model: str | None = None
    name: str | None = None


def prompt_chat(messages):
    roles = {"user": "Human", "assistant": "Assistant"}
    systeme, tours = [], []
    for message in messages:
        texte = message.texte()
        if message.role in ("system", "developer"):
            systeme.append("System: " + texte)
        else:
            tours.append(f"\n\n{roles[message.role]}: {texte}")
    return "\n\n".join(systeme) + "".join(tours) + "\n\nAssistant:"


def sequences_arret(stop, chat):
    sequences = [stop] if isinstance(stop, str) else stop or []
    if len(sequences) > 4 or any(not s or len(s) > 256 for s in sequences):
        raise HTTPException(400, "Indique jusqu’à quatre séquences d’arrêt de 1 à 256 caractères.")
    return (*sequences, *ARRETS_CHAT) if chat else tuple(sequences)


def couper_arret(texte, arrets):
    positions = [pos for s in arrets if (pos := texte.find(s)) >= 0]
    if positions:
        return texte[:min(positions)], "", True
    # Retient les préfixes incomplets pour éviter de les envoyer au client.
    garde = max((i for s in arrets for i in range(1, min(len(s), len(texte)+1))
                 if texte.endswith(s[:i])), default=0)
    return (texte[:-garde], texte[-garde:], False) if garde else (texte, "", False)


def maintenant():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


@lru_cache(maxsize=32)
def decrire_public(chemin, mode, revision):
    ckpt = metadata(chemin, mode)
    state = ckpt.get("state") or {}
    parametres = sum(t.numel() for t in state.values()) or ckpt.get("params_generation", 0) or 0
    poids = state.get("token.weight")
    dtype = {torch.bfloat16: "BF16", torch.float16: "F16", torch.float32: "F32"}
    return parametres, ckpt["contexte"], dtype.get(poids.dtype, "unknown") if poids is not None else "unknown"


def identifiant_modele(chemin):
    return "syncro-" + hashlib.sha256(str(chemin).encode()).hexdigest()[:10]


class MoteurInference:
    def __init__(self, racine=ESSAIS, run=None, device="cpu"):
        self.racine = Path(racine).resolve()
        self.defaut = Path(run).resolve() if run else None
        self.device = torch.device(device)
        self.verrou = anyio.Semaphore(1)
        self.charge = None

    def catalogue(self):
        runs = dict(runs_essais(self.racine))
        if self.defaut is not None and (mode := mode_modele(self.defaut)):
            runs[self.defaut] = mode
        return {identifiant_modele(p): (p, mode) for p, mode in runs.items()}

    def resoudre(self, nom):
        runs = self.catalogue()
        if not nom:
            nom = next((k for k, (p, _) in runs.items() if p == self.defaut), next(iter(runs), ""))
        identifiant = nom.removesuffix(":latest")
        if identifiant not in runs:
            raise HTTPException(404, "Modèle inconnu. Consulte la liste des modèles disponibles.")
        return identifiant, *runs[identifiant]

    def etat_ollama(self, identifiant, chemin, mode):
        fichier = chemin_checkpoint(chemin, mode)
        stat = fichier.stat()
        params, contexte, dtype = decrire_public(chemin, mode, stat.st_mtime_ns)
        taille = (f"{params/1e9:.2f}B" if params >= 1e9 else f"{params/1e6:.2f}M") if params else "unknown"
        nom = identifiant + ":latest"
        details = dict(parent_model="", format="syncro", family="syncro", families=["syncro"],
                       parameter_size=taille, quantization_level=dtype)
        taille_fichier = stat.st_size
        if fichier.suffix == ".json":
            from sauvegarde import lire_manifest
            for eclat in lire_manifest(fichier)["eclats"]:
                if eclat.get("path"):
                    chemin_eclat = fichier.parent / eclat["path"]
                    if chemin_eclat.is_file():
                        taille_fichier += chemin_eclat.stat().st_size
        return dict(name=nom, model=nom, size=taille_fichier,
                    digest=hashlib.sha256(f"{identifiant}:{stat.st_mtime_ns}".encode()).hexdigest(),
                    modified_at=datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
                    details=details), contexte, params

    def decharger(self):
        self.charge = None
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def charger(self, choix):
        identifiant, chemin, mode = choix
        revision = chemin_checkpoint(chemin, mode).stat().st_mtime_ns
        cle = (identifiant, revision)
        chargement = 0
        if self.charge is None or self.charge[0] != cle:
            self.decharger()
            avant = time.perf_counter_ns()
            modele, bpe, _ = charger_inference(chemin, mode, self.device)
            self.charge = (cle, modele, bpe)
            chargement = time.perf_counter_ns() - avant
        return chargement

    def flux(self, choix, prompt, arrets, maximum, **options):
        debut = time.perf_counter_ns()
        chargement = self.charger(choix)
        _, modele, bpe = self.charge
        ids = jetons_prompt(bpe, prompt)
        if len(ids) > modele.contexte:
            raise HTTPException(400, f"Le prompt dépasse la fenêtre de {modele.contexte} tokens.")
        budget = modele.contexte - len(ids) + 1
        maximum = min(maximum, budget) if maximum >= 0 else budget
        yield {"prompt_tokens": len(ids)}
        decodeur = DecodeStream(skip_special_tokens=True)
        raison, attente, compte = "length", "", 0
        avant = time.perf_counter_ns()
        jetons = iterer_jetons(modele, ids, maximum, **options)
        try:
            for jeton in jetons:
                compte += 1
                if jeton == EOS:
                    raison = "stop"
                    break
                fragment = decodeur.step(bpe, jeton) or ""
                texte, attente, arret = couper_arret(attente + fragment, arrets)
                if texte:
                    yield texte
                if arret:
                    raison = "stop"
                    break
            if attente:
                yield attente
        finally:
            jetons.close()
        yield dict(completion_tokens=compte, raison=raison, total_duration=time.perf_counter_ns()-debut,
                   load_duration=chargement, eval_duration=time.perf_counter_ns()-avant)

FIN = object()


async def avancer(iterateur):
    return await anyio.to_thread.run_sync(next, iterateur, FIN)


async def fermer(iterateur):
    with anyio.CancelScope(shield=True):
        await anyio.to_thread.run_sync(iterateur.close)


async def evenements(iterateur):
    while (item := await avancer(iterateur)) is not FIN:
        yield item


class FluxInference(StreamingResponse):
    def __init__(self, iterable, nettoyer, **options):
        super().__init__(iterable, **options)
        self.nettoyer = nettoyer

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self.nettoyer()


def usage(entete, fin):
    p, c = entete["prompt_tokens"], fin["completion_tokens"]
    return dict(prompt_tokens=p, completion_tokens=c, total_tokens=p+c)


def sse(data):
    return "data: " + json.dumps(data, ensure_ascii=False) + "\n\n"


def ndjson(data):
    return json.dumps(data, ensure_ascii=False) + "\n"


async def repondre(moteur, choix, prompt, arrets, options, stream, chat, openai, inclure_usage=False):
    flux = moteur.flux(choix, prompt, arrets, **options)
    cle = choix[0]
    await moteur.verrou.acquire()

    async def nettoyer():
        try:
            await fermer(flux)
        finally:
            moteur.verrou.release()

    try:
        entete = await avancer(flux)
    except BaseException:
        await nettoyer()
        raise
    identifiant = ("chatcmpl-" if chat else "cmpl-") + uuid4().hex
    cree = int(time.time())
    base = dict(id=identifiant, created=cree, model=cle)
    base_ollama = dict(model=cle + ":latest", created_at=maintenant())
    objet = "chat.completion" if chat else "text_completion"

    def reponse_ollama(texte, fin=None):
        contenu = {"message": {"role": "assistant", "content": texte}} if chat else {"response": texte}
        rep = dict(base_ollama, **contenu, done=fin is not None)
        if fin:
            rep.update(done_reason=fin["raison"], prompt_eval_count=entete["prompt_tokens"],
                       eval_count=fin["completion_tokens"],
                       **{k: fin[k] for k in ("total_duration", "load_duration", "eval_duration")})
        return rep

    def choix_openai(texte, raison=None, *, delta=False, role=False):
        if chat and delta:
            contenu = {"delta": {"role": "assistant", "content": ""} if role else
                       {"content": texte} if texte else {}}
        elif chat:
            contenu = {"message": {"role": "assistant", "content": texte}}
        else:
            contenu = {"text": texte, "logprobs": None}
        return dict(index=0, finish_reason=raison, **contenu)

    if not stream:
        texte = []
        try:
            async for item in evenements(flux):
                if isinstance(item, str):
                    texte.append(item)
                else:
                    fin = item
        finally:
            await nettoyer()
        sortie = "".join(texte)
        if openai:
            return dict(base, object=objet, choices=[choix_openai(sortie, fin["raison"])], usage=usage(entete, fin))
        return reponse_ollama(sortie, fin)

    async def diffuser():
        common = dict(base, object="chat.completion.chunk" if chat else objet)

        def bloc(choices, compte=None):
            data = dict(common, choices=choices)
            if inclure_usage:
                data["usage"] = compte
            return sse(data)

        try:
            if openai and chat:
                yield bloc([choix_openai("", delta=True, role=True)])
            async for item in evenements(flux):
                if isinstance(item, str):
                    yield bloc([choix_openai(item, delta=True)]) if openai else ndjson(reponse_ollama(item))
                elif openai:
                    yield bloc([choix_openai("", item["raison"], delta=True)])
                    if inclure_usage:
                        yield bloc([], usage(entete, item))
                else:
                    yield ndjson(reponse_ollama("", item))
        except Exception:
            logging.getLogger(__name__).exception("Erreur pendant la génération")
            data = erreur_api(openai, "Erreur locale d’inférence.", 500)
            yield sse(data) if openai else ndjson(data)
        if openai:
            yield "data: [DONE]\n\n"

    return FluxInference(diffuser(), nettoyer, media_type="text/event-stream" if openai else "application/x-ndjson",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def ajouter_api_inference(app, moteur):
    router = APIRouter(route_class=RouteInference)

    @router.get("/v1/models")
    def modeles():
        return dict(object="list", data=[dict(id=k, object="model", created=0, owned_by="syncro")
                                         for k in moteur.catalogue()])

    @router.post("/v1/chat/completions")
    async def chat(c: ChatOpenAI):
        inclure = bool((c.stream_options or {}).get("include_usage"))
        special = c.tools or c.tool_choice or any(
            m.tool_calls or m.tool_call_id or m.role == "tool" or m.content is None for m in c.messages)
        if not special:
            return await repondre(moteur, moteur.resoudre(c.model), prompt_chat(c.messages),
                                  sequences_arret(c.stop, True), c.options(), c.stream, True, True, inclure)
        plan = PlanOutils(c.tools or [], c.tool_choice)
        tours = historique(c.messages)
        if plan.instruction:
            tours.insert(0, plan.instruction)
        prompt = "\n\n".join([*tours, "Assistant:"])
        actif = bool(plan.validators)
        rep = await repondre(moteur, moteur.resoudre(c.model), prompt, sequences_arret(c.stop, True),
                             c.model_copy(update={"tools": None}).options(), c.stream and not actif,
                             True, True, inclure)
        if not actif:
            return rep
        # Validate the entire candidate before exposing any executable arguments to clients.
        choix = rep["choices"][0]
        msg = choix["message"]
        appel = plan.parse(msg["content"])
        if appel:
            msg.update(content=None, tool_calls=[appel])
            choix["finish_reason"] = "tool_calls"
        if not c.stream:
            return rep

        async def chunks():
            base = {k: rep[k] for k in ("id", "created", "model")}
            base["object"] = "chat.completion.chunk"
            delta = {"tool_calls": [dict(appel, index=0)]} if appel else {"content": msg["content"]}
            for bloc, raison in [({"role": "assistant"}, None), (delta, None), ({}, choix["finish_reason"])]:
                yield sse(dict(base, choices=[dict(index=0, delta=bloc, finish_reason=raison)]))
            if inclure:
                yield sse(dict(base, choices=[], usage=rep["usage"]))
            yield "data: [DONE]\n\n"
        return StreamingResponse(chunks(), media_type="text/event-stream")

    @router.post("/v1/completions")
    async def completion(c: CompletionOpenAI):
        return await repondre(moteur, moteur.resoudre(c.model), c.prompt, sequences_arret(c.stop, False),
                              c.options(), c.stream, False, True, bool((c.stream_options or {}).get("include_usage")))

    @router.get("/api/tags")
    def tags():
        return dict(models=[moteur.etat_ollama(k, *v)[0] for k, v in moteur.catalogue().items()])

    @router.get("/api/ps")
    def ps():
        charge = moteur.charge
        if charge is None:
            return dict(models=[])
        identifiant = charge[0][0]
        run = moteur.catalogue().get(identifiant)
        if run is None:
            return dict(models=[])
        fiche, contexte, _ = moteur.etat_ollama(identifiant, *run)
        vram = sum(t.numel() * t.element_size() for t in charge[1].parameters()) if moteur.device.type == "cuda" else 0
        return dict(models=[dict(fiche, size_vram=vram, context_length=contexte, expires_at="9999-12-31T23:59:59Z")])

    @router.get("/api/version")
    def version():
        return {"version": "0.12.0", "implementation": "syncro"}

    @router.post("/api/show")
    def show(c: ShowOllama):
        fiche, contexte, params = moteur.etat_ollama(*moteur.resoudre(c.model or c.name))
        return dict(details=fiche["details"], modified_at=fiche["modified_at"], template=TEMPLATE,
                    capabilities=["completion"], parameters="", model_info={
                        "general.architecture": "syncro", "general.parameter_count": params,
                        "syncro.context_length": contexte,
                    })

    @router.post("/api/chat")
    async def chat_ollama(c: ChatOllama):
        if c.tools or c.format:
            raise HTTPException(400, "Les outils et les sorties structurées ne sont pas pris en charge.")
        return await repondre(moteur, moteur.resoudre(c.model), prompt_chat(c.messages),
                              sequences_arret(c.options.stop, True), c.options.options(), c.stream, True, False)

    @router.post("/api/generate")
    async def generate(c: GenerationOllama):
        if c.images or c.format:
            raise HTTPException(400, "Cette interface génère uniquement du texte.")
        choix = moteur.resoudre(c.model)
        if not c.prompt and not c.system:
            decharger = c.keep_alive in (0, "0", "0s")
            async with moteur.verrou:
                if decharger:
                    if moteur.charge is not None and moteur.charge[0][0] == choix[0]:
                        await anyio.to_thread.run_sync(moteur.decharger)
                else:
                    await anyio.to_thread.run_sync(moteur.charger, choix)
            return dict(model=choix[0] + ":latest", created_at=maintenant(), response="", done=True,
                        done_reason="unload" if decharger else "load")
        prompt = c.prompt
        if not c.raw:
            messages = [Message(role="system", content=c.system)] if c.system else []
            messages.append(Message(role="user", content=c.prompt))
            prompt = prompt_chat(messages)
        return await repondre(moteur, choix, prompt, sequences_arret(c.options.stop, not c.raw),
                              c.options.options(), c.stream, False, False)

    app.include_router(router)
    app.add_middleware(CorsInference)
    return app


def creer_app_inference(run=None, device="cpu", racine=ESSAIS):
    racine = Path(racine).expanduser().resolve()
    if run is not None:
        run = Path(run).expanduser()
        if not run.exists():
            run = racine / run
        if mode_modele(run) is None:
            raise ValueError(f"Aucun checkpoint Syncro dans {run}.")
    app = FastAPI(title="Syncro Inference", docs_url=None, redoc_url=None, openapi_url=None)
    return ajouter_api_inference(app, MoteurInference(racine=racine, run=run, device=device))


def lancer_serveur(run, host, port, device):
    import uvicorn

    uvicorn.run(creer_app_inference(run, device), host=host, port=port)
