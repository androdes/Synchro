"""Chargeur et génération autonomes pour les exports Syncro."""
import json
import math
from pathlib import Path

import torch
from tokenizers import Tokenizer

from config import champs_largeurs
from config import champs_repartition
from modele import Modele

BOS, EOS, PAD, UNK = 1, 3, 0, 2
ARRETS_CHAT = ("\n\nHuman:", "Human:", "\n\nAssistant:", "Assistant:")


def construire_modele(config):
    with torch.device("meta"):
        return Modele(config["vocab"], config["contexte"], width=config["width"],
                      porte_contexte=config.get("porte_contexte", False),
                      contexte_direct=config["contexte_direct"], layers=config.get("layers", 4),
                      etages=config.get("etages", 2), experts=config.get("experts", 0),
                      top_k=config.get("top_k", 2), partage=config.get("partage", False),
                      vision=config.get("vision", False), dim_vision=config.get("dim_vision", 768),
                      img_id=config.get("img_id"), attention_config=config.get("attention_config"), **champs_repartition(config), **champs_largeurs(config))


def charger_modele(dossier, device="cpu"):
    """Charge le paquet local exporté par Syncro ; les poids restent en BF16."""
    dossier = Path(dossier)
    config = json.loads((dossier / "config.json").read_text(encoding="utf-8"))
    model = construire_modele(config)
    fichier = dossier / config["weights_file"]
    if fichier.suffix == ".safetensors":
        from safetensors.torch import load_file

        poids = load_file(str(fichier))
    else:
        poids = torch.load(fichier, map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(poids, assign=True)
    tokenizer = Tokenizer.from_file(str(dossier / "tokenizer_bpe.json"))
    return model.eval().to(device), tokenizer


def jetons_prompt(tokenizer, prompt, *, image=None):
    return [BOS, *tokenizer.encode(prompt, add_special_tokens=image is None).ids]


class SortieAdaptative:
    """Cache privé par requête. Chaque étage consomme son historique dans l’ordre."""
    def __init__(self, model, seuil, exclus, *, stabilite=False, entropie_max=None, collectif=None, controleur=None):
        self.collectif=collectif
        if collectif is None and controleur is None and not 0 < seuil <= 1:
            raise ValueError("Le seuil de sortie doit être compris entre 0 et 1.")
        if entropie_max is not None and not 0 <= entropie_max < float("inf"):
            raise ValueError("Le plafond d’entropie doit être positif ou nul.")
        self.controleur = controleur
        self.stabilite, self.entropie_max = stabilite, entropie_max
        self.model, self.seuil, self.exclus = model, seuil, exclus
        self.caches = [[[None, None] for _ in etage] for etage in model.etages]
        self.position = 0
        self.attente = [[] for _ in model.etages]

    def projeter(self, x, images=None):
        self.position += x.size(1)
        contexte = self.model.entree(x, images)
        if self.collectif is not None:
            return self.projeter_collectif(contexte)
        self.attente[0].append((contexte, contexte))
        precedent = None
        for i, etage in enumerate(self.model.etages):
            # Un préremplissage suivi de tokens unitaires conserve le masque causal
            # et le décalage RoPE, même après plusieurs sorties précoces.
            for h, ctx in self.attente[i]:
                h = self.model.entree_etage(i, h, ctx)
                for bloc, cache in zip(etage, self.caches[i], strict=True):
                    h = bloc(h, kv_cache=cache)
                if i + 1 < self.model.nb_etages:
                    self.attente[i+1].append((h, ctx))
            self.attente[i].clear()
            dernier = i == self.model.nb_etages - 1
            if i == 0 and not dernier and ((not self.stabilite and self.controleur is None) or self.model.nb_etages == 2):
                continue
            logits = self.model.projeter_vocab(i, h[:, -1:])[0, -1].float()
            logits[self.exclus] = -float("inf")
            if dernier:
                return logits, i
            if getattr(etage[0],"fenetre",0) and self.position > etage[0].fenetre:
                precedent = logits.argmax()
                continue
            if i == 0:
                precedent = logits.argmax()
                continue
            # Décision sur la distribution brute, avant température et échantillonnage.
            probabilites = logits.softmax(0)
            if self.controleur is not None:
                fenetre = getattr(etage[0],"fenetre",0)
                distance = (self.position/fenetre,) if fenetre and hasattr(self.controleur,"profils") else ()
                if self.controleur(i, probabilites, precedent, *distance).item():
                    return logits, i
                precedent = logits.argmax()
                continue
            confiance, candidat = probabilites.max(0)
            accepter = confiance >= self.seuil
            if self.stabilite:
                accepter &= candidat == precedent
                precedent = candidat
            if self.entropie_max is not None:
                # entr(0) = 0, y compris pour les tokens masqués.
                bits = torch.special.entr(probabilites).sum() / math.log(2)
                accepter &= bits <= self.entropie_max
            if accepter.item():
                return logits, i


    def projeter_collectif(self, contexte, prefill=False):
        from collectif import conclusion, transmettre
        decision=self.collectif
        distributions=[]
        self.attente[0].append((contexte,contexte,[]))
        for i,etage in enumerate(self.model.etages):
            for h,ctx,hist in self.attente[i]:
                if i and decision.memoire:
                    h=transmettre(self.model,h,hist)
                h=self.model.entree_etage(i,h,ctx)
                for bloc,cache in zip(etage,self.caches[i],strict=True):
                    h=bloc(h,kv_cache=cache)
                z=h if decision.memoire else h[:,-1:]
                *avis,p=conclusion(self.model,i,z,decision.k,True)
                avis=tuple(avis)
                if decision.attention is not None:
                    avis=(*avis, h[:, -1:].to(torch.bfloat16).clone())
                hist=hist+[avis]
                if i+1<self.model.nb_etages:
                    self.attente[i+1].append((h,ctx,hist))
            self.attente[i].clear()
            if not prefill:
                distributions.append(p[:,-1].clone())
                fenetre=getattr(etage[0],"fenetre",0)
                logits=decision.decider(hist,not fenetre or self.position<=fenetre,distributions)
                if logits is not None:
                    return logits,i


class TamponKV(list):
    """Les vues exposent uniquement le préfixe validé, même après un rejet."""
    def __init__(self, stats):
        super().__init__([None,None])
        self.stock = None
        self.stats = stats

    def ajouter(self,k,v):
        debut = 0 if self[0] is None else self[0].size(2)
        fin = debut+k.size(2)
        if self.stock is None or fin > self.stock[0].size(2):
            cap = max(16, 1 << (fin-1).bit_length())
            stock = [t.new_empty((*t.shape[:2],cap,t.size(3))) for t in (k,v)]
            for a,b in zip(stock,self):
                if debut:
                    a[:,:,:debut].copy_(b)
            delta = sum(t.nbytes for t in stock)-sum(t.nbytes for t in self.stock or [])
            self.stats["kv_octets"] = self.stats.get("kv_octets",0)+delta
            self.stock = stock
        for a,b in zip(self.stock,(k,v)):
            a[:,:,debut:fin].copy_(b)
        return tuple(a[:,:,:fin] for a in self.stock)


def _speculer(model, ids, maximum, k, caches, exclus, penalite, stats):
    # E0 est calculé une seule fois. Les autres étages vérifient le bloc causal.
    device = model.token.weight.device
    sortis = []
    stats.update(proposes=0, acceptes=0)

    def choisir(logits, historique):
        z = logits.float().clone()
        z[exclus] = -torch.inf
        if penalite != 1 and historique:
            ii = list(set(historique))
            z[ii] = torch.where(z[ii]<0,z[ii]*penalite,z[ii]/penalite)
        return int(z.argmax())

    logits = model(torch.tensor([ids],device=device), caches=caches, dernier_jeton=True)
    prochain = choisir(logits[0,-1],sortis)
    while len(sortis)<maximum:
        yield prochain
        if prochain==EOS or len(sortis)+1>=maximum:
            return
        sortis.append(prochain)
        essais, etats, entrees = [], [], []
        limite = min(k,maximum-len(sortis))
        for j in range(limite+1):
            ctx = model.entree(torch.tensor([[essais[-1] if essais else prochain]],device=device))
            h = model.entree_etage(0,ctx,ctx)
            for i,bloc in enumerate(model.etages[0]):
                h = bloc(h,kv_cache=caches[i])
            etats.append(h)
            entrees.append(ctx)
            if j<limite:
                essais.append(choisir(model.projeter_vocab(0,h)[0,0],sortis+essais))
                if essais[-1]==EOS:
                    break
        stats["proposes"] += len(essais)
        h,ctx = torch.cat(etats,1),torch.cat(entrees,1)
        idx = len(model.etages[0])
        for i in range(1,model.nb_etages):
            h = model.entree_etage(i,h,ctx)
            for bloc in model.etages[i]:
                h = bloc(h,kv_cache=caches[idx])
                idx += 1
        scores = model.projeter_vocab(model.nb_etages-1,h)[0]
        for j,z in enumerate(scores):
            prochain = choisir(z,sortis)
            if j==len(essais) or essais[j]!=prochain:
                break
            stats["acceptes"] += 1
            yield prochain
            sortis.append(prochain)
            if prochain==EOS or len(sortis)>=maximum:
                return
        fin = len(ids)+len(sortis)
        for cache in caches:
            cache[:] = [t[:,:,:fin] for t in cache]


@torch.inference_mode()
def iterer_jetons(model, ids, maximum, temperature, seed, *, top_p=None, repetition_penalty=1., image=None, seuil_sortie=0., stats=None,
                  stabilite=False, entropie_max=None, controleur=None, collectif=None):
    """Échantillonne les identifiants avec un KV-cache propre à la requête."""
    if maximum <= 0:
        return
    exclus = [PAD, BOS, UNK]
    device = model.token.weight.device
    if model.vision:
        exclus.append(model.img_id)
    nb_blocs = sum(len(e) for e in model.etages)
    caches = [[None, None] for _ in range(nb_blocs)]
    adaptatif = SortieAdaptative(model, seuil_sortie, exclus, stabilite=stabilite, entropie_max=entropie_max,
                                 controleur=controleur,collectif=collectif) if seuil_sortie or controleur is not None or collectif is not None else None

    perf = (stats or {}).get("performance",{})
    if perf:
        simple = adaptatif is None and image is None and not any(getattr(model,"attention_config",{}).get("fenetres") or [])
        if simple and perf.get("kv"):
            caches = [TamponKV(perf) for _ in caches]
        if perf.get("speculation"):
            if simple and model.nb_etages>1 and temperature==0:
                yield from _speculer(model,ids,maximum,perf["speculation"],caches,exclus,repetition_penalty,perf)
                return
            perf["repli"] = True

    def projeter(entree, images=None):
        x = torch.tensor([entree], device=device)
        if adaptatif is None:
            return model(x, caches=caches, images=images, dernier_jeton=True)[0, -1].float()
        logits, indice = adaptatif.projeter(x, images)
        if stats is not None:
            stats.setdefault("sorties", [0] * model.nb_etages)[indice] += 1
        return logits

    if image is None and collectif is not None and collectif.memoire:
        pas=min(128,model.attention_config.get("page",128))
        fin=((len(ids)-1)//pas)*pas
        for i in range(0,fin,pas):
            adaptatif.projeter_collectif(model.entree(torch.tensor([ids[i:i+pas]],device=device)),prefill=True)
        adaptatif.position=fin
        ids=ids[fin:]
    elif image is None and getattr(model,"attention_config",{}).get("fenetres"):
        pas = model.attention_config.get("page",256)
        if adaptatif:
            caches = [c for niveau in adaptatif.caches for c in niveau]
        fin = ((len(ids)-1)//pas)*pas
        for i in range(0,fin,pas):
            model(torch.tensor([ids[i:i+pas]],device=device), caches=caches, dernier_jeton=True)
        if adaptatif:
            adaptatif.position = fin
        ids = ids[fin:]
    logits = projeter(ids, [image] if image is not None else None)
    sortis = []
    rng = torch.Generator(device=device)
    if seed is None:
        rng.seed()
    else:
        rng.manual_seed(seed)
    for pas in range(maximum):
        logits[exclus] = -float("inf")
        if repetition_penalty != 1 and sortis:
            precedents = list(set(sortis))
            valeurs = logits[precedents]
            logits[precedents] = torch.where(valeurs < 0, valeurs * repetition_penalty, valeurs / repetition_penalty)
        if temperature == 0:
            nouveau = int(logits.argmax())
        elif top_p is None:
            scores, indices = logits.topk(min(24, logits.numel() - len(exclus)))
            probas = (scores / temperature).softmax(0)
        else:
            scores, indices = logits.sort(descending=True)
            probas = (scores / temperature).softmax(0)
            probas = probas.masked_fill(probas.cumsum(0) - probas >= top_p, 0)
        if temperature != 0:
            nouveau = indices[torch.multinomial(probas, 1, generator=rng)].item()
        if collectif is not None:
            collectif.echantillon(nouveau)
        yield nouveau
        if nouveau == EOS or pas + 1 == maximum:
            break
        sortis.append(nouveau)
        logits = projeter([nouveau])


@torch.inference_mode()
def generer(model, tokenizer, prompt, maximum=140, temperature=.65, seed=123, image=None, brut=False, *,
            top_p=None, repetition_penalty=1., stats=None, limite_caracteres=True, arrets=None, seuil_sortie=0.,
            stabilite=False, entropie_max=None, controleur=None, collectif=None):
    """Renvoie le prompt suivi du texte généré, avec KV-cache."""
    prompt_modele = prompt
    if image is not None:
        if not model.vision:
            raise ValueError("Choisis un checkpoint multimodal pour générer avec une image.")
        from vision import preparer_prompt_image
        if brut:
            prompt_modele = prompt
        elif prompt.lstrip().startswith("Human:"):
            prompt_modele = "\n\n" + prompt.lstrip()
        else:
            prompt_modele = f"\n\nHuman: {prompt}\n\nAssistant:"
        prompt_modele = preparer_prompt_image(prompt_modele)
    ids = jetons_prompt(tokenizer, prompt_modele, image=image)
    if image is not None and len(ids) > model.contexte:
        raise ValueError(f"Image et prompt dépassent le contexte de {model.contexte} jetons.")
    if arrets is None:
        dialogue = image is not None or prompt_modele.lstrip().startswith(("Human:", "System:"))
        arrets = () if brut else ARRETS_CHAT if dialogue else ("\n\nHuman:",)
    sortis, sortie = [], ""
    for nouveau in iterer_jetons(model, ids, maximum, temperature, seed, top_p=top_p,
                                repetition_penalty=repetition_penalty, image=image, seuil_sortie=seuil_sortie, stats=stats,
                                stabilite=stabilite, entropie_max=entropie_max, controleur=controleur,collectif=collectif):
        if nouveau == EOS:
            break
        sortis.append(nouveau)
        sortie = tokenizer.decode(sortis)
        positions = [pos for s in arrets if (pos := sortie.find(s)) >= 0]
        if positions:
            sortie = sortie[:min(positions)]
            break
        if limite_caracteres and len(sortie) >= maximum:
            break
    if stats is not None:
        stats["tokens"] = len(sortis)
    return prompt + (sortie[:maximum] if limite_caracteres else sortie).rstrip()
