"""Architecture Transformer MoE généralisée à N étages locaux avec RoPE et KV-cache."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from config import repartition_etages, dimensions_experts
from contexte_long import Pages, verifier, valeur
from optimiseurs import modules_residents

def verifier_phase(args):
    etage = getattr(args, "etage_actif", -1)
    if not -1 <= etage < args.etages:
        raise ValueError(f"--etage-actif doit être compris entre -1 et {args.etages - 1}.")
    if etage >= 0 and (getattr(args, "worker", []) or getattr(args, "offload", False)
                       or getattr(args, "vision", False) or getattr(args, "geler_llm", False)):
        raise ValueError("--etage-actif fonctionne sur un modèle texte local, sans --worker ni --offload.")
    return etage



def appliquer_rope(q, k, pos_offset=0, base=10000., facteur=1.):
    seq_len, head_dim = q.shape[2], q.shape[3]
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=q.device, dtype=torch.float32) / half))
    pos = torch.arange(pos_offset, pos_offset + seq_len, device=q.device, dtype=torch.float32)
    freqs = torch.outer(pos / facteur, inv_freq)
    cos, sin = freqs.cos().to(q.dtype)[None, None], freqs.sin().to(q.dtype)[None, None]
    def rot(t):
        t1, t2 = t[..., :half], t[..., half:]
        return torch.cat([t1 * cos - t2 * sin, t1 * sin + t2 * cos], dim=-1)
    return rot(q), rot(k)

class Experts(nn.Module):
    def __init__(self, width, nombre, top_k, partage=False, largeur_expert=None, largeur_partage=None):
        super().__init__()
        self.largeur = largeur_expert or 3 * width
        commun = largeur_partage or 2 * width
        self.top_k = top_k
        self.routeur = nn.Linear(width, nombre)
        self.experts = nn.ModuleList(
            nn.Sequential(nn.Linear(width, self.largeur), nn.GELU(), nn.Linear(self.largeur, width))
            for _ in range(nombre)
        )
        self.partage = nn.Sequential(nn.Linear(width, commun), nn.GELU(), nn.Linear(commun, width)) if partage else None
        self.observe = False
        self.routes = None
        self.aux = None
        self.actifs = None



    def calculer_routage(self, tokens, actifs, calculer_aux):
        logits = self.routeur(tokens)
        def standard():
            p = logits.float().softmax(dim=-1)
            w, ids = p.topk(self.top_k, dim=-1)
            return p, w / w.sum(dim=-1, keepdim=True), ids
        pilote = getattr(self,"pilote",None)
        if pilote and pilote.actif("routage",logits) and self.top_k<=4 and len(self.experts)<=128:
            probas, poids, indices = pilote.executer("routage", (self.numero,*logits.shape,self.top_k,str(logits.dtype)),
                standard, lambda: pilote.cuda.Routage.apply(logits,self.top_k))
        else:
            probas, poids, indices = standard()
        aux = None
        if calculer_aux:
            # Top-K sans doublon : éviter le tenseur [tokens, K, experts].
            choix = torch.zeros_like(probas, dtype=torch.float32).scatter_(1, indices.long(), 1.0 / self.top_k)
            if actifs is None:
                frequence = choix.mean(dim=0)
                moyenne = probas.mean(dim=0)
            else:
                masque = actifs.reshape(-1, 1)
                total = masque.sum().clamp_min(1)
                frequence = (choix * masque).sum(dim=0) / total
                moyenne = (probas * masque).sum(dim=0) / total
            aux = len(self.experts) * (frequence * moyenne).sum()
        return poids, indices, aux

    def forward(self, x):
        tokens = x.flatten(0, 1)
        poids, indices, aux = self.calculer_routage(tokens, self.actifs, torch.is_grad_enabled() and self.training)
        if self.observe:
            self.routes = indices.view(*x.shape[:2], self.top_k).detach()
        if aux is not None:
            self.aux = aux
        pilote = getattr(self,"pilote",None)
        if pilote and self.training and tokens.is_cuda:
            pilote.observer(self.numero,indices,len(self.experts))
        if hasattr(self, "banque"):
            out = self.banque(tokens, indices, poids, pilote).view_as(x)
            return out + self.partage(x) if self.partage is not None else out
        def standard():
            return self.distribuer(tokens,indices,poids)
        if (pilote and pilote.actif("experts",tokens) and tokens.size(0)>0
                and (tokens.dtype==torch.bfloat16 or torch.get_autocast_dtype("cuda")==torch.bfloat16
                     and torch.is_autocast_enabled("cuda"))
                and self.experts[0][0].weight.dtype in (torch.float32,torch.bfloat16)):
            cle=(self.numero,*tokens.shape,self.largeur,len(self.experts),self.top_k,str(tokens.dtype),self.groupe)
            resultat=pilote.executer("experts",cle,standard,
                lambda: pilote.cuda.experts(tokens,indices,poids,self.experts))
        else:
            resultat=standard()
        out=resultat.view_as(x)
        return out + self.partage(x) if self.partage is not None else out

    def distribuer(self,tokens,indices,poids):
        resultat = torch.zeros_like(tokens)
        if getattr(self, "groupe", False):
            ordre = indices.flatten().argsort()
            lignes = ordre // indices.size(-1)
            tailles = torch.bincount(indices.flatten(), minlength=len(self.experts)).tolist()
            groupes = tokens[lignes].split(tailles)
            sorties = torch.cat([expert(t) for expert, t in zip(self.experts, groupes)])
            resultat.index_add_(0, lignes, sorties.to(tokens.dtype)*poids.flatten()[ordre,None].to(tokens.dtype))
            return resultat
        for expert_id, expert in enumerate(self.experts):
            lignes, rangs = torch.where(indices == expert_id)
            actif = expert(tokens[lignes]).to(resultat.dtype) * poids[lignes, rangs, None].to(resultat.dtype)
            resultat.index_add_(0, lignes, actif)
        return resultat


class Bloc(nn.Module):
    def __init__(self, width, experts=0, top_k=2, partage=False, config=None, indice=0, largeur_expert=None, largeur_partage=None):
        super().__init__()
        self.n_heads = width // 64 if (width >= 256 and width % 64 == 0) else 4
        if (width // self.n_heads) % 2 != 0:
            raise ValueError("La dimension par tête doit être paire pour RoPE.")
        self.norm_attention = nn.LayerNorm(width)
        c = config or {}
        verifier(c, width)
        self.kv = c.get("kv_heads") or self.n_heads
        self.fenetre = valeur(c,"fenetres",indice,0)
        self.distantes = valeur(c,"distantes",indice,0) if self.fenetre else 0
        self.base, self.facteur = valeur(c,"bases",indice,10000), c.get("facteur",1)
        self.page, self.bits, self.cpu = c.get("page",256), c.get("bits",0), c.get("cpu",False)
        self.qkv = nn.Linear(width, width + 2*self.kv*(width//self.n_heads))
        self.proj = nn.Linear(width, width)
        if experts:
            self.mlp = nn.Sequential(nn.LayerNorm(width), Experts(width, experts, top_k, partage, largeur_expert, largeur_partage))
            self.mlp[1].groupe = c.get("groupe",False)
        else:
            self.mlp = nn.Sequential(
                nn.LayerNorm(width),
                nn.Linear(width, width * 3),
                nn.GELU(),
                nn.Linear(width * 3, width),
            )

    def attention(self, x, kv_cache=None):
        d = x.size(-1)//self.n_heads
        tailles = (x.size(-1), self.kv*d, self.kv*d)
        norm = self.norm_attention(x)
        pilote=getattr(self,"pilote",None)
        def separer(t):
            return tuple(z.view(*x.shape[:2],-1,d).transpose(1,2) for z in t.split(tailles,-1))
        def tourner(offset):
            def rotation(proj):
                q,k,v=separer(proj)
                return (*appliquer_rope(q,k,offset,self.base,self.facteur),v)
            if (pilote and d==64 and offset+x.size(1)<=8192 and pilote.actif("rope",norm)
                    and norm.is_contiguous() and self.qkv.weight.is_contiguous()
                    and (norm.dtype==torch.bfloat16 or torch.is_autocast_enabled("cuda")
                         and torch.get_autocast_dtype("cuda")==torch.bfloat16)):
                return pilote.executer("rope",(self.numero,"QKV",*norm.shape,self.kv,str(norm.dtype),self.base,self.facteur),
                    lambda: rotation(self.qkv(norm)),lambda: separer(pilote.cuda.ProjectionRoPE.apply(
                        norm,self.qkv.weight,self.qkv.bias,self.n_heads,self.kv,offset,self.base,self.facteur)))
            proj=self.qkv(norm)
            def standard():
                return rotation(proj)
            if pilote and pilote.actif("rope",proj) and offset+x.size(1)<=8192:
                return pilote.executer("rope",(self.numero,*proj.shape,self.kv,d,str(proj.dtype),self.base,self.facteur),
                    standard,lambda: separer(pilote.cuda.Rotation.apply(proj,self.n_heads,self.kv,d,offset,self.base,self.facteur)))
            return standard()
        if self.fenetre:
            pages = Pages() if kv_cache is None or kv_cache[0] is None else kv_cache[0]
            if kv_cache is not None:
                kv_cache[0] = pages
            q,k,v = tourner(pages.position)
            attn = pages.avancer(q,k,v,self,kv_cache is not None)
        else:
            offset = kv_cache[0].size(2) if kv_cache is not None and kv_cache[0] is not None else 0
            q,k,v = tourner(offset)
            if kv_cache is not None:
                if hasattr(kv_cache, "ajouter"):
                    k,v = kv_cache.ajouter(k,v)
                elif offset:
                    k = torch.cat([kv_cache[0], k], dim=2)
                    v = torch.cat([kv_cache[1], v], dim=2)
                kv_cache[:] = k,v
            masque = None
            if offset and q.size(2)>1:
                masque = torch.ones(q.size(2),k.size(2),device=x.device,dtype=torch.bool).tril(offset)
            attn = F.scaled_dot_product_attention(q,k,v,attn_mask=masque,
                is_causal=not offset and q.size(2)>1,enable_gqa=self.kv!=self.n_heads)
        return x + self.proj(attn.transpose(1, 2).reshape_as(x))

    def forward(self, x, kv_cache=None):
        x = self.attention(x, kv_cache)
        return x + self.mlp(x)

    def avec_perte_routage(self, x):
        expert = self.mlp[-1]
        if not isinstance(expert, Experts):
            return self(x), None
        try:
            return self(x), expert.aux
        finally:
            # Le recalcul du backward peut s’interrompre à l’intérieur du bloc.
            expert.aux = None


def compiler_etages(etages, device, demande):
    """Compile des méthodes, en conservant les modules et leurs clés de poids."""
    if not demande:
        return
    if device.type != "cuda":
        print("torch.compile ignoré : CUDA est requis. Exécution eager.", flush=True)
        return
    try:
        from contextlib import nullcontext
        from functorch.compile import make_boxed_func
        from torch._dynamo.exc import BackendCompilerFailed, InternalTorchDynamoError, Unsupported
        from torch._functorch import config as autograd_config
        from torch._inductor.compile_fx import compile_fx, compile_fx_inner
        from torch.utils._triton import has_triton

        with torch.cuda.device(device):
            disponible = hasattr(torch, "compile") and has_triton()
        if not disponible:
            raise RuntimeError("Triton est indisponible pour ce GPU")
    except (ImportError, OSError, RuntimeError) as exc:
        print(f"torch.compile indisponible ({exc}). Exécution eager.", flush=True)
        return

    erreur_compilation = False

    def repli(exc):
        nonlocal erreur_compilation
        if not erreur_compilation:
            raison = str(exc).strip().splitlines()
            detail = next((ligne for ligne in raison if ligne.strip()), type(exc).__name__)
            print(f"torch.compile : repli eager après un échec du compilateur ({detail[:250]}).", flush=True)
        erreur_compilation = True

    def compiler_graphe(graphe, entrees, **options):
        # Inductor passe aussi ici lors de la compilation différée du backward.
        if not erreur_compilation:
            try:
                return compile_fx_inner(graphe, entrees, **options)
            except torch.OutOfMemoryError:
                raise
            except Exception as exc:
                repli(exc)
        return make_boxed_func(graphe.forward)

    def compiler(graphe, entrees):
        # Conserve la même capture autograd lors du recalcul d’un bloc.
        # En cas d’échec, seuls les graphes Inductor suivants passent en eager.
        # Syncro sort de l’autocast avant loss.backward().
        patch = (autograd_config.patch(backward_pass_autocast="off")
                 if hasattr(autograd_config, "backward_pass_autocast") else nullcontext())
        with patch:
            return compile_fx(graphe, entrees, inner_compile=compiler_graphe)

    def appliquer(module, methode):
        originale = getattr(module, methode)
        compilee = torch.compile(originale, backend=compiler, dynamic=True)

        def executer(*args, **kwargs):
            nonlocal compilee
            if compilee is None or not module.training or not torch.is_grad_enabled():
                return originale(*args, **kwargs)
            try:
                return compilee(*args, **kwargs)
            except (BackendCompilerFailed, InternalTorchDynamoError, Unsupported) as exc:
                cause = getattr(exc, "inner_exception", None)
                if isinstance(cause, torch.OutOfMemoryError):
                    raise cause
                repli(cause or exc)
                compilee = None
                return originale(*args, **kwargs)

        setattr(module, methode, executer)

    for etage in etages:
        for bloc in etage:
            moe = bloc.mlp[-1]
            if isinstance(moe, Experts):
                appliquer(bloc, "attention")
                appliquer(moe, "calculer_routage")
                for expert in moe.experts:
                    appliquer(expert, "forward")
                if moe.partage is not None:
                    appliquer(moe.partage, "forward")
            else:
                appliquer(bloc, "forward")
    print("torch.compile activé : compilation au premier lot, avec recompilation possible selon les formes.", flush=True)


def entrainer_etage(blocs, h, gradient_checkpointing=False):
    pertes = []
    for bloc in blocs:
        executer = bloc.avec_perte_routage
        h, perte = (checkpoint(executer, h, use_reentrant=False) if gradient_checkpointing
                    else executer(h))
        if perte is not None:
            pertes.append(perte)
    return h, torch.stack(pertes).mean() if pertes else h.new_zeros(())


class Modele(nn.Module):
    def __init__(self, vocab, contexte, width=80, contexte_direct=True,
                 layers=4, etages=2, experts=0, top_k=2, premier_seul=False, partage=False,
                 porte_contexte=False, vision=False, dim_vision=768, img_id=None, couches_etages=None, experts_etages=None, top_k_etages=None, attention_config=None, largeurs_experts=None, largeurs_partages=None):
        self.attention_config = attention_config or {}
        super().__init__()
        self.couches_etages, self.experts_etages, self.top_k_etages = repartition_etages(
            layers, etages, experts, top_k, couches_etages, experts_etages, top_k_etages)
        self.largeurs_experts, self.largeurs_partages = dimensions_experts(width, etages, largeurs_experts, largeurs_partages)
        self.contexte = contexte
        self.contexte_direct = contexte_direct
        self.nb_etages = etages
        self.token = nn.Embedding(vocab, width)

        profils = list(zip(self.couches_etages, self.experts_etages, self.top_k_etages, strict=True))
        self.etages = nn.ModuleList(
            nn.Sequential(*(Bloc(width, n_experts, k, partage=partage, config=attention_config, indice=i, largeur_expert=self.largeurs_experts[i], largeur_partage=self.largeurs_partages[i]) for _ in range(n_couches)))
            for i, (n_couches, n_experts, k) in enumerate(profils[:1] if premier_seul else profils)
        )
        self.porte_contexte = porte_contexte and contexte_direct
        if self.porte_contexte:
            for bloc in list(self.etages)[1:]:
                bloc[0].porte = nn.Parameter(torch.zeros(1))
        self.normes_sortie = nn.ModuleList(nn.LayerNorm(width) for _ in self.etages)
        self.vision = vision
        self.img_id = (vocab - 1 if img_id is None else img_id) if vision else None
        self.dim_vision = dim_vision
        if vision:
            from vision import projecteur
            self.projecteur_vision = projecteur(dim_vision, width)
        self.apply(self.initialiser)

    def preparer_phase(self, etage):
        # Le modèle a été construit sur meta. Alloue directement les poids gelés en BF16.
        self.eval().requires_grad_(False).bfloat16()
        self.token.float()
        actifs = (self.etages[etage], self.normes_sortie[etage])
        for module in actifs:
            module.float().requires_grad_(True).train()
        self.token.requires_grad_(etage == 0)
        self.to_empty(device="cpu")
        for module in self.modules():
            if isinstance(module, nn.LayerNorm):
                module.reset_parameters()
            else:
                self.initialiser(module)
        if self.porte_contexte:
            for bloc in list(self.etages)[1:]:
                nn.init.zeros_(bloc[0].porte)
        return (self.token, *actifs)

    def charger_modules_geles(self, etat):
        modules = [("token", self.token)]
        modules.extend((f"etages.{i}", m) for i, m in enumerate(self.etages))
        modules.extend((f"normes_sortie.{i}", m) for i, m in enumerate(self.normes_sortie))
        for prefixe, module in modules:
            if not any(p.requires_grad for p in module.parameters()):
                module.load_state_dict({k: etat[f"{prefixe}.{k}"] for k in module.state_dict()}, assign=True)

    @torch.no_grad()
    def prefixe_phase(self, xs, etage, device, observer=None):
        if etage == 0:
            return [(None, None)] * len(xs)
        contextes = [self.token(x).bfloat16() for x in xs]
        relais = list(contextes)
        for i in range(etage):
            bloc = self.etages[i]
            if getattr(self,"prefixe_bits",0):
                from contexte_long import poids_prefixe
                if not hasattr(self,"prefixes_compacts"):
                    self.prefixes_compacts = {}
                for k, ctx in enumerate(contextes):
                    relais[k] = self.entree_etage(i,relais[k].to(device),ctx.to(device)).cpu()
                for couche, poids in poids_prefixe(bloc,self.prefixe_bits,device,self.prefixes_compacts):
                    for k,h in enumerate(relais):
                        relais[k] = torch.func.functional_call(couche,poids,(h.to(device),)).cpu()
            elif getattr(self, "poids_prefixe_exacts", False):
                poids = {k: v.to(device=device, dtype=torch.bfloat16) for k, v in bloc.state_dict().items()}
                for k, ctx in enumerate(contextes):
                    h = self.entree_etage(i, relais[k].to(device), ctx.to(device))
                    relais[k] = torch.func.functional_call(bloc, poids, (h,)).cpu()
                del poids
            else:
                with modules_residents((bloc,), device):
                    for k, ctx in enumerate(contextes):
                        relais[k] = self.executer_etage(i, relais[k].to(device), ctx.to(device)).cpu()
            if observer:
                for k, h in enumerate(relais):
                    observer(i,k,h)
        return list(zip(contextes, relais, strict=True))

    def entree_phase(self, x, etage, contexte, relais):
        if etage == 0:
            return self.token(x)
        poids = self.normes_sortie[etage].weight
        h = relais.to(device=poids.device, dtype=poids.dtype)
        return self.entree_etage(etage, h, contexte.to(poids.device)) if self.contexte_direct else h

    def routeurs(self, etage=None):
        bloc = self if etage is None else self.etages[etage]
        return [m for m in bloc.modules() if isinstance(m, Experts)]

    def perte_routage(self):
        pertes = [m.aux for m in self.routeurs() if m.aux is not None]
        for m in self.routeurs():
            m.aux = None
        return torch.stack(pertes).mean() if pertes else 0.0

    @staticmethod
    def initialiser(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def entree(self, x, images=None):
        h = self.token(x)
        if images is None:
            return h
        if not self.vision:
            raise ValueError("Ce modèle ne dispose pas de projecteur visuel.")
        from vision import NB_PATCHS, extraire_patchs

        masque = x == self.img_id
        if not masque.any():
            return h
        comptes = masque.sum(dim=1)
        avec_image = comptes > 0
        if len(images) != len(x) or torch.any(comptes[avec_image] != NB_PATCHS):
            raise ValueError(f"Prévois {NB_PATCHS} jetons [IMG] pour chaque image du lot.")
        patchs = extraire_patchs(
            [image for image, active in zip(images, avec_image.tolist(), strict=True) if active], h.device)
        if patchs.shape != (int(avec_image.sum()), NB_PATCHS, self.dim_vision):
            raise ValueError(f"Dimensions SigLIP inattendues : {tuple(patchs.shape)}.")
        poids = self.projecteur_vision[0].weight
        projetes = self.projecteur_vision(patchs.to(dtype=poids.dtype))
        return h.masked_scatter(masque.unsqueeze(-1), projetes.to(h.dtype))

    def configuration_vision(self):
        if not self.vision:
            return {}
        from vision import ENCODEUR, NB_PATCHS, REVISION
        return dict(vision=True, dim_vision=self.dim_vision, img_id=self.img_id,
                    encodeur_vision=ENCODEUR, revision_vision=REVISION, patchs_vision=NB_PATCHS)

    def projeter_vocab(self, idx_etage, h):
        return F.linear(self.normes_sortie[idx_etage](h), self.token.weight)

    def entree_etage(self, idx_etage, h, contexte_direct, *, relier=False):
        if idx_etage > 0 and self.contexte_direct:
            poids = self.etages[idx_etage][0].porte.to(h.device).sigmoid().to(h.dtype) if self.porte_contexte else 0.5
            h = h + poids * (contexte_direct if relier else contexte_direct.detach()).to(h.dtype)
        return h

    def executer_etage(self, idx_etage, h, contexte_direct):
        return self.etages[idx_etage](self.entree_etage(idx_etage, h, contexte_direct))

    def forward(self, x, caches=None, images=None, dernier_jeton=False):
        contexte = self.entree(x, images)
        h = contexte
        idx_bloc = 0
        for i in range(self.nb_etages):
            h = self.entree_etage(i, h, contexte)
            for bloc in self.etages[i]:
                h = bloc(h, kv_cache=caches[idx_bloc] if caches is not None else None)
                idx_bloc += 1
        if dernier_jeton:
            h = h[:, -1:]
        return self.projeter_vocab(self.nb_etages - 1, h)
