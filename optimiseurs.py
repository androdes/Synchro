"""Choix de l’optimiseur par étage."""
from contextlib import contextmanager
import warnings

import torch


def checkpoint_sft(meta):
    if meta.get("finetune") or meta.get("sft_masque"):
        return True
    corpus = (meta.get("progression_flux") or {}).get("corpus", {})
    return any(s[2] in ("conversations", "problem", "instruction") for s in corpus.get("sources", []))


def lr_couture(lr, automatique):
    """Taux de base commun au Studio, à la CLI et à Relay."""
    return 2e-5 if automatique or not lr else lr


def recommander_lr(width, batch, mode="nouveau", base_sft=False):
    """Point de départ pour AdamW, avant le warmup et la décroissance."""
    sft = mode == "finetune" or (mode == "resume" and base_sft)
    polissage = mode == "finetune" and base_sft
    if width is None:
        return dict(lr=2.5e-5, minimum=1.5e-5, maximum=3.5e-5, strategie="SFT")
    reference = 3e-4 * (768 / width) ** .5
    facteur = max(.5, min(2.5, (batch / 32) ** .5))
    lr = reference * facteur
    if polissage:
        return dict(lr=max(1.5e-5, min(2e-5, lr / 15)), minimum=1.5e-5, maximum=2e-5,
                    strategie="Polissage SFT")
    if sft:
        return dict(lr=max(1.5e-5, min(3.5e-5, lr / 10)), minimum=1.5e-5, maximum=3.5e-5,
                    strategie="SFT")
    return dict(lr=lr, minimum=reference * .5, maximum=reference * 2.5, strategie="Pré-entraînement")


def adamw(params, device, demande_8bit=False, offload=False, **options):
    if demande_8bit and device.type == "cuda":
        if offload:
            raise ValueError("--adam8bit sur CUDA requiert des étages résidents. Retire --offload ou utilise --worker.")
        try:
            from bitsandbytes.optim import AdamW8bit
        except (ImportError, OSError) as exc:
            raise RuntimeError("Installe bitsandbytes dans l’environnement CUDA pour utiliser --adam8bit.") from exc
        return AdamW8bit(params, **options)
    if demande_8bit:
        warnings.warn("--adam8bit : étape CPU, utilisation d’AdamW.", stacklevel=2)
    if offload:
        return torch.optim.AdamW(params, fused=False, foreach=False, **options)
    return torch.optim.AdamW(params, fused=device.type == "cuda", **options)


def deplacer_moments(opt, modules, device):
    if isinstance(opt, Hybride):
        for partie in opt.opts:
            deplacer_moments(partie, modules, device)
        return
    for module in modules:
        for parametre in module.parameters():
            for nom, tenseur in opt.state.get(parametre, {}).items():
                # AdamW non fusionné garde son compteur scalaire sur le CPU.
                if nom != "step" and isinstance(tenseur, torch.Tensor):
                    opt.state[parametre][nom] = tenseur.to(device)


def migrer_modules(modules, device, opt=None, moments=True):
    anciens = tuple(p for module in modules for p in module.parameters()) if opt is not None else ()
    for module in modules:
        module.to(device)
    if opt is None:
        return
    nouveaux = (p for module in modules for p in module.parameters())
    remplacements = {a: b for a, b in zip(anciens, nouveaux, strict=True) if a is not b}
    for partie in getattr(opt, "opts", [opt]):
        migrer_etat(partie, remplacements, modules, moments, device)


def migrer_etat(opt, remplacements, modules, moments, device):
    if remplacements:
        for groupe in opt.param_groups:
            groupe["params"] = [remplacements.get(p, p) for p in groupe["params"]]
        for a, b in remplacements.items():
            if a in opt.state:
                opt.state[b] = opt.state.pop(a)
    if moments:
        for module in modules:
            for p in module.parameters():
                for cle, valeur in opt.state.get(p, {}).items():
                    if isinstance(valeur, torch.Tensor):
                        opt.state[p][cle] = valeur.to(device)


@contextmanager
def modules_residents(modules, device, opt=None, moments=True):
    try:
        migrer_modules(modules, device, opt, moments)
        yield
    finally:
        migrer_modules(modules, "cpu", opt, moments)


def type_optim(opt):
    return getattr(opt, "nom", type(opt).__name__)


def verifier_optim(opt, sauvegarde):
    if sauvegarde != type_optim(opt):
        raise ValueError(f"Optimiseur du checkpoint : {sauvegarde}. Choisis les mêmes options et périphériques qu’à la sauvegarde.")


class LionCompact(torch.optim.Optimizer):
    """Moment quantifié par groupes de 128, poids conservés en précision native."""
    def __init__(self, params, lr, bits=8):
        super().__init__(params, dict(lr=lr))
        self.bits = bits

    def load_state_dict(self, etat):
        # Optimizer convertirait les entiers en flottants lors du chargement.
        for groupe, ancien in zip(self.param_groups, etat["param_groups"], strict=True):
            for p, identifiant in zip(groupe["params"], ancien["params"], strict=True):
                self.state[p] = {k:v.to(p.device) for k,v in etat["state"].get(identifiant,{}).items()}
            groupe["lr"] = ancien["lr"]

    @torch.no_grad()
    def step(self):
        from contexte_long import compacter, deplier
        for groupe in self.param_groups:
            lr = groupe["lr"]
            for p in groupe["params"]:
                if p.grad is None:
                    continue
                g, etat = p.grad, self.state[p]
                n = p.numel()
                nb = (n+127)//128
                if not etat:
                    etat["m"] = torch.zeros((nb,16*self.bits), device=p.device,
                                            dtype=torch.int8 if self.bits==8 else torch.uint8)
                    etat["s"] = torch.zeros(nb,1,device=p.device)
                pilote=getattr(self,"pilote",None)
                if self.bits==4 and pilote and pilote.actif("lion4",p) and p.is_contiguous() and g.is_contiguous():
                    with torch.cuda.device(p.device):
                        pilote.lion(p,g,etat["m"],etat["s"],lr)
                    continue
                if self.bits==8 and p.is_cuda and p.is_contiguous() and g.is_contiguous():
                    from lion_triton import lion8
                    with torch.cuda.device(p.device):
                        lion8[(nb,)](p,g,etat["m"],etat["s"],n,lr,128)
                    continue
                for i in range(0,nb,8192):
                    sl = slice(i,i+8192)
                    m = deplier((etat["m"][sl],etat["s"][sl]),p.device,torch.float32)
                    j = slice(i*128,(i+8192)*128)
                    grad = g.flatten()[j].float()
                    actif = m.flatten()[:grad.numel()]
                    p.view(-1)[j].mul_(1-lr*.01).add_(torch.lerp(actif,grad,.1).sign_(),alpha=-lr)
                    actif.lerp_(grad,.01)
                    etat["m"][sl],etat["s"][sl] = compacter(m,self.bits)


class Hybride:
    def __init__(self, nom, opts, liberer):
        self.nom, self.opts, self.liberer = nom, opts, liberer
        self.param_groups = [g for opt in opts for g in opt.param_groups]

    def step(self):
        for opt in self.opts:
            opt.step()
            if self.liberer:
                opt.zero_grad(set_to_none=True)

    def zero_grad(self, **kw):
        for opt in self.opts:
            opt.zero_grad(**kw)

    def state_dict(self):
        parties = [o.state_dict() for o in self.opts]
        return dict(parts=parties, param_groups=[g for o in parties for g in o["param_groups"]])

    def load_state_dict(self, d):
        for opt, etat in zip(self.opts,d["parts"],strict=True):
            opt.load_state_dict(etat)
        self.param_groups = [g for opt in self.opts for g in opt.param_groups]


def optimiser(model, params, device, args, offload):
    moteur = getattr(args,"moteur","adamw")
    liberer = getattr(args,"liberer",False)
    if moteur=="adamw":
        opt = adamw(params,device,args.adam8bit,offload=offload,lr=args.lr)
        if liberer:
            opt.register_step_post_hook(lambda opt,*_: opt.zero_grad(set_to_none=True))
        return opt
    noms = {p:k for k,p in model.named_parameters()}
    stables, communs, experts = [], [], []
    for p in params:
        nom = noms[p]
        if p.ndim<2 or ".routeur." in nom:
            stables.append(p)
        elif moteur.startswith("hybride") and ".experts." not in nom:
            communs.append(p)
        else:
            experts.append(p)
    opts = []
    if stables:
        opts.append(adamw(stables,device,offload=offload,lr=args.lr))
    if communs:
        opts.append(adamw(communs,device,args.adam8bit,offload=offload,lr=args.lr))
    if experts:
        opts.append(torch.optim.Adafactor(experts,lr=args.lr,foreach=False) if moteur.endswith("adafactor")
                    else LionCompact(experts,args.lr,4 if moteur.endswith("4") else 8))
    return Hybride(moteur+("-8bit" if args.adam8bit else ""),opts,liberer)
