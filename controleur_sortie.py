"""Prédit l'accord du premier choix avec le dernier étage, sans modifier le modèle."""
from contextlib import nullcontext
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from config import BOS, PAD, UNK
from optimiseurs import modules_residents

SEUIL = .95


def statistiques(probas):
    valeurs, _ = probas.topk(2, dim=-1)
    return torch.stack((valeurs[..., 0], valeurs[..., 0] - valeurs[..., 1],
                        torch.special.entr(probas).sum(-1) / math.log(2)), dim=-1)


def signaux(probas, precedent):
    stable = (probas.argmax(-1) == precedent).float()
    return torch.cat((statistiques(probas), stable.unsqueeze(-1)), dim=-1)


def score(parametres, x):
    moyenne, echelle, poids = parametres
    return (((x - moyenne) / echelle) @ poids[:-1] + poids[-1]).sigmoid()


class ControleurSortie:
    def __init__(self, profils, device):
        self.profils = [[torch.tensor(v, device=device, dtype=torch.float32) for v in p] for p in profils]

    def __call__(self, etage, probas, precedent, distance=0.):
        x = signaux(probas, precedent)
        profil = self.profils[etage-1]
        if profil[0].numel()==5:
            x = torch.cat((x,x.new_tensor([distance])))
        return score(profil,x) >= SEUIL


def avec_distance(x, positions, fenetres):
    if not any(fenetres):
        return x
    # Position relative à la fenêtre locale. Une attention dense reste à zéro.
    ratios = torch.stack([positions.float()/f if f else torch.zeros_like(positions).float()
                          for f in fenetres],1)
    return torch.cat((x,ratios.clamp_max(2).unsqueeze(-1)),-1)


def ajuster(x, y):
    moyenne = x.mean(0)
    echelle = x.std(0, unbiased=False).clamp_min(.01)
    z = torch.cat(((x - moyenne) / echelle, torch.ones_like(y[:, None])), 1)
    # Régression logistique régularisée, cinq coefficients par étage.
    poids = torch.zeros(z.size(1))
    reg = torch.eye(z.size(1)) * .001
    for _ in range(15):
        p = (z @ poids).sigmoid()
        gradient = z.T @ (p - y) / len(y) + reg @ poids
        hessienne = (z.T * (p * (1 - p))) @ z / len(y) + reg
        poids -= torch.linalg.solve(hessienne, gradient)
    return moyenne, echelle, poids


@torch.inference_mode()
def entrainer(model, ids, progression=lambda msg: None):
    if model.nb_etages < 3:
        raise ValueError("Le contrôleur nécessite au moins trois étages.")
    taille = min(128, model.contexte)
    ids = ids[:8192]
    blocs = len(ids) // taille
    if len(ids) < 512 or blocs < 4:
        raise ValueError("Fournis au moins 512 tokens de texte représentatif.")
    coupure = (blocs * 4 // 5) * taille
    observations = []
    exclus = [0, 1, 2] + ([model.img_id] if model.vision else [])
    for b in range(blocs):
        progression(f"Analyse du bloc {b+1} / {blocs}")
        x = torch.tensor([ids[b*taille:(b+1)*taille]], device=model.token.weight.device)
        h = contexte = model.entree(x)
        choix, mesures = [], []
        for i in range(model.nb_etages):
            h = model.executer_etage(i, h, contexte)
            logits = model.projeter_vocab(i, h)[0].float()
            logits[:, exclus] = -torch.inf
            if 0 < i < model.nb_etages - 1:
                mesures.append(signaux(logits.softmax(-1), choix[-1]))
            choix.append(logits.argmax(-1))
        observations.append((torch.stack(mesures, 1).cpu(), torch.stack(choix, 1).cpu()))
    x, predictions = (torch.cat(v) for v in zip(*observations))
    fenetres = [e[0].fenetre for e in model.etages[1:-1]]
    x = avec_distance(x,torch.arange(1,taille+1).repeat(blocs),fenetres)
    return apprendre(x, predictions, coupure)


def apprendre(x, predictions, coupure, pertes=None, octets=None):
    """Ajuster exclusivement sur le préfixe, simuler les sorties sur le reste."""
    accord = predictions[:, 1:-1] == predictions[:, -1:]
    profils = []
    restants = torch.ones(len(x) - coupure, dtype=torch.bool)
    etages = torch.full((len(restants),), predictions.size(1) - 1)
    erreurs = 0
    sorties = [0]
    for i in range(accord.size(1)):
        params = ajuster(x[:coupure, i], accord[:coupure, i].float())
        profils.append([p.tolist() for p in params])
        accepter = restants & (score(params, x[coupure:, i]) >= SEUIL)
        if x.size(-1)==5:
            accepter &= x[coupure:,i,-1]<=1
        etages[accepter] = i + 1
        erreurs += int((accepter & ~accord[coupure:, i]).sum())
        sorties.append(int(accepter.sum()))
        restants &= ~accepter
    sorties.append(int(restants.sum()))
    bilan = dict(apprentissage=coupure, validation=len(restants), sorties=sorties,
                 desaccords=erreurs, seuil=SEUIL, profondeur=float(etages.float().mean()) + 1)
    if pertes is not None and octets:
        complet = pertes[:, -1].sum().item() / octets
        adaptatif = pertes.gather(1, etages[:, None]).sum().item() / octets
        bilan.update(bpb_complet=complet, bpb_adaptatif=adaptatif, delta_bpb=adaptatif-complet)
    return dict(profils=profils, bilan=bilan)


def observer(h, y, norme, vocab, exclus):
    """Ne transférer que les statistiques utiles, jamais la matrice du vocabulaire."""
    masque = y.flatten() != PAD
    cibles = y.flatten()[masque]
    entrees = h.flatten(0, 1)[masque]
    choix, mesures, pertes = [], [], []
    for bloc, cible in zip(entrees.split(128), cibles.split(128), strict=True):
        logits = torch.nn.functional.linear(norme(bloc.to(norme.weight.dtype)).to(vocab.dtype), vocab).float()
        pertes.append(torch.nn.functional.cross_entropy(logits, cible, reduction="none") / math.log(2))
        logits[:, exclus] = -torch.inf
        probas = logits.softmax(-1)
        choix.append(logits.argmax(-1))
        mesures.append(statistiques(probas))
    return tuple(torch.cat(t).cpu() for t in (choix, mesures, pertes))


@torch.no_grad()
def sonder(model, lots, device, step, pipeline=None, decharger=False, opt=None):
    """Une petite sélection de lignes complètes pour chaque jeu de données."""
    exclus = [PAD, BOS, UNK] + ([model.img_id] if model.vision else [])
    def resident(*modules):
        return modules_residents(modules, device, opt, moments=False) if decharger else nullcontext()

    communs = [model.token] + ([model.projecteur_vision] if model.vision else [])
    with resident(*communs), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        contextes = [model.entree(x.to(device), images) for x, y, images in lots]
        relais = list(contextes)
        cibles = [y.to(device) for x, y, images in lots]
        observations = [[] for _ in lots]
        for i, bloc in enumerate(model.etages):
            norme = model.normes_sortie[i]
            with resident(bloc, norme):
                # La consolidation passe le bloc précédent en FP32, sa norme peut rester en BF16.
                dtype = bloc[0].qkv.weight.dtype
                for k, ctx in enumerate(contextes):
                    h = model.executer_etage(i, relais[k].to(dtype), ctx.to(dtype))
                    relais[k] = h
                    infos = observer(h, cibles[k], norme, model.token.weight, exclus)
                    if model.attention_config.get("fenetres"):
                        y = cibles[k]
                        positions = torch.arange(1,y.size(1)+1,device=y.device).expand_as(y)[y!=PAD]
                        infos = (*infos,positions.cpu(),bloc[0].fenetre)
                    observations[k].append(infos)
        if pipeline:
            for k, ctx in enumerate(contextes):
                requete = dict(step=step, h=relais[k].bfloat16().cpu(), contexte=ctx.bfloat16().cpu(),
                               y=cibles[k].cpu(), fin=k == len(lots)-1, sonde=exclus)
                if k == 0:
                    requete["vocab"] = model.token.weight.bfloat16().cpu()
                retour = pipeline.valider(requete)
                observations[k].extend(retour.get("sondes", []))
    return observations


@torch.inference_mode()
def calibrer(observations, octets, nb_etages):
    train, val = observations
    if len(train) != nb_etages or len(val) != nb_etages:
        return None  # Ancien worker distant.
    coupure = len(train[0][0])
    if coupure == 0 or len(val[0][0]) == 0:
        return None
    choix = torch.cat([torch.stack([o[0] for o in lot], 1) for lot in observations])
    mesures = torch.cat([torch.stack([o[1] for o in lot[1:-1]], 1) for lot in observations])
    stable = (choix[:, 1:-1] == choix[:, :-2]).float()
    x = torch.cat((mesures, stable.unsqueeze(-1)), -1)
    if len(train[0])>3:
        x = avec_distance(x,torch.cat([train[0][3],val[0][3]]),[o[4] for o in train[1:-1]])
    pertes = torch.stack([o[2] for o in val], 1)
    resultat = apprendre(x, choix, coupure, pertes, octets)
    resultat["bilan"]["automatique"] = True
    return resultat


def fichier(ckpt):
    return ckpt.with_name(ckpt.name + ".sortie.json")


def enregistrer(ckpt, revision, resultat):
    if ckpt.stat().st_mtime_ns != revision:
        raise ValueError("Checkpoint modifié pendant la calibration. Recommence.")
    with NamedTemporaryFile(dir=ckpt.parent, mode="w", delete=False) as f:
        tmp = Path(f.name)
    try:
        tmp.write_text(json.dumps(dict(resultat, revision=revision, version=1), allow_nan=False))
        tmp.replace(fichier(ckpt))
    finally:
        tmp.unlink(missing_ok=True)


def lire(ckpt, revision):
    try:
        data = json.loads(fichier(ckpt).read_text())
    except FileNotFoundError:
        return None
    if data["version"] == 1 and data["revision"] == revision:
        return data
