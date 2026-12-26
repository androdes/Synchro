"""Gradient global MoE BF16 ou INT4, un étage résident. Un pas optimiseur par lot."""
from contextlib import contextmanager, nullcontext
import time

import torch
import taux_pages

from config import PAD
from modele import entrainer_etage
from sauvegarde import ecrire_atomique
from validation import entropie_supervisee, supervision


def choisir(mode, resident, budget_gpu, ram_resident, budget_ram):
    if mode not in ("auto", "resident", "pagine"):
        raise ValueError("Placement du gradient INT4 inconnu.")
    if mode != "auto":
        return mode, "choix manuel"
    if budget_gpu is not None and resident > budget_gpu:
        return "pagine", "pic résident supérieur au budget VRAM"
    if budget_ram is not None and ram_resident > budget_ram:
        return "pagine", "mémoire de travail résidente trop élevée"
    return "resident", "groupe complet dans le budget estimé"


@contextmanager
def monter(a, i, etat, y, lecture):
    # L'aller garde le mode train (routage, dropout) mais ne charge pas Adam.
    modules, routeurs, opt = a.installer_etage(i, etat, lecture)
    modules.train(y is not None)
    if y is not None:
        for r in routeurs:
            r.actifs = y != PAD
    try:
        # Un cache autocast distinct par étage évite de retenir les anciens poids.
        with torch.autocast(a.device.type, dtype=torch.bfloat16, enabled=a.gpu):
            yield modules, routeurs, opt
    finally:
        for r in routeurs:
            del r.banque
            r.actifs = r.aux = None
        modules.zero_grad(set_to_none=True)
        modules.to_empty(device="meta")
        a.stats["cache_hits"] += a.cache.succes
        a.stats["octets_transmis"] += a.cache.transferts
        a.cache.reserver(0)
        a.cache.valeurs.clear()
        a.cache.frequences.clear()
        a.cache.taille = a.cache.succes = a.cache.transferts = 0


def etats(a, indices, pool, travail):
    from hierarchie import lire
    def lire_etage(i):
        if i in a.ram:
            return a.ram[i]
        if travail:
            return lire(a.chemin(i, True))
        return a.charger(i)
    suite = iter(indices)
    i = next(suite, None)
    futur = None
    while i is not None:
        etat = futur.result() if futur else lire_etage(i)
        suivant = next(suite, None)
        anticiper = suivant is not None and suivant not in a.ram and a.c["anticiper"]
        futur = pool.submit(lire_etage, suivant) if anticiper else None
        yield i, etat
        del etat
        i = suivant


def etat_rng(a):
    return torch.get_rng_state(), torch.cuda.get_rng_state(a.device) if a.gpu else None


def restaurer(a, rng):
    torch.set_rng_state(rng[0])
    if a.gpu:
        torch.cuda.set_rng_state(rng[1], a.device)


def traverser(a,i,h,lecture):
    c = a.c
    etage = a.model.etages[i]
    if not c.get("segment"):
        return entrainer_etage(etage,h,not lecture and c["checkpointing"])
    from progression_int4 import etage_segment
    from copy import copy
    caches = a.caches[i]
    if lecture:
        # L’aller est provisoire. Seul le retour valide les nouvelles pages.
        # Les tenseurs historiques sont immuables, seuls les conteneurs changent.
        provisoires = []
        for (page,) in caches:
            p = copy(page)
            if p is not None:
                p.local = page.local.copy()
                p.anciennes = page.anciennes.copy()
            provisoires.append([p])
        caches = provisoires
    return etage_segment(etage,h,caches,not lecture and c["checkpointing"])


def retour(a, i, etat, entree, contexte, y, dh, dc, rng, suite):
    from hierarchie import cpu
    c, m, dev = a.c, a.model, a.device
    dernier = i == c["etages"] - 1
    with monter(a, i, etat, y, False) as (modules, routeurs, opt):
        taux_pages.appliquer(opt,routeurs,a.taux_global,a.calendrier)
        # L'installation réinitialise la graine. Rejouer le même tirage, puis
        # reprendre le flux de l'arrondi stochastique Lion sans le rembobiner.
        if rng is not None:
            restaurer(a, rng)
        h = entree.to(dev).detach().requires_grad_()
        ctx = contexte.to(dev).detach().requires_grad_()
        sortie, aux = traverser(a,i,m.entree_etage(i,h,ctx,relier=True),False)
        if suite is not None:
            restaurer(a, suite)
        poids = c.get("auxiliaire", 0.)
        objectif = aux * (0.01 / c["etages"])
        mesure = None
        if dernier or poids:
            perte = entropie_supervisee(sortie, supervision(y, dev), m.normes_sortie[i], m.token.weight)
            mesure = float(perte.detach())
            objectif = objectif + perte * ((1 if dernier else poids) / (1 + poids * (c["etages"] - 1)))
        if dernier and a.strategie:
            correction=a.strategie.corriger(perte,m,sortie,a.entree_distillation,y,a.pas+a.lot_global+1)
            objectif=objectif+(correction-perte)/(1+poids*(c["etages"]-1))
        if not torch.isfinite(objectif):
            raise ValueError(f"Perte non finie à E{i}, paquet abandonné.")
        if dernier and a.jury:
            a.jury.prendre(m, 0, i, sortie, y)
        with torch.autocast(dev.type, enabled=False):
            if dernier:
                objectif.backward()
            else:
                torch.autograd.backward((sortie, objectif), (dh, None))
        if ctx.grad is not None:
            dc = ctx.grad if dc is None else dc.add_(ctx.grad)
        if a.strategie:
            a.strategie.synchroniser(modules)
        opt.step()
        image = dict(commun=cpu(modules.state_dict()), opt=cpu(taux_pages.etat(opt)),
                     banques=[r.banque.etat for r in routeurs])
        return h.grad, dc, image, mesure


@torch.no_grad()
def valider(a, pool):
    x, y = a.temoin
    m, dev = a.model, a.device
    ctx = h = m.entree(x.to(dev))
    pertes = []
    for i, etat in etats(a, range(a.c["etages"]), pool, True):
        with monter(a, i, etat, None, True):
            h = a.etage_temoin(i, h, ctx, y)
            pertes.append(float(entropie_supervisee(h, supervision(y, dev), m.normes_sortie[i], m.token.weight)))
    a.stats["perte_temoin"] = pertes


def executer(a, lots, pool):
    c, m, dev = a.c, a.model, a.device
    n = c["etages"]
    grad = a.stats["gradient"]
    grad.update(recalculs=0, relais_octets=0, aller_s=0., retour_s=0., ecritures_etages=0)
    pertes = [[] for _ in range(n)]
    gel=a.strategie.gel if a.strategie else 0
    m.token.requires_grad_(not gel)
    flux = None
    for k, (x, y, *_) in enumerate(lots):
        def signal(action, i):
            if a.suivi:
                a.suivi.actualiser(action, etage=i, lot=k+1, taille_paquet=len(lots), gradient=grad.copy())
        if a.pilote:
            a.pilote.nouveau_paquet()
        debut = time.perf_counter()
        a.taux_global=a.calendrier.taux(a.pas+k+1)
        a.opt_token.param_groups[0]["lr"]=a.taux_global
        a.opt_token.zero_grad(set_to_none=True)
        y = y.to(dev)
        # Ce petit graphe ne conserve que l'embedding, commun à tous les étages.
        if a.strategie:
            a.entree_distillation=x
            a.lot_global=k
        source = m.entree(x.to(dev))
        h = source.detach()
        entrees, graines = [h.cpu()], []
        with torch.no_grad():
            for i, etat in etats(a, range(n-1), pool, k > 0):
                signal("Aller · "+a.cache.precision.upper(), i)
                with monter(a, i, etat, y, True):
                    if flux is not None:
                        restaurer(a, flux)
                    graines.append(etat_rng(a))
                    h, _ = traverser(a,i,m.entree_etage(i,h,source,relier=True),i>=gel)
                    if flux is not None:
                        flux = etat_rng(a)
                    if a.jury:
                        a.jury.prendre(m, 0, i, h, y)
                    entrees.append(h.cpu())
        del h, etat
        grad["relais_octets"] = sum(t.nbytes for t in entrees)
        grad["aller_s"] += time.perf_counter() - debut
        debut = time.perf_counter()
        dh = dc = None
        # Le dernier étage s'exécute directement avec son graphe.
        for i, etat in etats(a, reversed(range(n)), pool, k > 0):
            signal("Perte finale" if i == n-1 else "Retour · recalcul", i)
            rng = graines[i] if i < n-1 else flux
            if i<gel:
                if etat is not None:
                    image=etat
                else:
                    from hierarchie import cpu
                    with monter(a,i,None,y,False) as (modules,routeurs,opt):
                        image=dict(commun=cpu(modules.state_dict()),opt=cpu(taux_pages.etat(opt)),
                                   banques=[r.banque.etat for r in routeurs])
                    del opt,modules,routeurs
                mesure=None
            else:
                with torch.autograd.graph.save_on_cpu() if c.get("deport") and a.gpu else nullcontext():
                    dh, dc, image, mesure = retour(a, i, etat, entrees[i], entrees[0], y, dh, dc,
                                               rng, etat_rng(a) if i < n-1 else None)
            if mesure is not None:
                pertes[i].append(mesure)
            if gel <= i < n-1:
                grad["recalculs"] += 1
            if c["stockage"] == "ram":
                a.ram[i] = image
            else:
                # La génération courante reste intacte jusqu'au manifeste final.
                ecrire_atomique(a.chemin(i, True), image)
                grad["ecritures_etages"] += 1
            del image, etat
        if not gel:
            source.backward(dh if dc is None else dh + dc)
            if a.strategie:
                a.strategie.synchroniser(m.token)
            a.opt_token.step()
        if a.jury:
            a.jury.apprendre(m, 0)
        flux = etat_rng(a)
        grad["retour_s"] += time.perf_counter() - debut
        del entrees, source, dh, dc
        if a.suivi:
            a.suivi.etat["gradient"] = grad.copy()
    if getattr(a, "temoin", None) is not None:
        if a.suivi:
            a.suivi.actualiser("Validation paginée")
        valider(a, pool)
    return [sum(v)/len(v) if v else None for v in pertes]
