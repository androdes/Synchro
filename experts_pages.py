"""Experts Syncro INT4. Une tranche dépliée à la fois, sans copie maîtresse FP32."""

from collections import OrderedDict

import torch
from torch.nn import functional as F

from contexte_long import compacter, deplier


def emballer(x, aleatoire=False):
    x = x.reshape(-1, 128)
    if not aleatoire:
        return compacter(x, 4)
    s = (x.abs().amax(-1, keepdim=True) / 7).clamp_min(1e-12)
    z = (x / s + torch.rand_like(x)).floor_().clamp_(-7, 7).add_(7).byte()
    return z[:, ::2] | (z[:, 1::2] << 4), s


class Cache:
    """Tranches compactes en VRAM, éviction LRU et prélecture sur un second flux."""

    def __init__(self, device, mio, anticiper):
        self.device = torch.device(device)
        self.max = mio * 2**20
        self.taille = self.succes = self.transferts = 0
        self.valeurs = OrderedDict()
        self.precision = "int4"
        self.prediction = self.predictif = self.fusion = False
        self.frequences = {}
        self.manques = self.ouvertures = self.utiles = self.inutiles = 0
        self.attente = None
        self.repli = False
        self.mesures = {}
        self.copies = []
        self.calibrer = False
        self.mode_experts = "standard"
        self.retour_direct = False
        self.chaud = {}
        self.budget_chaud = self.octets_chauds = self.hits_chauds = 0
        self.groupes = self.retours = 0
        self.choix = {}
        self.echec_groupe = False
        self._tampons(device, anticiper)

    def reserver(self, disponible):
        self.budget_chaud = max(0,disponible)
        if self.octets_chauds > self.budget_chaud:
            self.chaud.clear()
            self.octets_chauds = 0

    def poids_prets(self, banque, i, data):
        if self.precision=="bf16":
            return data[0]
        if not self.budget_chaud or not getattr(banque,"gele",False):
            return None
        cle = (banque.identifiant,i)
        if cle in self.chaud:
            self.hits_chauds += 1
            return self.chaud[cle]
        taille = data[0].numel()*4
        if self.octets_chauds+taille>self.budget_chaud:
            if not self.predictif or not self.chaud or taille>self.budget_chaud:
                return None
            victime = min(self.chaud,key=lambda k:self.frequences.get(k,0))
            if (self.frequences.get(cle,0)<=self.frequences.get(victime,0)+1 or
                    self.octets_chauds+taille-self.chaud[victime].nbytes>self.budget_chaud):
                return None
            self.octets_chauds -= self.chaud.pop(victime).nbytes
        if self.device.type=="cuda" and torch.cuda.mem_get_info(self.device)[0]<taille+512*2**20:
            return None
        try:
            w = deplier(data[:2],self.device,torch.bfloat16)
        except torch.cuda.OutOfMemoryError:
            self.reserver(0)
            return None
        self.chaud[cle] = w
        self.octets_chauds += w.nbytes
        return w

    def ouvrir(self, data, device):
        if self.precision=="bf16":
            return data[0].to(device=device,dtype=torch.float32)
        if self.fusion and self.device.type=="cuda" and not self.repli:
            try:
                from projection_int4 import ouvrir
                cle = str(data[0].numel())
                if self.calibrer and cle not in self.mesures:
                    import time
                    def essai(fn):
                        y = fn()
                        torch.cuda.synchronize(self.device)
                        debut = time.perf_counter()
                        for _ in range(3):
                            fn()
                        torch.cuda.synchronize(self.device)
                        return y, (time.perf_counter()-debut)*1000/3
                    a,ms = essai(lambda: deplier(data[:2],device,torch.float32))
                    b,ms2 = essai(lambda: ouvrir(*data[:2]))
                    self.mesures[cle] = dict(reference_ms=ms,fusion_ms=ms2,
                                              actif=torch.equal(a,b) and ms2<.95*ms)
                    del a,b
                if not self.mesures.get(cle,{}).get("actif",True):
                    return deplier(data[:2],device,torch.float32)
                w = ouvrir(*data[:2])
                self.ouvertures += 1
                return w
            except (ImportError,RuntimeError,AssertionError, OSError):
                self.repli = True
        return deplier(data[:2],device,torch.float32)

    def bilan(self):
        terminees = [a.elapsed_time(b) for a,b in self.copies if b.query()]
        self.copies.clear()
        return dict(copies_ms=sum(terminees),echantillon=len(terminees),cache_mio=self.max//2**20, manques=self.manques, fusion=self.ouvertures,
                    repli=self.repli, utiles=self.utiles, inutiles=self.inutiles+int(self.attente is not None),
                    calibration=self.mesures, bf16_octets=self.octets_chauds, bf16_hits=self.hits_chauds,
                    groupes=self.groupes, retours=self.retours, repli_groupe=self.echec_groupe,
                    essais_groupes=list(self.choix.values())[-6:])

    def anticiper_route(self, banque, actifs):
        # Une seule lecture en vol, uniquement pour les poids immuables.
        if self.attente is not None:
            cle, data, event = self.attente
            self.attente = None
            if cle[0] is banque and any(i==cle[1] for i,_ in actifs):
                courant = torch.cuda.current_stream(self.device)
                courant.wait_event(event)
                for t in data:
                    t.record_stream(courant)
                self.memoriser(cle,data)
                self.utiles += 1
            else:
                self.inutiles += 1
        banque.derniers = [i for i,_ in actifs]
        suivant = getattr(banque,"suivant",None)
        for i in getattr(suivant,"derniers",[]):
            cle = (suivant,i)
            data = suivant.etat[i]
            if cle in self.valeurs or sum(t.nbytes for t in data)>self.max:
                continue
            with torch.cuda.stream(self.flux):
                self.attente = (cle,self.lire(cle,data),self.flux.record_event())
            break

    def _tampons(self, device, anticiper):
        self.slots = [None, None]
        self.slot = 0
        self.flux = torch.cuda.Stream(device=device) if anticiper and self.device.type == "cuda" else None

    @staticmethod
    def identite(cle):
        if isinstance(cle,tuple) and len(cle)==2 and hasattr(cle[0],"identifiant"):
            return (cle[0].identifiant,cle[1])
        return cle

    def memoriser(self, cle, valeurs):
        if getattr(self,"suspendu",False):return
        cle=self.identite(cle)
        taille = sum(t.nbytes for t in valeurs)
        if taille > self.max:
            return
        if cle in self.valeurs:
            self.valeurs.pop(cle)
            self.taille -= taille
        while self.taille + taille > self.max:
            victime = next(iter(self.valeurs))
            if self.predictif:
                from itertools import islice
                victime = min(islice(self.valeurs,8),key=lambda k:self.frequences.get(k,0))
            self.taille -= sum(t.nbytes for t in self.valeurs.pop(victime))
        self.valeurs[cle] = valeurs
        self.taille += taille

    def lire(self, cle, valeurs):
        cle=self.identite(cle)
        if self.predictif and self.max and not getattr(self,"suspendu",False):
            self.frequences[cle] = min(255,self.frequences.get(cle,0)+1)
            if (self.manques+self.succes)%2048==2047:
                self.frequences = {k:v//2 for k,v in self.frequences.items() if v>1}
        if cle in self.valeurs:
            self.succes += 1
            self.valeurs.move_to_end(cle)
            return self.valeurs[cle]
        self.manques += 1
        self.transferts += sum(t.nbytes for t in valeurs)
        if self.flux and torch.cuda.current_stream(self.device) == self.flux:
            # Deux tampons épinglés réutilisables. Ne jamais écraser une copie en vol.
            self.slot ^= 1
            entree = self.slots[self.slot]
            if entree is not None:
                entree[1].synchronize()
            if entree is None or entree[0][0].shape != valeurs[0].shape:
                tampons = [torch.empty_like(t, pin_memory=True) for t in valeurs]
            else:
                tampons = entree[0]
            for t, v in zip(tampons, valeurs, strict=True):
                t.copy_(v)
            mesurer = (self.predictif or self.prediction or self.fusion) and len(self.copies)<32
            if mesurer:
                debut = torch.cuda.Event(enable_timing=True)
                debut.record(self.flux)
            resultat = tuple(t.to(self.device, non_blocking=True) for t in tampons)
            if mesurer:
                fin = torch.cuda.Event(enable_timing=True)
                fin.record(self.flux)
                self.copies.append((debut,fin))
            self.slots[self.slot] = (tampons, self.flux.record_event())
            return resultat
        return tuple(t.to(self.device, non_blocking=True) for t in valeurs)

    def parcourir(self, banque, morceaux):
        def charger(i):
            return self.lire((banque, i), banque.etat[i])

        if not self.flux:
            for i, infos in morceaux:
                yield i, infos, charger(i)
            return
        courant = torch.cuda.current_stream(self.device)
        futur = None
        for j, (i, infos) in enumerate(morceaux):
            if futur is None:
                courant_data = charger(i)
            else:
                courant.wait_stream(self.flux)
                courant_data = futur
                for t in courant_data:
                    t.record_stream(courant)
            if j + 1 < len(morceaux):
                self.flux.wait_stream(courant)
                with torch.cuda.stream(self.flux):
                    futur = charger(morceaux[j + 1][0])
            yield i, infos, courant_data


def verifier_bloc(bloc,precision,lignes):
    bf = precision=="bf16"
    if len(bloc)!=4:
        raise ValueError("État Lion manquant.")
    for z,s in (bloc[:2],bloc[2:]):
        if (z.dtype!=(torch.bfloat16 if bf else torch.uint8) or z.shape!=(lignes,128 if bf else 64)
                or s.shape!=(lignes,0 if bf else 1) or not s.is_floating_point()):
            raise ValueError("Bloc incompatible avec la précision du checkpoint.")


def arrondir_bf16(x):
    # Arrondi stochastique des 16 bits bas pour préserver les petites mises à jour.
    bits = x.contiguous().view(torch.int32)
    bruit = torch.randint(65536,bits.shape,device=x.device,dtype=torch.int32)
    return ((bits+bruit)>>16).to(torch.int16).view(torch.bfloat16)


class Banque:
    def __init__(self, d, n, tranche, cache, lr, etat=None, largeur=None):
        self.d, self.n, self.tranche, self.cache, self.lr = d, n, tranche, cache, lr
        self.h = largeur or 3*d
        self.largeur = 2*d*self.h + self.h + d
        self.pas = (self.largeur + 127) // 128 * 128
        self.etat = [] if etat is None else etat
        if etat is not None:
            for i,bloc in enumerate(etat):
                verifier_bloc(bloc,cache.precision,min(tranche,n-i*tranche)*self.pas//128)
            if len(etat)!=(n+tranche-1)//tranche:
                raise ValueError("Nombre de tranches incohérent.")
        if etat is None:
            for i in range(0, n, tranche):
                x = torch.randn(min(tranche, n - i), self.pas, device=cache.device) * 0.02
                x[:, 2*d*self.h :] = 0
                if cache.precision=="bf16":
                    w = x.reshape(-1,128).to(device="cpu",dtype=torch.bfloat16)
                    vide = w.new_empty((len(w),0))
                    self.etat.append((w,vide,torch.zeros_like(w),vide))
                    continue
                w, s = emballer(x)
                self.etat.append(
                    (
                        w.cpu(),
                        s.cpu(),
                        torch.full_like(w, 119, device="cpu"),
                        torch.zeros_like(s, device="cpu"),
                    )
                )

    def __call__(self, x, indices, poids, pilote):
        ordre = indices.flatten().argsort()
        tailles = torch.bincount(indices.flatten(), minlength=self.n).tolist()
        morceaux = []
        debut = 0
        for i in range(0, self.n, self.tranche):
            tailles_i = tailles[i : i + self.tranche]
            fin = debut + sum(tailles_i)
            if fin > debut:
                morceaux.append((i // self.tranche, (ordre[debut:fin], tailles_i)))
            debut = fin
        return RoutagePage.apply(x, poids, self, morceaux, pilote)

    def decouper(self, tailles):
        # 8 Mio par matrice BF16, padding compris.
        limite = max(1, 2**22 // max(self.d, self.h))
        if max(tailles) * len(tailles) <= limite:
            yield slice(None), slice(None), tailles
            return
        debut = 0
        for j, n in enumerate(tailles):
            for k in range(0, n, limite):
                nb = min(limite, n-k)
                yield slice(j,j+1), slice(debut+k,debut+k+nb), [nb]
            debut += n

    def calcul(self, x, w, tailles, *, dtype=None):
        d = self.d
        a, b, c, e, _ = w.split([self.h*d, self.h*d, self.h, d, self.pas - self.largeur], 1)
        dtype = dtype or (torch.bfloat16 if x.is_cuda else torch.float32)
        a, b, c, e = [v.to(dtype) for v in (a, b, c, e)]
        # Les groupes sont triés par expert. Le padding reste borné par la tranche.
        lot = torch.nn.utils.rnn.pad_sequence(x.to(dtype).split(tailles), batch_first=True)
        h = F.gelu(torch.bmm(lot, a.view(-1, self.h, d).transpose(1, 2)) + c[:, None])
        y = torch.bmm(h, b.view(-1, d, self.h).transpose(1, 2)) + e[:, None]
        return torch.cat([ligne[:n] for ligne, n in zip(y, tailles)]).to(x.dtype)

    @torch.no_grad()
    def groupe(self,x,lignes,data,pret,tailles,standard):
        c = self.cache
        cle = (self.d,self.h,len(tailles),len(lignes).bit_length(),max(tailles).bit_length(),pret is not None,x.dtype)
        if cle in c.choix and not c.choix[cle]["retenu"]:
            return None
        try:
            from experts_groupes import projeter
            def variante():
                return projeter(x[lignes],data if pret is None else (pret,pret),tailles,self.h,self.pas)
            if cle not in c.choix:
                from statistics import median
                def mesurer(f):
                    y = f()
                    temps = []
                    for _ in range(3):
                        a,b = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                        a.record()
                        y = f()
                        b.record()
                        b.synchronize()
                        temps.append(a.elapsed_time(b))
                    return y,median(temps)
                with torch.cuda.device(x.device):
                    a,t = mesurer(standard)
                    b,u = mesurer(variante)
                    erreur = ((a-b).float().norm()/a.float().norm().clamp_min(1e-8)).item()
                    ok = erreur<.01 and (c.mode_experts=="groupe" or u<t*.97)
                    c.choix[cle] = dict(erreur_relative=erreur if erreur<1e6 else None,reference_ms=t,groupe_ms=u,retenu=ok,bf16=pret is not None)
                    if not ok:
                        return a
                    del a
            else:
                b = variante()
            c.groupes += 1
            return b
        except (RuntimeError,ImportError,AssertionError,OSError):
            c.echec_groupe = True
            return None

    @torch.no_grad()
    def maj(self, i, w, g, data, pilote, tailles):
        m, s = data[2].clone(), data[3].clone()
        if self.cache.precision=="bf16":
            ancien = m.float().view_as(w)
            w.mul_(1-0.01*self.lr).add_(torch.lerp(ancien,g,0.1).sign_(),alpha=-self.lr)
            nouveau = (arrondir_bf16(w.view(-1,128)),s,ancien.lerp_(g,.01).view(-1,128).bfloat16(),s)
        elif pilote and pilote.actif("lion4", w):
            pilote.lion(w, g.contiguous(), m, s, self.lr)
        else:
            ancien = deplier((m, s), w.device, torch.float32).view_as(w)
            w.mul_(1 - 0.01 * self.lr).add_(torch.lerp(ancien, g, 0.1).sign_(), alpha=-self.lr)
            m, s = emballer(ancien.lerp_(g, 0.01))
        if self.cache.precision!="bf16":
            nouveau = (*emballer(w, True), m, s)
        if 0 in tailles:
            masque = torch.tensor(tailles, device=w.device).bool().repeat_interleave(self.pas // 128)[:, None]
            nouveau = tuple(torch.where(masque, v, ref) for v, ref in zip(nouveau, data))
        if getattr(self,"reseau",None):
            self.reseau.diffuser(nouveau)
        self.cache.memoriser((self, i), nouveau)
        self.etat[i] = tuple(v.cpu() for v in nouveau)


class RoutagePage(torch.autograd.Function):
    """Sauvegarde les tokens une seule fois pour tous les experts."""

    @staticmethod
    def forward(ctx, x, poids, banque, morceaux, pilote):
        ctx.save_for_backward(x, poids)
        ctx.infos = banque, morceaux, pilote
        y = torch.zeros_like(x)
        with torch.autocast(x.device.type, enabled=False):
            for i, (positions, tailles), data in banque.cache.parcourir(banque, morceaux):
                banque.cache.memoriser((banque, i), data)
                cache = banque.cache
                lignes = positions // poids.shape[-1]
                pret = cache.poids_prets(banque,i,data) if cache.mode_experts!="standard" else None
                def standard():
                    w = (pret if pret is not None else cache.ouvrir(data,x.device)).view(len(tailles),-1)
                    return torch.cat([banque.calcul(x[lignes[r]],w[j],ns)
                                      for j,r,ns in banque.decouper(tailles)])
                if (cache.mode_experts in ("auto","groupe") and not cache.echec_groupe and x.is_cuda
                        and banque.d%64==banque.h%64==0 and torch.cuda.get_device_capability(x.device)[0]>=8
                        and len(lignes)*max(banque.d,banque.h)<=2**24):
                    z = banque.groupe(x,lignes,data,pret,tailles,standard)
                else:
                    z = None
                if z is None:
                    # Borner les temporaires même sur de longues séquences.
                    w = (pret if pret is not None else cache.ouvrir(data,x.device)).view(len(tailles),-1)
                    for j,r,ns in banque.decouper(tailles):
                        z = banque.calcul(x[lignes[r]],w[j],ns)
                        y.index_add_(0,lignes[r],(z*poids.flatten()[positions[r],None]).to(y.dtype))
                    del w
                else:
                    y.index_add_(0,lignes,(z*poids.flatten()[positions,None]).to(y.dtype))
                del z,pret
        return y

    @staticmethod
    def backward(ctx, dy):
        x, poids = ctx.saved_tensors
        banque, morceaux, pilote = ctx.infos
        dx = torch.zeros_like(x)
        dp = torch.empty_like(poids, memory_format=torch.contiguous_format)
        with torch.autocast(x.device.type, enabled=False):
            reseau = getattr(banque, "reseau", None)
            # Tous les rangs parcourent la même union dans le même ordre.
            # Une tranche absente localement apporte un gradient nul.
            if reseau:
                actifs = torch.zeros(banque.n, dtype=torch.int32)
                for i, (_, tailles) in morceaux:
                    debut = i * banque.tranche
                    actifs[debut:debut+len(tailles)] = torch.tensor(tailles)
                reseau.moyenner(actifs, False)
                locaux = dict(morceaux)
                morceaux = [(i, locaux.get(i, (None, [0]*len(ns))))
                            for i, ns in enumerate(actifs.split(banque.tranche)) if ns.any()]
            for i, (positions, tailles) in reversed(morceaux):
                data = banque.cache.lire((banque, i), banque.etat[i])
                w = banque.cache.ouvrir(data,x.device).view(len(tailles), -1)
                g = torch.zeros_like(w)
                for experts, plage, ns in (banque.decouper(tailles) if positions is not None else ()):
                    pos = positions[plage]
                    lignes = pos // poids.shape[-1]
                    entree = x[lignes].detach()
                    part = w[experts].detach()
                    direct = banque.cache.retour_direct and x.is_cuda and len(ns)==1
                    if direct:
                        d,h = banque.d,banque.h
                        a,b,c,e,_ = part[0].bfloat16().split([h*d,h*d,h,d,banque.pas-banque.largeur])
                        a,b,t = a.view(h,d),b.view(d,h),entree.bfloat16()
                        pre = t@a.T+c
                        milieu = F.gelu(pre)
                        z = (milieu@b.T+e).to(x.dtype)
                    else:
                        part.requires_grad_()
                        entree.requires_grad_()
                        with torch.enable_grad():
                            z = banque.calcul(entree, part, ns)
                    grad = dy[lignes].to(torch.promote_types(z.dtype, poids.dtype))
                    dp.view(-1)[pos] = (grad * z.detach()).sum(-1).to(dp.dtype)
                    dz = (grad * poids.flatten()[pos, None]).to(z.dtype)
                    if direct:
                        dz = dz.bfloat16()
                        da = torch.ops.aten.gelu_backward(dz@b,pre)
                        gx = (da@a).to(x.dtype)
                        gw = torch.zeros_like(part)
                        gw[0,:banque.largeur] = torch.cat(((da.T@t).flatten(),(dz.T@milieu).flatten(),
                                                           da.sum(0),dz.sum(0)))
                        banque.cache.retours += 1
                        del a,b,c,e,_,t,pre,milieu,da
                    else:
                        gx, gw = torch.autograd.grad(z, (entree, part), dz)
                    dx.index_add_(0, lignes, gx)
                    g[experts].add_(gw)
                    del gx, gw, z, part, entree, grad, dz
                # Une seule mise à jour Lion par tranche après accumulation.
                if reseau:
                    reseau.moyenner(g)
                    debut = i * banque.tranche
                    tailles = actifs[debut:debut+len(tailles)].tolist()
                banque.maj(i, w, g, data, pilote, tailles)
                del w, g
        return dx, dp, None, None, None
