"""Attention par pages causales. Les résumés servent uniquement au choix des pages."""
import math
import torch
import torch.nn.functional as F


def verifier(c, width):
    heads = width // 64 if width >= 256 and width % 64 == 0 else 4
    if not isinstance(c, dict) or set(c) - {"kv_heads","bases","facteur","fenetres","distantes","page","bits","cpu","groupe"}:
        raise ValueError("Configuration d’attention inconnue.")
    for cle, minimum in (("bases", 2), ("fenetres", 0), ("distantes", 0)):
        valeurs = c.get(cle, [])
        if not isinstance(valeurs, list) or any(type(n) != int or n < minimum for n in valeurs):
            raise ValueError(f"{cle} attend des entiers ≥ {minimum}.")
    kv = c.get("kv_heads", 0)
    if type(kv) != int or kv < 0 or kv and heads % kv:
        raise ValueError(f"Les têtes KV doivent diviser les {heads} têtes de requête.")
    f = c.get("facteur", 1)
    if type(f) not in (int, float) or not 1 <= f < math.inf:
        raise ValueError("Interpolation RoPE ≥ 1 requise.")
    if type(c.get("page",256)) != int or not 1 <= c.get("page",256) <= 8192 or c.get("bits",0) not in (0,4,8):
        raise ValueError("Taille de page ou précision du cache incorrecte.")
    if any(type(c.get(k,False)) != bool for k in ("cpu","groupe")) or type(c.get("bits",0)) != int:
        raise ValueError("Format des options du cache incorrect.")
    for i in range(max(len(c.get("distantes", [])),len(c.get("fenetres", [])))):
        if valeur(c,"distantes",i,0) and not valeur(c,"fenetres",i,0):
            raise ValueError("Les pages distantes nécessitent une fenêtre locale.")


def valeur(c, cle, i, defaut):
    v = c.get(cle) or [defaut]
    return v[min(i, len(v)-1)]


def compacter(x, bits):
    if not bits:
        return x, None
    limite = (1 << (bits-1))-1
    echelle = (x.abs().amax(-1, keepdim=True).float()/limite).clamp_min(1e-12)
    z = (x.float()/echelle).round().clamp(-limite, limite).to(torch.int8)
    if bits == 4:
        z = ((z[..., ::2]+7) | ((z[..., 1::2]+7) << 4)).byte()
    return z, echelle


def deplier(paire, device, dtype):
    z, s = paire
    z = z.to(device, non_blocking=True)
    if s is None:
        return z.to(dtype)
    if z.dtype == torch.uint8:
        z = torch.stack((z & 15, z >> 4), -1).flatten(-2).float()-7
    return (z * s.to(device, non_blocking=True)).to(dtype)


class Pages:
    def __init__(self):
        self.position = 0
        self.local = []
        self.anciennes = []
        self.resumes = None
        self.choix = None

    def avancer(self, q, k, v, bloc, inference):
        taille, fen, nb = bloc.page, bloc.fenetre, bloc.distantes
        sorties = []
        debut = 0
        while debut < q.size(2):
            pos = self.position
            n = min(taille-pos%taille, q.size(2)-debut)
            tranche = slice(debut, debut+n)
            requete = q[:,:,tranche]
            a, b = k[:,:,tranche], v[:,:,tranche]
            if pos % taille:
                u, w = self.local.pop()
                a, b = torch.cat((u,a),2), torch.cat((w,b),2)
            else:
                self.choix = None
                while fen and len(self.local)*taille >= fen+taille:
                    ancien = self.local.pop(0)
                    if nb:
                        r = F.normalize(ancien[0].detach().float().mean((1,2)), dim=-1)
                        if self.resumes is None:
                            self.resumes = r.new_empty((r.size(0),16,r.size(1)))
                        if len(self.anciennes)==self.resumes.size(1):
                            self.resumes = torch.cat((self.resumes,torch.empty_like(self.resumes)),1)
                        self.resumes[:,len(self.anciennes)] = r
                        def stocker(x):
                            z, s = compacter(x.detach() if inference else x, bloc.bits if inference else 0)
                            if s is not None:
                                z,s=z.contiguous(),s.contiguous()
                            if inference and bloc.cpu:
                                return z.cpu(), s.cpu() if s is not None else None
                            return z, s
                        self.anciennes.append(tuple(map(stocker, ancien)))
            self.local.append((a,b))
            cles, valeurs = map(lambda t: torch.cat(t,2), zip(*self.local))
            longueur = cles.size(2)
            i = torch.arange(n,device=q.device)[:,None]+longueur-n
            delta = i-torch.arange(longueur,device=q.device)
            masque = delta >= 0
            if fen:
                masque &= delta < fen
            if self.anciennes:
                if self.choix is None:
                    # La première requête seule est disponible au début de la page.
                    r = F.normalize(requete[:,:,0].detach().float().mean(1),dim=-1)
                    scores = (self.resumes[:,:len(self.anciennes)]*r[:,None]).sum(-1)
                    self.choix = scores.topk(min(nb,len(self.anciennes)),1).indices.tolist()
                def classique(j):
                    return torch.stack([torch.cat([deplier(self.anciennes[p][j],q.device,q.dtype)[bi]
                                                   for p in ids],1) for bi,ids in enumerate(self.choix)])
                pilote=getattr(bloc,"pilote",None)
                if (inference and n==1 and bloc.bits and not bloc.cpu and q.size(0)==1
                        and pilote and pilote.actif("pages",q) and q.size(-1)<=128):
                    ancien=[self.anciennes[p] for p in self.choix[0]]
                    local_k,local_v=cles[:,:,-fen:],valeurs[:,:,-fen:]
                    def reference():
                        return F.scaled_dot_product_attention(requete,torch.cat((classique(0),local_k),2),
                            torch.cat((classique(1),local_v),2),enable_gqa=q.size(1)!=k.size(1))
                    sorties.append(pilote.executer("pages",(bloc.numero,"décodage",bloc.bits,len(ancien),
                        taille,fen,q.size(1),k.size(1),k.size(-1),str(q.dtype)),reference,
                        lambda: pilote.cuda.decoder(requete,local_k,local_v,ancien,bloc.bits)))
                    self.position+=n
                    debut+=n
                    continue
                def lire(j):
                    if inference and bloc.bits and not bloc.cpu and q.size(0)==1 and pilote and pilote.actif("pages",q):
                        paires=[self.anciennes[p][j] for p in self.choix[0]]
                        return pilote.executer("pages",(bloc.numero,bloc.bits,len(paires),taille,k.size(1),k.size(-1),str(q.dtype)),
                            lambda: classique(j),lambda: pilote.cuda.pages(paires,q.dtype,bloc.bits))
                    return classique(j)
                cles = torch.cat((lire(0),cles),2)
                valeurs = torch.cat((lire(1),valeurs),2)
                masque = F.pad(masque,(cles.size(2)-longueur,0),value=True)
            sorties.append(F.scaled_dot_product_attention(requete,cles,valeurs,attn_mask=masque,
                                                          enable_gqa=q.size(1)!=k.size(1)))
            self.position += n
            debut += n
        return torch.cat(sorties,2)


def poids_prefixe(bloc, bits, device, cache):
    """Double tampon CUDA. Les poids originaux restent disponibles pour la consolidation."""
    cuda = torch.device(device).type == "cuda"
    flux = torch.cuda.Stream(device=device) if cuda else None

    def charger(couche):
        if couche not in cache:
            paquet = {}
            for nom,x in couche.state_dict().items():
                z,s = compacter(x,bits if x.ndim==2 and x.size(-1)%2==0 else 0)
                if cuda:
                    z = z.pin_memory()
                    if s is not None:
                        s = s.pin_memory()
                paquet[nom] = (z,s)
            cache[couche] = paquet
        return {k:deplier(v,device,torch.bfloat16) for k,v in cache[couche].items()}

    suivant = charger(bloc[0])
    for i,couche in enumerate(bloc):
        courant = suivant
        if cuda:
            calcul = torch.cuda.current_stream(device)
            calcul.wait_stream(flux)
            for x in courant.values():
                x.record_stream(calcul)
            if i+1<len(bloc):
                with torch.cuda.stream(flux):
                    suivant = charger(bloc[i+1])
        elif i+1<len(bloc):
            suivant = charger(bloc[i+1])
        yield couche,courant
