"""Comparaison hors apprentissage. Aucune écriture de texte ni mise à jour des poids."""
from collections import Counter
import json
import time
from uuid import uuid4

from moteurs_fabrique import Moteurs, domaine, express


def comparer(c,base,sources,signal,publier):
    from atelier_corpus import empreinte
    from donnees import flux_huggingface
    from fabrique import noter,NoteInvalide
    moteurs=Moteurs(c,base)
    metriques={"professeur":Counter(),"court":Counter()}
    def configuration(court):
        q=c.model_copy(update={"court":court})
        q._mesures=metriques["court" if court else "professeur"]
        return q
    long,court=configuration(False),configuration(True)
    total=Counter()
    debut=time.monotonic()
    def informer(phase):
        publier(dict(progression=phase,objectif=c.taille_banc,total=total["faits"],
                     appels=total["appels"],secondes=round(time.monotonic()-debut),
                     moteurs=dict(metriques["professeur"]+metriques["court"])))
    def lire(src):
        for i,row in enumerate(flux_huggingface(src[0],src[1],"train",src[2])):
            if signal() or i>=2000:return
            t=row["texte"]
            if not t or not t.strip():continue
            cle=empreinte(t)
            if cle in vus or moteurs.eleve.connu(cle):continue
            # Réserver durablement un sous-ensemble ignoré par l’apprentissage en ligne.
            if int(cle[-4:],16)%10:continue
            vus.add(cle)
            yield t[:c.segment],cle
    def bilan():
        return {k:dict(v) for k,v in lignes.items()}
    def ajouter(k,d,ref,selection,temps,volume,delegue=False):
        for ensemble in (lignes,detail.setdefault(d,{})):
            r=ensemble.setdefault(k,Counter())
            r["n"]+=1
            r["accord"]+=int(ref==selection)
            if not delegue:r["accord_local"]+=int(ref==selection)
            r["positifs"]+=int(ref)
            r["faux_rejets"]+=int(ref and not selection)
            r["faux_accords"]+=int(not ref and selection)
            r["delegues"]+=int(delegue)
            r["secondes"]+=temps
            r["caracteres"]+=volume
    def garde(note):
        return note["decision"]=="ACCEPTER" and note["score"]>=c.seuil and not note["sensible"]
    def appel(conf,t):
        total["appels"]+=1
        start=time.monotonic()
        rep=noter(conf,t)
        return garde(rep),time.monotonic()-start
    lignes,detail,vus={},{},set()
    try:
        # Un premier tour par source, avant de prendre un deuxième extrait.
        if c.archive:
            from moteurs_fabrique import archives,amorcer
            amorcer(base,c,moteurs)
        if c.hors_ligne:
            for doc,src,groupe,t,note in archives(base,c):
                if signal():return
                if int(doc[-4:],16)%10 or moteurs.eleve.connu(doc):continue
                d=domaine(src)
                ref=garde(note)
                for k in ("express","intelligent","auto"):
                    start=time.monotonic()
                    pred=moteurs.predire(t,src,k,doc)
                    # Le coût de l’expertise archivée est inconnu.
                    ajouter(k,d,ref,ref if pred is None else garde(pred),time.monotonic()-start,len(t),pred is None)
                total["faits"]+=1
                informer("Relecture des annotations · "+d)
                if total["faits"]>=c.taille_banc:break
            actifs=[]
        else:
            actifs=[(s,lire(s)) for s in sources]
        while actifs and total["faits"]<c.taille_banc:
            prochain=[]
            for src,it in actifs:
                if signal():return
                d=domaine(src)
                informer("Échantillon réservé · "+d)
                exemple=next(it,None)
                if exemple is None:continue
                prochain.append((src,it))
                t,doc=exemple
                if express(t,src)["sensible"]:continue
                informer("Référence détaillée · "+d)
                try:
                    ref,duree=appel(long,t)
                    if signal():return
                    if c.comparer_court or c.court:
                        informer("Réponse courte · "+d)
                        rapide,dt=appel(court,t)
                except NoteInvalide:
                    total["invalides"]+=1
                    if total["invalides"]>=3:raise ValueError("Banc interrompu · trois réponses invalides. Vérifie le format et le contexte.")
                    continue
                ajouter("professeur",d,ref,ref,duree,len(t))
                if c.comparer_court or c.court:ajouter("court",d,ref,rapide,dt,len(t))
                for k in ("express","intelligent","auto"):
                    start=time.monotonic()
                    note=moteurs.predire(t,src,k,doc)
                    secondes=time.monotonic()-start
                    if note is None:
                        valeur,frais=(rapide,dt) if c.court else (ref,duree)
                        secondes+=frais
                    else:valeur=garde(note)
                    ajouter(k,d,ref,valeur,secondes,len(t),note is None)
                total["faits"]+=1
                informer("Comparaison · "+d)
                if total["faits"]>=c.taille_banc:break
            actifs=prochain
        if not total["faits"]:raise ValueError("Banc vide · aucun extrait inédit et encodable sur ces sources.")
        resultat=dict(modes=bilan(),domaines=detail,mesures=metriques,compteurs=dict(total),
                      modele=c.modele,seuil=c.seuil,configuration=c.model_dump(exclude={"cle"}))
        fichier=base/"annotations"/(c.nom+"-banc-"+uuid4().hex[:10]+".json")
        fichier.write_text(json.dumps(resultat,ensure_ascii=False,indent=2))
        return dict(banc=resultat,fichier=str(fichier))
    finally:
        moteurs.fermer()
