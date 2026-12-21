"""Tri local et apprentissage en ligne, sans exécuter le contenu du corpus."""
from collections import Counter
import hashlib
import json
import re
import sqlite3

import numpy as np


def identifiant(t):
    return hashlib.sha256(t.encode()).hexdigest()


def domaine(src):
    from atelier_corpus import type_source
    genre=type_source(src)
    if genre=="code":
        return "Code · "+(src[1] or src[0])
    if genre=="texte":
        return src[1] if src[1] and src[1]!="default" else src[0]
    return genre


def local(score,moteur,raison):
    return dict(decision="ACCEPTER",score=max(0,min(100,round(score))),sensible=False,
                moteur=moteur,justification=raison)


def express(t,src):
    from atelier_corpus import score_adapte
    score=score_adapte(t,src)
    if re.search(r"-----BEGIN (?:\w+ )?PRIVATE KEY-----|\b(?:sk-strata-|hf_)[\w-]{20,}",t):
        return dict(decision="REJETER",score=0,sensible=True,moteur="express",justification="Secret potentiel")
    return local(score,"express","Structure et diversité adaptées au domaine")


def vecteur(t,score):
    # Caractéristiques normalisées et fréquences de mots hachées, sans texte persistant.
    import zlib
    x=t[:12000]
    mots=re.findall(r"\w+",x.lower())
    m=max(1,len(x))
    v=np.zeros(2056,dtype=np.float32)
    for mot in mots:
        v[zlib.crc32(mot.encode())%2048]+=1
    np.sqrt(v,out=v)
    v/=max(1.,float(np.linalg.norm(v)))
    v[-8:]=[1,score/100,len(set(mots))/max(1,len(mots)),min(1,m/2000),
            sum(c.isalpha() for c in x)/m,sum(c.isdigit() for c in x)/m,
            min(1,x.count("\n")*50/m),min(1,len(set(x))/128)]
    return v


class Eleve:
    """Régression en ligne des notes du professeur par domaine."""
    def __init__(self,base,c):
        cle=identifiant(str((c.apprentissage,c.modele,c.court,c.probabilites and c.court,"v1")))[:24]
        dossier=base/"annotations"
        dossier.mkdir(exist_ok=True,parents=True)
        # Le banc travaille sur une copie en mémoire, sans modifier les poids.
        fichier=dossier/("eleve-"+cle+".db")
        if c.banc:
            self.db=sqlite3.connect(":memory:")
            if fichier.exists():
                source=sqlite3.connect(fichier.resolve().as_uri()+"?mode=ro",uri=True)
                try:source.backup(self.db)
                finally:source.close()
        else:self.db=sqlite3.connect(fichier)
        self.db.executescript("""CREATE TABLE IF NOT EXISTS poids(d TEXT PRIMARY KEY,w BLOB,n INT,erreur REAL);
        CREATE TABLE IF NOT EXISTS appris(id TEXT PRIMARY KEY,doc TEXT);
        CREATE INDEX IF NOT EXISTS documents ON appris(doc);""")
        self.memo={}

    def lire(self,d):
        if d not in self.memo:
            r=self.db.execute("SELECT w,n,erreur FROM poids WHERE d=?",(d,)).fetchone()
            self.memo[d]=(np.frombuffer(r[0],dtype=np.float32),r[1],r[2]) if r else (np.zeros(2056,np.float32),0,100.)
        return self.memo[d]

    def connu(self,doc):
        return bool(self.db.execute("SELECT 1 FROM appris WHERE doc=?",(doc,)).fetchone())

    def estimer(self,t,d,score):
        w,n,erreur=self.lire(d)
        pred=score+float(w@vecteur(t,score))
        return local(pred,"eleve",f"Estimation CPU · {n} exemples dans ce domaine")

    def apprendre(self,t,d,score,note,doc):
        if note.get("invalide") or note["sensible"]:return
        cle=identifiant(d+"\n"+t)
        w,n,err=self.lire(d)
        v=vecteur(t,score)
        cible=note["score"] if note["decision"]=="ACCEPTER" else 0
        delta=cible-score-float(w@v)
        coef=max(.03,1/(n+1))
        erreur=err+coef*(abs(delta)-err)
        nouveau=w+(.35*delta/float(v@v))*v
        with self.db:
            if not self.db.execute("INSERT OR IGNORE INTO appris VALUES(?,?)",(cle,doc)).rowcount:return
            self.db.execute("INSERT OR REPLACE INTO poids VALUES(?,?,?,?)",(d,nouveau.tobytes(),n+1,erreur))
        self.memo[d]=(nouveau,n+1,erreur)
        if d!="commun":
            self.apprendre(t,"commun",score,note,doc)


def cibles_encodeur(torch,device,classification):
    if device=="cpu" or not torch.cuda.is_available():
        return []
    cartes=[f"cuda:{i}" for i in range(torch.cuda.device_count())]
    if device!="auto":
        return [device] if device in cartes else []
    cartes.sort(key=lambda d:torch.cuda.mem_get_info(d)[0],reverse=True)
    return cartes[:2 if classification else 1]


class Encodeur:
    def __init__(self,dossier,classification,device="cpu"):
        from transformers import AutoTokenizer,AutoModel,AutoModelForSequenceClassification
        import torch, threading
        if not dossier.is_dir():
            raise ValueError(f"Moteur introuvable · installe les fichiers locaux dans {dossier}.")
        self.tok=AutoTokenizer.from_pretrained(dossier,local_files_only=True,trust_remote_code=False)
        classe=AutoModelForSequenceClassification if classification else AutoModel
        self.classification=classification
        self.lock=threading.Lock()
        self.compteur=0
        self.workers=[]

        # Une cible explicite ne doit jamais déborder sur une autre carte.
        def charger(dtype):
            return classe.from_pretrained(
                dossier,local_files_only=True,trust_remote_code=False,
                use_safetensors=True,torch_dtype=dtype
            ).eval()

        for dev in cibles_encodeur(torch,device,classification):
            try:
                libre,_=torch.cuda.mem_get_info(dev)
                dtype=torch.float16 if torch.cuda.get_device_capability(dev)[0]>=8 else torch.float32
                m=charger(dtype)
                if m.get_memory_footprint()+512*2**20 < libre*.85:
                    m.to(dev)
                    self.workers.append((dev,m,threading.Lock()))
                del m
            except torch.cuda.OutOfMemoryError:
                m=None
                torch.cuda.empty_cache()
        if not self.workers:
            self.workers.append(("cpu",charger(torch.float32),threading.Lock()))

        self.device = "+".join(d for d,_,_ in self.workers)

    def __call__(self,t):
        import torch
        # Même partage 3:1 que les deux branches de lecture.
        if len(self.workers) == 2:
            with self.lock:
                idx = 0 if (self.compteur % 4) != 3 else 1
                self.compteur += 1
        else:
            idx = 0
        dev, modele, verrou = self.workers[idx]
        with verrou, torch.inference_mode():
            batch=self.tok(t,return_tensors="pt",truncation=True,max_length=512)
            try:
                sortie=modele(**{k:v.to(dev) for k,v in batch.items()})
            except torch.cuda.OutOfMemoryError:
                if dev=="cpu":raise
                modele.cpu()
                modele.float()
                self.workers[idx]=("cpu", modele, verrou)
                self.device = "+".join(d for d,_,_ in self.workers)
                sortie=modele(**batch)
            if self.classification:
                y=sortie.logits[0].float()
                if len(y)==1:return float(y[0].clamp(0,5))*20
                if len(y)!=2:raise ValueError("Moteur de qualité incompatible · régression 0–5 ou deux classes requises.")
                return float(y.softmax(0)[1])*100
            x=sortie.last_hidden_state[0].float().mean(0)
            return (x/x.norm().clamp_min(1e-8)).cpu().numpy()

    def noter_lot(self, textes, gpu_idx=0):
        import torch
        if not textes:
            return []
        if not self.classification:
            return [self(t) for t in textes]
        idx = gpu_idx if gpu_idx < len(self.workers) else 0
        dev, modele, verrou = self.workers[idx]
        # Un document peut produire plusieurs extraits. Borner le lot réel
        # même si la carte de 4 Gio travaille seule sur toutes les sources.
        limite = 8 if dev=="cpu" or torch.cuda.get_device_properties(dev).total_memory<=5*2**30 else 32
        if len(textes)>limite:
            return [score for i in range(0,len(textes),limite)
                    for score in self.noter_lot(textes[i:i+limite],idx)]
        with verrou, torch.inference_mode():
            batch = self.tok(textes, return_tensors="pt", padding=True, truncation=True, max_length=512)
            try:
                sortie = modele(**{k: v.to(dev) for k, v in batch.items()})
            except torch.cuda.OutOfMemoryError:
                if dev=="cpu":raise
                modele.cpu().float()
                self.workers[idx]=("cpu",modele,verrou)
                self.device="+".join(d for d,_,_ in self.workers)
                sortie=modele(**batch)
            logits = sortie.logits.float()
            if logits.size(-1) == 1:
                return [float(y.clamp(0, 5)) * 20 for y in logits[:, 0]]
            if logits.size(-1) != 2:
                raise ValueError("Moteur de qualité incompatible · régression 0–5 ou deux classes requises.")
            return [float(p) * 100 for p in logits.softmax(-1)[:, 1]]




class Moteurs:
    def __init__(self,c,base):
        self.c=c
        self.stats=Counter()
        self.eleve=Eleve(base,c) if c.mode in ("auto","intelligent") or c.banc else None
        self.classe=Encodeur(base/"moteurs"/"qualite",True,c.gpu_aux) if c.classifieur and (c.mode=="intelligent" or c.banc) else None
        self.emb=Encodeur(base/"moteurs"/"embeddings",False,c.gpu_aux) if c.semantique and not c.banc else None
        self.actuel=""
        self.compteur=Counter()

    def proche(self,t,db,doc):
        if not self.emb:return False
        if db.execute("SELECT 1 FROM voisins WHERE id=?",(doc,)).fetchone():return False
        x=self.emb(t)
        voisins=[np.frombuffer(r[0],dtype=np.float32) for r in db.execute("SELECT v FROM voisins ORDER BY rowid DESC LIMIT 256")]
        if voisins and float((np.stack(voisins)@x).max())>=self.c.similarite:return True
        self.candidat=(doc,x.tobytes())
        return False

    def memoriser(self,db,doc):
        if self.emb and getattr(self,"candidat",(None,))[0]==doc:
            db.execute("INSERT OR REPLACE INTO voisins VALUES(?,?)",self.candidat)
            db.execute("DELETE FROM voisins WHERE rowid<=(SELECT max(rowid)-256 FROM voisins)")

    def predire(self,t,src,mode,doc):
        a=express(t,src)
        self.actuel=d=domaine(src)
        if a["sensible"] or mode=="express":return a
        if mode=="professeur":return None
        if mode=="intelligent" and self.classe:
            return local(self.classe(t),"classifieur","Classificateur local · 512 premiers tokens")
        _,n,err=self.eleve.lire(d)
        if n<self.c.amorcage and self.c.mutualiser:
            d="commun"
            self.actuel=d
            _,n,err=self.eleve.lire(d)
        pret=n>=self.c.amorcage and err<=self.c.erreur
        if mode=="intelligent" and not pret:
            # Deuxième filtre CPU sur le contenu et la répétition.
            mots=re.findall(r"\w+",t.casefold())
            groupes=list(zip(mots,mots[1:],mots[2:]))
            diversite=len(set(groupes))/max(1,len(groupes)) if groupes else 1
            return local(a["score"]*(.4+.6*diversite),"regles","Règles par domaine · pénalité de répétition des triplets")
        if not pret:return None
        p=self.eleve.estimer(t,d,a["score"])
        if mode=="auto" and (abs(p["score"]-self.c.seuil)<=self.c.marge
                         or int(doc[:8],16)%100<self.c.audit):
            return None
        return p

    def bilan(self):
        info=dict(self.stats)
        if self.classe:info["gpu_qualite"]=self.classe.device
        if self.emb:info["gpu_similarite"]=self.emb.device
        if self.eleve and self.actuel:
            _,n,err=self.eleve.lire(self.actuel)
            info.update(domaine=self.actuel,appris=n,erreur=round(err,2) if n else None)
        return info

    def fermer(self):
        if self.eleve:self.eleve.db.close()


def archives(base,c):
    """Lire les jugements détaillés historiques, sans modifier la collecte source."""
    chemin=base/"annotations"/(c.archive+".sqlite")
    if not chemin.is_file() or chemin.is_symlink():
        raise ValueError("Banc · projet d’annotations introuvable.")
    db=sqlite3.connect(chemin.resolve().as_uri()+"?mode=ro",uri=True)
    try:
        config=json.loads(db.execute("SELECT config FROM meta").fetchone()[0])
        if config[1]!=c.modele or (len(config)>7 and (config[7][0]!="professeur" or config[7][1] or any(isinstance(v,list) and v[0]=="echantillon" for v in config[7:]))):
            raise ValueError("Banc · indique le modèle exact du projet Professeur détaillé.")
        for doc,src,groupe,texte,notes in db.execute("SELECT id,src,groupe,texte,notes FROM docs WHERE texte!='' ORDER BY rowid"):
            for j,note in enumerate(json.loads(notes)):
                if note.get("invalide") or note.get("sensible"):continue
                t=texte[j*config[4]:(j+1)*config[4]]
                if t:yield doc,config[2][src],groupe,t,note
    finally:
        db.close()


def amorcer(base,c,moteurs):
    from atelier_corpus import score_adapte
    for doc,src,groupe,t,note in archives(base,c):
        if groupe=="train" and int(doc[-4:],16)%10:
            moteurs.eleve.apprendre(t,domaine(src),score_adapte(t,src),note,doc)
