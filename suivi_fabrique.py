"""Compteurs de la Fabrique, indépendants du tokenizer de Qwen."""
import json
from pathlib import Path
from collections import Counter


class Mesures:
    def __init__(self, base, db, projet, sources):
        self.seuil=projet.seuil
        self.compter=lambda texte: (len(texte.encode())+3)//4
        self.reference="Approximation · 4 octets UTF-8 par token"
        # Figer une copie par projet pour que les comparaisons restent stables.
        chemin=base/"annotations"/(projet.nom+".bpe.json")
        if not chemin.exists():
            from tokenizers import Tokenizer
            for fichier in sorted((base.parent/"essais").glob("*/tokenizer_bpe.json"), reverse=True):
                if fichier.is_symlink() or fichier.stat().st_size>16_000_000:
                    continue
                try:
                    tok=Tokenizer.from_file(str(fichier))
                    if tok.get_vocab_size()==32768 and '"ByteLevel"' in tok.to_str():
                        tmp=chemin.with_suffix(".tmp")
                        tok.save(str(tmp))
                        tmp.replace(chemin)
                        break
                except Exception:
                    continue
        if chemin.exists():
            from tokenizers import Tokenizer
            tok=Tokenizer.from_file(str(chemin))
            tok.no_padding()
            tok.no_truncation()
            self.compter=lambda texte: len(tok.encode(texte,add_special_tokens=False).ids)
            self.reference="BPE local de référence · 32 768 entrées, hors séparateurs"
        self.sources=[dict(nom=":".join([s[0],s[1] or "",s[2]]),lus=0,retenus=0,tokens=0) for s in sources]
        self.stats=Counter()
        self.derniers=[]
        self.encours=None
        for row in db.execute("SELECT src,groupe,texte,notes,score,decision FROM docs ORDER BY rowid"):
            self.ajouter(*row)
        self.initial=self.stats.copy()

    def ajouter(self,i,groupe,t,notes,score,decision):
        if isinstance(notes,str): notes=json.loads(notes)
        source=self.sources[i]
        source["lus"]+=1
        self.encours=None
        if not notes:
            return
        nb=sum(n.get("tokens_doc",0) for n in notes)
        if not nb and t:
            nb=self.compter(t)
        if not nb:
            self.stats["inconnus"]+=1
        self.stats["examines"]+=nb
        retenu=bool(t) and groupe=="train" and decision=="ACCEPTER" and score>=self.seuil
        if groupe=="train":
            self.stats["candidats"]+=1
        elif t:
            self.stats["validation"]+=nb
        if retenu:
            source["retenus"]+=1
            source["tokens"]+=nb
            self.stats["retenus"]+=nb
            self.stats["gardes"]+=1
        note=min((x for x in notes if x["decision"]==decision),key=lambda x:x["score"])
        self.derniers=([dict(src=i,groupe=groupe,retenu=retenu,score=score,note=note,
                              morceaux=len(notes),tokens=nb)]+self.derniers)[:6]

    def bilan(self,duree,export):
        m=self.stats.copy()
        delta=m-self.initial
        if self.encours:
            m["examines"]+=self.encours["tokens"]
        return dict(m,reference=self.reference,sources=self.sources,derniers=self.derniers,
                    encours=self.encours,seuil=self.seuil,
                    debit=(delta["examines"]+self.encours.get("nouveaux",0) if self.encours else delta["examines"])/max(.01,duree) if not export else None,
                    debit_utile=delta["retenus"]/max(.01,duree) if not export else None,
                    candidats_session=delta["candidats"],gardes_session=delta["gardes"])
