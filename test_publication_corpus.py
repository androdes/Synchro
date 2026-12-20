"""Parcours hors ligne, données synthétiques et dépôt de test en mémoire."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from atelier_corpus import empreinte
import publication_corpus as pub


def suivi(*args):
    pass


class Hub:
    def __init__(self):
        self.fichiers = {}
        self.prive = True
        self.existe = False
        self.tags = []
        self.echec = False

    def dataset_info(self, repo, **kwargs):
        if not kwargs.get("files_metadata"):
            return SimpleNamespace(card_data={"license":"cc-by-4.0" if repo=="demo/open" else "other"},
                                   sha="a"*40, gated=False, private=False)
        fichiers = [SimpleNamespace(rfilename=k, size=f.stat().st_size,
                    lfs=SimpleNamespace(sha256=pub.empreinte_fichier(f))) for k,f in self.fichiers.items()]
        return SimpleNamespace(id=repo, private=self.prive, sha="b"*40, siblings=fichiers)

    def create_repo(self, repo, **kwargs):
        if self.existe or not kwargs["private"] or kwargs["exist_ok"]:
            raise ValueError("collision")
        self.existe=True

    def upload_file(self, **kwargs):
        nom=kwargs["path_in_repo"]
        if self.echec and self.fichiers:
            raise ConnectionError
        assert nom not in self.fichiers and self.prive
        self.fichiers[nom]=Path(kwargs["path_or_fileobj"])
        return SimpleNamespace(oid="b"*40)

    def create_tag(self, repo, **kwargs):
        self.tags.append(kwargs["tag"])

    def update_repo_settings(self, repo, **kwargs):
        assert self.tags and "README.md" in self.fichiers
        self.prive=kwargs["private"]

    def hf_hub_download(self, **kwargs):
        assert kwargs["revision"]=="b"*40
        return str(self.fichiers[kwargs["filename"]])


def exemple(base):
    d=base/"pret/demo/v1"
    d.mkdir(parents=True)
    (d/"bilan.json").write_text(json.dumps(dict(documents=dict(train=3,validation=3))))
    with (d/"annotations.jsonl").open("w") as notes:
        for part in pub.PARTITIONS:
            with (d/(part+".txt")).open("wb") as sortie:
                for i,nom in enumerate(("demo/open","demo/open","demo/unknown")):
                    texte=[part+" un premier paragraphe\n\nLa suite du texte.",
                           "contact@example.com","non diffusé"][i]
                    sortie.write(texte.encode()+b"\n\n")
                    a=dict(source=[nom,"default","text",1],partition=part,retenu=True,
                           decision="ACCEPTER",score=90,segments=[],id=empreinte(texte))
                    if part=="validation":
                        a["octets"]=len(texte.encode())
                    print(json.dumps(a),file=notes)
    return d


class TestPublication(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base=Path(tmp.name)
        self.d=exemple(self.base)
        self.api=Hub()
        self.audit=pub.auditer(self.d,self.api,suivi)
        self.c=pub.Preparation(export="demo/v1",audit=self.audit["audit"],sources={"demo/open":"Original authors, text filtered."})

    def test_cycle(self):
        self.assertEqual(len(pub.catalogue(self.base)),1)
        res=pub.preparer(self.base,self.c,self.audit,suivi)
        self.assertEqual(res["stats"]["documents"],{"train":1,"validation":1})
        self.assertEqual(res["stats"]["excluded"],{"source":2,"quality_or_privacy":2})
        c=pub.Envoi(depot="demo/new",paquet=res["paquet"],droits=True,confirmation="demo/new",public=True)
        self.api.echec=True
        with self.assertRaises(ConnectionError):
            pub.envoyer(self.base,c,self.api,suivi)
        self.assertTrue(self.api.prive)
        self.api.echec=False
        pub.envoyer(self.base,c,self.api,suivi)
        self.assertFalse(self.api.prive)
        self.assertEqual(set(self.api.fichiers),{"README.md","data/train-00000.parquet","data/validation-00000.parquet"})
        cle=pub.recuperer(self.base,c.depot,self.api,suivi)["export"]
        texte=(self.base/"pret"/cle/"train.txt").read_text()
        self.assertEqual(texte,"train un premier paragraphe\n\nLa suite du texte.\n\n")

    def test_exclusions(self):
        self.c.sources={"demo/unknown":"Unverified"}
        with self.assertRaises(ValueError):
            pub.preparer(self.base,self.c,self.audit,suivi)
        with self.assertRaises(ValueError):
            pub.dossier_export(self.base,"../secret")
        self.c.sources={"demo/open":"Legal notice"}
        (self.d/"train.txt").write_text("different")
        with self.assertRaises(ValueError):
            pub.preparer(self.base,self.c,self.audit,suivi)

    def test_private(self):
        res=pub.preparer(self.base,self.c,self.audit,suivi)
        c=pub.Envoi(depot="demo/new",paquet=res["paquet"],confirmation="demo/new")
        with self.assertRaises(ValueError):
            pub.envoyer(self.base,c,self.api,suivi)
        self.assertFalse(self.api.existe)
        c.droits=True
        pub.envoyer(self.base,c,self.api,suivi)
        self.assertTrue(self.api.prive)
        self.api.fichiers["extra.txt"]=self.d/"train.txt"
        c.public=True
        with self.assertRaises(ValueError):
            pub.envoyer(self.base,c,self.api,suivi)
        self.assertTrue(self.api.prive)

    def test_routes(self):
        from fastapi.testclient import TestClient
        from studio import creer_studio
        with patch("fabrique.RACINE",self.base),TestClient(creer_studio(self.base/"essais")) as client:
            self.assertEqual(client.get("/api/corpus/bibliotheque").json()["exports"][0]["export"],"demo/v1")
            self.assertEqual(client.post("/api/corpus/parquet",json=self.c.model_dump()).status_code,400)
            self.assertEqual(client.post("/api/corpus/licences",json={"export":"../data"}).status_code,400)
