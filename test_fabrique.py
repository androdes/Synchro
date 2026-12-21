import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fabrique import Projet, construire, noter


class Flux(list):
    def skip(self,n):
        return self[n:]


class TestFabrique(unittest.TestCase):
    def test_placement_encodeur(self):
        from moteurs_fabrique import cibles_encodeur
        from unittest.mock import Mock
        torch=Mock()
        torch.cuda.device_count.return_value=3
        torch.cuda.mem_get_info.side_effect=lambda d:({"cuda:0":4,"cuda:1":12,"cuda:2":6}[d],16)
        self.assertEqual(cibles_encodeur(torch,"cpu",True),[])
        torch.cuda.is_available.assert_not_called()
        self.assertEqual(cibles_encodeur(torch,"cuda:0",True),["cuda:0"])
        self.assertEqual(cibles_encodeur(torch,"cuda:3",True),[])
        self.assertEqual(cibles_encodeur(torch,"auto",True),["cuda:1","cuda:2"])
        self.assertEqual(cibles_encodeur(torch,"auto",False),["cuda:1"])
        torch.cuda.is_available.return_value=False
        self.assertEqual(cibles_encodeur(torch,"cuda:1",True),[])

    def test_reprise_et_export(self):
        c=Projet(nom="test",modele="qwen",recette="a/b:part:text=1",nombre=50,validation=25,filtre=False)
        flux=Flux({"texte":f"Récit numéro {i} " + "x"*600} for i in range(60))
        c.segment=500
        etats=[]
        with tempfile.TemporaryDirectory() as d,patch("fabrique.modeles",return_value=["qwen"]),patch(
                "donnees.flux_huggingface",return_value=flux),patch("fabrique.noter",return_value=dict(
                decision="ACCEPTER",score=80,sensible=False)) as appel:
            self.assertIsNone(construire(c,lambda:appel.call_count>=3,etats.append,d))
            r=construire(c,lambda:False,etats.append,d)
            self.assertEqual(appel.call_count,100)
            m=etats[-1]["analyse"]
            self.assertEqual(m["gardes"],r["documents"]["train"])
            self.assertEqual(m["examines"],m["retenus"]+m["validation"])
            self.assertEqual(len(m["derniers"]),6)
            self.assertEqual(m["sources"][0]["lus"],50)
            chemin=Path(r["dossier"])
            sets=[set((chemin/(g+".txt")).read_text().strip().split("\n\n")) for g in ("train","validation")]
            self.assertTrue(sets[0].isdisjoint(sets[1]))
            self.assertEqual(len(sets[0]|sets[1]),50)
            c.export_seul=True
            self.assertNotEqual(construire(c,lambda:False,etats.append,d)["dossier"],str(chemin))
            self.assertEqual(appel.call_count,100)
            from fabrique import lire_reprise
            retablis = lire_reprise(c.nom, d)
            self.assertEqual(retablis["modele"], c.modele)
            self.assertEqual(retablis["segment"], 500)
            self.assertNotIn("cle", retablis)
            c.modele="autre"
            with self.assertRaisesRegex(ValueError, "modele"):
                construire(c,lambda:False,etats.append,d)

    def test_json_invalide_isole(self):
        from fabrique import NoteInvalide
        c=Projet(nom="essai",modele="qwen",recette="a/b:part:text=1",nombre=50,validation=25,filtre=False)
        flux=Flux({"texte":f"Une histoire {i}"} for i in range(50))
        avis=dict(decision="ACCEPTER",score=78,sensible=False)
        etats=[]
        with tempfile.TemporaryDirectory() as d,patch("fabrique.modeles",return_value=["qwen"]),patch(
                "donnees.flux_huggingface",return_value=flux),patch("fabrique.noter",
                side_effect=[NoteInvalide(),NoteInvalide()]+[avis]*49):
            r=construire(c,lambda:False,etats.append,d)
            self.assertEqual(sum(r["documents"].values()),49)
            self.assertEqual(etats[-1]["compteurs"]["VERIFIER"],1)
            self.assertEqual(etats[-1]["appels"],51)

    def test_reponse_invalide(self):
        with patch("fabrique.requete",return_value={"choices":[{"message":{"content":"{}"}}]}):
            with self.assertRaises(ValueError):
                noter(Projet(nom="test",modele="qwen",recette="a/b"),"document")

    def test_strata(self):
        from collections import Counter
        from fabrique import requete
        c=Projet(nom="test",recette="a/b",court=True,hote="192.168.0.10")
        with self.assertRaises(ValueError):
            requete(c)
        c._mesures=Counter()
        choix=dict(message=dict(content="A 81"))
        with patch("fabrique.requete",return_value=dict(choices=[choix],timings=dict(
                prompt_n=100,prompt_ms=50,predicted_n=3,predicted_ms=70))):
            self.assertEqual(noter(c,"extrait")["score"],81)
            self.assertEqual(c._mesures["lecture"],100)
            self.assertEqual(c._mesures["generation_ms"],70)
            c.probabilites=True
            with self.assertRaisesRegex(ValueError,"probabilités"):
                noter(c,"extrait")
            choix.update(message=dict(content="A"),logprobs=dict(content=[dict(top_logprobs=[
                dict(token="A",logprob=-.2),dict(token="X",logprob=-2)])]))
            self.assertEqual(noter(c,"extrait")["score"],86)

    def test_banc_et_auto(self):
        c=Projet(nom="test",modele="qwen",recette="a/b:part:text=1",mode="auto",nombre=80,
                 validation=25,filtre=False,amorcage=5,erreur=100,marge=0,audit=0)
        flux=Flux({"texte":f"Récit numéro {i} " + "Le voyage à Paris commence demain. "*12} for i in range(250))
        with tempfile.TemporaryDirectory() as d,patch("fabrique.modeles",return_value=["qwen"]),patch(
                "donnees.flux_huggingface",return_value=flux),patch("fabrique.noter",return_value=dict(
                decision="ACCEPTER",score=82,sensible=False)) as appel:
            construire(c,lambda:False,lambda x:None,d)
            self.assertTrue(5<=appel.call_count<80)
            appel.reset_mock()
            c.banc=True
            b=construire(c,lambda:False,lambda x:None,d)["banc"]
            self.assertEqual(appel.call_count,16)
            self.assertEqual(len(b["modes"]),5)
            self.assertEqual(b["modes"]["auto"]["accord_local"],8)
