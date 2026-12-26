import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient
from studio import ControleurRun, RepriseDirecte, creer_studio, plan_continuation


class TestContinuation(unittest.TestCase):
    def setUp(self):
        self.m = dict(id="modele", pas=80, config=dict(vocab=512, layers=2, etages=2),
                      recette=dict(objectif=100, batch=4, device="cpu", data="textes"))
        self.demande = RepriseDirecte(modele="modele", pas=80, objectif=100)

    def test_standard(self):
        c = plan_continuation(self.m, self.demande)
        self.assertEqual((c.mode, c.base, c.pas, c.data, c.batch), ("resume", "modele", 20, "textes", 4))
        for changement in (dict(pas=81), dict(recette_partielle=True), dict(cycle_rejeu={"pas":10})):
            with self.assertRaises(ValueError):
                plan_continuation({**self.m, **changement}, self.demande)
        self.m["pas"] = self.demande.pas = 100
        with self.assertRaises(ValueError):
            plan_continuation(self.m, self.demande)

    def test_int4_pas_de_deuxieme_ajout(self):
        self.m.update(int4=True, volume="studio", nom="test", stockage="ram")
        self.m["recette"]["construction_int4"] = dict(actif=1, joint=30)
        c = plan_continuation(self.m, self.demande)
        self.assertEqual((c.construction_int4.joint, c.construction_int4.ajout), (20, None))
        self.assertEqual((c.pas, c.reprise_pages), (20, "test"))

    def test_commande_int4_et_exclusion_mutuelle(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            dossier = root/"test"
            dossier.mkdir()
            self.m["recette"].update(data=str(root), atelier_corpus=dict(packing=True))
            arch = dict(self.m["config"], batch=4, width=256, experts=8, top_k=2,
                        tranche=4, seed=19, partage=True, porte_contexte=False, contexte=512)
            (dossier/"hierarchie.json").write_text(json.dumps(dict(architecture=arch,
                step=80, params=1000, stockage="ram", recette_run=self.m["recette"])))
            payload = dict(modele=str(dossier), pas=80, objectif=100)
            with TestClient(creer_studio(root)) as client, patch.object(ControleurRun,"demarrer") as run:
                with patch.object(ControleurRun,"etat",return_value={"code":None}):
                    self.assertEqual(client.post("/api/continuer",json=payload).status_code,409)
                    run.assert_not_called()
                rep = client.post("/api/continuer",json=payload)
                self.assertEqual(rep.status_code,200,rep.text)
                cmd,out = run.call_args.args[0]()
                self.assertEqual(out,dossier)
                self.assertIn("--reprendre-pages",cmd)
                self.assertNotIn("--base-construction",cmd)
                self.assertEqual(cmd[cmd.index("--steps")+1],"20")

    def test_couture_paginee(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            d = root/"base"
            d.mkdir()
            arch = dict(vocab=512, layers=2, etages=2, batch=4, width=256, experts=8,
                        top_k=2, tranche=4, seed=19, partage=True, porte_contexte=False, contexte=512)
            with TestClient(creer_studio(root)) as client, patch.object(ControleurRun, "demarrer") as run:
                for precision in ("int4", "bf16"):
                    arch["precision_experts"] = precision
                    (d/"hierarchie.json").write_text(json.dumps(dict(architecture=arch,
                        step=80, params=1000, stockage="ram")))
                    payload = dict(arch, couture=True, stockage="ram", reprise_pages="base",
                                   profondeur=0, pas=20, lr_auto=True, device="cpu", data=str(root))
                    rep = client.post("/api/run", json=payload)
                    self.assertEqual(rep.status_code, 200, rep.text)
                    cmd, out = run.call_args.args[0]()
                    self.assertNotEqual(out, d)
                    self.assertIn("--couture-int4", cmd)
                    self.assertEqual(cmd[cmd.index("--base-construction")+1], str(d))
                    self.assertEqual(float(cmd[cmd.index("--lr")+1]), 2e-5)
                    self.assertNotIn("--reprendre-pages", cmd)
                    run.reset_mock()
                    for changement in (dict(profondeur=1), dict(etages=1), dict(etage_actif=1)):
                        rep = client.post("/api/run", json={**payload, **changement})
                        self.assertEqual(rep.status_code, 400, rep.text)
                    run.assert_not_called()
