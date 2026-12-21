"""Public Space checks with synthetic inputs and no network calls."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from publication_space import OptionsSpace, publier_space
from space_template.runtime import prompt_compact


class TestSpace(unittest.TestCase):
    def setUp(self):
        self.c = OptionsSpace(modele="test", repo_id="demo/model", space_id="demo/chat")
        self.tok = Mock()
        self.tok.encode.side_effect = lambda text, **kw: SimpleNamespace(ids=list(text))

    def test_historique(self):
        histoire = [{"role":"user","content":"Hi"},
                    {"role":"assistant","content":[{"type":"text","text":"Hello"}]}]
        prompt = prompt_compact(self.tok,"Salut",histoire,True,128)
        self.assertEqual(prompt,"\n\nHuman: Hi\n\nAssistant: Hello\n\nHuman: Salut\n\nAssistant:")
        self.assertEqual(prompt_compact(self.tok,"Salut",histoire,True,30),"\n\nHuman: Salut\n\nAssistant:")
        self.assertEqual(prompt_compact(self.tok,"Salut",histoire,False,30),"Salut")
        with self.assertRaises(ValueError):
            prompt_compact(self.tok,"Salut",histoire,True,8)

    def test_echec_avant_envoi(self):
        api=Mock()
        with patch("publication_space.preparer_space",side_effect=ValueError("test")):
            with self.assertRaises(ValueError):
                publier_space(None,self.c,api,{})
        api.create_repo.assert_not_called()
        api.create_commit.assert_not_called()

    def test_mise_a_jour(self):
        api=Mock()
        self.c.actualiser=True
        api.space_info.return_value=SimpleNamespace(private=True,sdk="gradio",siblings=[],sha="abc")
        with patch("publication_space.preparer_space",return_value=({"app.py":b"test"}, 3)):
            with self.assertRaises(ValueError):
                publier_space(None,self.c,api,{})
            api.create_commit.assert_not_called()
            api.space_info.return_value.siblings=[SimpleNamespace(rfilename="space.json")]
            publier_space(None,self.c,api,{})
            self.assertEqual(api.create_commit.call_args.kwargs["parent_commit"],"abc")
            api.create_repo.assert_not_called()
