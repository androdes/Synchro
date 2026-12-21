import unittest
from unittest.mock import Mock, patch
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from publication_modele import PublicationModele, publier_modele
from publication_corpus import empreinte_fichier


class TestModelHub(unittest.TestCase):
    def test_publication(self):
        for fmt, public in [('Q8_0', True), ('F32', False), ('bf16', True)]:
            with self.subTest(fmt=fmt), TemporaryDirectory() as tmp:
                d = Path(tmp)
                c = PublicationModele(modele='test', repo_id='demo/model', format=fmt, public=public)
                names = ['README.md'] + (['model.safetensors','config.json','tokenizer_bpe.json']
                    if fmt=='bf16' else ['Modelfile','syncro-'+fmt.lower()+'.gguf'])
                files = []
                for name in names:
                    (d/name).write_bytes(b'test')
                    files.append(SimpleNamespace(rfilename=name,size=4,lfs=SimpleNamespace(sha256=empreinte_fichier(d/name))))
                api = Mock()
                def info(sha, private, siblings):
                    return SimpleNamespace(id=c.repo_id,sha=sha,private=private,siblings=siblings)
                api.model_info.side_effect = [info('a',True,[]),info('b',True,files),info('b',False,files)]
                api.create_commit.return_value.oid='b'
                with patch('export_hf.verifier_export_public'):
                    self.assertEqual(publier_modele(api,d,c,{})['public'],public)
                self.assertEqual(api.update_repo_settings.called, public)
                self.assertFalse(api.create_repo.call_args.kwargs['exist_ok'])
                self.assertEqual(set(names),{x.path_in_repo for x in api.create_commit.call_args.kwargs['operations']})
                if public:
                    api.reset_mock()
                    api.model_info.side_effect=[info('a',True,[]),info('b',True,files[:-1])]
                    with patch('export_hf.verifier_export_public'), self.assertRaises(ValueError):
                        publier_modele(api,d,c,{})
                    api.update_repo_settings.assert_not_called()
