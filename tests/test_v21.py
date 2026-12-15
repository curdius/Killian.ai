"""Offline regression tests for model profiles and targeted literature retries."""
import contextlib
import io
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch
import killian.agent.model_settings as ms
import scripts.build_literature as build


class ModelTests(unittest.TestCase):
    def test_profiles_and_validation(self):
        with patch.object(ms, 'capabilities', return_value={'thinking': True, 'tools': True}):
            settings = ms.resolve_settings({'model':'medgemma2:e4b'}, 'ministral-3:8b')
            opts = ms.model_options(settings)
            self.assertTrue(opts['reasoning'])
            self.assertEqual(opts['keep_alive'], '2m')
            self.assertEqual(opts['temperature'], 1.0)
            settings = ms.resolve_settings({'reasoning':'off', 'keep_alive':'-1', 'num_ctx':8192}, 'qwen3:8b')
            self.assertFalse(ms.model_options(settings)['reasoning'])
            self.assertEqual(ms.model_options(settings)['keep_alive'], -1)
            with self.assertRaises(ValueError): ms.resolve_settings({'num_ctx':1000}, 'x')
            with self.assertRaises(ValueError): ms.resolve_settings({'keep_alive':'100h'}, 'x')
        with patch.object(ms, 'capabilities', return_value={'thinking':False, 'tools':True}):
            self.assertNotIn('reasoning', ms.model_options(ms.resolve_settings({}, 'ministral-3:8b')))
            with self.assertRaises(ValueError): ms.resolve_settings({'reasoning':'on'}, 'x')

    def test_discovery(self):
        def ollama(path, payload=None):
            if path == '/api/tags':
                return {'models':[{'name':'local:8b'},{'name':'example-cloud'},{'name':'alias','remote_host':'https://example.com'}]}
            return {'capabilities':['completion','tools','thinking']}
        with patch.object(ms,'ollama',side_effect=ollama):
            self.assertEqual([r['name'] for r in ms.local_models()],['local:8b'])
            self.assertTrue(ms.capabilities('local:8b')['thinking'])
            with self.assertRaises(ValueError): ms.capabilities('example-cloud')


class RetryTests(unittest.TestCase):
    def test_retry_only_requested_doi_and_preserve_index(self):
        doi='10.3389/fpsyg.2019.01278'
        xml=f'''<article><front><article-meta><article-id pub-id-type="doi">{doi}</article-id><article-id pub-id-type="pmid">42</article-id><title-group><article-title>Test paper</article-title></title-group><permissions><license href="https://creativecommons.org/licenses/by/4.0/"/></permissions><abstract>Endurance training.</abstract></article-meta></front></article>'''.encode()
        class Collection:
            def __init__(self): self.rows={'other-paper': {'doi':'10.3389/other'}}
            def upsert(self, ids, documents, embeddings, metadatas): self.rows.update(zip(ids, metadatas))
            def get(self, where, include): return {'ids':[k for k,v in self.rows.items() if v['doi']==where['doi']]}
            def delete(self,ids):
                for k in ids: self.rows.pop(k)
            def count(self):return len(self.rows)
        class Model:
            def __init__(self,*a,**kw):pass
            def tokenizer(self,text,**kw):return {'offset_mapping':[(0,len(text))]}
            def encode(self,docs,**kw):return types.SimpleNamespace(tolist=lambda:[[.1,.2] for _ in docs])
        c=Collection(); fake_modules={'chromadb':types.SimpleNamespace(PersistentClient=lambda **kw:types.SimpleNamespace(get_or_create_collection=lambda *a,**kw:c)), 'chromadb.config':types.SimpleNamespace(Settings=lambda **kw:None), 'sentence_transformers':types.SimpleNamespace(SentenceTransformer=Model)}
        with tempfile.TemporaryDirectory() as d, patch.object(build,'ROOT',Path(d)), patch.dict(sys.modules,fake_modules), patch.object(build,'search',return_value=[{'doi':doi,'pmcid':'PMC42','pmid':'42'}]) as search, contextlib.redirect_stdout(io.StringIO()):
            with patch.object(sys,'argv',['build_literature.py','--doi',doi]), patch.object(build,'fetch',side_effect=TimeoutError): build.main()
            report=Path(d)/'failed_articles.json'
            self.assertIn(doi,build.read_failures(report))
            self.assertEqual(search.call_count,1)
            with patch.object(sys,'argv',['build_literature.py','--retry-failed']), patch.object(build,'fetch',return_value=xml): build.main()
            self.assertEqual(search.call_count,2)
            self.assertEqual(build.read_failures(report),{})
            self.assertIn('other-paper',c.rows)
            self.assertEqual(c.count(),2)

if __name__=='__main__': unittest.main()
