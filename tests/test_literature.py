"""Offline smoke tests; no external services or model weights needed."""
import sys
import tempfile
import types
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch
from contextlib import nullcontext
import killian.tools.literature_tool as lit
from scripts.build_literature import license_url, chunks
from killian.agent.killian_coach import KillianCoach

class Tests(unittest.TestCase):
    def test_license_and_chunks(self):
        root=ET.fromstring('''<article><front><article-meta><permissions><license href="https://creativecommons.org/licenses/by/4.0/"/></permissions><abstract>HRV in endurance athletes.</abstract></article-meta></front><body><sec><title>Results</title><p>Training improved performance.</p></sec></body><back><ref-list><ref>Do not index references.</ref></ref-list></back></article>''')
        self.assertEqual(license_url(root),'https://creativecommons.org/licenses/by/4.0/')
        class Tokenizer:
            def __call__(self,text,**kw):
                import re
                return {'offset_mapping':[m.span() for m in re.finditer(r'\S+',text)]}
        pairs=list(chunks(root,Tokenizer()))
        self.assertEqual(pairs,[('Abstract','HRV in endurance athletes.'),('Body / Results','Training improved performance.')])
        root.find('.//license').set('href','https://creativecommons.org/licenses/by-nc/4.0/')
        self.assertIsNone(license_url(root))
    def test_local_search(self):
        with tempfile.TemporaryDirectory() as d,patch.object(lit,'ROOT',Path(d)):
            t=lit.LiteratureTool()
            self.assertFalse(t.search('hrv_recovery')['available'])
            with self.assertRaises(ValueError): t.search('private training data')
            (Path(d)/'chroma').mkdir(); (Path(d)/'chroma/chroma.sqlite3').touch()
            class Collection:
                def count(self):return 4
                def query(self,**kw):
                    return {'documents':[['result A','result B','irrelevant','weak']], 'distances':[[.2,.3,.1,.9]], 'metadatas':[[{'pmid':str(i),'title':title,'section':'Results'} for i,title in enumerate(['Endurance athletes A','Endurance athletes B','Multiple sclerosis','Unrelated'],100)]]}
            t._client=types.SimpleNamespace(get_collection=lambda *a,**kw:Collection())
            t._model=types.SimpleNamespace(encode=lambda *a,**kw:types.SimpleNamespace(tolist=lambda:[[.1,.2]]))
            with patch.dict(sys.modules,{'chromadb':types.ModuleType('chromadb'),'sentence_transformers':types.SimpleNamespace(SentenceTransformer=None)}):
                result=t.search('hrv_recovery')
            self.assertEqual([p['pmid'] for p in result['papers']],['100','101'])
            self.assertEqual(result['hits'][0]['cosine_similarity'],.8)
    def test_agent_prefers_local_and_falls_back(self):
        class FakeLLM:
            def bind_tools(self,schemas):
                self.names=[s['function']['name'] for s in schemas];return self
            def invoke(self,messages):return types.SimpleNamespace(tool_calls=[{'name':'search_literature','args':{'topic':'hrv_recovery'}}])
            def stream(self,messages):
                yield types.SimpleNamespace(content='Recovery\nResearch informs monitoring [PMID: 100].')
        def paper(i):return {'pmid':str(i),'title':'Endurance monitoring','source':'local_full_text','passages':[{'text':'Example findings','section':'Results','cosine_similarity':.8}]}
        c=KillianCoach(); c._llm=FakeLLM(); calls=[]
        c.pubmed.search=lambda topic:(calls.append(topic) or {'papers':[{'pmid':'100','title':'HRV','abstract':'Example abstract'}]})
        mods={'langchain_ollama':types.SimpleNamespace(ChatOllama=FakeLLM),'langsmith':types.SimpleNamespace(tracing_context=lambda **kw:nullcontext())}
        with patch.dict(sys.modules,mods):
            c.literature.search=lambda topic:{'papers':[paper(100),paper(101)],'hits':[]}
            events=list(c._invoke_stream({}))
            self.assertEqual(calls,[])
            self.assertTrue(any(e.get('message')=='search_literature' for e in events))
            c.literature.search=lambda topic:{'papers':[],'hits':[]}
            events=list(c._invoke_stream({}))
            self.assertEqual(calls,['hrv_recovery'])
            self.assertTrue(any(e.get('message')=='search_pubmed' for e in events))

if __name__=='__main__': unittest.main()
