"""Offline regression tests for local PDF RAG and its independent tool switch."""
import json
import re
import sys
import tempfile
import types
import unittest
from contextlib import nullcontext
from datetime import date
from pathlib import Path
from unittest.mock import patch

from scripts.build_coaching import extract, split
from killian.tools.coaching_tool import CoachingTool, COLLECTION
from killian.agent.killian_coach import KillianCoach
from killian.tools.literature_tool import LiteratureTool

SID='UA-123456789ABC'
ARTICLE={'source_id':SID,'title':'Example coaching article','source':'coaching_pdf','filename':'example.pdf','publisher':'Uphill Athlete (user-supplied PDF collection)','passages':[{'page':1,'section':'Base training','text':'Maintain sustainable low intensity.', 'cosine_similarity':.8}]}
SETTINGS={'model':'ministral-3:8b','thinking':None,'num_ctx':16384,'keep_alive':'2m','num_predict':2048}

class CoachingTests(unittest.TestCase):
    def test_pdf_extract_excludes_footer_and_keeps_sections(self):
        import fitz
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'sample.pdf'
            doc=fitz.open(); page=doc.new_page(width=800,height=2600)
            page.insert_text((55,100),'Training Methodology Example',fontsize=30)
            page.insert_text((55,150),'JUNE 7, 2026',fontsize=12)
            page.insert_text((55,190),'Base training',fontsize=19)
            body='Build aerobic endurance through consistent low intensity work. '
            for i in range(8): page.insert_text((55,220+i*20),body,fontsize=12)
            page.insert_text((600,160),'Table of Contents',fontsize=13)
            page.insert_text((600,200),'Unwanted sidebar',fontsize=12)
            page.insert_text((55,450),'Related Articles',fontsize=20)
            page.insert_text((55,490),'Unwanted footer advertising',fontsize=12)
            doc.save(path); doc.close()
            title,published,sections=extract(path)
            text=' '.join(t for _,_,t in sections)
            self.assertEqual(title,'Training Methodology Example')
            self.assertEqual(published,'JUNE 7, 2026')
            self.assertIn('Base training',[s for _,s,_ in sections])
            self.assertIn('Build aerobic endurance',text)
            self.assertNotIn('Unwanted',text)

    def test_chunk_overlap(self):
        class Tokenizer:
            def __call__(self,text,**kwargs): return {'offset_mapping':[m.span() for m in re.finditer(r'\S+',text)]}
        chunks=list(split(' '.join(str(i) for i in range(400)),Tokenizer()))
        self.assertEqual(len(chunks),3)
        self.assertEqual(len(chunks[0].split()),220)
        self.assertEqual(chunks[0].split()[-45:],chunks[1].split()[:45])

    def test_retrieval_uses_separate_collection_and_shared_model(self):
        library=LiteratureTool()
        meta={k:v for k,v in ARTICLE.items() if k!='passages'} | {'page':1,'section':'Base training'}
        class Collection:
            def count(self): return 3
            def query(self,**kwargs): return {'documents':[['Good passage','Weak passage','Next passage']], 'metadatas':[[meta,meta,meta]],'distances':[[.2,.9,.3]]}
        names=[]
        library._client=types.SimpleNamespace(get_collection=lambda name,**kw:(names.append(name) or Collection()))
        library._model=types.SimpleNamespace(encode=lambda *a,**kw:types.SimpleNamespace(tolist=lambda:[[.1,.2]]))
        with tempfile.TemporaryDirectory() as d,patch('killian.tools.coaching_tool.ROOT',Path(d)):
            (Path(d)/'chroma').mkdir(); (Path(d)/'chroma'/'chroma.sqlite3').touch()
            tool=CoachingTool(library)
            self.assertTrue(tool.available())
            result=tool.search('aerobic base')
        self.assertEqual(names,[COLLECTION,COLLECTION])
        self.assertEqual(len(result['hits']),2)
        self.assertEqual(result['articles'][0]['source_id'],SID)
        self.assertNotIn('pmid',result['articles'][0])

    def test_agent_coaching_only_and_citation_validation(self):
        calls=[]
        class FakeLLM:
            def __init__(self,**kwargs): pass
            def bind_tools(self,schemas): calls.append(('schemas',schemas)); return self
            def invoke(self,messages): return types.SimpleNamespace(tool_calls=[{'name':'search_coaching_knowledge','args':{'query':'aerobic base'}}])
            def stream(self,messages):
                calls.append(('answer',json.loads(messages[1][1])))
                yield types.SimpleNamespace(content=f'Base training [COACH: {SID}] [COACH: UA-000000000000] [PMID: 123456].')
        c=KillianCoach(); c.coaching.available=lambda:True
        c.coaching.search=lambda q:{'articles':[ARTICLE],'hits':ARTICLE['passages']}
        c.literature.search=lambda q:self.fail('Science disabled')
        c.pubmed.search=lambda q:self.fail('PubMed disabled')
        modules={'langchain_ollama':types.SimpleNamespace(ChatOllama=FakeLLM),'langsmith':types.SimpleNamespace(tracing_context=lambda **kw:nullcontext())}
        with patch.dict(sys.modules,modules):
            events=list(c.ask_without_personal_context(day=date.today(),question='How do I plan my season?',system_prompt='Answer.',research=False,coaching=True,settings=SETTINGS))
            result=events[-1]['result']
            self.assertIn(f'[COACH: {SID}]',result['text'])
            self.assertIn('[unverified coaching citation removed]',result['text'])
            self.assertIn('[unverified citation removed]',result['text'])
            self.assertEqual(result['sources'][0]['locations'],[{'page':1,'section':'Base training'}])
            self.assertTrue(result['sources'][0]['cited'])
            self.assertEqual(calls[0][1][0]['function']['name'],'search_coaching_knowledge')
            self.assertEqual(calls[1][1]['coaching_evidence'],[ARTICLE])
            self.assertEqual(calls[1][1]['scientific_evidence'],[])
            calls.clear()
            events=list(c.ask_without_personal_context(day=date.today(),question='How do I plan my season?',system_prompt='Answer.',research=False,coaching=False,settings=SETTINGS))
            self.assertEqual(events[-1]['result']['sources'],[])
            self.assertEqual(calls[0][0],'answer')
            self.assertEqual(calls[0][1]['coaching_evidence'],[])

if __name__=='__main__': unittest.main()
