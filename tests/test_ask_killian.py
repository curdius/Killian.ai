"""Offline tests for one-shot questions and model settings propagation."""
import ast
import json
import sys
import types
import unittest
from datetime import date
from pathlib import Path
from contextlib import nullcontext
from unittest.mock import patch
from jinja2 import Environment
from killian.agent.killian_coach import KillianCoach, ASK_SYSTEM

SETTINGS = {'model':'qwen3.5:9b','reasoning':'off','thinking':False,'num_ctx':8192,'keep_alive':'2m'}

class FakeLLM:
    calls=[]
    def __init__(self, **kwargs): self.calls.append(('init',kwargs))
    def bind_tools(self, schemas): self.calls.append(('tools',schemas)); return self
    def invoke(self,messages):
        self.calls.append(('plan',messages))
        return types.SimpleNamespace(tool_calls=[{'name':'search_literature','args':{'topic':'hrv_recovery'}}])
    def stream(self,messages):
        self.calls.append(('answer',messages))
        yield types.SimpleNamespace(content='A short answer.')

class AskTests(unittest.TestCase):
    def setUp(self):
        FakeLLM.calls=[]
        self.coach=KillianCoach()
        self.modules={'langchain_ollama':types.SimpleNamespace(ChatOllama=FakeLLM),'langsmith':types.SimpleNamespace(tracing_context=lambda **kw:nullcontext())}

    def test_direct_questions_no_history_or_tools(self):
        with patch.dict(sys.modules,self.modules):
            for question in ('First question unique','Second question unique'):
                events=list(self.coach.ask_without_personal_context(day=date.today(),question=question,system_prompt='My custom instructions',research=False,settings=SETTINGS))
                self.assertEqual(events[-1]['result']['model'],SETTINGS['model'])
                self.assertFalse(events[-1]['result']['personal_context'])
                self.assertTrue(any(e['type']=='token' for e in events))
        calls=[x[1] for x in FakeLLM.calls if x[0]=='answer']
        self.assertEqual(len(calls),2)
        self.assertTrue(calls[1][0][1].startswith('My custom instructions'))
        payload=json.loads(calls[1][1][1])
        self.assertEqual(payload['question'],'Second question unique')
        self.assertIsNone(payload['personal_context'])
        self.assertNotIn('First question unique',str(calls[1]))
        self.assertFalse(any(x[0]=='tools' for x in FakeLLM.calls))
        self.assertEqual(len(self.coach._answers),0)
        self.assertEqual([x[1]['model'] for x in FakeLLM.calls if x[0]=='init'],[SETTINGS['model']]*2)

    def test_question_can_reuse_garmin_context_without_caching_answers(self):
        day=date(2026,12,13)
        health={'date':day.isoformat(),'numbers':{'rhr':51,'hrv':44,'sleep_score':98,'sleep_duration':27000}}
        races={'upcoming_races':[{'name':'Test objective','km':77}]}
        with patch.dict(sys.modules,self.modules):
            for _ in range(2):
                events=list(self.coach.analyse(account='TEST',day=day,health=health,fetch_activities=lambda *_:[],fetch_calendar=lambda _:{'errors':[],'days':[]},race_context=races,settings=SETTINGS,question='How should I train?',system_prompt=ASK_SYSTEM,research=False))
                self.assertTrue(events[-1]['result']['personal_context'])
                self.assertEqual(events[-1]['result']['mode'],'ask')
        payloads=[json.loads(v[1][1]) for k,v in FakeLLM.calls if k=='answer']
        self.assertEqual(len(payloads),2)
        self.assertEqual(payloads[0]['personal_context']['race_context'],races)
        self.assertEqual(len(self.coach._answers),0)

    def test_research_planner_receives_current_question_only(self):
        self.coach.literature.search=lambda topic:{'papers':[], 'hits':[]}
        self.coach.pubmed.search=lambda topic:{'papers':[]}
        with patch.dict(sys.modules,self.modules):
            events=list(self.coach.ask_without_personal_context(day=date.today(),question='How does HRV relate to recovery?',system_prompt=ASK_SYSTEM,research=True,settings=SETTINGS))
        plan=next(v for k,v in FakeLLM.calls if k=='plan')
        self.assertEqual(json.loads(plan[1][1])['question'],'How does HRV relate to recovery?')
        self.assertTrue(any(e.get('message')=='search_pubmed' for e in events))

    def test_template(self):
        template = (Path(__file__).resolve().parents[1] / 'killian/web/templates/index.html').read_text()
        env=Environment(autoescape=True)
        env.parse(template)
        ask=template[template.index('<section id="killian-ask"'):template.index('<div id="killian-panel"')]
        rendered=env.from_string(ask).render(ask_system=ASK_SYSTEM)
        self.assertIn(ASK_SYSTEM,__import__("html").unescape(rendered))
        self.assertNotIn('id="killian-settings-apply"',template)
        javascript = (Path(__file__).resolve().parents[1] / 'killian/web/static/js/dashboard.js').read_text()
        self.assertIn('settings:currentSettings()', javascript)
        self.assertIn('settingsPanel.dataset.modelsUrl', javascript)
        self.assertIn('data-models-url=', template)

if __name__=='__main__': unittest.main()
