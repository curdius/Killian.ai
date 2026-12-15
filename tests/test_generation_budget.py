"""Offline tests for independent output budgets and stream-stop diagnostics."""
import sys
import types
import unittest
from contextlib import nullcontext
from unittest.mock import patch
from datetime import date
import killian.agent.model_settings as ms
from killian.agent.killian_coach import KillianCoach


class GenerationTests(unittest.TestCase):
    def test_explicit_and_auto_budgets(self):
        with patch.object(ms, 'capabilities', return_value={'thinking':False,'tools':True}):
            for n in ms.OUTPUT_BUDGETS:
                settings = ms.resolve_settings({'num_predict':n}, 'ministral-3:8b')
                self.assertEqual(ms.model_options(settings)['num_predict'], n or 2048)
                self.assertEqual(ms.model_options(settings, planner=True)['num_predict'], 900)
            for invalid in (True, '4096', -2, 123):
                with self.assertRaises(ValueError):
                    ms.resolve_settings({'num_predict':invalid}, 'ministral-3:8b')

    def test_thinking_budget_and_context(self):
        with patch.object(ms, 'capabilities', return_value={'thinking':True,'tools':True}):
            settings=ms.resolve_settings({'num_predict':-1,'num_ctx':8192},'medgemma2:e4b')
            self.assertEqual(ms.model_options(settings)['num_predict'],-1)
            self.assertEqual(ms.model_options(settings,planner=True)['num_predict'],4096)
            self.assertTrue(ms.model_options(settings)['reasoning'])

    def test_length_stop_warns_and_retains_partial_answer(self):
        calls=[]
        class FakeLLM:
            def __init__(self, **kw): calls.append(kw)
            def stream(self, messages):
                yield types.SimpleNamespace(content='A partial plan')
                yield types.SimpleNamespace(content='',response_metadata={'done_reason':'length','eval_count':4096,'prompt_eval_count':3000})
        modules={'langchain_ollama':types.SimpleNamespace(ChatOllama=FakeLLM),'langsmith':types.SimpleNamespace(tracing_context=lambda **kw:nullcontext())}
        settings={'model':'ministral-3:8b','thinking':None,'num_ctx':16384,'keep_alive':'2m','num_predict':4096}
        with patch.dict(sys.modules,modules):
            events=list(KillianCoach().ask_without_personal_context(day=date.today(),question='Plan a season',system_prompt='Answer.',research=False,settings=settings))
        self.assertIn('A partial plan',events[-1]['result']['text'])
        self.assertIn('Answer may be incomplete',events[-1]['result']['text'])
        self.assertTrue(any(e.get('stage')=='generation' and e['data']['eval_count']==4096 for e in events))
        self.assertEqual(calls[0]['num_predict'],4096)

if __name__=='__main__': unittest.main()
