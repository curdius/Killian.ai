"""Offline regressions for ReAct control, observations and deterministic rates."""
import json
import sys
import types
import unittest
from contextlib import nullcontext
from datetime import date
from unittest.mock import patch

import killian.agent.model_settings as ms
from killian.agent.react_agent import investigate, fit_observation, packed
from killian.agent.killian_coach import KillianCoach
from killian.tools.activity_tools import ActivityTools


def exhaust(gen):
    events=[]
    while True:
        try: events.append(next(gen))
        except StopIteration as end: return events,end.value


def call(name='search', **args):
    return {'name':name,'args':args}


class ReactTests(unittest.TestCase):
    def run_loop(self, plans, **options):
        inputs, executed = [], []
        def select(initial, observations, round_no, remaining):
            inputs.append(json.loads(packed(observations)))
            if False: yield
            return types.SimpleNamespace(tool_calls=plans.pop(0))
        def execute(name,args):
            executed.append((name,args))
            if False: yield
            return {'status':'invalid_arguments','reason':'Use a valid date.'} if args.get('date')=='bad' else {'status':'ok','value':args}
        opts=dict(select=select,execute=execute,initial={},allowed={'search'},rounds=3,max_calls=6,seconds=60,context_chars=8000)
        events,(observations,reason)=exhaust(investigate(**(opts|options)))
        return inputs,executed,observations,reason,events

    def test_observe_correct_and_stop(self):
        inputs,executed,observations,reason,_=self.run_loop([[call(date='bad')],[call(date='2026-12-14')],[]])
        self.assertEqual(inputs[1][0]['result']['reason'],'Use a valid date.')
        self.assertEqual(inputs[2][1]['result']['status'],'ok')
        self.assertEqual(len(executed),2)
        self.assertEqual(reason,'model_finished')

    def test_duplicate_and_disabled_tool(self):
        inputs,executed,obs,reason,_=self.run_loop([[call(date='ok'),call('private_tool')],[call(date='ok')]])
        self.assertEqual(len(executed),1)
        self.assertEqual([x['result']['status'] for x in obs],['ok','invalid_arguments','duplicate_call'])
        self.assertEqual(reason,'repeated_calls')

    def test_round_and_call_limits(self):
        self.assertEqual(self.run_loop([[call(date='ok')]],rounds=1)[3],'round_limit')
        _,executed,_,reason,_=self.run_loop([[call(date='a'),call(date='b'),call(date='c')]],max_calls=2)
        self.assertEqual(len(executed),2)
        self.assertEqual(reason,'tool_call_limit')

    def test_deadline_between_actions(self):
        times=iter([0,0,61])
        _,executed,_,reason,_=self.run_loop([[call(date='ok')]],clock=lambda:next(times))
        self.assertEqual(executed,[])
        self.assertEqual(reason,'time_budget')

    def test_context_trim_preserves_totals(self):
        result={'status':'ok','total':{'sessions':50},'activities':[{'name':'x'*100} for _ in range(50)],'returned_count':50,'feedback_coverage':{'returned_with_rpe':50}}
        out=fit_observation(result,900)
        self.assertEqual(out['total'],result['total'])
        self.assertTrue(out['agent_context_truncated'])
        self.assertEqual(out['returned_count'],len(out['activities']))
        self.assertNotIn('feedback_coverage',out)
        self.assertLessEqual(len(packed(out)),900)
        self.assertEqual(fit_observation(result,1)['status'],'context_budget')

    def test_settings(self):
        with patch.object(ms,'capabilities',return_value={'thinking':True,'tools':True}):
            raw={'agent_mode':'react','agent_rounds':5,'agent_calls':10,'agent_minutes':20}
            s=ms.resolve_settings(raw,'qwen3.5:9b')
            self.assertEqual({k:s[k] for k in raw},raw)
            for key,val in [('agent_mode','other'),('agent_rounds',99),('agent_calls',True),('agent_minutes',0)]:
                with self.assertRaises(ValueError): ms.resolve_settings(raw|{key:val},'qwen3.5:9b')

    def test_coach_full_flow_observations_and_synthesis(self):
        inputs=[]; outputs=[]; schemas_seen=[]
        class Fake:
            def __init__(self,**kw): pass
            def bind_tools(self,schemas): schemas_seen.append(schemas); return self
            def invoke(self,messages):
                payload=json.loads(messages[1][1]); inputs.append(payload)
                if len(inputs)==1: calls=[call('summarize_activity_history',start_date='2026-01-01',end_date='2026-05-31')]
                elif len(inputs)==2: calls=[call('summarize_activity_history',start_date='2026-10-01',end_date='2026-12-14')]
                else: calls=[]
                return types.SimpleNamespace(tool_calls=calls)
            def stream(self,messages):
                outputs.append(json.loads(messages[1][1])); yield types.SimpleNamespace(content='Compared both periods.')
        day=date(2026,12,14)
        rows=[{'activityId':1,'startTimeLocal':'2026-01-02 10:00:00','activityType':'running','duration':3600,'distance':10000,'averageHR':130},
              {'activityId':2,'startTimeLocal':'2026-10-02 10:00:00','activityType':'running','duration':3600,'distance':10000,'averageHR':130}]
        tool=ActivityTools(lambda *_:rows,lambda *_:True,lambda rows,*_:rows,as_of=day,max_hr=175,correction_factor=1.12)
        settings={'model':'test','thinking':False,'num_ctx':32768,'keep_alive':'2m','agent_mode':'react','agent_rounds':3,'agent_calls':6,'agent_minutes':10}
        modules={'langchain_ollama':types.SimpleNamespace(ChatOllama=Fake),'langsmith':types.SimpleNamespace(tracing_context=lambda **kw:nullcontext())}
        with patch.dict(sys.modules,modules):
            coach=KillianCoach()
            events=list(coach.analyse(account='TEST',day=day,health={'date':day.isoformat(),'numbers':{}},fetch_activities=lambda *_:[],fetch_calendar=lambda _:{'errors':[],'days':[]},settings=settings,question='Compare training',research=False,coaching=False,activity_tools=tool))
            self.assertEqual(len(inputs),3)
            self.assertEqual(inputs[1]['observations'][0]['result']['calendar_days'],151)
            self.assertEqual(len(inputs[2]['observations']),2)
            self.assertEqual(len(outputs[0]['activity_tool_results']),2)
            self.assertEqual(outputs[0]['investigation']['stop_reason'],'model_finished')
            self.assertEqual(outputs[0]['activity_tool_results'][0]['result']['total']['weekly_normalized']['duration_min'],2.78)
            self.assertEqual(events[-1]['result']['text'],'Compared both periods.')
            self.assertTrue(all({s['function']['name'] for s in schema}=={'search_activities','summarize_activity_history'} for schema in schemas_seen))
            schemas_seen.clear()
            list(coach.ask_without_personal_context(day=day,question='Generic question',system_prompt=None,research=False,coaching=False,settings=settings))
            self.assertFalse(schemas_seen)
            self.assertIsNone(outputs[-1]['personal_context'])

if __name__=='__main__': unittest.main()
