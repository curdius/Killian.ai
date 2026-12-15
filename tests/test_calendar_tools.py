"""Offline tool contract and orchestration tests; no private calendar or LLM calls."""
from datetime import date, timedelta
import json
import sys
import types
import unittest
from unittest.mock import patch
from contextlib import nullcontext
from killian.tools.calendar_tools import CalendarTools
from killian.agent.killian_coach import KillianCoach


class CalendarTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.tools = CalendarTools(self.reader, allow_google=True)

    def reader(self, monday, source):
        self.calls.append((monday, source))
        return {'errors': [], 'days': [{'day': monday + timedelta(days=i), 'events': [
            {'source': source, 'time': '09:00–10:00', 'title': 'Private title', 'location': 'Private location', 'description': 'Private description'},
            {'source': source, 'time': '11:00–12:00', 'transparent': True},
            {'source': source, 'time': '13:00'},
            {'source': source, 'time': 'All day', 'all_day': True},
            {'source': 'other', 'time': '15:00–16:00'}
        ]} for i in range(7)]}

    def test_inclusive_range_crosses_week_boundary(self):
        result = self.tools.execute('get_training_calendar', {'start_date':'2026-12-13','end_date':'2026-12-14'})
        self.assertEqual(self.calls, [(date(2026,12,7),'garmin'),(date(2026,12,14),'garmin')])
        self.assertEqual({r['date'] for r in result['planned_workouts']}, {'2026-12-13','2026-12-14'})
        self.assertEqual(result['count'],8)
        self.assertIn('Private title', str(result))

    def test_google_minimized(self):
        result = self.tools.execute('get_calendar_availability', {'start_date':'2026-12-14','end_date':'2026-12-14'})
        self.assertEqual(result['busy_slots'], [{'date':'2026-12-14','time':'All day','all_day':True}, {'date':'2026-12-14','time':'09:00–10:00','all_day':False}])
        for word in ['Private title','Private location','Private description']:
            self.assertNotIn(word, json.dumps(result))

    def test_opt_in_and_invalid_ranges_do_not_read_feeds(self):
        tools = CalendarTools(self.reader)
        self.assertEqual(len(tools.schemas()),1)
        self.assertEqual(tools.execute('get_calendar_availability', {})['status'],'unavailable')
        for args in [{'start_date':'2026-12-01','end_date':'2027-01-01'}, {'start_date':'2026-12-14','end_date':'2026-12-13'}, {'start_date':'2026-12-14','end_date':'2026-12-14','url':'https://example.com'}, {'start_date':'20261214','end_date':'2026-12-14'}]:
            self.assertEqual(tools.execute('get_training_calendar', args)['status'],'invalid_range')
        self.assertEqual(self.calls,[])

    def test_feed_error_and_truncation(self):
        def broken(*_): raise RuntimeError('private feed URL')
        result=CalendarTools(broken).execute('get_training_calendar',{'start_date':'2026-12-14','end_date':'2026-12-14'})
        self.assertEqual(result['status'],'unavailable')
        self.assertNotIn('private feed URL',str(result))
        result=self.tools.execute('get_training_calendar',{'start_date':'2026-12-01','end_date':'2026-12-31'})
        self.assertTrue(result['truncated'])
        self.assertEqual(len(result['planned_workouts']),24)

    def test_calendar_only_planner_and_final_payload(self):
        calls=[]
        class LLM:
            def __init__(self,**kwargs): pass
            def bind_tools(self,schemas):
                calls.append(('schemas',schemas)); return self
            def invoke(self,messages):
                calls.append(('plan',messages))
                return types.SimpleNamespace(tool_calls=[{'name':'get_training_calendar','args':{'start_date':'2026-12-14','end_date':'2026-12-15'}}, {'name':'search_pubmed','args':{'topic':'hrv_recovery'}}])
            def stream(self,messages):
                calls.append(('answer',messages)); yield types.SimpleNamespace(content='Review the plan.')
        modules={'langchain_ollama':types.SimpleNamespace(ChatOllama=LLM),'langsmith':types.SimpleNamespace(tracing_context=lambda **kw:nullcontext())}
        coach=KillianCoach()
        def unexpected(*_): raise AssertionError('Scientific tool disabled')
        coach.literature.search=coach.pubmed.search=unexpected
        settings={'model':'qwen3.5:9b','reasoning':'off','thinking':False,'num_ctx':8192,'keep_alive':'2m'}
        with patch.dict(sys.modules,modules):
            events=list(coach._invoke_stream({'date':'2026-12-13'},settings,question='What is planned next week?',research=False,calendar_tools=CalendarTools(self.reader)))
        self.assertEqual([s['function']['name'] for s in calls[0][1]],['get_training_calendar'])
        payload=json.loads(calls[-1][1][1][1])
        self.assertEqual(payload['calendar_tool_results'][0]['tool'],'get_training_calendar')
        self.assertEqual(payload['scientific_evidence'],[])
        self.assertTrue(any(e.get('message')=='get_training_calendar' for e in events))
        self.assertFalse(any(e.get('message')=='search_pubmed' for e in events))

if __name__ == '__main__': unittest.main()
