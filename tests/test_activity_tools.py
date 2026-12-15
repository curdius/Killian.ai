"""Offline regression tests: shared grid cache and bounded agent activity search."""
import ast
import json
import math
import sys
import types
import unittest
from collections import OrderedDict
from contextlib import nullcontext
from datetime import date
from hashlib import sha256
from pathlib import Path
from threading import RLock
from unittest.mock import patch
from killian.tools.activity_tools import ActivityTools
from killian.agent.killian_coach import KillianCoach
from killian.activities.activity_vo2max import effective_vo2max

# Use the actual grid functions without starting Flask or authenticating.
TREE=ast.parse((Path(__file__).resolve().parents[1] / 'killian/web/routes.py').read_text())
NAMES={'_number','_in_range','_type_name','_activity_sort_value','_sort_activities','_cached_activity_summaries','_workout_names','_add_activity_workouts','_resolve_activity_workouts'}

def grid_namespace():
    nodes=[n for n in TREE.body if isinstance(n,ast.FunctionDef) and n.name in NAMES]
    ns={'Any':object,'GarminPersonalApiClient':object,'WORKOUT_CACHE_SIZE':2048,'_workout_cache':{},'app':types.SimpleNamespace(logger=types.SimpleNamespace(warning=lambda *_:None)),'math':math,'sha256':sha256,'NUMERIC_SORT_FIELDS':{'distance':'distance','elevation':'elevationGain'},'API_SORT_FIELDS':{'date':'startLocal','name':'name'},'SEARCH_CACHE_SIZE':3,'SEARCH_CACHE_TTL':900,'_search_lock':RLock(),'_search_cache':OrderedDict()}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),'<grid-helpers>','exec'),ns)
    return ns

DAY=date(2025,12,14)
ARGS={'start_date':'2025-12-01','end_date':'2025-12-14'}

def row(i, **kw):
    return {'activityId':i,'startTimeLocal':f'2025-12-{i:02d} 10:00:00','activityType':'running','activityName':'Easy run','distance':i*1000,'duration':3600,'averageHR':130,'elevationGain':20,'elevationLoss':20,**kw}

class ActivityTests(unittest.TestCase):
    def setUp(self):
        self.ns=grid_namespace(); self.calls=[]
        self.rows=[row(i) for i in range(1,12)]+[row(12,activityType='trail_running',workoutName='Uphill threshold')]
        def read(*args): self.calls.append(args); return self.rows
        self.tool=ActivityTools(read,self.ns['_in_range'],self.ns['_sort_activities'],as_of=DAY,max_hr=175,correction_factor=1.12)

    def test_global_sort_and_totals_before_limit(self):
        result=self.tool.execute('search_activities',ARGS|{'sort_by':'distance','limit':2})
        self.assertEqual(result['status'],'ok'); self.assertEqual(result['matching_count'],12)
        self.assertEqual(result['returned_count'],2); self.assertTrue(result['truncated'])
        self.assertEqual([a['activity_id'] for a in result['activities']],['12','11'])
        self.assertEqual(result['total']['distance_km'],78)
        self.assertEqual(result['by_sport']['trail_running']['sessions'],1)
        self.assertNotIn('_effective_vo2max', self.rows[0])

    def test_filters_and_vo2(self):
        result=self.tool.execute('search_activities',ARGS|{'min_distance_km':8,'max_distance_km':11,'sort_by':'effective_vo2max','sort_direction':'asc'})
        self.assertEqual(result['matching_count'],4)
        vals=[a['effective_vo2max'] for a in result['activities']]
        self.assertEqual(vals,sorted(vals))
        self.assertAlmostEqual(vals[0],effective_vo2max(self.rows[7],175,1.12)['value'],places=2)
        def resolve(rows):
            for item in rows:
                item['_workout_display'] = 'Uphill threshold' if item['activityId'] == 12 else 'Unavailable'
        self.tool.resolve_workouts=resolve
        result=self.tool.execute('search_activities',ARGS|{'workout':'threshold'})
        self.assertEqual(result['matching_count'],1)
        self.assertEqual(result['unknown_workout_names_before_workout_filter'],11)

    def test_full_workout_substring_filter_before_limit_and_cache(self):
        # Full endpoint names may differ from both truncated summary fields.
        # A match past character 120 and past the first 20 activities must survive.
        from datetime import timedelta
        long_name='Mountain session ' + 'x'*130 + ' Z4 uphill'
        self.rows=[row(1, activityId=i, startTimeLocal=(DAY-timedelta(days=i)).isoformat()+' 10:00:00',
                       activityName='Z4 misleading title', workoutName='truncated…',
                       _workout_display='Z4 unverified display') for i in range(1, 41)]
        self.rows[0]['workoutName']='Z4 misleading summary'
        names={1:[{'workoutName':'Easy run'}], 23:[{'workoutName':long_name}],
               31:[{'workoutName':'Warmup'}, {'workoutName':'UPHILL z4 3x12min'}],
               37:[{'workoutName':'Lower Body Strength'}]}
        calls=[]; opens=[]
        def read_workout(i):
            calls.append(i); return names.get(i, [])
        def open_client(key):
            opens.append(key); return nullcontext(types.SimpleNamespace(get_activity_workouts=read_workout))
        self.ns['_open_activity_client']=open_client
        self.tool.resolve_workouts=lambda rows:self.ns['_resolve_activity_workouts'](rows,'A')
        args={'start_date':'2025-06-14','end_date':'2025-12-14'}
        # Unfiltered requests never fetch the workout endpoint.
        self.tool.execute('summarize_activity_history',args)
        self.assertEqual(calls,[])
        result=self.tool.execute('search_activities',args|{'workout_contains':'z4','limit':1})
        self.assertEqual(result['status'],'ok'); self.assertEqual(result['matching_count'],2)
        self.assertEqual(result['returned_count'],1); self.assertTrue(result['truncated'])
        self.assertEqual(result['activities'][0]['workout'],long_name)
        self.assertEqual(result['workout_lookup']['candidate_activities'],40)
        self.assertEqual(result['workout_lookup']['with_linked_workout_name'],4)
        self.assertEqual(result['workout_lookup']['without_linked_workout'],36)
        self.assertTrue(result['workout_lookup']['complete']); self.assertFalse(result['partial'])
        self.assertEqual(calls,list(range(1,41)))
        lower=self.tool.execute('search_activities',args|{'workout_contains':' LOWER BODY '})
        self.assertEqual([a['activity_id'] for a in lower['activities']],['37'])
        hist=self.tool.execute('summarize_activity_history',args|{'workout':'Z4','group_by':'month'})
        self.assertEqual(hist['total']['sessions'],2); self.assertTrue(hist['workout_lookup']['complete'])
        self.assertEqual(sum(p['total']['sessions'] for p in hist['periods']),2)
        self.assertEqual(opens,['A']); self.assertEqual(len(calls),40)
        self.assertEqual(self.rows[22]['_workout_display'],'Z4 unverified display')
        # Cache isolation: another account must resolve its own linked names.
        self.tool.resolve_workouts=lambda rows:self.ns['_resolve_activity_workouts'](rows,'B')
        self.tool.execute('search_activities',args|{'workout_contains':'z4'})
        self.assertEqual(opens,['A','B']); self.assertEqual(len(calls),80)

    def test_workout_lookup_failures_are_not_negative_matches(self):
        class GarminError(Exception):
            def __init__(self,status): self.response=types.SimpleNamespace(status_code=status)
        self.rows=[row(i,workoutName='z4 unverified') for i in range(1,7)]
        calls=[]
        def get_workouts(i):
            calls.append(i)
            if i==1: return [{'workoutName':'Z4'}]
            if i==2: return []
            if i==3: return [{'workoutName':None}]
            if i==4: raise GarminError(404)
            if i==5: raise GarminError(429)
            self.fail('Do not continue after rate limiting')
        self.ns['_open_activity_client']=lambda _:nullcontext(types.SimpleNamespace(get_activity_workouts=get_workouts))
        self.tool.resolve_workouts=lambda rows:self.ns['_resolve_activity_workouts'](rows,'A')
        result=self.tool.execute('search_activities',ARGS|{'workout_contains':'z4'})
        self.assertEqual(result['matching_count'],1); self.assertTrue(result['partial'])
        self.assertEqual(result['workout_lookup']['unresolved'],4)
        self.assertEqual(result['workout_lookup']['without_linked_workout'],1)
        self.assertFalse(result['workout_lookup']['complete']); self.assertEqual(calls,[1,2,3,4,5])
        self.assertEqual(len(self.ns['_workout_cache']),2)
        # Retry unresolved entries only; authentication failure preserves cached matches.
        def auth_fail(_): raise RuntimeError('private credential')
        self.ns['_open_activity_client']=auth_fail
        result=self.tool.execute('search_activities',ARGS|{'workout_contains':'z4'})
        self.assertEqual(result['matching_count'],1); self.assertTrue(result['partial'])
        self.assertNotIn('private credential',str(result))
        self.assertEqual(result['workout_lookup']['unresolved'],4)

    def test_garmin_empty_placeholder_is_no_linked_workout(self):
        parse = self.ns['_workout_names']
        placeholder = {'workoutName': '', 'manufacturer': '', 'sport': 'GENERIC', 'steps': []}
        for payload in (None, [], [placeholder], [dict(placeholder, workoutName=None, steps=None)]):
            with self.subTest(payload=payload):
                self.assertEqual(parse(payload), '—')
        self.assertEqual(parse([placeholder, {'workoutName': 'Uphill Z4'}]), 'Uphill Z4')
        for payload in ([{'workoutName': None}], [dict(placeholder, steps=[{'intensity': 'ACTIVE'}])],
                        [dict(placeholder, workoutId=42)], [dict(placeholder, manufacturer='GARMIN')],
                        {'error': 'unexpected response'}):
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    parse(payload)

    def test_placeholder_is_cached_and_ordinary_activity_remains_available(self):
        from killian.agent.killian_coach import activity_record
        from tests.test_activity_grid import render_grid, TableParser
        placeholder = {'workoutName': '', 'manufacturer': '', 'sport': 'GENERIC', 'steps': []}
        self.rows = [row(1, activityName='Easy run'), row(2, activityName='Lower body Strength'),
                     row(3, activityName='Threshold')]
        calls = []
        def read_workout(i):
            calls.append(i)
            return [{'workoutName': 'Uphill Z4'}] if i == 3 else [placeholder]
        client = types.SimpleNamespace(get_activity_workouts=read_workout)
        self.ns['_open_activity_client'] = lambda _: nullcontext(client)
        self.tool.resolve_workouts = lambda rows: self.ns['_resolve_activity_workouts'](rows, 'A')
        # The same parser and cache are used by the activity grid and the agent.
        self.ns['_add_activity_workouts'](client, 'A', self.rows)
        self.assertEqual([a['_workout_display'] for a in self.rows], ['—', '—', 'Uphill Z4'])
        parser = TableParser(); parser.feed(render_grid(self.rows))
        self.assertEqual([r[4] for r in parser.rows[1:]], ['—', '—', 'Uphill Z4'])
        result = self.tool.execute('search_activities', ARGS | {'workout_contains': 'z4'})
        self.assertEqual(result['matching_count'], 1)
        self.assertEqual(result['workout_lookup']['without_linked_workout'], 2)
        self.assertTrue(result['workout_lookup']['complete'])
        self.assertFalse(result['partial'])
        result = self.tool.execute('search_activities', ARGS | {'activity_contains': 'lower body'})
        self.assertEqual(result['matching_count'], 1)
        self.assertIsNone(result['activities'][0]['workout'])
        self.assertEqual(result['activities'][0]['workout_status'], 'no_linked_workout')
        self.assertNotIn('workout', activity_record(self.rows[1]))
        self.assertEqual(activity_record(self.rows[1])['workout_status'], 'no_linked_workout')
        self.assertEqual(calls, [1, 2, 3])

    def test_activity_contains_uses_titles_without_workout_lookups(self):
        self.rows=[row(1,activityName='Strength: Lower Body',workoutName=None),
                   row(2,activityName='LOWER BODY session',workoutName=''),
                   row(3,activityName='Upper Body',workoutName='Lower Body'),
                   row(4,activityName='x'*130+' Lower Body',workoutName=None)]
        def unexpected_lookup(_):
            self.fail('An activity-title filter must not resolve linked workouts')
        self.tool.resolve_workouts=unexpected_lookup
        for tool in ('search_activities','summarize_activity_history'):
            result=self.tool.execute(tool,ARGS|{'activity_contains':' lower BODY '})
            self.assertEqual(result['status'],'ok')
            self.assertEqual(result['matching_count'],3)
            self.assertNotIn('workout_lookup',result)
            self.assertEqual(result['activity_contains'],'lower BODY')
        self.assertEqual(self.tool.execute('search_activities',ARGS|{'name':'lower body'})['matching_count'],3)
        self.assertEqual(self.tool.execute('search_activities',ARGS|{'name':'upper','activity_contains':'lower'})['status'],'invalid_arguments')
        self.assertEqual(self.tool.execute('search_activities',ARGS|{'activity_contains':False})['status'],'invalid_arguments')
        for schema in self.tool.schemas():
            self.assertIn('activity_contains',schema['function']['parameters']['properties'])

    def test_workout_filter_schema_and_validation(self):
        for schema in self.tool.schemas():
            props=schema['function']['parameters']['properties']
            desc=props['workout_contains']['description']
            for text in ('case-insensitive','substring','FULL','not the activity title','z4','lower body'):
                self.assertIn(text,desc)
            self.assertIn('workout_contains',schema['function']['description'])
        for invalid in ({'workout_contains':' '},{'workout_contains':False},
                        {'workout_contains':'z4','workout':'lower body'}):
            self.assertEqual(self.tool.execute('search_activities',ARGS|invalid)['status'],'invalid_arguments')
        self.assertEqual(self.calls,[])
        # No resolver means unknown, even when a summary happens to match.
        result=self.tool.execute('search_activities',ARGS|{'workout_contains':'threshold'})
        self.assertEqual(result['matching_count'],0); self.assertTrue(result['partial'])
        self.assertEqual(result['workout_lookup']['unresolved'],12)

    def test_validation_and_errors(self):
        for invalid in ({'end_date':'2025-12-15'},{'start_date':'2020-01-01'},{'limit':0},{'sort_by':'invalid'},{'min_distance_km':True},{'url':'secret'},{'min_distance_km':5,'max_distance_km':2}):
            self.assertEqual(self.tool.execute('search_activities',ARGS|invalid)['status'],'invalid_arguments')
        self.assertEqual(self.calls,[])
        def fail(*_): raise RuntimeError('private credential')
        self.tool.read=fail
        result=self.tool.execute('search_activities',ARGS)
        self.assertEqual(result['status'],'unavailable'); self.assertNotIn('private credential',str(result))

    def test_large_limits_normalization_and_feedback_budget(self):
        from datetime import timedelta
        self.rows = [row(1) | {'activityId':i+1, 'startTimeLocal': (DAY-timedelta(days=i//3)).isoformat()+' 10:00:00'} for i in range(540)]
        self.tool.read=lambda *_:self.rows
        feedback_calls=[]
        self.tool.enrich_feedback=lambda rows: feedback_calls.append(len(rows)) or rows
        args={'start_date':'2025-01-01','end_date':'2025-12-14'}
        result=self.tool.execute('search_activities',args|{'limit':50,'sport':None})
        self.assertEqual(result['status'],'ok'); self.assertEqual(result['returned_count'],50)
        self.assertEqual(result['matching_count'],540)
        result=self.tool.execute('search_activities',args|{'limit':999})
        self.assertEqual(result['requested_limit'],999); self.assertEqual(result['applied_limit'],500)
        self.assertEqual(result['returned_count'],500); self.assertTrue(result['truncated'])
        self.assertEqual(feedback_calls,[20,20])
        self.assertIn('limit',self.tool.execute('search_activities',args|{'limit':-1})['reason'])

    def test_two_month_history(self):
        self.rows=[row(1, startTimeLocal='2025-10-20 10:00:00', directWorkoutRpe=30, directWorkoutFeel=75),
                   row(2, startTimeLocal='2025-11-20 10:00:00', directWorkoutRpe=20, directWorkoutFeel=0),
                   row(3, activityType='trail_running'),row(4,activityType='strength_training',distance=None)]
        self.tool.enrich_feedback=lambda _:self.fail('History should not retrieve details')
        args={'start_date':'2025-10-14','end_date':'2025-12-14'}
        result=self.tool.execute('summarize_activity_history',args)
        self.assertEqual(result['status'],'ok'); self.assertEqual(result['matching_count'],4)
        a,b=result['periods']; self.assertEqual(a['end_date'],'2025-11-13'); self.assertEqual(b['start_date'],'2025-11-14')
        self.assertEqual([a['calendar_days'],b['calendar_days']],[31,31])
        self.assertEqual([a['total']['sessions'],b['total']['sessions']],[1,3])
        self.assertEqual(b['by_sport']['running']['mean_rpe'],2)
        self.assertEqual(b['by_sport']['running']['feel_counts'],{'Very weak':1})
        self.assertEqual(b['by_sport']['trail_running']['unflagged_effective_vo2max_n'],0)
        self.assertIsNone(b['by_sport']['strength_training']['mean_rpe'])
        self.assertNotIn('activities',result)
        monthly=self.tool.execute('summarize_activity_history',args|{'group_by':'month'})
        self.assertEqual([p['calendar_days'] for p in monthly['periods']],[18,30,14])
        self.assertEqual(sum(p['total']['sessions'] for p in monthly['periods']),4)
        weekly=self.tool.execute('summarize_activity_history',args|{'group_by':'week'})
        self.assertEqual(len(weekly['periods']),9); self.assertTrue(any(p['total']['sessions']==0 for p in weekly['periods']))
        self.assertEqual(sum(p['calendar_days'] for p in weekly['periods']),62)

    def test_trail_vo2_excluded_in_detail_sort_and_history(self):
        road = row(1, distance=10000, duration=3600)
        trail = row(2, activityType={'typeKey':'trail_running'}, distance=20000,
                    duration=3600, directWorkoutRpe=60, directWorkoutFeel=75)
        self.tool.read = lambda *_: [trail, road]
        for direction in ('asc','desc'):
            result = self.tool.execute('search_activities', ARGS | {
                'sort_by':'effective_vo2max', 'sort_direction':direction})
            self.assertEqual(result['status'],'ok')
            self.assertEqual([r['activity_id'] for r in result['activities']], ['1','2'])
            trail_detail = result['activities'][1]
            self.assertNotIn('effective_vo2max', trail_detail)
            self.assertIn('excluded', trail_detail['effective_vo2max_excluded_reason'])
            self.assertEqual(trail_detail['rpe'],6)
        result = self.tool.execute('summarize_activity_history', ARGS)
        for summary in (result, result['periods'][0]):
            trail_stats = summary['by_sport']['trail_running']
            self.assertEqual(trail_stats['effective_vo2max_n'],0)
            self.assertEqual(trail_stats['unflagged_effective_vo2max_n'],0)
            self.assertEqual(trail_stats['effective_vo2max_trail_excluded_n'],1)
            self.assertIsNone(trail_stats['effective_vo2max_median'])
            self.assertIsNone(trail_stats['unflagged_effective_vo2max_median'])
            self.assertEqual(trail_stats['distance_km'],20)
            self.assertEqual(trail_stats['mean_rpe'],6)
            self.assertEqual(trail_stats['feel_counts'],{'Strong':1})
            self.assertEqual(summary['total']['sessions'],2)
            self.assertEqual(summary['by_sport']['running']['effective_vo2max_n'],1)

    def test_full_year_history(self):
        self.tool.read=lambda *_:[]
        result=self.tool.execute('summarize_activity_history',{'start_date':'2024-12-15','end_date':'2025-12-14','group_by':'month'})
        self.assertEqual(result['status'],'ok'); self.assertEqual(sum(p['calendar_days'] for p in result['periods']),365)
        self.assertEqual(len(result['periods']),13)
        self.assertEqual(result['total']['sessions'],0)
        self.assertEqual(self.tool.execute('summarize_activity_history',{'start_date':'2024-12-13','end_date':'2025-12-14'})['status'],'invalid_arguments')

    def test_shared_cache_ttl_refresh_and_account(self):
        now=[10]; calls=[]; ns=self.ns
        ns['monotonic']=lambda:now[0]; ns['_open_activity_client']=lambda k:nullcontext(k)
        def fetch(client,**kw): calls.append((client,kw)); return self.rows
        ns['_fetch_all_activities']=fetch
        fn=ns['_cached_activity_summaries']; params=ARGS|{'api_key':'A','activity_type':''}
        self.assertIs(fn(**params),fn(**params,sort_by='name'))
        self.assertEqual(len(calls),1)
        fn(**(params|{'api_key':'B'})); self.assertEqual(len(calls),2)
        fn(**params,refresh=True); self.assertEqual(len(calls),3)
        now[0]+=901; fn(**params); self.assertEqual(len(calls),4)

    def test_agent_only_injects_records_after_tool_call(self):
        calls=[]
        class Fake:
            def __init__(self,**kw): pass
            def bind_tools(self,schemas): calls.append(('schemas',schemas)); return self
            def invoke(self,messages):
                calls.append(('plan',messages))
                return types.SimpleNamespace(tool_calls=[{'name':'search_activities','args':ARGS|{'limit':2}}])
            def stream(self,messages):
                calls.append(('answer',messages)); yield types.SimpleNamespace(content='Done.')
        modules={'langchain_ollama':types.SimpleNamespace(ChatOllama=Fake),'langsmith':types.SimpleNamespace(tracing_context=lambda **kw:nullcontext())}
        settings={'model':'test','reasoning':'off','thinking':False,'num_ctx':8192,'keep_alive':'2m'}
        coach=KillianCoach()
        with patch.dict(sys.modules,modules):
            events=list(coach.analyse(account='TEST',day=DAY,health={'date':DAY.isoformat(),'numbers':{}},fetch_activities=lambda *_:self.rows,fetch_calendar=lambda _:{'errors':[],'days':[]},settings=settings,question='Find past activities',research=False,coaching=False,activity_tools=self.tool))
            plan=json.loads(next(v for k,v in calls if k=='plan')[1][1])['personal_context']
            answer=json.loads(next(v for k,v in calls if k=='answer')[1][1])
            self.assertNotIn('activities',plan); self.assertNotIn('activities',answer['personal_context'])
            self.assertIn('computed_training_windows',plan)
            self.assertEqual(plan['computed_training_windows']['previous_30_days']['total']['sessions'],12)
            self.assertEqual(answer['activity_tool_results'][0]['result']['returned_count'],2)
            self.assertEqual(events[-1]['result']['activities_in_prompt'],0)
            calls.clear()
            def trend_invoke(self,messages):
                calls.append(('plan',messages))
                return types.SimpleNamespace(tool_calls=[{'name':'summarize_activity_history','args':ARGS|{'group_by':'week'}}])
            Fake.invoke=trend_invoke
            events=list(coach.analyse(account='TEST',day=DAY,health={'date':DAY.isoformat(),'numbers':{}},fetch_activities=lambda *_:self.rows,fetch_calendar=lambda _:{'errors':[],'days':[]},settings=settings,question='Fitness evolution',research=False,coaching=False,activity_tools=self.tool))
            answer=json.loads(next(v for k,v in calls if k=='answer')[1][1])
            self.assertEqual(answer['activity_tool_results'][0]['result']['group_by'],'week')
            self.assertEqual(len(answer['activity_tool_results'][0]['result']['periods']),2)
            trace=next(e for e in events if e.get('stage')=='tool_call' and e.get('message')=='summarize_activity_history')
            self.assertEqual(trace['data']['group_by'],'week')
            calls.clear()
            list(coach.ask_without_personal_context(day=DAY,question='Generic question',system_prompt=None,research=False,settings=settings,coaching=False))
            self.assertFalse(any(k=='schemas' for k,v in calls))
            self.assertEqual(json.loads(calls[-1][1][1][1])['activity_tool_results'],[])

    def test_empty_and_missing_data(self):
        self.tool.read=lambda *_:[row(1,startTimeLocal=None),row(2,distance=None,averageHR=None)]
        result=self.tool.execute('search_activities',ARGS)
        self.assertEqual(result['excluded_missing_dates'],1)
        self.assertEqual(result['total']['distance_km_missing_sessions'],1)
        self.assertIsNone(result['activities'][0]['avg_hr_bpm'])
        self.assertNotIn('effective_vo2max',result['activities'][0])

if __name__=='__main__': unittest.main()
