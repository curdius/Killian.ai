"""Synthetic SDK fixtures and offline agent integration for historical recovery."""
import json
import sys
import types
from contextlib import nullcontext
from datetime import date, timedelta
from unittest.mock import patch

import pytest
from killian.tools.recovery_tools import (RecoveryTools, GarminRecoveryReader, RecoveryCache,
    normalize, METRICS)
from killian.agent.react_agent import fit_observation, packed
from killian.agent.killian_coach import KillianCoach

FIRST = date(2026, 1, 1)
LAST = date(2026, 1, 5)
ARGS = {'start_date':str(FIRST),'end_date':str(LAST)}


@pytest.mark.parametrize('source,raw,expected',[
    ('daily', {'data':[{'calendarDate':'2026-01-01','heartRate':{'restingValue':48},'stress':{'avgLevel':25},'bodyBattery':{'endOfDayValue':17}}]}, {'resting_hr_bpm':48,'daily_stress':25}),
    ('hrv', {'hrvSummaries':[{'calendarDate':'2026-01-01','lastNightAvg':43,'weeklyAvg':50}]}, {'overnight_hrv_ms':43}),
    ('sleep', [{'calendarDate':'2026-01-01','sleepTimeSeconds':27000,'sleepScores':{'overall':{'value':95}},'averageRespirationValue':15}], {'sleep_hours':7.5,'sleep_score':95,'sleep_respiration_per_min':15}),
    ('weight', {'dailyWeightSummaries':[{'summaryDate':'2026-01-01','latestWeight':{'weight':69500},'allWeightMetrics':[{'weight':70000}]}], 'previousDateWeight':{'calendarDate':'2025-12-30','weight':75000}}, {'weight_kg':69.5}),
    ('vo2', [{'generic':{'calendarDate':'2026-01-01','vo2MaxPreciseValue':54.4},'cycling':{'calendarDate':'2026-01-01','vo2MaxValue':60}}], {'running_vo2max':54.4}),
])
def test_normalize(source,raw,expected):
    assert normalize(source,raw,FIRST,LAST)=={FIRST:expected}


def test_missing_and_out_of_range():
    assert normalize('hrv',None,FIRST,LAST)=={}
    assert normalize('hrv',{'hrvSummaries':[{'calendarDate':'2025-12-31','lastNightAvg':40},{'calendarDate':'2026-01-01','lastNightAvg':-1},{'calendarDate':'2026-01-02','lastNightAvg':True}]},FIRST,LAST)=={}
    with pytest.raises(ValueError): normalize('daily',{'unexpected':[]},FIRST,LAST)
    with pytest.raises(ValueError): normalize('hrv',[{'lastNightAvg':40}],FIRST,LAST)


def test_statistics_and_alignment():
    rows={FIRST:{'resting_hr_bpm':50},FIRST+timedelta(days=1):{'resting_hr_bpm':54},LAST:{'resting_hr_bpm':48}}
    tool=RecoveryTools(lambda *_:(rows,[]),as_of=LAST)
    result=tool.execute('summarize_recovery_history',ARGS|{'metric':'resting_hr_bpm'})
    total=result['total']['resting_hr_bpm']
    assert (total['n'],total['missing_days'],total['mean'],total['median'],total['reading_change'])==(3,2,50.67,50,-2)
    assert [p['calendar_days'] for p in result['periods']]==[2,3]  # same split as activity tool
    assert result['periods'][1]['metrics']['resting_hr_bpm']['n']==1
    daily=tool.execute('search_recovery',ARGS|{'metric':'resting_hr_bpm'})
    assert len(daily['days'])==5 and daily['days'][2]['resting_hr_bpm'] is None
    assert daily['status']=='ok'


def test_month_week_boundaries():
    tool=RecoveryTools(lambda *_:({},[]),as_of=date(2026,3,5))
    args={'start_date':'2026-01-30','end_date':'2026-03-05','metric':'overnight_hrv_ms'}
    monthly=tool.execute('summarize_recovery_history',args|{'group_by':'month'})
    assert [p['calendar_days'] for p in monthly['periods']]==[2,28,5]
    weekly=tool.execute('summarize_recovery_history',args|{'group_by':'week'})
    assert sum(p['calendar_days'] for p in weekly['periods'])==35
    assert monthly['status']=='no_data'


@pytest.mark.parametrize('args',[ARGS|{'metric':'bad'},ARGS|{'url':'invalid'},ARGS|{'start_date':'20260101'},ARGS|{'end_date':'2026-01-06'},ARGS|{'start_date':'2025-01-01'},ARGS|{'start_date':{'date':'2026-01-01'}}])
def test_invalid_requests_do_not_fetch(args):
    def read(*_): pytest.fail('Invalid requests must not fetch')
    assert RecoveryTools(read,as_of=LAST).execute('search_recovery',args)['status']=='invalid_arguments'


@pytest.mark.parametrize('name', ['search_recovery', 'summarize_recovery_history'])
@pytest.mark.parametrize('days', [31, 184, 366, 367])
def test_recovery_tools_share_inclusive_date_limit(name, days):
    end = FIRST + timedelta(days=days-1)
    calls = []
    def read(first, last, metrics):
        calls.append((first, last, metrics))
        return {first: {'resting_hr_bpm': 48}, last: {'resting_hr_bpm': 50}}, []
    tool = RecoveryTools(read, as_of=end)
    result = tool.execute(name, {'start_date': str(FIRST), 'end_date': str(end),
                                 'metric': 'resting_hr_bpm'})
    if days > 366:
        assert result['status'] == 'invalid_arguments'
        assert '366' in result['reason'] and not calls
        return
    assert result['status'] == 'ok' and result['calendar_days'] == days
    assert calls == [(FIRST, end, ['resting_hr_bpm'])]
    if name == 'search_recovery':
        assert len(result['days']) == days
        assert result['days'][0] == {'date': str(FIRST), 'resting_hr_bpm': 48}
        assert result['days'][-1] == {'date': str(end), 'resting_hr_bpm': 50}
        assert result['days'][1]['resting_hr_bpm'] is None
    else:
        assert sum(p['calendar_days'] for p in result['periods']) == days


def test_batch_cache_refresh_and_account_isolation():
    calls=[]
    class Client:
        def get_daily_sleep_summaries(self,first,last):
            calls.append((first,last)); return [{'calendarDate':str(first),'sleepTimeSeconds':28800}]
    cache=RecoveryCache()
    end=FIRST+timedelta(days=64)
    def reader(account,refresh=False): return GarminRecoveryReader(lambda:nullcontext(Client()),cache,account,refresh=refresh)
    a=reader('a'); rows,failures=a(FIRST,end,['sleep_hours'])
    assert not failures and len(calls)==3 and len(rows)==3
    assert [(b-a).days+1 for a,b in calls]==[30,30,5]
    a(FIRST,end,['sleep_score']); assert len(calls)==3  # source cache, not metric cache
    reader('b')(FIRST,end,['sleep_hours']); assert len(calls)==6
    fresh=reader('a',True); fresh(FIRST,end,['sleep_hours']); fresh(FIRST,end,['sleep_hours']); assert len(calls)==9


def test_partial_failures_and_rate_limit():
    calls=[]
    class RateLimit(Exception): status_code=429
    class Client:
        def get_daily_summaries(self,*_): calls.append('daily'); return {'data':[{'calendarDate':str(FIRST),'restingHeartRate':50}]}
        def get_daily_hrv_summaries(self,*_): calls.append('hrv'); raise RateLimit('private information must not escape')
        def get_daily_sleep_summaries(self,*_): pytest.fail('Rate limit must stop further network calls')
    reader=GarminRecoveryReader(lambda:nullcontext(Client()),RecoveryCache(),'a')
    result=RecoveryTools(reader,as_of=LAST).execute('search_recovery',ARGS)
    assert calls==['daily','hrv'] and result['status']=='ok' and result['partial']
    assert result['total']['overnight_hrv_ms']['n']==0
    assert result['total']['resting_hr_bpm']['n']==1
    assert 'private information' not in packed(result)
    assert result['failed_ranges'][0]['reason']=='HTTP 429'


def test_trim_preserves_totals_and_marks_missing_detail():
    result={'status':'ok','total':{'n':30},'days':[{'date':str(FIRST),'values':'x'*100} for _ in range(30)]}
    out=fit_observation(result,600)
    assert out['total']==result['total'] and out['agent_context_truncated']
    assert out['days_included_count']==len(out['days'])<30


@pytest.mark.parametrize('mode',['react','single'])
def test_agent_recovery_tools_in_both_modes(mode):
    schemas_seen=[]; outputs=[]; plans=[]; synthesis_instructions=[]
    class Fake:
        def __init__(self,**kw): pass
        def bind_tools(self,schemas): schemas_seen.append(schemas); return self
        def invoke(self,messages):
            plans.append(messages)
            calls=[{'name':'summarize_recovery_history','args':ARGS|{'metric':'resting_hr_bpm'}}] if len(plans)==1 else []
            return types.SimpleNamespace(tool_calls=calls)
        def stream(self,messages):
            synthesis_instructions.append(messages[0][1])
            outputs.append(json.loads(messages[1][1])); yield types.SimpleNamespace(content='Historical comparison.')
    modules={'langchain_ollama':types.SimpleNamespace(ChatOllama=Fake),'langsmith':types.SimpleNamespace(tracing_context=lambda **kw:nullcontext())}
    settings={'model':'test','thinking':False,'num_ctx':32768,'keep_alive':'2m','agent_mode':mode,'agent_rounds':3,'agent_calls':6,'agent_minutes':10}
    tool=RecoveryTools(lambda *_:({FIRST:{'resting_hr_bpm':50}},[]),as_of=LAST)
    with patch.dict(sys.modules,modules):
        coach=KillianCoach()
        events=list(coach.analyse(account='TEST',day=LAST,health={'date':str(LAST),'numbers':{}},fetch_activities=lambda *_:[],fetch_calendar=lambda _:{'errors':[],'days':[]},question='Historical recovery?',research=False,coaching=False,settings=settings,recovery_tools=tool))
        assert events[-1]['type']=='done'
        assert {s['function']['name'] for s in schemas_seen[0]}=={'search_recovery','summarize_recovery_history'}
        assert outputs[0]['recovery_tool_results'][0]['result']['total']['resting_hr_bpm']['mean']==50
        initial=json.loads(plans[0][1][1])
        assert initial['personal_context']['data_scope']['computed_recovery_history']['start_date']==str(LAST-timedelta(days=6))
        assert initial['personal_context']['data_scope']['computed_recovery_history']['end_date']==str(LAST)
        assert initial['historical_data_scope']['historical_recovery']['status']=='not_retrieved'
        final_scope=outputs[0]['historical_data_scope']
        assert final_scope['historical_activities']['status']=='not_retrieved'
        assert final_scope['historical_recovery']['status']=='retrieved'
        assert final_scope['historical_recovery']['results'][0]['granularity']=='period aggregates'
        assert final_scope['historical_recovery']['results'][0]['start_date']==str(FIRST)
        if mode=='react':
            assert json.loads(plans[1][1][1])['historical_data_scope']['historical_recovery']['status']=='retrieved'

        evidence=outputs[0]['recovery_tool_results'][0]['result']
        assert evidence['period_mean_comparison']['metrics']['resting_hr_bpm']['first_period_mean']==50
        assert evidence['period_mean_comparison']['metrics']['resting_hr_bpm']['period_mean_change'] is None
        assert 'period_mean_comparison as the authoritative' in synthesis_instructions[0]
        assert 'training-related explanations require actual activity evidence' in synthesis_instructions[0]
        assert 'request activity evidence for matching dates' in plans[0][0][1]
        if mode=='react': assert len(plans)==2 and json.loads(plans[1][1][1])['observations'][0]['tool']=='summarize_recovery_history'
        schemas_seen.clear()
        list(coach.ask_without_personal_context(day=LAST,question='Generic question',system_prompt=None,research=False,coaching=False,settings=settings))
        assert not schemas_seen and 'recovery_tool_results' not in outputs[-1]


def test_period_mean_comparison_distinguishes_readings_and_means():
    # Reproduce the observed failure: HRV starts and ends higher, but the
    # monthly averages fall. Both facts must be independently available.
    rows={date(2026,9,1):{'overnight_hrv_ms':42,'resting_hr_bpm':48},
          date(2026,9,2):{'overnight_hrv_ms':46.6,'resting_hr_bpm':49.66},
          date(2026,12,14):{'overnight_hrv_ms':35.26,'resting_hr_bpm':54.74},
          date(2026,12,15):{'overnight_hrv_ms':43,'resting_hr_bpm':49}}
    args={'start_date':'2026-09-01','end_date':'2026-12-15','group_by':'month'}
    result=RecoveryTools(lambda *_:(rows,[]),as_of=date(2026,12,15)).execute('summarize_recovery_history',args)
    comparison=result['period_mean_comparison']
    assert comparison['first_period']['start_date']=='2026-09-01'
    assert comparison['last_period']['end_date']=='2026-12-15'
    assert comparison['last_period']['calendar_days']==15
    assert comparison['metrics']['overnight_hrv_ms']=={
        'first_period_mean':44.3,'first_period_n':2,'last_period_mean':39.13,'last_period_n':2,
        'period_mean_change':-5.17,'period_mean_change_pct':-11.67}
    assert comparison['metrics']['resting_hr_bpm']['period_mean_change']==3.04
    total=result['total']['overnight_hrv_ms']
    assert (total['first_reading'],total['last_reading'],total['reading_change'])==(42,43,1)
    assert not {'first','last','change'} & total.keys()
    # Even if periods are trimmed, the boundary means are preserved.
    budget=len(packed({**result,'periods':[]}))+500
    trimmed=fit_observation(result,budget)
    assert trimmed['agent_context_truncated']
    assert trimmed['period_mean_comparison']==comparison
    assert len(trimmed['periods']) < len(result['periods'])


def test_period_comparison_missing_boundary_and_zero_baseline():
    rows={date(2026,1,1):{'daily_stress':0},
          date(2026,2,1):{'weight_kg':69},
          date(2026,3,1):{'daily_stress':20,'weight_kg':70}}
    tool=RecoveryTools(lambda *_:(rows,[]),as_of=date(2026,3,1))
    result=tool.execute('summarize_recovery_history',{'start_date':'2026-01-01','end_date':'2026-03-01','group_by':'month'})
    comp=result['period_mean_comparison']['metrics']
    assert comp['daily_stress']['period_mean_change']==20
    assert comp['daily_stress']['period_mean_change_pct'] is None
    assert comp['weight_kg']['first_period_mean'] is None
    assert comp['weight_kg']['first_period_n']==0
    assert comp['weight_kg']['period_mean_change'] is None
    assert comp['weight_kg']['period_mean_change_pct'] is None
    result=tool.execute('summarize_recovery_history',{'start_date':'2026-01-01','end_date':'2026-01-31','group_by':'month'})
    assert result['period_mean_comparison']=={'status':'insufficient_periods','metrics':{}}
    result=tool.execute('summarize_recovery_history',{'start_date':'2026-01-01','end_date':'2026-03-01','group_by':'month','metric':'overnight_hrv_ms'})
    assert result['period_mean_comparison']['status']=='no_comparable_data'


def test_history_scope_reports_truncated_daily_rows_and_failed_retrieval():
    scope=KillianCoach._history_scope([
        {'tool':'search_recovery','result':{'status':'ok','start_date':'2026-01-01','end_date':'2026-01-05',
          'agent_context_truncated':True,'days':[{'date':'2026-01-01','resting_hr_bpm':48}]}},
        {'tool':'search_activities','result':{'status':'unavailable','start_date':'2026-01-01','end_date':'2026-01-05'}}])
    assert scope['historical_activities']['status']=='attempted_no_successful_result'
    daily=scope['historical_recovery']['results'][0]
    assert daily['granularity']=='daily measurements'
    assert daily['end_date']=='2026-01-05'
    assert daily['last_daily_date_supplied']=='2026-01-01'
    assert daily['daily_rows_supplied']==1 and daily['agent_context_truncated']
