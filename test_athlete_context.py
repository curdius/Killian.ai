"""Offline regression tests: Garmin profile allowlist, caching and LLM context."""
import ast
import json
import unittest
from contextlib import nullcontext
from datetime import date
from pathlib import Path
from unittest.mock import patch
from jinja2 import Environment
from athlete_context import AthleteCache, normalize
from killian_coach import KillianCoach, ASK_SYSTEM
from test_ask_killian import FakeLLM, SETTINGS

DAY = date(2026, 12, 13)
RAW = {
    'age': [{'chronologicalAge': 51, 'fitnessAge': 44}],
    'profile': {'displayName': 'PRIVATE', 'availableTrainingDays': ['MONDAY'], 'preferredLongTrainingDays': ['SUNDAY']},
    'zones': [{'sport': 'DEFAULT', 'maxHeartRateUsed': 175, 'restingHeartRateUsed': 50,
               'zone1Floor': 100, 'zone2Floor': 130, 'zone3Floor': 140,
               'zone4Floor': 150, 'zone5Floor': 161, 'lactateThresholdHeartRateUsed': 155,
               'trainingMethod': 'BPM', 'restingHrAutoUpdateUsed': False},
              {'sport': 'RUNNING', 'zone1Floor': 110, 'zone2Floor': 131}],
    'weight': {'dailyWeightSummaries': [{'calendarDate': '2026-12-12', 'latestWeight': {'weight': 69500, 'bodyFat': 10.2}}]},
    'vo2': [{'generic': {'calendarDate': '2026-12-12', 'vo2MaxPreciseValue': 54.4},
             'cycling': {'calendarDate': '2026-12-12', 'vo2MaxValue': 62}}],
}

class Client:
    def get_heart_rate_zones(self): return RAW['zones']
    def get_fitness_age(self, day): return RAW['age']
    def get_user_profile_settings(self): return RAW['profile']
    def get_weight_measurements(self, start, end): return RAW['weight']
    def get_daily_vo2_max(self, start, end): return RAW['vo2']

class AthleteTests(unittest.TestCase):
    def test_normalization(self):
        profile = normalize(RAW, DAY)
        self.assertEqual(profile['chronological_age_years'], 51)
        self.assertIsNone(profile['height_cm'])
        self.assertEqual(profile['body_composition']['weight_kg'], 69.5)
        self.assertEqual(profile['running_vo2max']['value_ml_kg_min'], 54.4)
        self.assertEqual(profile['sport_hr_zones'][0]['zone_ranges_bpm']['Z2'], [130, 139])
        self.assertNotIn('zone_ranges_bpm', profile['sport_hr_zones'][1])
        self.assertNotIn('lactate', json.dumps(profile).lower())
        self.assertNotIn('PRIVATE', json.dumps(profile))
        self.assertNotIn('cycling', json.dumps(profile))

    def test_cache_isolation_refresh_and_copy(self):
        cache = AthleteCache(); calls = []
        def client():
            calls.append(1); return nullcontext(Client())
        first = cache.get('A', DAY, client)
        first['chronological_age_years'] = 99
        self.assertEqual(cache.get('A', DAY, client)['chronological_age_years'], 51)
        self.assertEqual(len(calls), 1)
        cache.get('B', DAY, client); cache.get('A', DAY, client, refresh=True)
        self.assertEqual(len(calls), 3)
        cache.get('A', date(2026,12,14), client)
        self.assertEqual(len(calls), 4)

    def test_partial_failure(self):
        class Partial(Client):
            def get_weight_measurements(self, *args): raise RuntimeError('private data')
        result = AthleteCache().get('A', DAY, lambda:nullcontext(Partial()))
        self.assertIsNone(result['body_composition'])
        self.assertEqual(result['unavailable_requests'], ['weight'])
        self.assertEqual(result['chronological_age_years'], 51)

    def test_both_modes_use_profile_and_guard(self):
        FakeLLM.calls=[]
        coach=KillianCoach()
        profile=normalize(RAW, DAY)
        with patch.dict(__import__('sys').modules, {
            'langchain_ollama':__import__('types').SimpleNamespace(ChatOllama=FakeLLM),
            'langsmith':__import__('types').SimpleNamespace(tracing_context=lambda **kw:nullcontext())}):
            for question in (None, 'Should I do intervals?'):
                list(coach.analyse(account='TEST',day=DAY,health={'date':DAY.isoformat(),'numbers':{}},
                    fetch_activities=lambda *_:[],fetch_calendar=lambda _:{'errors':[],'days':[]},
                    athlete_profile=profile,settings=SETTINGS,question=question,system_prompt='Custom prompt',research=False,refresh=True))
        answers=[v for k,v in FakeLLM.calls if k=='answer']
        self.assertEqual(len(answers),2)
        for messages in answers:
            self.assertIn('Do not extrapolate individual activity performance', messages[0][1])
            context=json.loads(messages[1][1])['personal_context']
            self.assertEqual(context['athlete_profile'],profile)
            self.assertIn('Whole-session totals',context['activity_data_granularity'])

    def test_panel_template(self):
        tree=ast.parse(Path(__file__).with_name('app.py').read_text())
        template=next(n.value.value for n in ast.walk(tree) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='TEMPLATE' for t in n.targets))
        env=Environment(autoescape=True); env.parse(template)
        panel=template[template.index('{% if athlete %}'):template.index('<nav class="view-tabs"')]
        macro=next(line.strip() for line in template.splitlines() if '{% macro metric(value,' in line)
        result=env.from_string(macro+panel).render(athlete=normalize(RAW, DAY)|{'fetched_at':'19:00'},athlete_refresh_url='/refresh')
        self.assertIn('69.50 kg',result)
        self.assertIn('130–139',result)
        self.assertIn('Refresh athlete data',result)

if __name__=='__main__': unittest.main()
