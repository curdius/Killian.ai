"""Offline tests for the two independent race data sources and daily cache."""
import ast
import json
import tempfile
import unittest
from pathlib import Path
from datetime import date
from contextlib import nullcontext
from jinja2 import Environment
from killian.context.race_context import RaceCache, coach_context, fetch_past, load_goals, years_ago

TODAY = date(2026, 12, 13)
RACE = {'activityId':1,'activityName':'Mountain race','eventType':{'typeKey':'race'},'activityType':{'typeKey':'trail_running'},'startTimeLocal':'2026-10-10 08:00:00','distance':50000,'elevationGain':3000,'elevationLoss':2800,'duration':25200,'elapsedDuration':26000,'comments':[{'comment':'Good legs'}],'description':'Rain'}
GOAL = {'name':'Mountain ultra','date':'2027-07-10','type':'trail_running','distance_km':77,'elevation_gain_m':5000,'priority':'A','notes':'Main objective'}

class Client:
    def __init__(self, fail=False):
        self.calls = []
        self.fail = fail

    def get(self, path, params=None):
        self.calls.append((path, params))
        # Any attempt to call the removed Garmin events endpoint fails this test.
        if 'activitylist' not in path:
            raise AssertionError(path)
        if self.fail:
            raise PermissionError('test')
        return [RACE, {**RACE,'activityId':2,'eventType':{'typeKey':'training'}}] if params['start']==0 else []

class TestRace(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / 'goals.json'
        self.write([GOAL])

    def write(self, data):
        self.path.write_text(json.dumps(data), encoding='utf-8')

    def test_past(self):
        client=Client(); r=fetch_past(client,years_ago(TODAY),TODAY)
        self.assertEqual(len(r),1); self.assertEqual(r[0]['km'],50); self.assertEqual(r[0]['pace_s_km'],504)
        self.assertEqual(r[0]['notes'],'Rain\nGood legs'); self.assertEqual(r[0]['vertical_m_per_km'],60)
        self.assertEqual(client.calls[1][1]['start'],2)
        self.assertEqual(years_ago(date(2024,2,29)),date(2019,2,28))

    def test_goals_units_and_dates(self):
        self.write([GOAL, {**GOAL,'name':'Road race','date':'2027-01-01','type':'road_running','distance_km':42.195,'elevation_gain_m':0}, {**GOAL,'date':'2026-01-01'}])
        rows = load_goals(self.path, TODAY)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]['km'], 42.195)
        self.assertEqual(rows[0]['gain_m'], 0)
        self.assertEqual(rows[1]['gain_m'], 5000)
        self.assertEqual(rows[1]['vertical_m_per_km'],64.9)
        self.assertTrue(rows[1]['primary'])
        self.assertEqual(rows[1]['days_until'], (date(2027,7,10)-TODAY).days)

    def test_invalid_missing_and_empty_goals(self):
        for record in [{**GOAL,'distance_km':0},{**GOAL,'distance_km':True},{**GOAL,'distance_km':'77'},{**GOAL,'elevation_gain_m':-1},{**GOAL,'type':'cycling'},{**GOAL,'date':'2027-02-30'},{**GOAL,'example':'true'}]:
            with self.subTest(record=record):
                self.write([record])
                with self.assertRaises(ValueError): load_goals(self.path,TODAY)
        self.path.write_text('{bad')
        with self.assertRaises(ValueError): load_goals(self.path,TODAY)
        self.path.unlink()
        with self.assertRaises(ValueError): load_goals(self.path,TODAY)
        self.write([])
        self.assertEqual(load_goals(self.path,TODAY),[])

    def test_cache_and_refresh(self):
        c=Client(); cache=RaceCache(); f=lambda:nullcontext(c)
        r=cache.get('a',TODAY,f,goals_path=self.path); calls=len(c.calls)
        self.write([{**GOAL,'distance_km':80}])
        self.assertIs(cache.get('a',TODAY,f,goals_path=self.path),r)
        self.assertEqual(len(c.calls),calls)
        updated=cache.get('a',TODAY,f,goals_path=self.path,refresh=True)
        self.assertEqual(updated['next'][0]['km'],80)
        self.assertGreater(len(c.calls),calls)
        self.assertTrue(all('activitylist' in path for path,_ in c.calls))
        other=self.path.with_name('goals-other_user.json'); other.write_text('[]')
        self.assertEqual(cache.get('b',TODAY,f,goals_path=other)['next'],[])
        self.assertEqual(coach_context(r,TODAY)['upcoming_count'],1)
        self.assertIsNone(coach_context(r,date(2026,10,1))['upcoming_races'])
        self.assertEqual(coach_context(r,date(2026,10,1))['recent_races'],[])

    def test_independent_sources_and_examples(self):
        cache=RaceCache()
        self.write([{**GOAL,'example':True}, {**GOAL,'name':'Actual race','example':False}])
        r=cache.get('a',TODAY,lambda:nullcontext(Client(True)),goals_path=self.path)
        self.assertIsNone(r['past']); self.assertTrue(r['past_error'])
        self.assertEqual(len(r['next']),2)
        self.assertEqual(coach_context(r,TODAY)['upcoming_count'],1)
        self.assertEqual(coach_context(r,TODAY)['upcoming_races'][0]['name'],'Actual race')
        self.path.unlink()
        r=cache.get('a',TODAY,lambda:nullcontext(Client()),goals_path=self.path,refresh=True)
        self.assertIsNone(r['next']); self.assertTrue(r['next_error'])
        self.assertEqual(len(r['past']),1)

    def test_race_panel_template(self):
        # Extract the actual Jinja template without importing Flask
        # or contacting Garmin. Test the changed panel with real normalized rows.
        template = (Path(__file__).resolve().parents[1] / 'killian/web/templates/index.html').read_text()
        env=Environment(autoescape=True)
        env.parse(template)
        panel=template[template.index('  {% if races %}'):template.index('      <div data-settings-content="athlete"')]
        self.write([{**GOAL,'example':True}])
        snapshot=RaceCache().get('a',TODAY,lambda:nullcontext(Client()),goals_path=self.path)
        macro=next(line.strip() for line in template.splitlines() if '{% macro metric(value,' in line)
        html=env.from_string(macro+panel).render(races=snapshot,races_refresh_url='/',race_duration=lambda x:'duration',race_pace=lambda x:'pace')
        for expected in ['Mountain ultra','(example)','goals.json','5000 m','64.9 m','Mountain race']:
            self.assertIn(expected,html)
        self.assertEqual(html.count('<details class="race-panel">'),2)

if __name__=='__main__': unittest.main()
