"""Offline tests: calibration, missing data, sport isolation and global sorting."""
import ast
import math
from pathlib import Path
import unittest
from jinja2 import Environment
from activity_vo2max import effective_vo2max, running_max_hr, display_estimate

BASE = dict(activityType={'typeKey': 'running'}, distance=8010, duration=2723,
            averageHR=124.44, elevationGain=20, elevationLoss=20)


class EffectiveVO2Tests(unittest.TestCase):
    def test_reference_example(self):
        # The screenshot rounds %HRmax to 71%. 124.44 bpm is an illustrative
        # compatible input, not the measured average HR of the actual run.
        r = effective_vo2max(BASE, 175, 1.12)
        self.assertAlmostEqual(r['unadjusted'], 58.60, delta=.02)
        self.assertAlmostEqual(r['value'], 58.78, delta=.02)
        self.assertEqual(r['elevation_delta_m'], 20)
        self.assertAlmostEqual(r['value'] / effective_vo2max(BASE, 175, 1)['value'], 1.12)

    def test_comparable_runs(self):
        original = effective_vo2max(BASE, 175, 1.12)['value']
        faster = effective_vo2max(dict(BASE, duration=2600), 175, 1.12)['value']
        lower_hr = effective_vo2max(dict(BASE, averageHR=120), 175, 1.12)['value']
        self.assertGreater(faster, original)
        self.assertGreater(lower_hr, original)

    def test_missing_and_invalid(self):
        for activity in (dict(BASE, averageHR=None), dict(BASE, duration=0),
                         dict(BASE, distance=float('nan')), dict(BASE, averageHR=180),
                         dict(BASE, activityType='cycling'), dict(BASE, activityType='strength_training')):
            self.assertIsNone(effective_vo2max(activity, 175, 1.12)['value'])
        self.assertIsNone(effective_vo2max(BASE, None)['value'])
        r = effective_vo2max(dict(BASE, elevationLoss=None), 175, 1.12)
        self.assertEqual(r['value'], r['unadjusted'])
        self.assertTrue(display_estimate(r, BASE)[2])

    def test_sport_specific_hr_and_warnings(self):
        profile = {'sport_hr_zones': [{'sport':'DEFAULT','max_hr_bpm':170},
                   {'sport':'CYCLING','max_hr_bpm':178},{'sport':'RUNNING','max_hr_bpm':175}]}
        self.assertEqual(running_max_hr(profile), 175)
        self.assertEqual(running_max_hr({'sport_hr_zones': profile['sport_hr_zones'][:2]}), 170)
        self.assertIsNone(running_max_hr({'sport_hr_zones': profile['sport_hr_zones'][1:2]}))
        trail = dict(BASE, activityType='trail_running', elevationGain=1000, elevationLoss=1000)
        self.assertIsNone(effective_vo2max(trail, 175)['value'])
        text, reason, caution = display_estimate(effective_vo2max(trail, 175), trail)
        self.assertEqual(text, '—')
        self.assertIn('Trail running excluded', reason)
        self.assertFalse(caution)
        intervals = dict(BASE, _workout_display='3x12 threshold')
        self.assertTrue(display_estimate(effective_vo2max(intervals, 175), intervals)[2])

    def test_trail_excluded_even_when_flat_and_fast(self):
        for kind in ('trail_running', {'typeKey':'trail_running'}, 'Trail Running'):
            trail = dict(BASE, activityType=kind, elevationGain=0, elevationLoss=0)
            self.assertIsNone(effective_vo2max(trail, 175, 1.12)['value'])
        self.assertIsNotNone(effective_vo2max(BASE, 175, 1.12)['value'])

    def test_grid_global_sort_and_template(self):
        # Load pure existing sorting functions from the actual app without Flask,
        # Garmin authentication or other optional runtime dependencies.
        tree = ast.parse(Path(__file__).with_name('app.py').read_text())
        names = {'_number','_type_name','_activity_sort_value','_sort_activities'}
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
        namespace = {'math': math, 'Any': object, 'NUMERIC_SORT_FIELDS': {'distance':'distance','elevation':'elevationGain'}}
        exec(compile(ast.Module(body=nodes,type_ignores=[]), '<app-sort>', 'exec'), namespace)
        rows = [dict(BASE, activityId=i, duration=2700+i*10) for i in range(25)]
        rows.append(dict(BASE,activityId=26,averageHR=None))
        for row in rows:
            row['_effective_vo2max'] = effective_vo2max(row,175,1.12)
        order = namespace['_sort_activities'](rows,'effective_vo2max','desc')
        self.assertEqual([r['activityId'] for r in order[:20]],list(range(20)))
        self.assertEqual(order[-1]['activityId'],26)
        self.assertEqual(namespace['_sort_activities'](rows,'effective_vo2max','asc')[-1]['activityId'],26)
        template = next(n.value.value for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='TEMPLATE' for t in n.targets))
        Environment().parse(template)
        self.assertIn("sort_url('effective_vo2max')",template)
        self.assertIn('row.effective_vo2max_detail',template)


if __name__ == '__main__':
    unittest.main()
