"""Regression tests for subjective ratings, missing values and cached enrichment."""
import unittest
from contextlib import nullcontext
from killian.activities.activity_feedback import FeedbackCache, feedback
import tests.test_activity_tools as fixtures


class FeedbackTests(unittest.TestCase):
    def test_normalization(self):
        self.assertEqual(feedback({'directWorkoutRpe': 70, 'directWorkoutFeel': 0}), {'rpe': 7, 'feel': 'Very weak'})
        self.assertEqual(feedback({'summaryDTO': {'directWorkoutRpe': 10, 'directWorkoutFeel': 100}}), {'rpe': 1, 'feel': 'Very strong'})
        self.assertEqual(feedback({'directWorkoutRpe': 0, 'directWorkoutFeel': False}), {'rpe': None, 'feel': None})
        self.assertEqual(feedback({'directWorkoutRpe': 7, 'directWorkoutFeel': 13}), {'rpe': None, 'feel': None})
        self.assertEqual(feedback({'directWorkoutRpe': 90, 'summaryDTO': {'directWorkoutRpe': 20, 'directWorkoutFeel': 50}}), {'rpe': 9, 'feel': 'Normal'})

    def test_cache_isolated_and_refreshable(self):
        calls = []; now = [0]
        class Client:
            def get_activity(self, ident):
                calls.append(ident)
                return {'summaryDTO': {'directWorkoutRpe': 40, 'directWorkoutFeel': 0}}
        cache = FeedbackCache(clock=lambda: now[0]); source = [{'activityId': 1}, {'activityId': 2, 'directWorkoutRpe': 50, 'directWorkoutFeel': 100}]
        def enrich(account='A', refresh=False): return cache.enrich(source, account, lambda: nullcontext(Client()), refresh=refresh)
        self.assertEqual(feedback(enrich()[0]), {'rpe': 4, 'feel': 'Very weak'})
        self.assertEqual(calls, [1]); self.assertEqual(source[0], {'activityId': 1})
        enrich(); self.assertEqual(calls, [1]); enrich('B'); self.assertEqual(calls, [1,1])
        enrich(refresh=True); self.assertEqual(len(calls), 3)
        now[0] = 901; enrich(); self.assertEqual(len(calls), 4)

    def test_missing_and_failed_detail(self):
        calls=[]
        class Client:
            def get_activity(self, ident):
                calls.append(ident)
                if ident == 2: raise RuntimeError('private response')
                return {'summaryDTO': {}}
        cache = FeedbackCache()
        def enrich(): return cache.enrich([{'activityId': i} for i in (1,2,3)], 'A', lambda: nullcontext(Client()))
        rows = enrich(); self.assertEqual(calls, [1,2]); self.assertIsNone(feedback(rows[0])['rpe'])
        self.assertTrue(rows[1]['_feedback_unavailable']); self.assertTrue(rows[2]['_feedback_unavailable'])
        enrich(); self.assertEqual(calls, [1,2,2])

    def test_tool_only_enriches_returned_sample(self):
        fixture = fixtures.ActivityTests(); fixture.setUp(); calls=[]
        def enrich(rows):
            calls.extend(r['activityId'] for r in rows)
            return [dict(r, directWorkoutRpe=60, directWorkoutFeel=75) for r in rows]
        fixture.tool.enrich_feedback = enrich
        result = fixture.tool.execute('search_activities', fixtures.ARGS | {'sort_by':'distance','limit':2})
        self.assertEqual(calls, [12,11]); self.assertEqual(result['matching_count'],12)
        self.assertEqual(result['activities'][0]['rpe'],6); self.assertEqual(result['activities'][0]['feel'],'Strong')
        self.assertEqual(result['feedback_coverage']['returned_with_rpe'],2)
        self.assertEqual(result['feedback_coverage']['scope'],'returned sample only')
