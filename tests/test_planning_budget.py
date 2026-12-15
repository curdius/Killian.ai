"""Offline regression tests for ReAct's request-scoped generation budget."""
import unittest
from killian.agent.model_settings import CONTEXTS, OUTPUT_BUDGETS, model_options


class PlanningBudgetTests(unittest.TestCase):
    def settings(self, **overrides):
        return dict(model='ministral-3:8b', thinking=False, num_ctx=32768,
                    keep_alive='2m', num_predict=16384, agent_mode='react') | overrides

    def test_explicit_react_budgets_match_synthesis(self):
        # Every UI choice except Auto must pass through, including -1.
        for model, thinking in [('ministral-3:8b', False), ('qwen3.5:9b', True),
                                ('medgemma2:8b', True), ('other', None)]:
            for context in CONTEXTS:
                for budget in OUTPUT_BUDGETS[1:]:
                    with self.subTest(model=model, context=context, budget=budget):
                        settings = self.settings(model=model, thinking=thinking,
                                                 num_ctx=context, num_predict=budget)
                        self.assertEqual(model_options(settings, planner=True), model_options(settings))
                        self.assertEqual(model_options(settings, planner=True)['num_predict'], budget)

    def test_auto_profiles_and_context_caps(self):
        for model, thinking, expected in [('ministral-3:8b', False, 2048),
                                           ('qwen3.5:9b', True, 4096),
                                           ('medgemma2:8b', True, 8192)]:
            for context in CONTEXTS:
                with self.subTest(model=model, context=context):
                    settings = self.settings(model=model, thinking=thinking,
                                             num_ctx=context, num_predict=0)
                    self.assertEqual(model_options(settings, planner=True), model_options(settings))
                    self.assertEqual(model_options(settings, planner=True)['num_predict'],
                                     min(expected, context // 2))

    def test_single_pass_and_legacy_budgets_unchanged(self):
        for mode in ('single', None):
            for model, thinking, expected in [('ministral-3:8b', False, 900),
                                               ('qwen3.5:9b', True, 4096),
                                               ('medgemma2:8b', True, 8192)]:
                for context in CONTEXTS:
                    for budget in OUTPUT_BUDGETS:
                        with self.subTest(mode=mode, model=model, context=context, budget=budget):
                            settings = self.settings(model=model, thinking=thinking, num_ctx=context,
                                                     num_predict=budget, agent_mode=mode)
                            if mode is None:
                                settings.pop('agent_mode')
                            self.assertEqual(model_options(settings, planner=True)['num_predict'],
                                             min(expected, context // 2))


if __name__ == '__main__':
    unittest.main()
