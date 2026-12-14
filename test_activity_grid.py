"""Render the real activity-grid Jinja markup; catch missing or shifted cells."""
import ast
import re
import unittest
from html.parser import HTMLParser
from pathlib import Path
from jinja2 import Environment
from activity_feedback import feedback
from activity_vo2max import effective_vo2max, display_estimate

SOURCE = Path(__file__).with_name('app.py').read_text()
TREE = ast.parse(SOURCE)
TEMPLATE = next(n.value.value for n in TREE.body if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == 'TEMPLATE' for t in n.targets))


def render_grid(items):
    # Use the production presentation adapter and actual template fragment,
    # without starting Flask or authenticating to Garmin.
    names = {'_rows', '_format_distance', '_format_duration', '_session_type', '_type_name', '_terrain'}
    nodes = [n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name in names]
    ns = {'Any': object, 're': re, 'display_estimate': display_estimate, 'feedback': feedback}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), '<activity-rows>', 'exec'), ns)
    rows = ns['_rows'](items)
    macro = re.search(r'{% macro terrain_icon.*?{%- endmacro %}', TEMPLATE, re.S).group()
    start = TEMPLATE.index('  {% if rows %}\n  <div id="activity-grid-controls"')
    end = TEMPLATE.index('  {% if rows %}<p class="muted">Eff.', start)
    return Environment(autoescape=True).from_string(macro + TEMPLATE[start:end]).render(
        rows=rows, sort_by='date', direction='desc', sort_url=lambda field: '#'+field,
        url_for=lambda *args, **kwargs: '#workout', searched=True, error=None)


class TableParser(HTMLParser):
    def __init__(self):
        super().__init__(); self.rows = []; self.row = None; self.cell = None
    def handle_starttag(self, tag, attrs):
        if tag == 'tr': self.row = []
        elif tag in ('td','th'): self.cell = []
    def handle_data(self, data):
        if self.cell is not None: self.cell.append(data)
    def handle_endtag(self, tag):
        if tag in ('td','th') and self.cell is not None:
            self.row.append(''.join(self.cell).strip()); self.cell = None
        elif tag == 'tr' and self.row is not None:
            self.rows.append(self.row); self.row = None


class ActivityGridTests(unittest.TestCase):
    def test_real_rendered_grid_cell_alignment(self):
        base = dict(activityId=25280342157, activityName='Easy run', activityType='running',
                    distance=8010, duration=2723, averageHR=124.44, elevationGain=20,
                    elevationLoss=20, calories=538, directWorkoutRpe=30, directWorkoutFeel=75)
        base['_effective_vo2max'] = effective_vo2max(base, 175, 1.12)
        strength = dict(activityId=25355019445, activityName='Strength', activityType='strength_training',
                        duration=2620, averageHR=97, calories=260)
        missing = dict(base, activityId=3, averageHR=None, _effective_vo2max=None)
        parser = TableParser(); parser.feed(render_grid([base, strength, missing]))
        header, run, lift, absent = parser.rows
        self.assertEqual(len(header), 15)
        self.assertEqual(header[-6:], ['Calories', 'Avg HR', 'Eff. VO₂max', 'RPE', 'Feeling', 'ID'])
        for row in (run, lift, absent): self.assertEqual(len(row), len(header))
        self.assertEqual(run[-6:], ['538', '124.44', '58.78', '3/10', 'Strong', '25280342157'])
        self.assertEqual(lift[-6:], ['260', '97', '—', '—', '—', '25355019445'])
        self.assertEqual(absent[-5:], ['—', '—', '3/10', 'Strong', '3'])

    def test_trail_vo2_is_blank_with_exclusion_reason(self):
        trail = dict(activityId=10, activityType='trail_running', activityName='Mountain run',
                     distance=10000, duration=3600, averageHR=130, elevationGain=500,
                     elevationLoss=500, directWorkoutRpe=60, directWorkoutFeel=75)
        trail['_effective_vo2max'] = effective_vo2max(trail,175,1.12)
        html = render_grid([trail])
        parser = TableParser(); parser.feed(html)
        self.assertEqual(parser.rows[1][-4:], ['—','6/10','Strong','10'])
        self.assertIn('Trail running excluded from Effective VO2max',html)

    def test_empty_results_have_no_scroll_controls(self):
        html = render_grid([])
        self.assertNotIn('id="activity-grid-controls"', html)
        self.assertIn('No activities matched your filters.', html)


if __name__ == '__main__': unittest.main()
