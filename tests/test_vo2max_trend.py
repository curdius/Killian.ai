"""Regression and date/filter semantics for the all-results trend."""
from killian.activities.activity_vo2max import effective_vo2max, effective_vo2max_trend


def run(day, index=1, distance=8000, **kwargs):
    return dict(activityId=index, activityName=f'Run {index}', activityType='running',
                startTimeLocal=f'2026-09-{day:02d} 10:00:00', distance=distance,
                duration=3000, averageHR=135, elevationGain=0, elevationLoss=0, **kwargs)


def test_all_points_use_grid_formula_and_real_dates():
    rows = [run(i, i, 8000 + 50*i) for i in range(1, 29)]
    rows += [dict(run(1, 29), activityType='trail_running'), dict(run(2, 30), averageHR=None), dict(run(3, 31), startTimeLocal='invalid')]
    result = effective_vo2max_trend(list(reversed(rows)), 175, 1.12)
    assert result['matching_count'] == 31
    assert len(result['points']) == 28  # beyond the grid's 20-row page
    assert result['missing_estimate'] == 2 and result['missing_date'] == 1
    for point, row in zip(result['points'], rows):
        assert point['name'] == row['activityName']
        assert point['value'] == round(effective_vo2max(row, 175, 1.12)['value'], 2)
    assert result['trend'][0]['date'] == '2026-09-01'
    assert result['trend'][1]['date'] == '2026-09-28'
    assert result['trend'][1]['value'] > result['trend'][0]['value']


def test_regression_respects_elapsed_days_not_point_index():
    rows = [run(1, 1, 7000), run(2, 2, 10000), run(30, 3, 7500)]
    result = effective_vo2max_trend(rows, 175)
    ys = [p['value'] for p in result['points']]
    xs = [0, 1, 29]
    mx, my = sum(xs)/3, sum(ys)/3
    slope = sum((x-mx)*(y-my) for x,y in zip(xs,ys))/sum((x-mx)**2 for x in xs)
    assert result['trend'] == [{'date':'2026-09-01','value':round(my-slope*mx,4)},
                               {'date':'2026-09-30','value':round(my+slope*(29-mx),4)}]


def test_missing_hrmax_empty_and_single_date():
    assert effective_vo2max_trend([run(1)], None)['points'] == []
    assert effective_vo2max_trend([], 175)['trend'] == []
    assert effective_vo2max_trend([run(1)], 175)['trend'] == []
    same = effective_vo2max_trend([run(1),run(1,2,9000)], 175)
    assert len(same['points']) == 2 and same['trend'] == []


def test_gmt_fallback_is_swiss_date():
    row = dict(run(1), startTimeLocal=None, startTimeGMT='2026-09-01T23:30:00Z')
    assert effective_vo2max_trend([row], 175)['points'][0]['date'] == '2026-09-02'
