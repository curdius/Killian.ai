"""Read-only, bounded activity search for Killian. No credentials or URLs in schemas.

The host injects its cached Garmin reader and the grid's filter/sort functions.
The model supplies query parameters only; Python computes full-match totals
before limiting the detail records returned to the model.
"""
from datetime import date, datetime, timedelta
from collections import defaultdict, Counter
from statistics import median, mean
from killian.context.training_context import activity_start, sport, totals, number, TZ
from killian.activities.activity_vo2max import effective_vo2max, display_estimate, sport_key, TRAIL_VO2MAX_EXCLUSION
from killian.activities.activity_feedback import feedback

MAX_DAYS = 366
MAX_ROWS = 500
MAX_FEEDBACK_DETAIL_ROWS = 20
GROUPS = ('halves', 'month', 'week')
SPORTS = {'all':'', 'running':'running', 'trail_running':'running/trail_running',
          'cycling':'cycling', 'swimming':'swimming', 'fitness_equipment':'fitness_equipment',
          'strength_training':'fitness_equipment/strength_training', 'elliptical':'fitness_equipment/elliptical',
          'stair_climbing':'fitness_equipment/stair_climbing'}
SORTS = ('date','name','sport','workout','distance','elevation','effective_vo2max')
BOUNDS = ('min_distance_km','max_distance_km','min_elevation_m','max_elevation_m')

def compact(value, limit=120):
    return ' '.join(str(value or '').split())[:limit]

class ActivityTools:
    def __init__(self, read, in_range, sort, *, as_of, max_hr=None, correction_factor=1.0, enrich_feedback=None, resolve_workouts=None):
        self.read, self.in_range, self.sort = read, in_range, sort
        self.as_of, self.max_hr, self.factor = as_of, max_hr, correction_factor
        self.enrich_feedback = enrich_feedback
        self.resolve_workouts = resolve_workouts

    def schemas(self):
        props = {'start_date':{'type':'string','description':'First local date YYYY-MM-DD, inclusive'},
                 'end_date':{'type':'string','description':'Last local date YYYY-MM-DD, inclusive, not after assessment date'},
                 'sport':{'type':'string','enum':list(SPORTS),'description':'Default all; running includes trail running'},
                 'activity_contains':{'type':'string','description':'Case-insensitive literal substring anywhere in the recorded Garmin ACTIVITY title (activityName), e.g. lower body matches Lower Body Strength. Use for user-named sessions, including strength training with no linked workout. No linked-workout lookup needed.'},
                 'name':{'type':'string','description':'Legacy alias for activity_contains; prefer activity_contains.'},
                 'workout_contains':{'type':'string','description':'Optional case-insensitive literal substring anywhere in the FULL linked Garmin structured workout name (not the activity title). Example: z4 matches Uphill Z4 3x12min; lower body matches Lower Body Strength. Retrieves missing full names before filtering across the entire date range. Not an exact match, regex or HR-zone filter.'},
                 'workout':{'type':'string','description':'Legacy alias for workout_contains; prefer workout_contains. Same case-insensitive full linked workout name substring search.'},
                 'sort_by':{'type':'string','enum':list(SORTS)},
                 'sort_direction':{'type':'string','enum':['asc','desc']},
                 'limit':{'type':'integer','minimum':1,'maximum':MAX_ROWS,'description':'Default 20. Up to 500 detail rows; larger requests are capped. Prefer the history summary tool for trends to avoid large prompts.'}}
        props.update({k:{'type':'number','minimum':0} for k in BOUNDS})
        # Both tools use the same read/filter pipeline. The history tool returns
        # deterministic period aggregates instead of hundreds of session records.
        trend_props = {k:v for k,v in props.items() if k not in ('sort_by','sort_direction','limit')}
        trend_props['group_by'] = {'type':'string','enum':list(GROUPS), 'description':'Default halves: two near-equal chronological periods; month: calendar months; week: consecutive 7-day periods from start date.'}
        def schema(name, description, parameters):
            return {'type':'function','function':{'name':name,'description':description,'parameters':{'type':'object','properties':parameters,'required':['start_date','end_date'],'additionalProperties':False}}}
        return [schema('search_activities', 'Search completed Garmin activities for up to 366 inclusive days. Prefer for recent (up to 30 days) activity examples or specific historical records. Full-match totals plus up to 500 sorted whole-session records, not intervals. Use activity_contains for a substring in the recorded activity title (e.g. lower body for named strength sessions), or workout_contains for a substring in the full linked workout name (e.g. z4), even for older activities. Choose the field that actually holds the name; if both filters are supplied both must match. For before/after recovery comparisons request individual session dates with a sufficiently large limit; check lookup coverage and truncation. For long-term evolution prefer summarize_activity_history, which returns period statistics without loading all records into the model.', props),
                schema('summarize_activity_history', 'Compare activity history over up to 366 inclusive days, especially fitness evolution, training volume, aerobic efficiency and workload trends beyond 30 days. Returns full-match chronological period totals by sport, qualified local VO2max statistics excluding trail running and available summary-level subjective ratings, no individual rows. Use activity_contains to aggregate recorded activity titles containing a substring (e.g. lower body), or workout_contains to aggregate full linked workout names containing a substring (e.g. z4). If both are supplied both must match. Default halves is suitable for two-month comparisons; choose month for annual trends.', trend_props)]

    def execute(self, name, args):
        schemas = {s['function']['name']:s['function']['parameters']['properties'] for s in self.schemas()}
        if name not in schemas:
            return {'status':'unavailable','reason':'Tool not enabled.'}
        history = name == 'summarize_activity_history'
        # Normalize harmless model deviations without asking the LLM to retry.
        try:
            if not isinstance(args, dict): raise ValueError('Arguments must be an object.')
            unknown = set(args)-set(schemas[name])
            if unknown: raise ValueError('Unsupported parameter(s): '+', '.join(sorted(unknown)))
            args = {k:v for k,v in args.items() if v is not None}
            def parse_day(key):
                try:
                    d = date.fromisoformat(args[key])
                    if d.isoformat() != args[key]: raise ValueError()
                    return d
                except (KeyError, ValueError, TypeError):
                    raise ValueError(f'{key} must be an inclusive YYYY-MM-DD date.') from None
            first,last = (parse_day(k) for k in ('start_date','end_date'))
            if first.year<1900 or not 1 <= (last-first).days+1 <= MAX_DAYS: raise ValueError('Date range must contain 1–366 inclusive days.')
            if last>self.as_of: raise ValueError(f'end_date must be on or before {self.as_of.isoformat()}.')
            kind = args.get('sport','all'); order = args.get('sort_by','date'); direction=args.get('sort_direction','desc')
            if isinstance(kind,str): kind=kind.strip().lower().replace(' ','_').replace('-','_')
            if not isinstance(kind,str) or kind not in SPORTS: raise ValueError('sport must be one of: '+', '.join(SPORTS))
            if order not in SORTS: raise ValueError('sort_by must be one of: '+', '.join(SORTS))
            if direction not in ('asc','desc'): raise ValueError('sort_direction must be asc or desc.')
            group_by = args.get('group_by','halves')
            if group_by not in GROUPS: raise ValueError('group_by must be halves, month or week.')
            requested_limit = args.get('limit',20)
            if isinstance(requested_limit,str) and requested_limit.isascii() and requested_limit.isdigit() and len(requested_limit)<=10: requested_limit=int(requested_limit)
            if type(requested_limit) is float and requested_limit.is_integer(): requested_limit=int(requested_limit)
            if type(requested_limit) is not int or requested_limit<1: raise ValueError('limit must be a positive integer.')
            limit=min(requested_limit,MAX_ROWS)
            for k in ('name','activity_contains','workout','workout_contains'):
                if k in args and (not isinstance(args[k],str) or not args[k].strip() or len(args[k])>120): raise ValueError(f'{k} must be non-empty text of at most 120 characters.')
            # Keep the old parameter compatible, but expose an unambiguous name
            # for natural-language "includes/contains" queries.
            activity_filter = args.get('activity_contains', args.get('name'))
            if 'activity_contains' in args and 'name' in args and args['activity_contains'].strip().casefold() != args['name'].strip().casefold():
                raise ValueError('Use activity_contains or its alias name, not conflicting values.')
            activity_filter = activity_filter.strip() if activity_filter is not None else None
            workout_filter = args.get('workout_contains', args.get('workout'))
            if 'workout_contains' in args and 'workout' in args and args['workout_contains'].strip().casefold() != args['workout'].strip().casefold():
                raise ValueError('Use workout_contains or its alias workout, not conflicting values.')
            workout_filter = workout_filter.strip() if workout_filter is not None else None
            bounds=[]
            for k in BOUNDS:
                v=args.get(k)
                if k in args and (type(v) not in (int,float) or number(v) is None): raise ValueError(f'{k} must be a finite non-negative number.')
                bounds.append(v)
            for i in (0,2):
                low,high = bounds[i:i+2]
                if low is not None and high is not None and low>high: raise ValueError(f'{BOUNDS[i]} cannot exceed {BOUNDS[i+1]}.')
        except (ValueError,KeyError,TypeError,OverflowError) as exc:
            return {'status':'invalid_arguments','reason':str(exc) if isinstance(exc,ValueError) else 'Invalid parameter type.'}
        result={'start_date':first.isoformat(),'end_date':last.isoformat(),'sport_filter':kind,'sort_by':order,'sort_direction':direction}
        if activity_filter is not None:
            result['activity_contains'] = activity_filter
        try:
            raw=self.read(first,last,SPORTS[kind])
            if not isinstance(raw,list): raise ValueError()
            candidates=[]; rows=[]; missing_dates=0; unknown_workouts=0
            now=datetime.now(TZ)
            for item in raw:
                if not isinstance(item,dict): raise ValueError()
                stamp=activity_start(item)
                if stamp is None:
                    missing_dates+=1; continue
                if not first<=stamp.date()<=last or stamp>now: continue
                if not self.in_range(item.get('distance'),tuple(bounds[:2]),1000) or not self.in_range(item.get('elevationGain'),tuple(bounds[2:])): continue
                if activity_filter is not None and activity_filter.casefold() not in str(item.get('activityName') or '').casefold(): continue
                candidates.append(dict(item))

            # Resolve full linked names BEFORE filtering, sorting or taking the
            # detail limit. Never use a summary title as a match for this filter.
            coverage = {}
            if workout_filter is not None:
                if self.resolve_workouts is not None and candidates:
                    self.resolve_workouts(candidates)
                else:
                    for row in candidates:
                        row['_workout_display'] = 'Unavailable'
                known, no_link, unresolved = 0, 0, 0
                for row in candidates:
                    workout = row.get('_workout_display')
                    if workout == '—':
                        no_link += 1
                    elif not isinstance(workout, str) or not workout.strip() or workout == 'Unavailable':
                        unresolved += 1
                    else:
                        known += 1
                        if workout_filter.casefold() in workout.casefold():
                            rows.append(row)
                unknown_workouts = unresolved
                coverage = {'workout_contains':workout_filter,
                    'workout_lookup':{'source':'Full linked Garmin workout names (not activity titles)',
                        'candidate_activities':len(candidates),'with_linked_workout_name':known,
                        'without_linked_workout':no_link,'unresolved':unresolved,
                        'complete':unresolved == 0 and missing_dates == 0},
                    'partial':unresolved > 0 or missing_dates > 0}
            else:
                # Ordinary searches keep their cheap summary-only behavior.
                rows = candidates
                for row in rows:
                    workout=row.get('_workout_display') or row.get('workoutName')
                    if workout in (None,'','Unavailable'):
                        unknown_workouts+=1
                    row['_workout_display']=workout
            if order=='effective_vo2max':
                for row in rows:
                    row['_effective_vo2max']=effective_vo2max(row,self.max_hr,self.factor)
            if history:
                return result | self._history(rows, first, last, group_by, now) | coverage | {
                    'status':'ok', 'matching_count':len(rows), 'excluded_missing_dates':missing_dates,
                    'unknown_workout_names_before_workout_filter':unknown_workouts}
            # The complete filtered set is sorted before truncating; aggregates
            # describe all matching records rather than only the displayed sample.
            ordered=self.sort(rows,order,direction)
            groups=defaultdict(list)
            for row in rows: groups[sport(row)].append(row)
            details=[]
            # Fetch detail-only ratings for the bounded sample, not every match.
            selected = ordered[:limit]
            if self.enrich_feedback is not None:
                selected = self.enrich_feedback(selected[:MAX_FEEDBACK_DETAIL_ROWS]) + selected[MAX_FEEDBACK_DETAIL_ROWS:]
            for row in selected:
                estimate=row.get('_effective_vo2max') or effective_vo2max(row,self.max_hr,self.factor)
                val,_,caution=display_estimate(estimate,row)
                record={'activity_id':str(row.get('activityId') or ''), 'start':activity_start(row).isoformat(), 'sport':sport(row), 'name':compact(row.get('activityName')), 'workout':(row.get('_workout_display') if workout_filter is not None else compact(row.get('_workout_display'))) if row.get('_workout_display') not in (None,'','—','Unavailable') else None}
                for source,key,scale,precision in [('duration','duration_min',60,1),('distance','distance_km',1000,2),('elevationGain','gain_m',1,0),('elevationLoss','loss_m',1,0),('averageHR','avg_hr_bpm',1,1)]:
                    n=number(row.get(source)); record[key]=round(n/scale,precision) if n is not None else None
                if row.get('_workout_display') == '—':
                    record['workout_status'] = 'no_linked_workout'
                elif row.get('_workout_display') == 'Unavailable':
                    record['workout_status'] = 'lookup_unavailable'
                record.update(feedback(row))
                if row.get('_feedback_unavailable'): record['feedback_lookup_unavailable'] = True
                if val!='—': record.update(effective_vo2max=float(val), effective_vo2max_caution=caution)
                elif sport_key(row) == 'trail_running':
                    record['effective_vo2max_excluded_reason'] = TRAIL_VO2MAX_EXCLUSION
                details.append(record)
            return result | coverage | {'status':'ok','requested_limit':requested_limit,'applied_limit':limit,'matching_count':len(rows),'returned_count':len(details),'truncated':len(rows)>len(details),'total':totals(rows),'by_sport':{k:totals(v) for k,v in sorted(groups.items())},'activities':details,'feedback_coverage':{'returned_with_rpe':sum(a['rpe'] is not None for a in details),'returned_with_feel':sum(a['feel'] is not None for a in details),'scope':'returned sample only','detail_lookup_max_rows':MAX_FEEDBACK_DETAIL_ROWS},'excluded_missing_dates':missing_dates,'unknown_workout_names_before_workout_filter':unknown_workouts,'notes':'Totals cover all matches in the inclusive dates, not weekly averages. activity_contains matches the recorded activity title independently of linked workout names. When workout_contains (or workout) is supplied, matching uses full linked workout names before the row limit. Check workout_lookup.complete and unresolved: partial results may omit matching activities; no linked workout is different from a failed lookup. Without that filter, workout names are summary/cache only. A null workout with workout_status=no_linked_workout means Garmin returned no linked workout; lookup_unavailable means the lookup failed. Both remain valid completed activities. Whole-session records only, not laps or time in zones. Effective VO2max is a local approximate estimate using current running HRmax and correction factor, not measured fitness; trail running is excluded entirely from this estimate. Compare only similar eligible sessions. Historical selected-day activities are retrospective. RPE is self-reported 1–10; feel is a separate ordinal self-rating. Null means missing or unavailable. Only the first 20 returned rows can receive additional detail lookups; other rows use summary feedback if available. Feedback coverage describes returned rows only; do not infer full-range trends from a truncated sample.'}
        except Exception:
            return result | {'status':'unavailable','reason':'Garmin activity search or processing failed; narrow the range or retry. No complete result available.'}

    def _history(self, rows, first, last, grouping, now):
        """Aggregate every matching summary in disjoint, dated periods.

        Historical aggregates use summaries (full linked names may have been
        resolved before filtering). Report
        sample counts and separate caution-free estimates from flagged ones.
        Neither group establishes physiological fitness or equivalent routes.
        """
        def normalized(items, days):
            # Use full calendar-day denominators including zero-activity days.
            # Missing metrics remain unknown rather than silently becoming zero.
            t = totals(items)
            return t | {'weekly_normalized': {k:round(t[k]*7/days,2) if t[k] is not None else None
                    for k in ('sessions','duration_min','distance_km','gain_m','loss_m')}}
        def stats(items, days):
            estimates, unflagged, efforts, feelings = [], [], [], []
            for row in items:
                est = effective_vo2max(row,self.max_hr,self.factor)
                val,_,caution = display_estimate(est,row)
                if val != '—':
                    estimates.append(est['value'])
                    if not caution: unflagged.append(est['value'])
                rating = feedback(row)
                if rating['rpe'] is not None: efforts.append(rating['rpe'])
                if rating['feel'] is not None: feelings.append(rating['feel'])
            return normalized(items, days) | {
                'effective_vo2max_median':round(median(estimates),2) if estimates else None,
                'effective_vo2max_n':len(estimates),
                'effective_vo2max_trail_excluded_n':sum(sport_key(r)=='trail_running' for r in items),
                'unflagged_effective_vo2max_median':round(median(unflagged),2) if unflagged else None,
                'unflagged_effective_vo2max_n':len(unflagged),
                'mean_rpe':round(mean(efforts),2) if efforts else None, 'rpe_n':len(efforts),
                'feel_counts':dict(Counter(feelings)), 'feel_n':len(feelings)}
        def by_sport(items, days):
            groups=defaultdict(list)
            for row in items: groups[sport(row)].append(row)
            return {k:stats(v, days) for k,v in sorted(groups.items())}
        dated=[(activity_start(r).date(),r) for r in rows]
        periods=[]; start=first
        days=(last-first).days+1
        while start<=last:
            if grouping=='halves':
                end=min(last, first+timedelta(days=max(1,days//2)-1)) if start==first else last
            elif grouping=='week': end=min(last,start+timedelta(days=6))
            else:
                next_month=date(start.year+(start.month==12),start.month%12+1,1)
                end=min(last,next_month-timedelta(days=1))
            items=[r for d,r in dated if start<=d<=end]
            n=(end-start).days+1
            periods.append({'start_date':start.isoformat(),'end_date':end.isoformat(),'calendar_days':n,
                            'includes_incomplete_today':end==now.date(), 'total':normalized(items,n), 'by_sport':by_sport(items,n)})
            start=end+timedelta(days=1)
        return {'group_by':grouping,'calendar_days':days,'includes_incomplete_today':last==now.date(),'total':normalized(rows,days),'by_sport':by_sport(rows,days),'periods':periods,
                'effective_vo2max_parameters':{'current_running_max_hr':self.max_hr,'correction_factor':self.factor},
                'feedback_scope':'All matching list summaries only; no additional detail lookups. Missing ratings are unknown, not zero.',
                'notes':'Periods are disjoint and include empty periods. Use calendar_days when comparing unequal periods; today may be incomplete. Totals are raw; weekly_normalized fields are per 7 calendar days, including inactive days and any incomplete today. Missing values remain null. Trail running is excluded from all local Effective VO2max statistics, including flagged medians; its other training metrics remain included. A null median is not zero fitness. Compare eligible sport-specific local effective VO2max medians and sample sizes cautiously; even unflagged sessions are not necessarily comparable in route or effort. Garmin profile VO2max is a separate current estimate, not a historical series. No lap data or HR zone durations. RPE and feeling describe available subjective ratings only. Missing distance for strength is normal. If workout_contains was requested, check workout_lookup.complete before treating counts as exhaustive; otherwise workout names are summary/cache only.'}
