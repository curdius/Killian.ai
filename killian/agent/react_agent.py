"""Bounded ReAct-style investigation: reason (select), act, observe, repeat.

This host-side loop uses native tool selection but sends explicit structured
observations on the next invocation. No private reasoning is recorded. It is
request-local and independent of LangGraph, Flask and any particular model.
"""
import json
from time import monotonic


def packed(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), sort_keys=True)


def fit_observation(result, remaining):
    """Keep evidence within a soft character budget, never silently slice JSON.

    Preserve full-match aggregates when trimming detail samples or period lists.
    Character counts are a conservative heuristic, NOT an Ollama token count.
    """
    if len(packed(result)) <= remaining:
        return result
    trimmed = dict(result)
    for field in ('activities', 'periods', 'days'):
        if isinstance(trimmed.get(field), list):
            rows = trimmed[field]
            trimmed[field] = []
            trimmed['agent_context_truncated'] = True
            trimmed[field + '_original_count'] = len(rows)
            trimmed[field + '_included_count'] = 0
            if field == 'activities':
                trimmed['returned_count'] = 0
                trimmed['truncated'] = True
                # Coverage no longer describes the visible rows.
                trimmed.pop('feedback_coverage', None)
            for row in rows:
                trimmed[field].append(row)
                trimmed[field + '_included_count'] += 1
                if field == 'activities':
                    trimmed['returned_count'] = len(trimmed[field])
                if len(packed(trimmed)) > remaining:
                    trimmed[field].pop()
                    trimmed[field + '_included_count'] -= 1
                    if field == 'activities':
                        trimmed['returned_count'] = len(trimmed[field])
                    break
            if len(packed(trimmed)) <= remaining:
                return trimmed
    return {'status':'context_budget', 'reason':'Result too large for remaining evidence budget. Request a smaller date range, fewer details or narrower filter.'}


def investigate(*, select, execute, initial, allowed, rounds, max_calls,
                seconds, context_chars, clock=monotonic):
    """Generator yields public trace events; returns observations + stop reason.

    select receives prior observations, including failures; execute is the only
    path to tools. Limits count attempted calls, including rejected duplicates.
    The deadline is cooperative: an in-flight tool/model call is not interrupted.
    """
    deadline = clock() + seconds
    observations, seen = [], set()
    attempts = 0
    reason = 'round_limit'
    for round_no in range(1, rounds + 1):
        if clock() >= deadline:
            reason = 'time_budget'; break
        if attempts >= max_calls:
            reason = 'tool_call_limit'; break
        yield {'type':'trace','stage':'decision','message':f'ReAct investigation round {round_no}/{rounds}; {attempts}/{max_calls} tool attempts used.', 'data':{'round':round_no,'remaining_calls':max_calls-attempts}}
        try:
            response = yield from select(initial, observations, round_no, max_calls-attempts)
        except Exception:
            reason = 'planner_error'
            yield {'type':'trace','stage':'warning','message':'Investigation planner failed; synthesizing available evidence.'}
            break
        calls = getattr(response, 'tool_calls', []) or []
        if not calls:
            if getattr(response, 'invalid_tool_calls', []):
                reason = 'invalid_tool_calls'
                yield {'type':'trace','stage':'warning','message':'Model produced an unparseable tool call; no action executed.'}
            else:
                reason = 'model_finished'
            break
        new_actions = 0
        for call in calls:
            if attempts >= max_calls:
                reason = 'tool_call_limit'; break
            if clock() >= deadline:
                reason = 'time_budget'; break
            attempts += 1
            name = call.get('name') if isinstance(call,dict) else None
            args = call.get('args') if isinstance(call,dict) else None
            # Never execute tools outside the request's permission allowlist.
            if not isinstance(name,str) or name not in allowed or not isinstance(args,dict):
                safe_name = name if isinstance(name,str) and name in allowed else 'unavailable_tool'
                result = {'status':'invalid_arguments','reason':'Choose an enabled tool with object arguments.'}
                args = {}
            else:
                safe_name = name
                signature = packed([name,args])
                if signature in seen:
                    result = {'status':'duplicate_call','reason':'Identical request already attempted. Use the previous observation or change the arguments.'}
                else:
                    seen.add(signature)
                    new_actions += 1
                    result = yield from execute(name,args)
            # Keep only the host-approved arguments in model-visible observations.
            # Raw rejected arguments are unnecessary and may contain private data.
            obs = {'tool':safe_name,'result':result}
            remaining = max(0,context_chars-len(packed(observations))-len(packed({'tool':safe_name,'result':{}}))-256)
            obs['result'] = fit_observation(result, remaining)
            if obs['result'] != result:
                yield {'type':'trace','stage':'warning','message':f'{safe_name}: observation reduced to fit agent evidence budget.', 'data':{'status':obs['result'].get('status'),'included_activities':obs['result'].get('activities_included_count'),'included_periods':obs['result'].get('periods_included_count'),'included_days':obs['result'].get('days_included_count')}}
            observations.append(obs)
            if result.get('status') == 'duplicate_call' or safe_name == 'unavailable_tool':
                yield {'type':'trace','stage':'tool_result','message':f'{safe_name}: {result["status"]}', 'data':result}
            if len(packed(observations)) >= context_chars:
                reason = 'context_budget'; break
        if reason in ('tool_call_limit','time_budget','context_budget'):
            break
        if not new_actions and all(o['result'].get('status')=='duplicate_call' for o in observations[-min(len(calls),attempts):]):
            reason = 'repeated_calls'; break
        if attempts >= max_calls:
            reason = 'tool_call_limit'; break
    yield {'type':'trace','stage':'decision','message':f'ReAct investigation ended: {reason}; {attempts} tool attempts. Proceed to final synthesis.', 'data':{'stop_reason':reason,'attempts':attempts,'observations':len(observations)}}
    return observations, reason
