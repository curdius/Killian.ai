"""Local Ollama discovery and request-scoped inference settings (no personal data)."""
from __future__ import annotations
import json
from urllib.request import Request, build_opener, ProxyHandler


BASE = 'http://127.0.0.1:11434'
CONTEXTS = (8192, 16384, 32768)
OUTPUT_BUDGETS = (0, 1024, 2048, 4096, 8192, 16384, -1)  # 0 = Auto; -1 = no explicit cap


# Ollama is a local HTTP service. Discovery only reads model metadata; it never
# loads weights or sends personal data. Disable proxies for these loopback calls.
def ollama(path, payload=None, timeout=8):
    body = None if payload is None else json.dumps(payload).encode()
    req = Request(BASE + path, data=body, headers={'Content-Type': 'application/json'})
    with build_opener(ProxyHandler({})).open(req, timeout=timeout) as response:
        return json.load(response)


# Read installed model names; ignore cloud-backed models to keep health data local.
def local_models():
    result = []
    for item in ollama('/api/tags').get('models', []):
        name = item.get('name') or item.get('model')
        if not isinstance(name, str) or 'cloud' in name.lower() or item.get('remote_host') or item.get('remote_model'):
            continue
        result.append({'name': name, 'size': item.get('size'), 'digest': item.get('digest', '')})
    return result


# Ask Ollama about supported modalities before allowing tool calls or thinking.
def capabilities(name):
    if name not in {m['name'] for m in local_models()}:
        raise ValueError('Select a locally installed model.')
    info = ollama('/api/show', {'model': name})
    if info.get('remote_host') or info.get('remote_model') or 'cloud' in name.lower():
        raise ValueError('Cloud models are not permitted for private Garmin data.')
    caps = info.get('capabilities')
    if not isinstance(caps, list) or 'completion' not in caps or 'tools' not in caps:
        raise ValueError('Select a local text-generation model with tool calling support.')
    return {'name': name, 'thinking': 'thinking' in caps, 'tools': True}


# Treat browser configuration as untrusted input and validate it on the server.
def resolve_settings(raw, default_model):
    if not isinstance(raw, dict):
        raise ValueError('Invalid model settings.')
    name = raw.get('model') or default_model
    mode = raw.get('reasoning', 'auto')
    ctx = raw.get('num_ctx', 16384)
    if not isinstance(name, str) or mode not in ('auto', 'off', 'on') or type(ctx) is not int or ctx not in CONTEXTS:
        raise ValueError('Invalid model, thinking mode or context window.')
    output = raw.get('num_predict', 0)
    if type(output) is not int or output not in OUTPUT_BUDGETS:
        raise ValueError('Invalid generation token budget.')
    keep = raw.get('keep_alive', '2m')
    if keep not in ('0', '2m', '5m', '15m', '-1'):
        raise ValueError('Invalid model retention setting.')
    agent_mode = raw.get('agent_mode', 'single')
    rounds = raw.get('agent_rounds', 3)
    calls = raw.get('agent_calls', 6)
    minutes = raw.get('agent_minutes', 10)
    if agent_mode not in ('single', 'react') or type(rounds) is not int or rounds not in (1,2,3,5) or type(calls) is not int or calls not in (2,4,6,10) or type(minutes) is not int or minutes not in (5,10,20):
        raise ValueError('Invalid agent mode or investigation budget.')
    cap = capabilities(name)
    if mode == 'on' and not cap['thinking']:
        raise ValueError('Ollama does not advertise thinking support for this model.')
    # Auto: enable thinking on supported models; omit the API flag for other models.
    thinking = (mode != 'off') if cap['thinking'] else None
    return {'model': name, 'reasoning': mode, 'thinking': thinking, 'num_ctx': ctx, 'keep_alive': keep, 'num_predict': output, 'agent_mode': agent_mode, 'agent_rounds': rounds, 'agent_calls': calls, 'agent_minutes': minutes}


# The same LangChain class is used for each model, with model-specific inference
# options. Reasoning is a runtime flag only for models advertising support.
def model_options(settings, *, planner=False):
    name = settings['model'].lower()
    # ReAct uses the selected generation budget for each planning round.
    # Keep the original bounded planner for single-pass and legacy clients.
    bounded_planner = planner and settings.get('agent_mode') != 'react'
    options = {'num_ctx': settings['num_ctx'], 'num_predict': 4096 if settings['thinking'] else (900 if bounded_planner else 2048),
               'temperature': .2, 'keep_alive': int(settings['keep_alive']) if settings['keep_alive'] in ('0','-1') else settings['keep_alive']}
    if settings['thinking'] is not None:
        options['reasoning'] = settings['thinking']
    if name.startswith('medgemma2') and settings['thinking']:
        options.update(temperature=1.0, top_p=.95, top_k=64, num_predict=8192)
    elif name.startswith('qwen') and settings['thinking']:
        options.update(temperature=.6)
    # Only Auto and the bounded tool planner use the context-based heuristic.
    # Explicit budgets, including Ollama's -1, pass through unchanged.
    # Reasoning tokens may count against this budget, depending on the model.
    requested = settings.get('num_predict', 0)
    if not bounded_planner and requested != 0:
        options['num_predict'] = requested
    else:
        options['num_predict'] = min(options['num_predict'], settings['num_ctx']//2)
    return options


# Release only the previously selected Killian model when switching.
def unload(name):
    try:
        ollama('/api/generate', {'model': name, 'prompt': '', 'stream': False, 'keep_alive': 0}, timeout=15)
    except Exception:
        return False
    return True
