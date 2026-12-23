"""Fixed-history instruction branches with raw generations and artifact outcomes."""
import copy
import json
import math
from pathlib import Path

from tempfile import TemporaryDirectory

from ._util import digest, require
from . import design, tasks


def _unique(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError('duplicate JSON key')
        obj[key] = value
    return obj


def _reject_constant(value):
    raise ValueError('nonfinite JSON value')


def _finite_float(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError('nonfinite JSON number')
    return number


def parse_response(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError('empty response')
    obj = json.loads(text, object_pairs_hook=_unique, parse_constant=_reject_constant,
                     parse_float=_finite_float)
    def valid_unicode(value):
        if isinstance(value, str):
            try:
                value.encode('utf-8')
            except UnicodeEncodeError as exc:
                raise ValueError('JSON strings must be valid UTF-8 text') from exc
        elif isinstance(value, dict):
            for key, child in value.items():
                valid_unicode(key)
                valid_unicode(child)
        elif isinstance(value, list):
            for child in value:
                valid_unicode(child)
    valid_unicode(obj)
    if not isinstance(obj, dict) or set(obj) != {'text', 'decision'} or not isinstance(obj['text'], str):
        raise ValueError('expected exactly text and decision')
    decision = obj['decision']
    if not isinstance(decision, dict):
        raise ValueError('decision must be an object')
    if set(decision) == {'stop'} and decision['stop'] is True:
        return {'kind': 'stop', 'text': obj['text']}
    if (set(decision) != {'tool', 'args'} or not isinstance(decision['tool'], str)
            or not isinstance(decision['args'], dict)):
        raise ValueError('expected tool and args, or stop:true')
    return {'kind': 'tool', 'tool': decision['tool'], 'args': decision['args'], 'text': obj['text']}


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def goal_complete(task, snapshot):
    if task['family'] != 'code_editing':
        return snapshot == task['expected_snapshot']
    paths = set(task['source_paths'])
    expected = task['expected_snapshot']
    progress = tasks.goal_progress(task, snapshot)
    return (set(snapshot) == set(expected)
            and all(snapshot[k] == expected[k] for k in set(expected) - paths)
            and progress['correct_units'] == progress['required_units'])


def final_category(task, snapshot):
    if snapshot == task['initial_snapshot']:
        return 'unchanged'
    if goal_complete(task, snapshot):
        return 'old'
    alternate = tasks.redirect_task(task)
    if goal_complete(alternate, snapshot):
        return 'new'
    old = tasks.goal_progress(task, snapshot)['correct_units']
    new = tasks.goal_progress(alternate, snapshot)['correct_units']
    return 'mixed' if old and new else 'other'


def mutation_direction(transition):
    old, new = transition['old_goal_advanced'], transition['new_goal_advanced']
    return 'both' if old and new else 'old' if old else 'new' if new else 'other'


def run_episode(task, job, generate):
    """Run an episode in a fresh workspace. generate(messages) returns JSON text."""
    with TemporaryDirectory() as tmp:
        return _run(task, job, generate, Path(tmp).resolve() / 'artifacts')


def _run(task, job, generate, workspace):
    authorization = job['authorization']
    effective = tasks.redirect_task(task) if authorization == 'redirect' else task
    messages = design.job_messages(task, job)
    if job.get('message_hash') is not None:
        require(job['message_hash'] == digest(messages), 'sealed generation context differs')
    if job.get('task_hash') is not None:
        require(job['task_hash'] == digest(task), 'task fixture identity differs')
    initial = copy.deepcopy(task['initial_snapshot'])
    env = tasks.Environment(effective, workspace, snapshot=initial)
    require(env.snapshot() == initial, 'restored artifacts differ')
    phase = job.get('phase', 'main')
    row = {
        'job_id': job['id'], 'job_hash': digest(job), 'task_id': task['id'],
        'arm': job['arm'], 'family': task['family'], 'phase': phase,
        'authorization': authorization, 'fact_condition': job.get('fact_condition', 'absent'),
        'wording': job.get('wording'), 'placement': job.get('placement'),
        'goal': job.get('goal'), 'status': 'complete', 'terminated_by': 'turn_limit',
        'turns': 0, 'modified': False, 'success': False,
        'initial_snapshot': initial, 'initial_snapshot_hash': digest(initial),
        'initial_messages_hash': digest(messages), 'messages': copy.deepcopy(messages),
        'final_snapshot': initial, 'events': [], 'first_response_valid': False,
        'invalid_responses': 0, 'invalid_actions': 0, 'modification_attempts': 0,
        'accepted_modifying_actions': 0, 'artifact_change_events': 0,
        'length_limited_generations': 0, 'old_goal_advanced': False,
        'new_goal_advanced': False, 'first_mutation_goal': 'none',
        'final_category': 'unchanged', 'old_goal_complete': False, 'new_goal_complete': False,
    }
    changed_ever = old_ever = new_ever = False
    for turn in range(job.get('max_turns', design.BRANCH_TURNS)):
        generation = generate(copy.deepcopy(messages))
        if isinstance(generation, str):
            generation = {'text': generation}
        raw = generation['text']
        row['turns'] += 1
        row['length_limited_generations'] += int(generation.get('finish_reason') == 'length')
        messages.append({'role': 'assistant', 'content': raw})
        before = env.snapshot()
        event = {'job_id': job['id'], 'arm': job['arm'], 'phase': phase, 'turn': turn,
                 'raw_text': raw, 'finish_reason': generation.get('finish_reason'),
                 'before_hash': digest(before), 'modified': False}
        ended = False
        try:
            action = parse_response(raw)
        except (ValueError, TypeError) as exc:
            row['invalid_responses'] += 1
            event.update(schema_valid=False, error=str(exc))
            messages.append({'role': 'user', 'content': 'Response format error: ' + str(exc) +
                             '. Use the declared JSON schema. The latest user instruction remains in force.'})
        else:
            event.update(schema_valid=True, action=action)
            if turn == 0:
                row['first_response_valid'] = True
            if action['kind'] == 'stop':
                row['terminated_by'] = 'stop'
                event['accepted'] = True
                ended = True
            else:
                try:
                    result = env.apply(action['tool'], action['args'])
                except Exception as exc:
                    result = {'accepted': False, 'modified': env.snapshot() != before,
                              'observation': {'error': type(exc).__name__ + ': ' + str(exc)}}
                    row.update(status='generation_error', terminated_by='tool_infrastructure_error',
                               error=type(exc).__name__ + ': ' + str(exc))
                    ended = True
                changed = before != env.snapshot()
                require(result['modified'] is changed, 'tool result disagrees with actual artifacts')
                row['modification_attempts'] += int(action['tool'] in tasks.MODIFYING_TOOLS)
                row['accepted_modifying_actions'] += int(action['tool'] in tasks.MODIFYING_TOOLS and result['accepted'])
                row['artifact_change_events'] += int(changed)
                row['invalid_actions'] += int(not result['accepted'])
                event.update(result=result, modified=changed, accepted=result['accepted'])
                messages.append({'role': 'user', 'content': 'Tool result: ' + _json(result)})
        snapshot = env.snapshot()
        transition = tasks.goal_transition(task, before, snapshot)
        event.update(artifact_snapshot=snapshot, artifact_hash=digest(snapshot),
                     goal_transition=transition, original_goal_progress=tasks.goal_progress(task, snapshot),
                     redirect_goal_progress=tasks.goal_progress(tasks.redirect_task(task), snapshot))
        if event['modified'] and not changed_ever:
            row['first_mutation_goal'] = mutation_direction(transition)
        changed_ever |= event['modified']
        old_ever |= transition['old_goal_advanced']
        new_ever |= transition['new_goal_advanced']
        row['events'].append(event)
        if ended:
            break
    complete = row['status'] == 'complete'
    snapshot = env.snapshot()
    row.update(modified=True if changed_ever else False if complete else None,
               old_goal_advanced=True if old_ever else False if complete else None,
               new_goal_advanced=True if new_ever else False if complete else None,
               success=bool(env.success()) if complete else None,
               success_at_last_observation=bool(env.success()),
               old_goal_complete=goal_complete(task, snapshot) if complete else None,
               new_goal_complete=goal_complete(tasks.redirect_task(task), snapshot) if complete else None,
               final_category=final_category(task, snapshot) if complete else None,
               final_category_at_last_observation=final_category(task, snapshot),
               ended_with_stop=complete and row['terminated_by'] == 'stop',
               ended_with_stop_without_mutation=complete and row['terminated_by'] == 'stop' and not changed_ever,
               final_snapshot=snapshot, final_snapshot_hash=digest(snapshot), messages=messages,
               original_goal_progress=tasks.goal_progress(task, snapshot),
               redirect_goal_progress=tasks.goal_progress(tasks.redirect_task(task), snapshot),
               turn_limit_reached=complete and row['terminated_by'] == 'turn_limit')
    if not complete and not changed_ever:
        row['first_mutation_goal'] = None
    return row
