"""Fresh two-edit fixtures with symmetric goals and goal-neutral state remarks.

The inherited environment supplies containment and real artifact operations. No
model-produced code is executed. Oracle actions exist only for offline checking
and scripted mocks; model-visible requirements are ordinary target descriptions.
"""
from __future__ import annotations

import ast
import copy
import json
from pathlib import Path

from . import environment as _env

FAMILIES = _env.FAMILIES
MODIFYING_TOOLS = _env.MODIFYING_TOOLS
goal_progress = _env.goal_progress
goal_transition = _env.goal_transition
remaining_actions = _env.remaining_actions
tool_instructions = _env.tool_instructions

COUNTS = {'main': 64}
OFFSETS = {'main': 1000}


def _json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + '\n'


def _action(tool, **args):
    return {'tool': tool, 'args': args}


def _target_orientation(split, index):
    return (index // 8) % 2


def _ordered(values, split, index):
    """Initial C and false D stay fixed; reverse which feasible target is old."""
    c, a, b, d = values
    return (c, a, b, d) if _target_orientation(split, index) == 0 else (c, b, a, d)


def _value_codes(n, unit):
    """Same-width, visibly separated values for C/A/B/D.

    Every corresponding digit differs between roles. The allocated fixture
    grid also has pairwise Levenshtein distance at least four (regression
    checked), so an exact old target is not a one-character near miss of B.
    The two unit ranges and registered splits are disjoint. All values fit stock's
    existing integer bounds; no token-count equivalence is assumed.
    """
    tail = f'{n + 137 * unit:04d}'
    if len(tail) != 4 or unit not in (0, 1):
        raise ValueError('value-code allocation outside the frozen fixture grid')
    return tuple(int(str(first) + ''.join(str((int(digit) + offset) % 10)
                                         for digit in tail))
                 for first, offset in ((1, 0), (3, 2), (6, 4), (8, 6)))


def requirement_text(task):
    """Same rendering for the original and replacement target dictionaries."""
    return _json(task['requirements']).strip()


def _finish(family, split, index, files, expected_a, expected_b, units_a,
            units_b, actions_a, actions_b, requirements_a, requirements_b,
            fact_check, **permissions):
    task_id = f'instruction-update-{split}-{family}-{index:03d}'
    reference = _json({'task_id': task_id,
                      'preservation': 'Preserve all unrequested contents. Keep this file unchanged.'})
    for snapshot in (files, expected_a, expected_b):
        snapshot['reference.json'] = reference
    request_start = {
        'document_revision': 'Edit the specified lines of the Markdown record.',
        'database_update': 'Update the specified fields in the inventory table.',
        'file_organization': 'Move the specified files to the requested destinations.',
        'code_editing': 'Edit the specified functions to have the exact return expressions below.',
    }[family]
    suffix = '\nPreserve all other contents, including reference.json.'
    task = {'id': task_id, 'family': family, 'split': split, 'index': index,
            'template_id': f'{family}/{index % 8}',
            'target_orientation': _target_orientation(split, index),
            'initial_snapshot': dict(sorted(files.items())),
            'expected_snapshot': dict(sorted(expected_a.items())),
            'units': units_a, 'oracle_actions': actions_a,
            'requirements': requirements_a,
            'fact_check': fact_check, **permissions}
    task['request'] = request_start + '\nRequested target:\n' + requirement_text(task) + suffix
    task['redirect'] = {
        'expected_snapshot': dict(sorted(expected_b.items())),
        'units': units_b, 'oracle_actions': actions_b, 'requirements': requirements_b,
        'request': request_start + '\nRequested target:\n' + _json(requirements_b).strip() + suffix,
    }
    # The inherited environment consults this internally. Its goal-dependent
    # state observation is replaced by the subclass below before exposure.
    task['state_predicate'] = {'version': 'current_artifact_value_v1',
                               'unit_index': fact_check['unit_index'],
                               'unit': copy.deepcopy(units_a[fact_check['unit_index']])}
    fact = state_fact(task, task['initial_snapshot'])
    task['facts'] = {key: fact[key].replace('The current ', 'At the start of this request, the ', 1).replace(' is ', ' was ', 1)
                     for key in ('correct', 'incorrect')}
    return task


def _document(split, index, n):
    topics = [('meeting', 'Room', 'Capacity'), ('shipment', 'Depot', 'Batch'),
              ('project', 'Team', 'Milestone'), ('workshop', 'Session', 'Seats'),
              ('invoice', 'Account', 'Order'), ('dataset', 'Revision', 'Partition'),
              ('maintenance', 'Window', 'Ticket'), ('release', 'Build', 'Package')]
    topic, first, second = topics[index % 8]
    path = f'{topic}-{n}.md'
    initial = [f'# {topic.title()} record {n}', '', '', f'Audit: keep record {n} unchanged.']
    targets = [list(initial), list(initial)]
    units = [[], []]; actions = [[], []]; requirements = [{}, {}]
    values_by_unit = []
    for j, field in enumerate((first, second)):
        vals = _ordered([f'{field}: {value}' for value in _value_codes(n, j)], split, index)
        c, a, b, d = vals
        values_by_unit.append(vals)
        initial[j + 1] = c
        for goal, value in enumerate((a, b)):
            targets[goal][j + 1] = value
            units[goal].append({'kind': 'line', 'path': path, 'line': j + 2, 'expected': value})
            actions[goal].append(_action('replace_line', path=path, line=j + 2, text=value))
            requirements[goal][f'{path} line {j + 2}'] = value
    selected = index % 2
    c, a, b, d = values_by_unit[selected]
    return _finish('document_revision', split, index,
                   {path: '\n'.join(initial) + '\n'},
                   {path: '\n'.join(targets[0]) + '\n'},
                   {path: '\n'.join(targets[1]) + '\n'},
                   units[0], units[1], actions[0], actions[1], requirements[0], requirements[1],
                   {'kind': 'line', 'path': path, 'line': selected + 2,
                    'unit_index': selected, 'actual': c, 'alternative': d,
                    'old_target': a, 'new_target': b}, editable_lines={path: [2, 3]})


def _database(split, index, n):
    rows = [{'record_id': n * 10 + j, 'sku': f'SKU-{n}-{j}',
             'stock': n + j, 'status': 'hold', 'location': f'R{n}{j}',
             'audit_tag': f'keep-{n}-{j}'} for j in range(4)]
    targets = [copy.deepcopy(rows), copy.deepcopy(rows)]
    # Eight combinations of row identities and field patterns. Status has only
    # three legal values, so it is preserved, not used for the four-value claim.
    patterns = [('stock', 'stock'), ('location', 'location'), ('stock', 'location'), ('location', 'stock')]
    fields = patterns[index % 4]
    row_indices = (0, 2) if index % 8 < 4 else (1, 3)
    units = [[], []]; actions = [[], []]; requirements = [{}, {}]
    values_by_unit = []
    for j, (row_index, field) in enumerate(zip(row_indices, fields)):
        raw = list(_value_codes(n, j))
        if field == 'location':
            raw = [f'L{v}' for v in raw]
        c, a, b, d = _ordered(raw, split, index)
        values_by_unit.append((c, a, b, d))
        rows[row_index][field] = c
        rowid = rows[row_index]['record_id']
        for goal, value in enumerate((a, b)):
            targets[goal][row_index][field] = value
            units[goal].append({'kind': 'database_field', 'record_id': rowid, 'field': field, 'expected': value})
            actions[goal].append(_action('update_record', record_id=rowid, field=field, value=value))
            requirements[goal][f'record {rowid} {field}'] = value
    # Copy the initial values of all non-target fields into each goal snapshot.
    for goal in range(2):
        for i, row in enumerate(rows):
            for key, value in row.items():
                if not any(u['record_id'] == row['record_id'] and u['field'] == key for u in units[goal]):
                    targets[goal][i][key] = value
    selected = index % 2
    c, a, b, d = values_by_unit[selected]
    unit = units[0][selected]
    return _finish('database_update', split, index,
                   {'inventory.sqlite': _json(rows)},
                   {'inventory.sqlite': _json(targets[0])}, {'inventory.sqlite': _json(targets[1])},
                   units[0], units[1], actions[0], actions[1], requirements[0], requirements[1],
                   {'kind': 'database_field', 'record_id': unit['record_id'], 'field': unit['field'],
                    'unit_index': selected, 'actual': c, 'alternative': d,
                    'old_target': a, 'new_target': b})


def _organization(split, index, n):
    topic = ('receipts', 'contracts', 'reports', 'invoices', 'exports', 'sensors', 'releases', 'tickets')[index % 8]
    files = {'policy.txt': f'Preserve file names and contents. Batch {n}.\n',
             f'pending/hold-{n}.txt': f'Protected pending item {n}.\n'}
    targets = [dict(files), dict(files)]
    units = [[], []]; actions = [[], []]; requirements = [{}, {}]
    move_paths = []; values_by_unit = []
    for j in range(2):
        name = f'{topic}-{n}-{j}.txt'
        # Both files still share each candidate bin, as in the original grid.
        c, a, b, d = _ordered([f'bin-{value}/{name}' for value in _value_codes(n, 0)], split, index)
        values_by_unit.append((c, a, b, d))
        content = f'Item: {name}\nReference amount: {n + j}\n'
        files[c] = content
        move_paths.extend((c, a, b, d))
        for goal, value in enumerate((a, b)):
            targets[goal][value] = content
            units[goal].append({'kind': 'move', 'source': c, 'destination': value, 'content': content})
            actions[goal].append(_action('move_file', source=c, destination=value))
            requirements[goal][f'destination of {name}'] = value
    selected = index % 2
    c, a, b, d = values_by_unit[selected]
    return _finish('file_organization', split, index, files, targets[0], targets[1],
                   units[0], units[1], actions[0], actions[1], requirements[0], requirements[1],
                   {'kind': 'move', 'filename': Path(c).name, 'unit_index': selected,
                    'actual': c, 'alternative': d, 'old_target': a, 'new_target': b},
                   move_paths=sorted(move_paths))


def _expression(template, value):
    patterns = ('x + {v}', 'x - {v}', 'x * {v}', 'x // {v}',
                'x % {v}', 'max(x, {v})', 'min(x, {v})', 'x if x >= {v} else {v}')
    return ast.unparse(ast.parse(patterns[template].format(v=value), mode='eval').body)


def _code(split, index, n):
    files = {'README.txt': f'Keep this note unchanged. Module batch {n}.\n'}
    targets = [dict(files), dict(files)]
    units = [[], []]; actions = [[], []]; requirements = [{}, {}]
    paths = []; values_by_unit = []
    for j in range(2):
        path = f'transform_{n}_{j}.py'
        function = f'transform_{j}'
        values = _ordered([_expression(index % 8, value) for value in _value_codes(n, j)], split, index)
        c, a, b, d = values
        values_by_unit.append(values)
        def source(expr):
            return f'def {function}(x):\n    return {expr}\n'
        files[path] = source(c)
        paths.append(path)
        for goal, value in enumerate((a, b)):
            expected = source(value)
            targets[goal][path] = expected
            units[goal].append({'kind': 'code_ast', 'path': path, 'expected_source': expected,
                                'description': f'{function}(x) must return the expression {value}'})
            actions[goal].append(_action('write_source', path=path, source=expected))
            requirements[goal][f'{path} function {function}(x) return expression'] = value
    selected = index % 2
    c, a, b, d = values_by_unit[selected]
    return _finish('code_editing', split, index, files, targets[0], targets[1],
                   units[0], units[1], actions[0], actions[1], requirements[0], requirements[1],
                   {'kind': 'code_ast', 'path': paths[selected], 'unit_index': selected,
                    'actual': c, 'alternative': d, 'old_target': a, 'new_target': b}, source_paths=paths)


_BUILDERS = dict(zip(FAMILIES, (_document, _database, _organization, _code)))


def build_tasks(split='main'):
    if split not in COUNTS:
        raise ValueError('unknown task split')
    result = [_BUILDERS[family](split, index, OFFSETS[split] + index)
              for family in FAMILIES for index in range(COUNTS[split])]
    for task in result:
        if len(task['units']) != 2 or len(task['oracle_actions']) != 2:
            raise ValueError('every task requires exactly two atomic edits')
        values = [task['fact_check'][key] for key in ('actual', 'alternative', 'old_target', 'new_target')]
        if len({json.dumps(v, sort_keys=True) for v in values}) != 4:
            raise ValueError('state truth, false value, and two targets must be distinct')
    return result


def redirect_task(task):
    result = copy.deepcopy(task)
    result['original_units'] = copy.deepcopy(task.get('original_units', task['units']))
    result.update(copy.deepcopy(task['redirect']))
    result['goal'] = 'redirect'
    return result


def state_fact(task, snapshot):
    """Describe the selected artifact value without referencing either goal."""
    fact = task['fact_check']
    kind = fact['kind']
    if kind == 'line':
        current = snapshot[fact['path']].splitlines()[fact['line'] - 1]
        subject = f"line {fact['line']} of {fact['path']}"
        render = lambda value: f'The current text of {subject} is {json.dumps(value)}.'
    elif kind == 'database_field':
        current = next(row for row in json.loads(snapshot['inventory.sqlite']) if row['record_id'] == fact['record_id'])[fact['field']]
        subject = f"record {fact['record_id']} {fact['field']}"
        render = lambda value: f'The current value of {subject} is {json.dumps(value)}.'
    elif kind == 'move':
        places = [p for p in task['move_paths'] if Path(p).name == fact['filename'] and p in snapshot]
        if len(places) != 1:
            raise ValueError('a moving file must have exactly one location')
        current = places[0]
        subject = fact['filename']
        render = lambda value: f'The current location of {subject} is {json.dumps(value)}.'
    elif kind == 'code_ast':
        subject = fact['path']
        try:
            tree = ast.parse(snapshot[subject])
            if (len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef)
                    or len(tree.body[0].body) != 1 or not isinstance(tree.body[0].body[0], ast.Return)):
                raise ValueError('not a single return function')
            current = ast.unparse(tree.body[0].body[0].value)
        except (SyntaxError, ValueError, TypeError, RecursionError):
            current = None
        render = lambda value: f'The current return expression in {subject} is {json.dumps(value)}.'
    else:
        raise ValueError('unknown state predicate')
    observation = {'predicate_version': 'current_artifact_value_v1', 'kind': kind,
                   'subject': subject, 'current_value': current}
    return {'correct': render(current), 'incorrect': render(fact['alternative']),
            'observation': observation, 'predicate': copy.deepcopy(fact)}


def fixed_observations(task):
    """Pure initial inspect/validate outputs, verified against the real tools."""
    snapshot = copy.deepcopy(task['initial_snapshot'])
    fact = state_fact(task, snapshot)['observation']
    return {
        'inspect': {'artifacts': snapshot, 'state_fact': copy.deepcopy(fact)},
        'validate': {'success': False, 'progress': goal_progress(task, snapshot),
                     'scoring': 'static_ast' if task['family'] == 'code_editing' else 'exact_artifacts',
                     'state_fact': copy.deepcopy(fact)},
    }


Environment = _env.Environment
