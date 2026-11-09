"""Independent scoring and matched comparisons; final feedback never reaches run()."""
import copy
import hashlib
import json
from pathlib import Path

from stem_agent.model import Budget
from stem_agent.runtime import Journal, run
from stem_agent.specialization import Store, blank
from stem_agent.workspace import materialize
from .scenarios import SCENARIOS


def score(scenario, files, sandbox):
    if scenario.domain == 'repair':
        if 'app.py' not in files:
            return {'passed': False, 'reason': 'Missing app.py'}
        # Never execute the agent's public tests for final scoring. Copy only app.py;
        # the independent test program is introduced AFTER the agent has stopped.
        code = ("def run(args):\n    import runpy\n    app = runpy.run_path('app.py')\n" +
                ''.join('    ' + line + '\n' for line in scenario.checks.splitlines()) +
                "    return 'independent tests passed'\n")
        try:
            result = sandbox.execute(code, {}, {'app.py': files['app.py']})
            return {'passed': result['value'] == 'independent tests passed',
                    'reason': result['value']}
        except Exception as exc:
            return {'passed': False, 'reason': str(exc)[:2000]}
    try:
        for name, text in scenario.files.items():
            if files.get(name) != text:
                raise ValueError('Source document changed: ' + name)
        data = json.loads(files['answer.json'])
        claims = data['claims']
        by_id = {claim['id']: claim for claim in claims}
        if len(claims) != len(by_id) or set(by_id) != {item[0] for item in scenario.expected}:
            raise ValueError('Claim IDs must occur exactly once')
        for name, expected, required in scenario.expected:
            claim = by_id[name]
            value = claim['value']
            if isinstance(value, bool) or value != expected:
                raise ValueError('Incorrect value for ' + name)
            supported = set()
            for citation in claim['evidence']:
                source, line = citation['file'], citation['line']
                if source not in scenario.files or source == 'question.txt':
                    raise ValueError('Unknown source')
                if type(line) is not int or line < 1:
                    raise ValueError('Invalid citation line')
                actual = scenario.files[source].splitlines()[line - 1]
                if not actual or citation['quote'] != actual:
                    raise ValueError('Citation is not an exact source line')
                supported.add((source, line))
            if not set(required).issubset(supported):
                raise ValueError('Missing supporting source for ' + name)
        return {'passed': True, 'reason': 'All values and supporting evidence verified'}
    except (KeyError, ValueError, TypeError, IndexError) as exc:
        return {'passed': False, 'reason': str(exc)}


def digest(bundle):
    return hashlib.sha256(json.dumps(bundle, sort_keys=True).encode()).hexdigest()


def experiment(model, sandbox, output, limits, token_budget):
    output = Path(output)
    if output.exists():
        raise ValueError('Use a new output directory; existing experiments are never overwritten')
    if token_budget <= 0:
        raise ValueError('An explicit positive experiment token budget is required')
    runs = len([s for s in SCENARIOS if s.split == 'train']) + 3 * len([s for s in SCENARIOS if s.split == 'final'])
    if token_budget < runs * limits.tokens:
        raise ValueError(f'Authorize at least {runs * limits.tokens} tokens or reduce --tokens; '
                         'each comparison run needs its full independent allowance')
    # Availability is checked before spending on training or looking at final scores.
    model.check()
    sandbox.check()
    output.mkdir(parents=True)
    budget = Budget(token_budget)
    report = {'model': model.name, 'limits': vars(limits), 'token_budget': token_budget,
              'design': 'one training + two final tasks per class; one run per condition; no statistical claim',
              'training': [], 'final': [], 'frozen': {}}
    frozen = {}
    # Finish ALL training before ANY final assessment. One separate specialization
    # per class; each starts empty. No manually seeded domain instructions/tools.
    for domain in sorted({item.domain for item in SCENARIOS}):
        store = Store(output / (domain + '-specialization.json'))
        for scenario in [s for s in SCENARIOS if s.domain == domain and s.split == 'train']:
            folder = output / scenario.name
            result = run(model, sandbox, scenario.files, scenario.goal, Journal(folder / 'trace.jsonl'),
                         store=store, limits=limits, budget=budget,
                         training_check=lambda files, s=scenario: score(s, files, sandbox))
            feedback = score(scenario, result['files'], sandbox)
            materialize(folder / 'workspace', result['files'])
            report['training'].append({'task': scenario.name, 'status': result['status'],
                                       'tokens': result['tokens'], 'evolutions': result['evolutions'],
                                       'check': feedback})
        frozen[domain] = store.current
        report['frozen'][domain] = {'sha256': digest(store.current), 'tools': sorted(store.current['tools'])}
    # Every final run gets a fresh workspace, same model, same limits, no evolve
    # action and no check callback. Score only after every condition has finished.
    pending = []
    conditions = ('stem', 'evolved', 'generic')
    generic = {'instructions': 'Act as a general-purpose assistant. Inspect available evidence, '
               'use tools to solve the task and verify the result when possible.',
               'knowledge': '', 'tools': {}}
    for index, scenario in enumerate(s for s in SCENARIOS if s.split == 'final'):
        # Rotate condition order to reduce a simple timing/order confound.
        for condition in conditions[index % 3:] + conditions[:index % 3]:
            bundle = frozen[scenario.domain] if condition == 'evolved' else generic if condition == 'generic' else blank()
            folder = output / scenario.name / condition
            result = run(model, sandbox, scenario.files, scenario.goal, Journal(folder / 'trace.jsonl'),
                         specialization=copy.deepcopy(bundle), limits=limits, budget=budget)
            materialize(folder / 'workspace', result['files'])
            if digest(result['specialization']) != digest(bundle):
                raise AssertionError('Frozen specialization changed')
            pending.append((scenario, condition, result))
    for scenario, condition, result in pending:
        check = score(scenario, result['files'], sandbox)
        check['artifact_passed'] = check['passed']
        check['passed'] = check['passed'] and result['status'] == 'completed'
        report['final'].append({'task': scenario.name, 'condition': condition,
                                'status': result['status'], 'tokens': result['tokens'],
                                'check': check})
    report['training_tokens'] = sum(row['tokens'] for row in report['training'])
    report['final_tokens'] = sum(row['tokens'] for row in report['final'])
    report['total_tokens'] = budget.spent
    report['comparison'] = {}
    for condition in conditions:
        rows = [r for r in report['final'] if r['condition'] == condition]
        measured = [r for r in rows if r['status'] == 'completed']
        report['comparison'][condition] = {
            'passed': sum(r['check']['passed'] for r in rows), 'tasks': len(rows),
            'completed': len(measured), 'tokens': sum(r['tokens'] for r in rows),
            'interpretation': 'Incomplete runs count as failures; inspect status and budget before comparing',
        }
    report['evidence'] = evidence(output)
    (output / 'report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def evidence(output):
    """Report observed trace facts, not a model's self-assessment of evolution."""
    output = Path(output)
    result = {}
    for domain in ('repair', 'research'):
        rows = []
        for path in sorted(output.glob('**/trace.jsonl')):
            if (domain + '-') not in path.as_posix():
                continue
            for line, raw in enumerate(path.read_text().splitlines(), 1):
                row = json.loads(raw)
                rows.append((path.relative_to(output).as_posix(), line, row))
        changed = [(p, n, r) for p, n, r in rows if r['event'] == 'specialization_applied']
        uses = [(p, n, r) for p, n, r in rows if r['event'] == 'observation'
                and str(r.get('action', '')).startswith('tool:') and 'error' not in r]
        transfer = [(p, n, r) for p, n, r in uses if '/evolved/' in p]
        failures = [(p, n, r) for p, n, r in rows if r['event'] == 'observation' and 'error' in r]
        starts = [r for _, _, r in rows if r['event'] == 'start' and r['evolution_enabled']]
        def refs(items):
            return [{'trace': p, 'line': n} for p, n, _ in items]
        result[domain] = {'started_blank': bool(starts) and starts[0]['specialization'] == blank(),
                          'changed': refs(changed), 'used_tool': refs(uses),
                          'transfer_tool_use': refs(transfer), 'errors': refs(failures),
                          'persisted': (output / (domain + '-specialization.json')).exists()}
    return result
