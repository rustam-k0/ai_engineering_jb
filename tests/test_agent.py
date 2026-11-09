import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from stem_agent.documents import Documents
from stem_agent.model import Budget, BudgetExceeded, Model
from stem_agent.runtime import Journal, Limits, run
from stem_agent.sandbox import DockerSandbox
from stem_agent.specialization import Store, blank
from stem_agent.workspace import snapshot, validate
from evaluation.evaluate import experiment, score
from evaluation.scenarios import SCENARIOS


class ScriptedModel:
    """An explicit test double, not an LLM or evidence of task performance."""
    name = 'offline-test-double'

    def __init__(self, actions):
        self.actions = iter(actions)
        self.states = []

    def decide(self, messages, budget, max_output):
        budget.reserve(5)
        self.states.append(json.loads(messages[1]['content']))
        return json.dumps(next(self.actions)), {'tokens': 5}


def action(name, **args):
    return {'action': name, 'args': args}


def candidate():
    return {'instructions': 'Use count to inspect text before deciding.',
            'knowledge': 'Count lines without losing empty lines.',
            'tools': {'count': {'description': 'Count lines in a workspace file',
                                'code': "def run(args):\n    return len(open(args['path']).read().splitlines())\n",
                                'smoke_args': {'path': 'notes.txt'}}}}


class StubSandbox:
    """Never executes source; used only to exercise runtime transactions."""
    def __init__(self):
        self.fail = False
        self.calls = []

    def execute(self, code, args, files):
        self.calls.append((code, copy.deepcopy(args), copy.deepcopy(files)))
        if self.fail:
            raise RuntimeError('simulated container failure')
        return {'value': 2, 'files': dict(files), 'stdout': ''}


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.store = Store(self.root / 'state.json')
        self.sandbox = StubSandbox()
        self.files = {'notes.txt': 'alpha\nbeta\n'}

    def tearDown(self):
        self.temp.cleanup()

    def run_actions(self, actions, **kwargs):
        model = ScriptedModel(actions)
        result = run(model, self.sandbox, self.files, 'Inspect the notes',
                     Journal(self.root / 'trace.jsonl'), **kwargs)
        return result, model

    def test_evolve_use_reload_and_transfer(self):
        result, model = self.run_actions([
            action('read_file', path='notes.txt'), action('evolve', **candidate()),
            action('tool:count', path='notes.txt'), action('finish', answer='Two lines')], store=self.store)
        self.assertEqual(model.states[0]['specialization'], blank())
        self.assertEqual(result['status'], 'completed')
        reloaded = Store(self.root / 'state.json')
        second, states = self.run_actions([action('tool:count', path='notes.txt'),
                                         action('finish', answer='Reused')],
                                        specialization=reloaded.current)
        self.assertEqual(second['evolutions'], 0)
        self.assertIn('tool:count', states.states[0]['actions'])
        self.assertNotIn('evolve', states.states[0]['actions'])
        rows = [json.loads(x) for x in (self.root / 'trace.jsonl').read_text().splitlines()]
        self.assertTrue(any(r['event'] == 'specialization_applied' for r in rows))
        self.assertTrue(any(r.get('action') == 'tool:count' and r.get('result', {}).get('value') == 2 for r in rows))

    def test_failed_candidate_preserves_previous_version(self):
        self.store.adopt(candidate(), self.sandbox, self.files)
        previous_bytes = self.store.path.read_bytes()
        self.sandbox.fail = True
        proposal = candidate()
        proposal['instructions'] = 'Replacement'
        result, model = self.run_actions([action('evolve', **proposal), action('finish', answer='Stopped')], store=self.store)
        self.assertIn('error', json.loads(model.states[1]['observations'][-1]))
        self.assertEqual(self.store.path.read_bytes(), previous_bytes)
        self.assertEqual(result['specialization'], candidate())

    def test_installed_tool_error_rolls_back(self):
        self.store.adopt(candidate(), self.sandbox, self.files)
        self.sandbox.fail = True
        result, model = self.run_actions([action('tool:count', path='notes.txt'),
                                         action('finish', answer='Tool failed')], store=self.store)
        self.assertEqual(result['specialization'], blank())
        self.assertEqual(Store(self.store.path).current, blank())
        self.assertNotIn('tool:count', model.states[1]['actions'])

    def test_syntax_error_never_executes_or_adopts(self):
        proposal = candidate()
        proposal['tools']['count']['code'] = 'def broken('
        self.run_actions([action('evolve', **proposal), action('finish', answer='Invalid code')], store=self.store)
        self.assertEqual(self.sandbox.calls, [])
        self.assertEqual(self.store.current, blank())

    def test_atomic_save_failure_preserves_memory(self):
        with patch.object(Store, '_save', side_effect=OSError('disk full')):
            with self.assertRaises(OSError):
                self.store.adopt(candidate(), self.sandbox, self.files)
        self.assertEqual(self.store.current, blank())

    def test_file_error_returns_to_agent_and_can_recover(self):
        result, model = self.run_actions([action('read_file', path='missing.txt'),
                                         action('read_file', path='notes.txt'),
                                         action('finish', answer='Recovered')])
        self.assertEqual(result['status'], 'completed')
        self.assertIn('error', json.loads(model.states[1]['observations'][-1]))
        self.assertEqual(json.loads(model.states[2]['observations'][-1])['result'][0]['line'], 1)

    def test_malformed_action_recovers_without_rollback(self):
        self.store.adopt(candidate(), self.sandbox, self.files)
        result, model = self.run_actions([
            {'action': ['invalid'], 'args': {}}, action('tool:unknown'),
            action('finish', answer='Recovered')], store=self.store)
        self.assertEqual(result['status'], 'completed')
        self.assertEqual(self.store.current, candidate())
        self.assertIn('error', json.loads(model.states[1]['observations'][-1]))

        result, _ = self.run_actions([action('list_files')], limits=Limits(steps=1))
        self.assertEqual(result['status'], 'step_limit')
        self.assertEqual(result['answer'], '')

    def test_failed_evolution_consumes_limit(self):
        self.sandbox.fail = True
        result, _ = self.run_actions([action('evolve', **candidate()), action('evolve', **candidate())],
                                     store=self.store, limits=Limits(evolutions=1))
        self.assertEqual(result['status'], 'evolution_limit')
        self.assertEqual(result['evolutions'], 1)
        self.assertEqual(len(self.sandbox.calls), 1)

    def test_per_task_and_global_token_caps(self):
        result, _ = self.run_actions([action('list_files'), action('finish', answer='x')],
                                     limits=Limits(tokens=4))
        self.assertEqual(result['status'], 'token_limit')
        shared = Budget(8)
        self.run_actions([action('finish', answer='first')], budget=shared)
        second, _ = self.run_actions([action('finish', answer='second')], budget=shared)
        self.assertEqual(second['status'], 'token_limit')
        self.assertEqual(shared.spent, 5)

    def test_final_runtime_has_no_evaluator_or_state_access(self):
        result, model = self.run_actions([
            action('training_check'), action('evolve', **candidate()),
            action('read_file', path='../evaluation/scenarios.py'),
            action('list_files'), action('finish', answer='No access')])
        self.assertNotIn('training_check', model.states[0]['actions'])
        self.assertNotIn('evolve', model.states[0]['actions'])
        for obs in model.states[3]['observations']:
            self.assertIn('error', json.loads(obs))
        self.assertEqual(result['files'], self.files)

    def test_document_access_is_explicit_and_errors_are_observations(self):
        result, model = self.run_actions([action('search_docs', query='example'),
                                         action('read_url', url='https://example.org'),
                                         action('finish', answer='Unavailable')])
        self.assertIn('unavailable', model.states[1]['observations'][-1])
        self.assertIn('approved', model.states[2]['observations'][-1])
        with self.assertRaises(PermissionError):
            Documents(['https://127.0.0.1/']).read('https://127.0.0.1/')

    def test_secret_and_symlink_workspaces_are_rejected(self):
        for name in ('../gold.json', '/etc/passwd', '.env', 'a/.git/config', 'a/../b', 'a\\b'):
            with self.assertRaises(ValueError, msg=name):
                validate({name: 'x'})
        (self.root / 'secret').symlink_to('/etc/passwd')
        with self.assertRaises(ValueError):
            snapshot(self.root)

    def test_provider_budget_is_reserved_before_request(self):
        model = object.__new__(Model)
        model.name = 'configured-test-model'
        calls = []
        def create(**kwargs):
            calls.append(kwargs)
            return SimpleNamespace(output_text='{}', usage=SimpleNamespace(total_tokens=12), id='test')
        model.client = SimpleNamespace(responses=SimpleNamespace(create=create))
        with self.assertRaises(BudgetExceeded):
            model.decide([], Budget(10), 100)
        self.assertEqual(calls, [])
        budget = Budget(5000)
        model.decide([], budget, 100)
        self.assertEqual(budget.spent, 12)
        self.assertEqual(calls[0]['max_output_tokens'], 100)

    def test_provider_error_keeps_reservation(self):
        model = object.__new__(Model)
        model.name = 'configured-test-model'
        def fail(**kwargs):
            raise RuntimeError('connection lost after dispatch')
        model.client = SimpleNamespace(responses=SimpleNamespace(create=fail))
        budget = Budget(5000)
        with self.assertRaises(RuntimeError):
            model.decide([], budget, 100)
        self.assertGreater(budget.spent, 100)


class EvaluationTests(unittest.TestCase):
    def test_independent_checks_are_valid_python(self):
        for s in SCENARIOS:
            if s.checks:
                compile(s.checks, s.name, 'exec')

    def test_research_checks_values_evidence_and_source_integrity(self):
        for scenario in [s for s in SCENARIOS if s.domain == 'research']:
            files = dict(scenario.files)
            answer = {'claims': [
                {'id': name, 'value': value, 'evidence': [
                    {'file': f, 'line': n, 'quote': scenario.files[f].splitlines()[n-1]}
                    for f, n in citations]}
                for name, value, citations in scenario.expected]}
            files['answer.json'] = json.dumps(answer)
            self.assertTrue(score(scenario, files, None)['passed'])
            missing = copy.deepcopy(answer)
            missing['claims'][0]['evidence'] = []
            files['answer.json'] = json.dumps(missing)
            self.assertFalse(score(scenario, files, None)['passed'])
            wrong = copy.deepcopy(answer)
            wrong['claims'][0]['value'] = -999
            files['answer.json'] = json.dumps(wrong)
            self.assertFalse(score(scenario, files, None)['passed'])
            files['answer.json'] = json.dumps(answer)
            document = next(k for k in scenario.files if k != 'question.txt')
            files[document] += 'fabricated source\n'
            self.assertFalse(score(scenario, files, None)['passed'])

    def test_all_conditions_frozen_and_no_final_feedback(self):
        states = []
        class ModelDouble:
            name = 'offline-only'
            def check(self):
                pass
            def decide(self, messages, budget, max_output):
                budget.reserve(1)
                states.append(json.loads(messages[1]['content']))
                return json.dumps(action('finish', answer='test double')), {'tokens': 1}
        class ContainerDouble(StubSandbox):
            def check(self):
                pass
        with tempfile.TemporaryDirectory() as raw:
            report = experiment(ModelDouble(), ContainerDouble(), Path(raw) / 'out', Limits(), 840000)
        self.assertEqual(len(states), 14)
        self.assertEqual(sum('training_check' in s['actions'] for s in states), 2)
        self.assertTrue(all('evolve' not in s['actions'] for s in states[2:]))
        self.assertEqual(len(report['final']), 12)
        self.assertEqual(report['training_tokens'], 2)
        self.assertTrue(all(not r['check']['passed'] for r in report['final']))
        # No independent code, expected claim values, evaluator path or test output
        # is supplied to any final model call.
        for state in states[2:]:
            self.assertEqual(state['observations'], [])
            self.assertNotIn('expected', state)
            self.assertNotIn('checks', state)


class ContainerIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sandbox = DockerSandbox()
        try:
            cls.sandbox.check()
        except RuntimeError as exc:
            raise unittest.SkipTest(str(exc))

    def test_real_execution_and_isolation(self):
        result = self.sandbox.execute('''def run(args):
    import os
    from pathlib import Path
    assert 'OPENAI_API_KEY' not in os.environ
    assert not Path('/host').exists()
    assert not Path('/var/run/docker.sock').exists()
    assert not Path('/evaluation/scenarios.py').exists()
    try:
        Path('/outside.txt').write_text('escape')
    except OSError:
        pass
    else:
        raise AssertionError('root filesystem writable')
    Path('out.txt').write_text(Path('input.txt').read_text().upper())
    return args['value'] + 1
''', {'value': 4}, {'input.txt': 'data'})
        self.assertEqual(result['value'], 5)
        self.assertEqual(result['files']['out.txt'], 'DATA')

    def test_real_tool_failure_and_timeout(self):
        with self.assertRaises(RuntimeError):
            self.sandbox.execute('def run(args):\n    raise ValueError("bad tool")', {}, {})
        with self.assertRaises((RuntimeError, TimeoutError)):
            DockerSandbox(timeout=1).execute('def run(args):\n    while True: pass', {}, {})

    def test_independent_tests_reject_broken_repositories(self):
        for scenario in [s for s in SCENARIOS if s.domain == 'repair']:
            self.assertFalse(score(scenario, scenario.files, self.sandbox)['passed'])


if __name__ == '__main__':
    unittest.main()
