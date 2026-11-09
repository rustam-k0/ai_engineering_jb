"""One CLI for local tasks, model discovery and independent evaluation."""
import argparse
import json
import os
from pathlib import Path

from .documents import Documents
from .model import Model
from .runtime import Journal, Limits, run
from .sandbox import DockerSandbox
from .specialization import Store
from .workspace import materialize, snapshot


def main():
    parser = argparse.ArgumentParser(prog='stem-agent')
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('models', help='List current models available to your API account')
    doctor = commands.add_parser('doctor', help='Check container access; no LLM calls')
    doctor.add_argument('--image', default='python:3.12-slim')
    for name in ('run', 'evaluate'):
        command = commands.add_parser(name)
        command.add_argument('--model', default=os.getenv('STEM_MODEL'))
        command.add_argument('--steps', type=int, default=24)
        command.add_argument('--tokens', type=int, default=60000, help='Per-task total token cap')
        command.add_argument('--output-tokens', type=int, default=2400)
        command.add_argument('--evolutions', type=int, default=3)
        command.add_argument('--image', default='python:3.12-slim')
        command.add_argument('--output', type=Path, required=True, help='New output directory')
        if name == 'run':
            command.add_argument('--workspace', type=Path, required=True, help='Dedicated text-only task input')
            command.add_argument('--goal', required=True)
            command.add_argument('--state', type=Path, default=Path('.stem/specialization.json'))
            command.add_argument('--frozen', action='store_true')
            command.add_argument('--doc', action='append', default=[], help='Approved public HTTPS document URL')
        else:
            command.add_argument('--budget', type=int, default=os.getenv('STEM_EXPERIMENT_TOKENS'),
                                 help='Explicit whole-experiment token authorization')
    args = parser.parse_args()
    try:
        if args.command == 'doctor':
            DockerSandbox(args.image).check()
            print('Container available; no host execution fallback.')
            return
        if not os.getenv('OPENAI_API_KEY'):
            raise ValueError('OPENAI_API_KEY is not configured; no LLM experiment was run')
        if args.command == 'models':
            print('\n'.join(Model(None).available()))
            return
        if not args.model:
            raise ValueError('Select --model or STEM_MODEL after running `stem-agent models`')
        limits = Limits(args.steps, args.evolutions, args.tokens, args.output_tokens)
        sandbox = DockerSandbox(args.image)
        model = Model(args.model)
        if args.command == 'evaluate':
            from evaluation.evaluate import experiment
            if not args.budget:
                raise ValueError('Set --budget or STEM_EXPERIMENT_TOKENS before any paid experiment')
            result = experiment(model, sandbox, args.output, limits, args.budget)
            print(json.dumps(result['comparison'], indent=2))
        else:
            if args.output.exists():
                raise ValueError('Output must be a new directory')
            files = snapshot(args.workspace)
            state = Store(args.state)
            model.check()
            sandbox.check()
            result = run(model, sandbox, files, args.goal, Journal(args.output / 'trace.jsonl'),
                         store=None if args.frozen else state,
                         specialization=state.current, limits=limits, documents=Documents(args.doc))
            materialize(args.output / 'workspace', result['files'])
            summary = {key: value for key, value in result.items() if key not in ('files', 'specialization')}
            (args.output / 'result.json').write_text(json.dumps(summary, indent=2))
            print(json.dumps(summary, indent=2, ensure_ascii=False))
            if result['status'] != 'completed':
                raise SystemExit(2)
    except (ValueError, RuntimeError, OSError, ImportError) as exc:
        parser.exit(2, f'{exc}\n')


if __name__ == '__main__':
    main()
