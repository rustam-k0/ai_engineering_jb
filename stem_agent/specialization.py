"""Versioned instructions, knowledge and runnable tools; atomic adoption/rollback."""
import copy
import json
import re
from pathlib import Path


def blank():
    return {'instructions': '', 'knowledge': '', 'tools': {}}


def validate(bundle):
    if not isinstance(bundle, dict) or set(bundle) != set(blank()):
        raise ValueError('Specialization needs instructions, knowledge and tools')
    for key in ('instructions', 'knowledge'):
        if not isinstance(bundle[key], str) or len(bundle[key]) > 6000:
            raise ValueError(key + ' must be a short string')
    if not isinstance(bundle['tools'], dict) or len(bundle['tools']) > 6:
        raise ValueError('At most six tools')
    for name, tool in bundle['tools'].items():
        if not re.fullmatch(r'[a-z][a-z0-9_]{0,39}', name):
            raise ValueError('Invalid tool name')
        if set(tool) != {'description', 'code', 'smoke_args'}:
            raise ValueError('Tool needs description, code and smoke_args')
        if not isinstance(tool['description'], str) or len(tool['description']) > 1000:
            raise ValueError('Invalid tool description')
        if not isinstance(tool['code'], str) or len(tool['code']) > 16000:
            raise ValueError('Invalid tool code')
        if not isinstance(tool['smoke_args'], dict):
            raise ValueError('smoke_args must be an object')
        compile(tool['code'], '<candidate>', 'exec')  # Parse only; never execute here.
    if len(json.dumps(bundle)) > 100_000:
        raise ValueError('Specialization too large')
    return bundle


class Store:
    def __init__(self, path):
        self.path = Path(path)
        self.versions = [blank()]
        self.active = 0
        if self.path.exists():
            data = json.loads(self.path.read_text())
            self.versions = [validate(item) for item in data['versions']]
            self.active = data['active']
            if not 0 <= self.active < len(self.versions):
                raise ValueError('Invalid specialization version')

    @property
    def current(self):
        return copy.deepcopy(self.versions[self.active])

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.path.with_suffix('.tmp')
        temp.write_text(json.dumps({'active': self.active, 'versions': self.versions}, indent=2))
        temp.replace(self.path)

    def adopt(self, candidate, sandbox, files):
        candidate = copy.deepcopy(validate(candidate))
        # Smoke tests are operational checks, NOT independent quality evaluation.
        for tool in candidate['tools'].values():
            sandbox.execute(tool['code'], tool['smoke_args'], dict(files))
        previous = (self.versions[:], self.active)
        self.versions = self.versions[:self.active + 1] + [candidate]
        self.active += 1
        try:
            self._save()
        except Exception:
            self.versions, self.active = previous
            raise
        return self.current

    def rollback(self):
        if self.active == 0:
            raise ValueError('No earlier version')
        previous = self.active
        self.active -= 1
        try:
            self._save()
        except Exception:
            self.active = previous
            raise
        return self.current
