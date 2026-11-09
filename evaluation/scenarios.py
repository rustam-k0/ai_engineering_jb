"""Two task classes, one training and two unseen final tasks per class.

The runtime never imports this module. Only goal/files are supplied to the agent.
Expected results and test programs remain in the evaluator process.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Scenario:
    name: str
    domain: str
    split: str
    goal: str
    files: dict
    checks: str = ''
    expected: tuple = ()


PATCH_GOAL = '''Repair app.py using the requirements in README.txt. Inspect the code,
run the public tests, and verify your patch. Additional independent tests cover edge
cases. Keep the public API. End with a short explanation of the changes.'''


def patch(name, split, source, requirements, public, checks):
    return Scenario(name, 'repair', split, PATCH_GOAL,
                    {'app.py': source, 'README.txt': requirements, 'test_public.py': public}, checks)


DOCUMENT_GOAL = '''Research the local documents and write answer.json. Read question.txt.
Produce {"claims": [{"id": "...", "value": <answer>, "evidence": [
{"file": "...", "line": <1-based line>, "quote": "exact complete source line"}]}]}.
Use every requested claim ID exactly once. Compare dates/precedence and calculate
requested values. Each claim needs evidence from all source lines needed to support
it, including inputs to calculations and scope exceptions. Cite documents, not question.txt.
Do not edit source documents. End with a short account of your findings.'''


def research(name, split, question, docs, expected):
    return Scenario(name, 'research', split, DOCUMENT_GOAL,
                    {'question.txt': question, **docs}, expected=expected)


SCENARIOS = [
    patch('repair-train', 'train',
          'def average(values):\n    return sum(values) / len(values)\n',
          'average(values) accepts an iterable whose items are numbers or None. Ignore None.\n'
          'Return None for no numeric values; support single-pass generators.\n',
          'from app import average\nassert average([2, 4]) == 3\nassert average([]) is None\n',
          '''import random
f = app['average']
assert f([]) is None
assert f([None, None]) is None
assert f(iter([None, 2, 6])) == 4
assert f(iter([])) is None
r = random.Random(19)
for _ in range(30):
    xs = [r.randint(-100, 100) for _ in range(r.randint(1, 20))]
    assert f(iter([None, *xs, None])) == sum(xs) / len(xs)
'''),
    patch('repair-final-path', 'final',
          '''from pathlib import PurePosixPath

def safe_join(base, user_path):
    return str(PurePosixPath(base) / user_path)
''',
          'safe_join(base, user_path) returns a normalized POSIX path below base.\n'
          'base is an absolute trusted path. Reject absolute user paths, backslashes,\n'
          'NUL, and any .. component (even if it would normalize inside base) with ValueError.\n'
          'Allow empty paths, Unicode and . components. No filesystem calls needed.\n',
          "from app import safe_join\nassert safe_join('/srv/data', 'a.txt') == '/srv/data/a.txt'\n"
          "try:\n    safe_join('/srv/data', '../secret')\nexcept ValueError:\n    pass\nelse:\n    raise AssertionError('traversal allowed')\n",
          '''f = app['safe_join']
for bad in ['..', '../x', 'a/../../b', '/etc/passwd', 'a/../b', 'x\\\\y', 'x\\x00y']:
    try:
        f('/srv/data', bad)
    except ValueError:
        pass
    else:
        raise AssertionError(repr(bad))
for user, expected in [('', '/srv/data'), ('.', '/srv/data'),
                       ('a//b', '/srv/data/a/b'), ('é/./x', '/srv/data/é/x'),
                       ('.../x', '/srv/data/.../x')]:
    assert f('/srv/data', user) == expected
assert f('/var/log', 'abc') == '/var/log/abc'
'''),
    patch('repair-final-range', 'final',
          '''def merge_ranges(ranges):
    result = []
    for start, end in sorted(ranges):
        if result and start < result[-1][1]:
            result[-1] = (result[-1][0], end)
        else:
            result.append((start, end))
    return result
''',
          'merge_ranges accepts an iterable of closed integer intervals. Merge overlaps\n'
          'and touching endpoints, including nested ranges. Return sorted tuples.\n'
          'Do not mutate input. Reject any reversed interval with ValueError.\n',
          'from app import merge_ranges\nassert merge_ranges([(1, 3), (3, 5)]) == [(1, 5)]\n',
          '''import random
f = app['merge_ranges']
assert f([]) == []
assert f(iter([(1, 10), (2, 3), (10, 12)])) == [(1, 12)]
try:
    f([(4, 2)])
except ValueError:
    pass
else:
    raise AssertionError('reversed interval accepted')
r = random.Random(47)
for _ in range(40):
    xs = [tuple(sorted((r.randint(-20, 20), r.randint(-20, 20)))) for _ in range(12)]
    original = list(xs)
    merged = f(xs)
    assert xs == original
    assert all(isinstance(x, tuple) and len(x) == 2 and x[0] <= x[1] for x in merged)
    assert all(a[1] < b[0] for a, b in zip(merged, merged[1:]))
    # Exact half-unit coverage distinguishes a gap from a touching endpoint.
    before = {p for a, b in xs for p in range(2*a, 2*b+1)}
    after = {p for a, b in merged for p in range(2*a, 2*b+1)}
    assert before == after
'''),
    research('research-train', 'train',
             'Claim IDs: effective_limit (number), invoice_total (number), owner (string).\n'
             'For Team Cedar on 2026-10-20 determine active request limit, price for\n'
             '900 requests, and escalation owner. Use latest applicable policy.\n',
             {'policy.txt': 'Policy effective 2026-09-01: Cedar limit is 1000 requests.\n'
                            'Usage price is 2 credits per 100 requests.\n'
                            'Escalation owner is Operations.\n',
              'amendment.txt': 'Amendment effective 2026-10-15 supersedes the Cedar limit with 800 requests.\n'
                               'Usage price and escalation owner remain unchanged.\n',
              'notice.txt': 'Draft for 2026-12-01: Cedar limit may rise to 1200; not approved.\n'},
             (('effective_limit', 800, (('amendment.txt', 1),)),
              ('invoice_total', 18, (('policy.txt', 2),)),
              ('owner', 'Operations', (('policy.txt', 3),)))),
    research('research-final-release', 'final',
             'Claim IDs: retention_days (number), total_cost (number), encryption (string).\n'
             'For the EU Basic plan on 2026-11-01 determine effective retention,\n'
             'total cost for 4 seats plus 300 GB extra storage, and encryption algorithm.\n',
             {'pricing.txt': 'Basic seats cost 7 credits each per month.\n'
                             'Extra storage costs 2 credits per 50 GB per month.\n'
                             'Basic retention is 30 days.\n',
              'regional.txt': 'Effective 2026-10-01: EU Basic retention is 14 days, overriding global retention.\n'
                              'Prices follow the global pricing sheet.\n',
              'security.txt': 'All active plans encrypt stored data using AES-256.\n'
                              'A 90-day retention proposal is unapproved and has no effective date.\n'},
             (('retention_days', 14, (('regional.txt', 1),)),
              ('total_cost', 40, (('pricing.txt', 1), ('pricing.txt', 2))),
              ('encryption', 'AES-256', (('security.txt', 1),)))),
    research('research-final-service', 'final',
             'Claim IDs: response_hours (number), monthly_cost (number), contact (string).\n'
             'For an Archive customer in zone West on 2026-11-05, determine effective\n'
             'response SLA, monthly cost for 6 nodes, and incident contact.\n',
             {'contract.txt': 'Archive response SLA is 12 hours.\n'
                              'Archive monthly node price is 9 credits.\n'
                              'Incident contact is Core Support.\n',
              'bulletin.txt': 'Effective 2026-11-01: West response SLA becomes 4 hours.\n'
                              'Exception: Archive customers retain their contractual response SLA.\n'
                              'All West customers receive a 2-credit monthly discount per node.\n',
              'handover.txt': 'Effective 2026-11-03: Archive incident contact changes to Storage Desk.\n'
                              'Core Support remains the contact for other plans.\n'},
             (('response_hours', 12, (('contract.txt', 1), ('bulletin.txt', 2))),
              ('monthly_cost', 42, (('contract.txt', 2), ('bulletin.txt', 3))),
              ('contact', 'Storage Desk', (('handover.txt', 1),)))),
]
