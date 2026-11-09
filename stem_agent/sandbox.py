"""Execute untrusted Python ONLY in disposable Docker containers, without mounts."""
import json
import subprocess
import uuid

from .workspace import validate

# Read by Python inside the container. Payloads and files travel over stdin/stdout;
# no host paths, environment, evaluator, specialization store or credentials are mounted.
RUNNER = r'''
import contextlib, io, json, os, pathlib, traceback
p = json.load(__import__('sys').stdin)
os.chdir('/work')
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
for name, text in p['files'].items():
    path = pathlib.Path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
stream = io.StringIO()
try:
    scope = {'__name__': 'tool'}
    with contextlib.redirect_stdout(stream):
        exec(compile(p['code'], '<tool>', 'exec'), scope)
        value = scope['run'](p['args'])
    files = {}
    total = 0
    for path in pathlib.Path('.').rglob('*'):
        if path.is_symlink():
            raise ValueError('Tool created a symlink')
        if path.is_file():
            if any(x.startswith('.') for x in path.parts):
                raise ValueError('Tool created a hidden file')
            if path.stat().st_size > 256000:
                raise ValueError('Tool file too large')
            text = path.read_text()
            total += len(text.encode())
            if total > 256000 or len(files) >= 100:
                raise ValueError('Tool workspace too large')
            files[path.as_posix()] = text
    result = {'value': value, 'files': files, 'stdout': stream.getvalue()[:4000]}
    print(json.dumps(result))
except BaseException:
    print(json.dumps({'error': traceback.format_exc()[-4000:]}))
'''


class DockerSandbox:
    def __init__(self, image='python:3.12-slim', timeout=12):
        self.image = image
        self.timeout = timeout

    def check(self):
        try:
            process = subprocess.run(['docker', 'image', 'inspect', self.image],
                                     capture_output=True, timeout=10)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError('Docker unavailable; host execution is disabled') from exc
        if process.returncode:
            detail = process.stderr.decode(errors='replace')[-1000:].strip()
            raise RuntimeError('Docker unavailable or image missing: ' + detail)

    def execute(self, code, args, files):
        validate(files)
        name = 'stem-' + uuid.uuid4().hex
        command = [
            'docker', 'run', '--rm', '--pull=never', '--name', name,
            '--network=none', '--read-only', '--cap-drop=ALL',
            '--security-opt=no-new-privileges', '--pids-limit=32',
            '--memory=192m', '--memory-swap=192m', '--cpus=0.5',
            '--ulimit', 'cpu=8:8', '--ulimit', 'fsize=1048576:1048576',
            '--user=65534:65534', '--log-driver=none',
            '--tmpfs', '/work:rw,nosuid,nodev,noexec,size=16m,mode=1777',
            '--tmpfs', '/tmp:rw,nosuid,nodev,noexec,size=8m,mode=1777',
            '--workdir=/work', '-i', self.image, 'python', '-I', '-B', '-c', RUNNER,
        ]
        # A file-backed output avoids unbounded host RAM use from hostile stdout.
        # The cap is checked while polling and the container is killed on overflow.
        import tempfile
        import time
        with tempfile.TemporaryFile() as inp, tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
            inp.write(json.dumps({'code': code, 'args': args, 'files': files}).encode())
            inp.seek(0)
            process = subprocess.Popen(command, stdin=inp, stdout=out, stderr=err)
            try:
                deadline = time.monotonic() + self.timeout
                while process.poll() is None:
                    if time.monotonic() > deadline:
                        raise TimeoutError('Container time limit exceeded')
                    if out.tell() + err.tell() > 1_000_000:
                        raise RuntimeError('Container output limit exceeded')
                    time.sleep(0.02)
                if out.tell() + err.tell() > 1_000_000:
                    raise RuntimeError('Container output limit exceeded')
                out.seek(0)
                err.seek(0)
                if process.returncode:
                    raise RuntimeError('Container failed: ' + err.read(4000).decode(errors='replace'))
                result = json.loads(out.read(1_000_001))
            finally:
                if process.poll() is None:
                    process.kill()
                process.wait()
                # Killing the Docker client alone does not stop its container.
                subprocess.run(['docker', 'rm', '-f', name], capture_output=True, timeout=10)
        if 'error' in result:
            raise RuntimeError(result['error'])
        validate(result['files'])
        return result
