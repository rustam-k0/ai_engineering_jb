"""The only host file boundary: bounded text snapshots, never host execution."""
from pathlib import Path, PurePosixPath

MAX_BYTES = 256_000
MAX_FILES = 100


def relative(name):
    path = PurePosixPath(name)
    if (not isinstance(name, str) or not name or path.is_absolute()
            or any(part.startswith('.') for part in path.parts)
            or '\\' in name or ':' in name or str(path) != name):
        raise ValueError('Only canonical relative, non-hidden paths are allowed')
    return path


def validate(files):
    if not isinstance(files, dict) or len(files) > MAX_FILES:
        raise ValueError('Workspace file limit exceeded')
    total = 0
    for name, content in files.items():
        relative(name)
        if not isinstance(content, str):
            raise ValueError('Workspace accepts UTF-8 text only')
        total += len(name.encode()) + len(content.encode())
    if total > MAX_BYTES:
        raise ValueError('Workspace byte limit exceeded')
    return files


def snapshot(root):
    root = Path(root)
    files = {}
    for path in root.rglob('*'):
        if path.is_symlink():
            raise ValueError('Workspace must not contain symlinks')
        if path.is_file():
            name = path.relative_to(root).as_posix()
            relative(name)  # Reject hidden files, including secrets; never silently include them.
            if path.stat().st_size > MAX_BYTES:
                raise ValueError('Workspace byte limit exceeded')
            files[name] = path.read_text(encoding='utf-8')
    return validate(files)


def materialize(root, files):
    validate(files)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    # The caller owns a private temporary directory; never overwrite a user's repo.
    for name, content in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding='utf-8')
