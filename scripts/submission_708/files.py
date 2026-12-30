"""Trace Python imports to include the source actually used in the project."""
from pathlib import Path
import ast,json,re
def paths():
    result={Path(f) for f in [
        'Classroom-AE708-Alerts.cmd','pyproject.toml','configs/ur-isotropic-wide-20261012-001.yaml',
        'scripts/classroom_live/style.css','requirements/core-tested.txt',
        'scripts/assess_frozen_squared.py','scripts/verify_frozen_squared.py',
        'tests/test_squared_live.py','tests/test_squared_descent_ae.py','tests/test_frozen_squared.py','tests/test_ae708_visibility.py']}
    for sub in ('src/fall_detect','scripts/ae708_visibility','scripts/squared_live','scripts/squared_descent_ae'):
        result.update(p for p in Path(sub).rglob('*') if p.suffix in ('.py','.js','.css','.html'))
    pending=list(result)
    while pending:
        p=pending.pop()
        if p.suffix!='.py':continue
        for v in ast.walk(ast.parse(p.read_text(encoding='utf-8-sig'))):
            if isinstance(v,ast.Import):
                targets=[k.name for k in v.names]
            elif isinstance(v,ast.ImportFrom):
                prefix=(str(p.parents[v.level-1]).replace('\\','.')+'.') if v.level else ''
                base=prefix+(v.module or '')
                targets=[base]+[base.rstrip('.')+'.'+i.name for i in v.names]
            else:continue
            for name in targets:
                if not name.startswith('scripts.'):continue
                path=Path(*name.split('.'))
                for test in (path.with_suffix('.py'),path/'__init__.py',path.parent/'__init__.py'):
                    if test.is_file() and test not in result:
                        pending.append(test)
                        result.add(test)
    return sorted(p.as_posix() for p in result)
if __name__=='__main__':print(json.dumps(paths()))
