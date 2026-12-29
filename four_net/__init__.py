"""Research-only four-network prototype. No implicit execution or promotion."""


def _bot_tools():
    """Bind BOT's namespace before spawn unpickles the worker or any Factory.

    use_engine puts the simulator (which also ships a tools package) first.
    Looking up tools on sys.path, even lazily, is therefore ambiguous. Keep
    sim's search priority intact and restrict just tools to this checkout.
    """
    from importlib.machinery import PathFinder
    from importlib.util import module_from_spec
    from pathlib import Path
    import sys

    root = Path(__file__).resolve().parents[1]
    package = sys.modules.get('tools')
    if package is None:
        spec = PathFinder.find_spec('tools', [str(root)])
        if spec is None or spec.loader is not None:
            raise ImportError('missing BOT tools namespace')
        package = module_from_spec(spec)
        sys.modules['tools'] = package
    for name, module in tuple(sys.modules.items()):
        if name == 'tools' or name.startswith('tools.'):
            path = getattr(module, '__file__', None)
            if path and (root/'tools') not in Path(path).resolve().parents:
                raise ImportError('foreign tools module already loaded')
    package.__path__ = [str(root/'tools')]


_bot_tools()
