"""SpotMAX uses the current Cell-ACDC import paths.

Cell-ACDC's package-layout refactor (after v1.9.0) moved most modules
(e.g., `cellacdc.widgets.myMessageBox` ->
`cellacdc.shared.widgets.message_box.myMessageBox`). The old paths still
work but emit a `MovedWarning` and will eventually be removed. SpotMAX
imports the new paths when `spotmax.ACDC_PACKAGE_LAYOUT` is True and the old
ones (Cell-ACDC <= 1.9.0) in the `else` branch of
`if ACDC_PACKAGE_LAYOUT:` blocks.

With Cell-ACDC <= 1.9.0 installed these tests pass trivially (or are
skipped), since there are no moved paths.
"""
import ast
import importlib.util
import os
import re
import subprocess
import sys
import textwrap

import pytest

import spotmax

SPOTMAX_PATH = os.path.dirname(os.path.abspath(spotmax.__file__))

# Local scratch files ignored by git (see .gitignore)
EXCLUDED_FILES = {'qtest.py', 'test.py'}

MOVED_MESSAGE = 'Cell-ACDC import path moved'


def _compat_moves():
    if importlib.util.find_spec('cellacdc._compat_moves') is None:
        pytest.skip('Installed Cell-ACDC does not have the package layout')
    from cellacdc import _compat_moves
    return _compat_moves


def _is_flag_test(node):
    return isinstance(node, ast.Name) and node.id == 'ACDC_PACKAGE_LAYOUT'


def _old_layout_nodes(tree):
    """Nodes inside the `else` branch of `if ACDC_PACKAGE_LAYOUT:` blocks
    (the imports for Cell-ACDC <= 1.9.0)."""
    nodes = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and _is_flag_test(node.test):
            for stmt in node.orelse:
                nodes.update(ast.walk(stmt))
    return nodes


def _moved_reason(path, moves):
    """Why the dotted cellacdc `path` is an old import path, or None."""
    parts = path.split('.')
    for i in range(len(parts), 1, -1):
        module = '.'.join(parts[:i])
        if module in moves.OLD_MODULES or module in moves.MODULE_ALIASES:
            return f'{module} is an old module'
        if i < len(parts):
            name = parts[i]
            if name in moves.PLUGIN_API.get(module, ()):
                return None
            entry = moves.NAME_MOVES.get(module, {}).get(name)
            if entry is not None:
                home, attr = entry
                new = home if attr is None else f'{home}.{attr}'
                return f'moved to {new}'
    return None


def _attr_chain(node):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return parts[::-1]
    return None


def find_old_cellacdc_paths(root, moves):
    """List the old Cell-ACDC paths used in the .py files under `root`,
    outside the `else` branches of `if ACDC_PACKAGE_LAYOUT:` blocks."""
    problems = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d != '__pycache__']
        for filename in filenames:
            if not filename.endswith('.py'):
                continue
            filepath = os.path.join(dirpath, filename)
            if filename in EXCLUDED_FILES and dirpath == root:
                continue
            with open(filepath, encoding='utf-8') as file:
                tree = ast.parse(file.read())
            skip = _old_layout_nodes(tree)
            rel = os.path.relpath(filepath, root)
            bindings = {}
            for node in ast.walk(tree):
                if node in skip:
                    continue
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name.split('.')[0] != 'cellacdc':
                            continue
                        paths = [(alias.name, alias.asname or 'cellacdc')]
                        if alias.asname is None:
                            paths = [(alias.name, None), ('cellacdc', 'cellacdc')]
                        for path, name in paths:
                            reason = _moved_reason(path, moves)
                            if reason:
                                problems.append(f'{rel}:{node.lineno} {path} ({reason})')
                            if name:
                                bindings[name] = path
                elif isinstance(node, ast.ImportFrom):
                    module = node.module or ''
                    if node.level or module.split('.')[0] != 'cellacdc':
                        continue
                    for alias in node.names:
                        path = f'{module}.{alias.name}'
                        reason = _moved_reason(path, moves)
                        if reason:
                            problems.append(f'{rel}:{node.lineno} {path} ({reason})')
                        bindings[alias.asname or alias.name] = path
            for node in ast.walk(tree):
                if node in skip or not isinstance(node, ast.Attribute):
                    continue
                chain = _attr_chain(node)
                if not chain or chain[0] not in bindings:
                    continue
                path = '.'.join([bindings[chain[0]], *chain[1:]])
                reason = _moved_reason(path, moves)
                if reason:
                    problems.append(f'{rel}:{node.lineno} {path} ({reason})')
    return sorted(set(problems))


def test_no_old_cellacdc_paths_in_source():
    moves = _compat_moves()
    problems = find_old_cellacdc_paths(SPOTMAX_PATH, moves)
    assert not problems, (
        'Old Cell-ACDC import paths (use the new path in an '
        '`if ACDC_PACKAGE_LAYOUT:` block, see CODEMAP.md of Cell-ACDC):\n'
        + '\n'.join(problems)
    )


def test_layout_flag_matches_installed_cellacdc():
    has_compat = importlib.util.find_spec('cellacdc._compat_moves') is not None
    assert spotmax.ACDC_PACKAGE_LAYOUT == has_compat


def test_imports_emit_no_moved_warning():
    # Fresh interpreter: modules imported by other tests would not be
    # imported (and warn) again
    code = textwrap.dedent(f"""
        import importlib
        import warnings
        warnings.filterwarnings('error', message={MOVED_MESSAGE!r})
        import spotmax
        modules = [
            'spotmax.pipe', 'spotmax.core', 'spotmax.io', 'spotmax.utils',
            'spotmax.config', 'spotmax.prompts', 'spotmax._warnings',
        ]
        if spotmax.GUI_INSTALLED:
            modules += [
                'spotmax.widgets', 'spotmax.dialogs', 'spotmax.qtworkers',
                'spotmax.gui',
            ]
        for module in modules:
            importlib.import_module(module)
    """)
    env = {**os.environ, 'QT_QPA_PLATFORM': 'offscreen'}
    result = subprocess.run(
        [sys.executable, '-c', code], capture_output=True, text=True, env=env
    )
    assert result.returncode == 0, result.stderr[-3000:]


def test_config_widget_names_resolve():
    if not spotmax.GUI_INSTALLED:
        pytest.skip('GUI libraries not installed')
    from spotmax import widgets

    with open(os.path.join(SPOTMAX_PATH, 'config.py'), encoding='utf-8') as file:
        src = file.read()
    pattern = r"'(?:formWidgetFunc|autoTuneWidget)': '(\w+)\.(\w+)'"
    names = set(re.findall(pattern, src))
    assert names
    widgets_globals = vars(widgets)
    # Same lookup as `widgets.ParamFormWidget`
    missing = [
        f'{module}.{attr}' for module, attr in sorted(names)
        if not hasattr(widgets_globals.get(module), attr)
        and attr not in widgets_globals
    ]
    assert not missing, f'Widgets not found in spotmax.widgets: {missing}'
