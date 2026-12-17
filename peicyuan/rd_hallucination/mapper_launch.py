"""Amendment 2: guarded in-process prompt patch, then unchanged official argv.

No model imports on module import. Only main() imports the actual wrapper/runner;
CPU tests exercise the patch directly with a fake tokenizer, never inference.
"""
from __future__ import annotations

import __future__
import ast
import hashlib
import importlib
import inspect
import sys
import textwrap

from .common import MAPPER_DESCRIPTION, OFFICIAL, OFFICIAL_COMMIT

# Must precede every upstream import, including when called without -B.
sys.dont_write_bytecode = True

# Verified against qwen.py:406-425 at OFFICIAL_COMMIT. Line endings are
# normalized by inspect.getsource; only common indentation is removed.
VERIFIED_PROMPT_SOURCE_SHA256 = 'f7c3251f1ba8c4ad4430a4753d3e630136d425349bd666935da2b357721dcbae'


class PatchTargetError(RuntimeError):
    """The verified patch contract no longer matches; inference must not start."""


def install_prompt_patch(wrapper_class):
    """Replace exactly the verified method, returning the original for restore.

    Compile the verified method with one extra keyword in its existing call.
    This preserves its messages, template flags and both fallback paths without
    mutating the tokenizer or changing any source file. Fail before assigning a
    replacement if the method, signature or source is not the verified version.
    """
    original = getattr(wrapper_class, '_build_prompt', None)
    if not inspect.isfunction(original):
        raise PatchTargetError('Qwen3TextWrapper._build_prompt is missing or is not a function')
    if getattr(original, '_rd_thinking_disabled', False):
        raise PatchTargetError('Qwen3TextWrapper._build_prompt is already patched; use a fresh process')
    try:
        signature = inspect.signature(original, follow_wrapped=False)
        params = list(signature.parameters.values())
        if ([p.name for p in params] != ['self', 'prompt'] or
                any(p.kind != inspect.Parameter.POSITIONAL_OR_KEYWORD or
                    p.default is not inspect.Parameter.empty for p in params) or
                params[0].annotation is not inspect.Parameter.empty or
                params[1].annotation not in ('str', str) or signature.return_annotation not in ('str', str)):
            raise PatchTargetError('Qwen3TextWrapper._build_prompt signature differs from the verified (self, prompt: str) -> str')
        source = textwrap.dedent(inspect.getsource(original)).replace('\r\n', '\n')
        digest = hashlib.sha256(source.encode('utf-8')).hexdigest()
        if digest != VERIFIED_PROMPT_SOURCE_SHA256:
            raise PatchTargetError(f'Qwen3TextWrapper._build_prompt source differs from verified commit {OFFICIAL_COMMIT}: sha256={digest}')
        tree = ast.parse(source)
        calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Attribute) and node.func.attr == 'apply_chat_template']
        if len(calls) != 1 or [k.arg for k in calls[0].keywords] != ['tokenize', 'add_generation_prompt']:
            raise PatchTargetError('Verified apply_chat_template call is missing or changed')
        calls[0].keywords.append(ast.keyword(arg='enable_thinking', value=ast.Constant(value=False)))
        namespace = dict(original.__globals__)
        code = compile(ast.fix_missing_locations(tree), '<rd_hallucination:thinking-disabled>', 'exec',
                       flags=__future__.annotations.compiler_flag, dont_inherit=True)
        exec(code, namespace)
        replacement = namespace['_build_prompt']
    except PatchTargetError:
        raise
    except (OSError, TypeError, ValueError, SyntaxError, KeyError) as exc:
        raise PatchTargetError(f'Cannot verify Qwen3TextWrapper._build_prompt: {exc}') from exc
    replacement.__module__ = original.__module__
    replacement.__qualname__ = original.__qualname__
    replacement._rd_thinking_disabled = True
    # Assignment is the only runtime mutation, after every verification passes.
    wrapper_class._build_prompt = replacement
    return original


def main():
    # Package parent must be on PYTHONPATH for -m to discover this launcher. Adding
    # the official root here then resolves inference.* independently of cwd.
    if str(OFFICIAL) not in sys.path:
        sys.path.insert(0, str(OFFICIAL))
    try:
        qwen = importlib.import_module('inference.wrappers.qwen')
        wrapper_class = getattr(qwen, 'Qwen3TextWrapper', None)
        original = install_prompt_patch(wrapper_class)
    except PatchTargetError as exc:
        print(f'[FATAL] Thinking-disabled mapper was not started: {exc}', file=sys.stderr, flush=True)
        raise SystemExit(2) from exc
    try:
        print(f'{MAPPER_DESCRIPTION}; official commit {OFFICIAL_COMMIT} (verified prompt source)', flush=True)
        runner = importlib.import_module('inference.runner.eval_hallucination_from_analysis_text')
        # No argv parsing/rebuilding and no model instantiation in this launcher.
        # Official main consumes the original sys.argv[1:] unchanged.
        return runner.main()
    finally:
        wrapper_class._build_prompt = original


if __name__ == '__main__':
    main()
