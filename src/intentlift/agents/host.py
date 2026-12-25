"""Shared compiler Agent host. Every backend uses the same guarded tools."""
import ast
from bisect import bisect_right
from functools import cached_property
import hashlib
from itertools import islice
import json
import os
from pathlib import Path
import re
import threading
from ..core.cuda_diagnostics import stable_failure
from ..core.errors import LiftError, failure_diagnostic, require, with_compiler_route
from ..core.extension_tree import fingerprint, publish_extensions, snapshot_extensions
from ..core.frontend_compat import RULES_FILE, parse_overloads
from ..core.frontend_rules import AST_RULES_FILE, parse_ast_rules
from ..core.sandbox import ROOT, PACKAGE, EXTENSIONS, KNOWLEDGE, VALIDATION, REFERENCE_PROJECTS, compiler_worker
from .candidate_policy import IdentityDispatch
from .cuda_headers import CudaHeaders


STOP_KINDS = {'no_progress', 'boundary_required', 'dsl_expression_obstacle'}
REPAIR_KINDS = {'capability_missing', 'extension_invalid', 'generated_program_invalid', 'result_mismatch'}
FRONTEND_RULES = {RULES_FILE: parse_overloads, AST_RULES_FILE: parse_ast_rules}
SOURCE_PAGE_CHARS = 12_000


def semantic_state(root):
    """Ignore comments, layout and docstrings for no-progress detection."""
    digest = hashlib.sha256()
    for path in sorted(Path(root).glob('*')):
        if not path.is_file() or path.suffix not in {'.py', '.json'}:
            continue
        digest.update(path.name.encode())
        try:
            if path.suffix == '.py':
                tree = ast.parse(path.read_text())
                for node in ast.walk(tree):
                    if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant) and isinstance(node.body[0].value.value, str):
                            node.body = node.body[1:]
                content = ast.dump(tree, include_attributes=False)
            else:
                content = json.dumps(json.loads(path.read_text()), sort_keys=True)
        except (SyntaxError, ValueError):
            content = path.read_text()
        digest.update(content.encode())
    return digest.hexdigest()


def function(name, description, properties=None, required=None):
    return {'type': 'function', 'name': name, 'description': description, 'strict': True,
            'parameters': {'type': 'object', 'properties': properties or {},
                           'required': required or [], 'additionalProperties': False}}


TEXT = {'type': 'string'}
OFFSET = {'type': 'integer', 'minimum': 0, 'maximum': 2147483647}
TOOLS = [
    function('task_context', 'Read the request, CUDA source preview, failure, observations, needs_repair and rules_path. '
             'If cuda_source_next is present, use read_cuda_source to read more.'),
    function('read_cuda_source', 'Read a page of the original CUDA source. Start at a diagnostic line and column, '
             'or follow next from the previous page. Line and column start at 1.',
             {'line': {'type': 'integer', 'minimum': 1}, 'column': {'type': 'integer', 'minimum': 1}},
             ['line', 'column']),
    function('inspect', 'Read the candidate pipeline, registered components, frontend_ast rules and frontend compatibility declarations.'),
    function('cuda_ast', 'Read the current CUDA parsed with candidate frontend rules. Use definition=-1 and offset=0 to list definitions, then a returned definition index to read nodes. Definition 0 is the entry. Follow next_offset for more nodes.',
             {'definition': {'type': 'integer', 'minimum': -1},
              'offset': OFFSET},
             ['definition', 'offset']),
    function('list_cuda_headers', 'List headers actually included by Clang for this input. Start at offset=0. Empty query lists paths. A nonempty query matches a path substring.',
             {'query': TEXT, 'offset': OFFSET}, ['query', 'offset']),
    function('read_cuda_header', 'Read a dependency using its index from list_cuda_headers. Empty query reads a line window with offset=first_line-1. A nonempty query returns matching source lines and line numbers.',
             {'index': OFFSET, 'query': TEXT, 'offset': OFFSET}, ['index', 'query', 'offset']),
    function('read_file', 'Read compiler or knowledge files by repository-relative path, component filename or approved absolute path. Also reads the current CUDA source.', {'path': TEXT}, ['path']),
    function('propose_changes',
             'Submit one change group using paths relative to extensions/. '
             'Set content to complete file text to add or replace a file. '
             'Set content to null to delete an existing extension file and update its references in the same group. '
             'Actual changes automatically recompile and validate the current CUDA. '
             'Explain the semantic effect in functional_basis and the retained behavior in preservation_analysis.',
             {'files': {'type': 'array', 'items': {'type': 'object',
                        'properties': {'path': TEXT, 'content': {'type': ['string', 'null']}},
                        'required': ['path', 'content'], 'additionalProperties': False}},
              'functional_basis': TEXT, 'preservation_analysis': TEXT}, ['files', 'functional_basis', 'preservation_analysis']),
    function('edit_extensions', 'Edit existing candidate extension files as one change group using paths relative to extensions/. old_text must identify one occurrence, and occurrence is its one-based occurrence number. Use 1 for a unique match or the requested match when text repeats. Actual changes trigger the same recompilation and validation as propose_changes. Provide the same functional_basis and preservation_analysis.',
             {'edits': {'type': 'array', 'items': {'type': 'object', 'properties': {
                         'path': TEXT, 'old_text': TEXT, 'new_text': TEXT,
                         'occurrence': {'type': 'integer', 'minimum': 1}},
                         'required': ['path', 'old_text', 'new_text', 'occurrence'], 'additionalProperties': False}},
              'functional_basis': TEXT, 'preservation_analysis': TEXT}, ['edits', 'functional_basis', 'preservation_analysis']),
    function('compile', 'Compile the current CUDA with candidate extensions. Returns attempt and DSL, or a preview and line count for large DSL. Use read_generated for the remaining source.'),
    function('read_generated', 'Read DSL generated in this session using its attempt and the location from the diagnostic. line and column start at 1.',
             {'attempt': {'type': 'integer', 'minimum': 1},
              'line': {'type': 'integer', 'minimum': 1, 'maximum': 2147483647},
              'column': {'type': 'integer', 'minimum': 1, 'maximum': 2147483647}},
             ['attempt', 'line', 'column']),
    function('validate', 'Recompile the current CUDA with candidate extensions and run protected runtime validation on that DSL. A successful repair is accepted and published by the host.'),
    function('stop', 'Request an evidenced stop. Set kind to no_progress, boundary_required or dsl_expression_obstacle. evidence states the concrete blocker. next_requirement states what is needed to continue. The host may return review_agent_stop for a no_progress request.',
             {'kind': {'type': 'string', 'enum': sorted(STOP_KINDS)}, 'evidence': TEXT,
              'next_requirement': TEXT}, ['kind', 'evidence', 'next_requirement']),
]


class AgentHost:
    def __init__(self, request, validator, work, model=None, backend="api", extension_root=None):
        self.request = request
        self.validator = validator
        self.work = Path(work).resolve()
        self.model = model
        self.backend = backend
        self._tool_lock = threading.RLock()
        self.extensions = Path(extension_root or EXTENSIONS).resolve(strict=True)
        protected = (PACKAGE / 'core', PACKAGE / 'agents', KNOWLEDGE, VALIDATION)
        require(not any(self.extensions.is_relative_to(path) or path.is_relative_to(self.extensions)
                        for path in (*protected, *REFERENCE_PROJECTS)),
                "invalid extension maintenance root", "boundary_required")
        self.needs_repair = True
        self.failure = {}
        self.last_failure = None
        self.source_diagnosed = False
        self.source_ast = None
        self.source_locations = {}
        self.source_ast_rules = None
        self.cuda_headers = CudaHeaders(request)
        self.tool_calls = 0
        self.seen_idle = set()
        self.failed_states = set()
        self.warned_states = set()
        self.reviewed_stop = None
        self.candidate = self.work / 'candidate'
        self.original = snapshot_extensions(self.extensions, self.candidate)
        self.protected = {path: fingerprint(path) for path in protected}
        self.attempt = 0
        self.accepted = None
        self.stopped = None
        self.changes = []
        self.observations = []

    def compile(self):
        self.attempt += 1
        has_structure = self.source_diagnosed or 'input_structure' in self.failure.get('details', {})
        result = compiler_worker({**self.request, 'extension_root': str(self.candidate)},
                                 diagnose_source=not has_structure)
        self.source_diagnosed = has_structure or 'input_structure' in result.get('details', {})
        record = {k: v for k, v in result.items() if k != 'dsl'}
        record.update({'action': 'compile', 'attempt': self.attempt})
        self.observations.append(record)
        if result.get('ok'):
            path = self.work / f'generated_{self.attempt}.intent.py'
            path.write_text(result['dsl'])
            result['dsl_path'] = str(path)
        return result

    def read_source_ast(self, definition, offset):
        from .source_ast import describe_ast

        paths = [self.candidate / name for name in FRONTEND_RULES]
        rules = tuple(path.read_bytes() if path.exists() else None for path in paths)
        if self.source_ast is None or rules != self.source_ast_rules:
            result = compiler_worker({**self.request, 'action': 'source_ast',
                                      'extension_root': str(self.candidate)})
            if not result['ok']:
                return result
            self.source_ast = result['parsed']
            self.source_locations = result['source_locations']
            self.source_ast_rules = rules
        return describe_ast(self.source_ast, definition, offset, self.source_locations)

    def read_generated(self, attempt, line, column):
        path = self.work / f'generated_{attempt}.intent.py'
        if attempt > self.attempt or not path.is_file():
            return LiftError('extension_invalid', 'no generated DSL for this compilation attempt',
                             attempt=attempt).record()
        with path.open() as source:
            window = [
                {'line': n, 'text': content.rstrip('\n')[column - 1:column + 599]}
                for n, content in enumerate(islice(source, line - 1, line + 10), line)
            ]
        return {'ok': True, 'attempt': attempt, 'column': column, 'lines': window}

    def validate(self):
        self.check_protected()
        result = self.compile()
        if not result.get('ok'):
            return {**result, 'attempt': self.attempt}
        dsl_path = result['dsl_path']
        validated = result['compiler_sha256']
        result = with_compiler_route(
            self.validator.validate(dsl_path, self.work / f'validation_{self.attempt}', generated=True), result)
        if not result.get('ok') and result.get('kind') in REPAIR_KINDS:
            self.needs_repair = True
        self.check_protected()
        self.observations.append({'action': 'validate', 'compiler_sha256': validated, 'attempt': self.attempt,
                                  'ok': result['ok'], **failure_diagnostic(result)})
        if result.get('ok'):
            require(self.changes or not self.needs_repair, 'Agent must explain a general compiler change before acceptance', 'boundary_required')
            published = publish_extensions(self.extensions, self.candidate, self.original, validated)
            self.accepted = {**result, 'compiler_sha256': published,
                             'dsl_path': dsl_path,
                             'accepted_components': sorted({f for change in self.changes for f in change['files']})}
        feedback = {'ok': result['ok'], 'attempt': self.attempt, **failure_diagnostic(result)}
        if result['ok']:
            feedback['numeric_verdict'] = result['numeric_verdict']
        return feedback

    def check_protected(self):
        for path, digest in self.protected.items():
            require(fingerprint(path) == digest, 'protected framework, knowledge or runtime validation changed during iteration',
                    'boundary_required')

    @cached_property
    def source_snapshot(self):
        raw = Path(self.request['source']).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == self.request['source_sha256'],
                'CUDA source changed before the repair session read it', 'input_invalid')
        text = raw.decode('utf-8', errors='backslashreplace').replace('\r\n', '\n').replace('\r', '\n')
        return text, [0, *(match.end() for match in re.finditer('\n', text))]

    def read_cuda_source(self, line, column):
        text, starts = self.source_snapshot
        require(1 <= line <= len(starts), 'CUDA source line is outside the file', 'extension_invalid', line=line)
        first = starts[line - 1]
        line_end = starts[line] - 1 if line < len(starts) else len(text)
        offset = first + column - 1
        require(1 <= column and offset <= line_end, 'CUDA source column is outside the line',
                'extension_invalid', line=line, column=column)
        end = min(offset + SOURCE_PAGE_CHARS, len(text))
        next_page = None
        if end < len(text):
            next_line = bisect_right(starts, end)
            next_page = {'line': next_line, 'column': end - starts[next_line - 1] + 1}
        return {'ok': True, 'content': text[offset:end], 'line': line, 'column': column, 'next': next_page}

    def read_file(self, path):
        requested = Path(path).expanduser()
        if requested.is_absolute():
            target = requested.resolve()
            if target == Path(self.request['source']).resolve():
                return self.read_cuda_source(1, 1)
            for extension in (self.candidate, self.extensions, EXTENSIONS):
                if target.is_relative_to(extension):
                    target = (self.candidate / target.relative_to(extension)).resolve()
                    root = self.candidate
                    break
            else:
                if target.is_relative_to(PACKAGE):
                    root = PACKAGE
                elif target in (ROOT / 'README.md', ROOT / 'AGENTS.md'):
                    root = ROOT
                else:
                    raise LiftError('boundary_required', 'read path outside the compiler, knowledge and selected source', requested_path=path)
        else:
            parts = requested.parts
            if parts[:3] == ('src', 'intentlift', 'extensions'):
                root, suffix = self.candidate, Path(*parts[3:])
            elif parts[:1] == ('extensions',):
                root, suffix = self.candidate, Path(*parts[1:])
            elif len(parts) == 1 and (requested.suffix in {'.py', '.json'}
                                      or (self.candidate / requested).is_file()):
                root, suffix = self.candidate, requested
            elif parts[:2] == ('src', 'intentlift'):
                root, suffix = PACKAGE, Path(*parts[2:])
            elif parts[:1] in {('core',), ('agents',), ('validation',)}:
                root, suffix = PACKAGE, requested
            elif parts[:1] == ('knowledge',):
                root, suffix = KNOWLEDGE, Path(*parts[1:])
            elif str(requested) in {'README.md', 'AGENTS.md'}:
                root, suffix = ROOT, requested
            else:
                raise LiftError('boundary_required', 'read access limited to compiler and knowledge', requested_path=path)
            target = (root / suffix).resolve()
        require(target.is_relative_to(root) and target.suffix in {'.py', '.json', '.md'},
                'invalid read path', 'boundary_required', requested_path=path)
        if not target.is_file():
            components = sorted(p.name for p in self.candidate.iterdir() if p.is_file())
            return LiftError('extension_invalid', 'Compiler file not found; component filenames may be read directly.',
                             diagnostic_code='compiler_file_not_found', requested_path=path,
                             available_components=components).record()
        return {'ok': True, 'content': target.read_text()}

    def editable_extension(self, name):
        relative = Path(name)
        require(len(relative.parts) == 1 and relative.name not in {'__init__.py', '.', '..'}
                and (relative.suffix == '.py' or relative.name == 'pipeline.json' or relative.name in FRONTEND_RULES),
                'only direct extension Python files and supported extension declarations are writable',
                'boundary_required')
        path = self.candidate / relative
        require(not path.is_symlink(), 'extension symlink forbidden', 'boundary_required')
        return path

    def _check_deletion_dependencies(self, deleted):
        """Reject deletions that are still referenced by the candidate tree.

        The Agent may remove genuinely unused helpers, but a successful compile
        alone is not enough evidence for deleting a registered component. A
        conservative token scan catches imports and pipeline references before
        the files are removed. The normal compile and validation steps remain
        the final check for dependencies that are expressed indirectly.
        """
        names = {Path(name).stem for name in deleted}
        if not names:
            return
        pattern = re.compile(r"(?<![A-Za-z0-9_])(?:" + "|".join(
            re.escape(name) for name in sorted(names, key=len, reverse=True)
        ) + r")(?![A-Za-z0-9_])")
        for path in sorted(self.candidate.iterdir()):
            if not path.is_file() or path.name in deleted or path.suffix not in {'.py', '.json'}:
                continue
            try:
                content = path.read_text()
            except UnicodeDecodeError:
                continue
            match = pattern.search(content)
            referenced = next((name for name in deleted
                               if Path(name).stem == (match.group() if match else None)), None)
            require(match is None,
                    'cannot delete an extension still referenced by the candidate tree',
                    'boundary_required', file=referenced,
                    referenced_by=path.name)

    def propose_changes(self, files, functional_basis, preservation_analysis):
        require(self.needs_repair, "normal compilation needs no Agent modification", "boundary_required")
        require(functional_basis.strip() and preservation_analysis.strip(), 'generality and preservation explanations required', 'boundary_required')
        require(files, 'empty compiler change group', 'boundary_required')
        staged = {}
        for item in files:
            path = self.editable_extension(item['path'])
            content = item['content']
            if content is None:
                require(path.name not in {'pipeline.json', AST_RULES_FILE},
                        'required compiler declaration file must be kept', 'extension_invalid', file=path.name)
                require(path.is_file(), 'delete requires an existing candidate file',
                        'extension_invalid', file=path.name)
                staged[path.name] = None
                continue
            require(len(content) <= 200_000, 'component too large', 'boundary_required')
            if path.suffix == '.py':
                IdentityDispatch(path.name).visit(ast.parse(content))
            elif path.name in FRONTEND_RULES:
                FRONTEND_RULES[path.name](content)
            else:
                data = json.loads(content)
                require(isinstance(data, list) and data and all(isinstance(x, str) for x in data),
                        'invalid pipeline list', 'extension_invalid')
            staged[path.name] = content
        self._check_deletion_dependencies({name for name, content in staged.items() if content is None})
        before = fingerprint(self.candidate)
        for name, content in staged.items():
            path = self.candidate / name
            if content is None:
                path.unlink()
            else:
                path.write_text(content)
        after = fingerprint(self.candidate)
        self.changes.append({'files': list(staged), 'functional_basis': functional_basis,
                             'preservation_analysis': preservation_analysis,
                             'changed': before != after})
        return {'ok': True, 'changed': before != after, 'compiler_sha256': after}

    def edit_extensions(self, edits, functional_basis, preservation_analysis):
        staged = {}
        for edit in edits:
            path = self.editable_extension(edit['path'])
            require(path.is_file(), 'edit requires an existing candidate file', 'extension_invalid', file=path.name)
            content = staged[path.name] if path.name in staged else path.read_text()
            old = edit['old_text']
            count = content.count(old) if old else 0
            occurrence = edit.get('occurrence')
            require(old and count and (count == 1 if occurrence is None else 1 <= occurrence <= count),
                    'edit text must identify one occurrence or provide a valid occurrence number',
                    'extension_invalid', file=path.name, occurrences=count)
            if occurrence is None:
                staged[path.name] = content.replace(old, edit['new_text'], 1)
            else:
                start = -1
                for _ in range(occurrence):
                    start = content.find(old, start + 1)
                staged[path.name] = content[:start] + edit['new_text'] + content[start + len(old):]
        return self.propose_changes([{'path': name, 'content': content} for name, content in staged.items()],
                                    functional_basis, preservation_analysis)

    def dispatch(self, name, args):
        if name == 'task_context':
            return {'ok': True, **self.context()}
        if name == 'read_cuda_source':
            return self.read_cuda_source(**args)
        if name == 'inspect':
            return compiler_worker({'action': 'inspect', 'extension_root': str(self.candidate)})
        if name == 'cuda_ast':
            return self.read_source_ast(**args)
        if name == 'list_cuda_headers':
            return self.cuda_headers.list(self.candidate, **args)
        if name == 'read_cuda_header':
            return self.cuda_headers.read(**args)
        if name == 'read_file':
            return self.read_file(**args)
        if name == 'read_generated':
            return self.read_generated(**args)
        if name in {'propose_changes', 'edit_extensions'}:
            apply = self.propose_changes if name == 'propose_changes' else self.edit_extensions
            proposed = apply(**args)
            if proposed['changed']:
                return {**proposed, **self.validate(), 'validation_triggered': True}
            return proposed
        if name == 'compile':
            result = self.compile()
            if result.get('ok') and len(result['dsl']) > 12_000:
                dsl = result.pop('dsl')
                result.pop('dsl_path')
                result.update(dsl_lines=dsl.count('\n'), dsl_preview=dsl[:1_200])
            return {**result, 'attempt': self.attempt}
        if name == 'validate':
            return self.validate()
        if name == 'stop':
            require(args['kind'] in STOP_KINDS and args['evidence'].strip() and args['next_requirement'].strip(),
                    'stop requires concrete evidence and next requirement', 'boundary_required')
            latest = self.last_failure or self.failure
            if args['kind'] == 'no_progress' and latest.get('kind') in REPAIR_KINDS:
                state = (semantic_state(self.candidate), stable_failure(failure_diagnostic(latest)))
                if state != self.reviewed_stop:
                    self.reviewed_stop = state
                    return LiftError('extension_invalid',
                                     'Reconsider next_requirement using last_failure. If a compiler change can be '
                                     'tested in this session, submit a coherent part and continue from its diagnostic. '
                                     'If no distinct attempt can be tested, identify the missing evidence and call '
                                     'stop with kind=no_progress again.',
                                     diagnostic_code='review_agent_stop', last_failure=latest,
                                     next_requirement=args['next_requirement']).record()
            self.stopped = {'ok': False, **args}
            self.stopped.update(self.stop_diagnostics('agent_reported'))
            return self.stopped
        raise LiftError('boundary_required', 'unknown tool requested')

    def instructions(self):
        return (KNOWLEDGE / 'compiler.md').read_text()

    def context(self):
        page = self.read_cuda_source(1, 1)
        continuation = {'cuda_source_next': page['next']} if page['next'] is not None else {}
        return {'rules_path': 'knowledge/compiler.md', 'failure': failure_diagnostic(self.failure),
                'request': self.request,
                'cuda_source': page['content'], **continuation,
                'needs_repair': self.needs_repair, 'observations': self.observations}

    def stop_diagnostics(self, trigger):
        diagnostics = {'stop_trigger': trigger}
        failure = self.last_failure or self.failure
        if failure:
            diagnostics['last_failure'] = failure_diagnostic(failure)
        return diagnostics

    def idle(self):
        state = semantic_state(self.candidate)
        if state in self.seen_idle:
            self.stopped = {'ok': False, 'kind': 'no_progress',
                            'evidence': 'unchanged compiler and repeated response without an actionable tool call',
                            'next_requirement': 'a distinct evidence-based compiler modification plan',
                            **self.stop_diagnostics('repeated_idle')}
        self.seen_idle.add(state)
        return LiftError('extension_invalid',
                         'Call a registered tool for the next evidence-based action, or call stop with concrete '
                         'evidence and next_requirement.').record()

    def invoke(self, name, args):
        # MCP clients may submit tools concurrently; candidate changes and runtime
        # acceptance must observe one ordered compiler state across all backends.
        with self._tool_lock:
            try:
                return self._invoke(name, args)
            except LiftError as exc:
                self.stopped = exc.record()
                raise

    def _invoke(self, name, args):
        from jsonschema import Draft202012Validator
        schemas = {tool['name']: tool['parameters'] for tool in TOOLS}
        require(name in schemas, 'unknown tool requested', 'boundary_required')
        errors = list(Draft202012Validator(schemas[name]).iter_errors(args))
        if errors:
            return LiftError('extension_invalid', errors[0].message[:1000]).record()
        if (self.accepted is not None or self.stopped is not None) and name not in {
                'task_context', 'inspect', 'read_file', 'read_cuda_source', 'cuda_ast', 'read_generated',
                'list_cuda_headers', 'read_cuda_header'}:
            return self.accepted or self.stopped
        self.check_protected()
        self.tool_calls += 1
        try:
            result = self.dispatch(name, args)
        except LiftError as exc:
            if exc.kind not in REPAIR_KINDS:
                raise
            result = exc.record()
        except (ValueError, TypeError, KeyError, SyntaxError) as exc:
            result = LiftError('extension_invalid', str(exc)[:1000]).record()
        if (name in {'compile', 'validate', 'propose_changes', 'edit_extensions'}
                and not result.get('ok') and result.get('kind') in REPAIR_KINDS):
            self.last_failure = failure_diagnostic(result)
            identity = stable_failure(self.last_failure)
            signature = (semantic_state(self.candidate), json.dumps(identity, sort_keys=True))
            if signature in self.failed_states:
                if signature in self.warned_states:
                    self.stopped = {'ok': False, 'kind': 'no_progress',
                                    'evidence': 'identical compiler state and failure repeated after explicit no-progress feedback',
                                    'next_requirement': 'a distinct evidence-based compiler modification',
                                    **self.stop_diagnostics('repeated_failure')}
                else:
                    result['next_step_required'] = ('The compiler state and diagnostic are unchanged. Submit a change '
                                                    'based on new evidence, or call stop with kind=no_progress.')
                    self.warned_states.add(signature)
            self.failed_states.add(signature)
        if result.get('kind') == 'source_result_mismatch':
            self.stopped = result
            return result
        if not result.get('ok') and result.get('kind') not in REPAIR_KINDS | STOP_KINDS:
            raise LiftError.from_record(result)
        return result

    def run(self, failure):
        from .config import create_backend
        self.failure = failure
        self.needs_repair = True
        try:
            backend = create_backend(self.backend, self.model)
            statistics = backend.run(self, failure)
        except LiftError as exc:
            exc.details.setdefault('last_failure', self.last_failure or failure_diagnostic(failure))
            raise
        require(self.accepted is not None or self.stopped is not None,
                'Agent exited before validation or an evidenced stop', 'agent_protocol_failure')
        result = {**(self.accepted or self.stopped), 'agent_backend': self.backend,
                  'agent_tool_calls': self.tool_calls, **statistics}
        safe = {'initial_failure': failure, 'result': result,
                'compiler_changes': self.changes, 'observations': self.observations}
        (self.work / 'agent_result.json').write_text(json.dumps(safe, indent=2))
        return result

