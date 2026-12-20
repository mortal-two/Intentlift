"""Resolve diagnostic declaration references against the parse that failed."""
import re

from .cuda_declarations import walk


DECLARATION_FIELDS = ('declaration', 'declaration_id', 'referencedDecl', 'referencedMemberDecl')
CLANG_ID = re.compile(r'0x[0-9a-fA-F]+\Z')


def source_roots(program):
    return [program['function'], *program['device_functions'].values(),
            *program['records'], *program['constants'].values()]


def diagnostic_refs(details):
    for field in DECLARATION_FIELDS:
        value = details.get(field)
        identity = value.get('id') if isinstance(value, dict) else value
        if isinstance(identity, str) and CLANG_ID.fullmatch(identity):
            yield field, identity


def add_declarations(details, program, locations):
    causes = details.get('causes')
    records = [details]
    if isinstance(causes, list):
        records.extend(cause.get('details', {}) for cause in causes if isinstance(cause, dict))
    targets = [(record, field, identity) for record in records if isinstance(record, dict)
               for field, identity in diagnostic_refs(record)]
    if not targets:
        return
    wanted = {identity for _, _, identity in targets}
    declarations = {identity: node for group in ('device_functions', 'constants')
                    for identity, node in program[group].items() if identity in wanted}
    references = {}
    uses = {}
    for root in source_roots(program):
        for node in walk(root):
            identity = node.get('id')
            if identity in wanted and node.get('kind', '').endswith('Decl'):
                declarations.setdefault(identity, node)
            reference = node.get('referencedDecl', {})
            target = reference.get('id') or node.get('referencedMemberDecl')
            if target in wanted:
                references.setdefault(target, reference or node)
                loc = locations.get(identity)
                if loc:
                    positions = uses.setdefault(target, [])
                    if loc not in positions and len(positions) < 4:
                        positions.append(loc)
    for record, field, identity in targets:
        declaration = declarations.get(identity)
        node = declaration or references.get(identity)
        if node is None:
            continue
        children = node.get('inner', []) if declaration is not None else []
        evidence = {
            'field': field,
            'name': node.get('name'),
            'kind': node.get('kind'),
            'type': node.get('type', {}).get('qualType'),
            'declaration_retained': declaration is not None,
            'child_count': len(children),
            'children': [{key: child[key][:160] if isinstance(child[key], str) else child[key]
                          for key in ('kind', 'value') if key in child}
                         for child in children[:12]],
            'reference_locations': sorted(uses.get(identity, []), key=lambda loc: (loc['line'], loc['column'])),
        }
        if declaration is not None:
            location = locations.get(node.get('id'))
            if location:
                evidence['declaration_location'] = location
        if evidence['kind'] == 'VarDecl':
            evidence['initializer_available'] = any(child.get('kind') and not child['kind'].endswith('Attr')
                                                    for child in children)
        if evidence['kind'] in {'FunctionDecl', 'CXXMethodDecl', 'CXXConversionDecl',
                                'CXXConstructorDecl', 'CXXDestructorDecl'}:
            evidence['body_available'] = any(child.get('kind') == 'CompoundStmt' for child in children)
        existing = record.get('source_declarations')
        record['source_declarations'] = [*existing, evidence] if isinstance(existing, list) else [evidence]


def stable_failure(value):
    """Exclude observation artifacts from repeated-failure comparisons."""
    if isinstance(value, list):
        return [stable_failure(item) for item in value]
    if not isinstance(value, dict):
        return value
    excluded = {'input_structure', 'diagnostic', 'compatibility_diagnostic',
                'compiler_route', 'compiler_route_truncated', 'checks'}
    evidence = value.get('source_declarations')
    resolved = ({item.get('field') for item in evidence if isinstance(item, dict)
                 and isinstance(item.get('field'), str)} if isinstance(evidence, list) else set())
    return {key: stable_failure(item) for key, item in value.items() if key not in excluded | resolved}
