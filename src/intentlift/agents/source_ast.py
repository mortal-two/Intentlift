"""Compact, paginated views of Clang's resolved AST for the selected CUDA input."""
from itertools import islice

from ..core.errors import LiftError


PAGE_SIZE = 80


def ast_nodes(root):
    pending = [(0, root)]
    while pending:
        depth, node = pending.pop()
        row = {'depth': depth, 'kind': node.get('kind')}
        for key in ('name', 'opcode', 'value', 'castKind', 'spelling', 'isArrow'):
            if key in node:
                row[key] = node[key]
        if node.get('kind', '').endswith('Decl'):
            row['id'] = node.get('id')
        if 'type' in node:
            row['type'] = node['type']
        if 'ctorType' in node:
            row['constructor'] = node['ctorType'].get('qualType')
        if 'referencedMemberDecl' in node:
            row['member'] = node['referencedMemberDecl']
        if 'referencedDecl' in node:
            row['reference'] = node['referencedDecl']
        yield row
        pending.extend((depth + 1, child) for child in reversed(node.get('inner', [])))


def describe_ast(program, definition, offset):
    helpers = program['device_functions']
    nodes = [program['function'], *helpers.values(), *program['records'], *program['constants'].values()]
    if definition == -1:
        return {'ok': True, 'definitions': [
            {'index': index, 'kind': node['kind'], 'name': node.get('name'),
             'type': node.get('type', {}).get('qualType'), 'id': node['id']}
            for index, node in enumerate(nodes)
        ], 'helper_references': {ref: node['id'] for ref, node in helpers.items()}}
    if not 0 <= definition < len(nodes):
        return LiftError('extension_invalid', 'unknown CUDA AST definition index',
                         definition=definition).record()
    page = list(islice(ast_nodes(nodes[definition]), offset, offset + PAGE_SIZE + 1))
    return {'ok': True, 'definition': definition, 'offset': offset, 'nodes': page[:PAGE_SIZE],
            'next_offset': offset + PAGE_SIZE if len(page) > PAGE_SIZE else None}
