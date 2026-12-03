"""Shared syntax for compiler-emitted IntentDSL parallel domains."""
import ast


def dimension_expression(view, axis):
    return f"{view}.dim({axis})"


def view_dimension(node):
    """Return the named view and axis from a static dimension reference."""
    if (isinstance(node, ast.Call) and not node.keywords and len(node.args) == 1
            and isinstance(node.func, ast.Attribute) and node.func.attr == 'dim'
            and isinstance(node.func.value, ast.Name)
            and isinstance(node.args[0], ast.Constant) and type(node.args[0].value) is int):
        return node.func.value.id, node.args[0].value
    return None


def parallel_headers(view, coordinates, *, grouped=False):
    """Render loop headers for the complete logical coordinates of a view."""
    dimensions = tuple(dimension_expression(view, axis) for axis in range(len(coordinates)))
    if grouped and len(coordinates) > 1:
        return [f"    for {', '.join(coordinates)} in I.parallel(({', '.join(dimensions)})):"]
    return [f"{'    ' * (axis + 1)}for {coord} in I.parallel({bound}):"
            for axis, (coord, bound) in enumerate(zip(coordinates, dimensions))]
