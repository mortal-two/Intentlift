from ..core.errors import LiftError


def require(condition, message, kind="validation_failure"):
    if not condition:
        raise LiftError(kind, message)
