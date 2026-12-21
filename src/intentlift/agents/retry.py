"""Restart recoverable repair sessions from the current official compiler."""
import shutil
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from ..core.errors import LiftError, failure_diagnostic, with_compiler_route
from ..core.sandbox import compiler_worker
from .config import API_FAILURE_KINDS
from .host import AgentHost, REPAIR_KINDS


MAX_AGENT_SESSIONS = 3
RETRY_DELAY_SECONDS = 30
TRANSIENT_HTTP_STATUS = {408, 409, 429, 500, 502, 503, 504}
TRANSIENT_API_ERRORS = {'APIConnectionError', 'APITimeoutError'}
ATTEMPT_FIELDS = ('ok', 'kind', 'message', 'stage', 'diagnostic_code', 'compiler_sha256',
                  'agent_tool_calls', 'agent_api_calls', 'stop_trigger', 'next_requirement')


def compile_and_validate(request, validator, work):
    compilation = compiler_worker(request, diagnose_source=True)
    if not compilation['ok']:
        return compilation
    artifact = work / 'generated.intent.py'
    artifact.write_text(compilation['dsl'])
    result = with_compiler_route(validator.validate(artifact, work / 'validation', generated=True), compilation)
    result['compiler_sha256'] = compilation['compiler_sha256']
    if result['ok']:
        result['dsl_path'] = str(artifact)
    return result


def check_repair_input(validator, work, failure):
    original = validator.check_original(work)
    if not original['ok']:
        original['details']['compiler_failure'] = failure_diagnostic(failure)
        if 'compiler_sha256' in failure:
            original['compiler_sha256'] = failure['compiler_sha256']
    return original


def attempt_summary(result, number):
    summary = {'session': number, **{key: result[key] for key in ATTEMPT_FIELDS if key in result}}
    details = result.get('details', {})
    for key in ('http_status', 'api_error'):
        if details.get(key) is not None:
            summary[key] = details[key]
    if 'api_calls' in details:
        summary.setdefault('agent_api_calls', details['api_calls'])
    last_failure = result.get('last_failure') or details.get('last_failure')
    if last_failure:
        summary['last_failure'] = {key: last_failure[key] for key in ('kind', 'message', 'stage', 'diagnostic_code')
                                   if key in last_failure}
    return summary


def retryable(result, attempts):
    if result['ok']:
        return False
    kind = result['kind']
    if kind == 'no_progress':
        return result.get('last_failure', {}).get('kind') in REPAIR_KINDS
    if kind == 'boundary_required':
        return result.get('diagnostic_code') == 'compiler_baseline_changed'
    if kind == 'api_failure':
        detail = result.get('details', {})
        status = detail.get('http_status')
        if status == 401:
            return sum(attempt.get('http_status') == 401 for attempt in attempts) == 1
        return status in TRANSIENT_HTTP_STATUS or detail.get('api_error') in TRANSIENT_API_ERRORS
    return kind in REPAIR_KINDS


def run_with_retries(request, validator, work, model, backend, *, stop_on_agent_api_failure=False):
    attempts = []
    exhausted = False
    original_checked = False
    for number in range(1, MAX_AGENT_SESSIONS + 1):
        # Removing each failed workspace keeps drafts and observations out of the next session.
        with TemporaryDirectory(prefix='attempt-', dir=work) as temporary:
            current = Path(temporary)
            try:
                result = compile_and_validate(request, validator, current)
                if not result['ok'] and result['kind'] in REPAIR_KINDS:
                    if not original_checked and result['kind'] != 'result_mismatch':
                        original = check_repair_input(validator, current / 'original_validation', result)
                        if not original['ok']:
                            result = original
                            break
                    original_checked = True
                    host = AgentHost(request, validator, current, model, backend=backend,
                                     extension_root=request['extension_root'])
                    try:
                        result = host.run(result)
                    except LiftError as exc:
                        result = exc.record()
                    result.setdefault('compiler_sha256', host.original)
                    result.setdefault('agent_tool_calls', host.tool_calls)
                    attempts.append(attempt_summary(result, number))
                if result['ok']:
                    artifact = work / 'output.intent.py'
                    shutil.copyfile(result['dsl_path'], artifact)
                    result['dsl_path'] = str(artifact)
                    break
            except LiftError as exc:
                result = exc.record()
                break

        if stop_on_agent_api_failure and result['kind'] in API_FAILURE_KINDS:
            break
        # An external MCP client owns its connection and starts its own next session.
        if len(attempts) != number or backend == 'mcp' or not retryable(result, attempts):
            break
        if number == MAX_AGENT_SESSIONS:
            exhausted = True
            break

        attempt = attempts[-1]
        reason = [attempt['kind']]
        if attempt.get('diagnostic_code'):
            reason.append(attempt['diagnostic_code'])
        if attempt.get('http_status') is not None:
            reason.append(f"HTTP {attempt['http_status']}")
        message = attempt.get('message') or attempt.get('last_failure', {}).get('message')
        if message:
            reason.append(' '.join(message.splitlines()))
        print(f"[Intentlift] Agent 会话 {number}/{MAX_AGENT_SESSIONS} 失败（{' · '.join(reason)}）。"
              f"{RETRY_DELAY_SECONDS} 秒后重新编译并检验原 Kernel。",
              file=sys.stderr, flush=True)
        time.sleep(RETRY_DELAY_SECONDS)

    result.update(agent_invoked=bool(attempts), agent_attempts=attempts)
    if attempts:
        result.setdefault('agent_backend', backend)
    if exhausted:
        result['agent_retry_exhausted'] = True
    return result
