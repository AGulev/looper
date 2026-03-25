from __future__ import annotations

import argparse
import json
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence


SCHEMA_VERSION = 1
SUCCESS_FILE = "successes.json"
FAILURE_FILE = "failures.json"
OUTPUT_PROMPT = (
    "Never run tests. When you are done the output should be 2 sentences "
    "where you explain what you have done"
)
ERROR_OUTPUT_PROMPT = "return `Errors fixed.` when you are done and nothing else"
INITIAL_RESULT_TEMPLATE = (
    "The result for this attempt is {benchmark_result}. "
    "Let's try the next best solution you have in mind:"
)
SUCCESS_RESULT_TEMPLATE = (
    "The result for this attempt is {benchmark_result} it's {percent}% better! "
    "Good result. I committed it. Let's try the next best solution you have in mind:"
)
FAILURE_RESULT_TEMPLATE = (
    "The result for this attempt is {benchmark_result} it's {percent}% worse! "
    "I reverted it. Let's try the next best solution you have in mind:"
)
ERROR_RESULT_TEMPLATE = "The result for this attempt is error `{error}`. Make sure you have fixed it"
MAX_ERROR_FIX_ATTEMPTS = 5
ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


class LoopError(Exception):
    """Raised when the loop cannot continue safely."""


@dataclass(frozen=True)
class LoopConfig:
    agent: str
    benchmark: Path
    iter_count: int
    prompt_text: str
    prompt_path: Path | None
    session: str | None


@dataclass(frozen=True)
class AgentResult:
    session_id: str | None
    summary: str


@dataclass(frozen=True)
class BenchmarkResult:
    kind: str
    value: float | None = None
    error: str | None = None


@dataclass(frozen=True)
class RunSummary:
    run_id: str
    success_count: int
    failure_count: int
    current_session_id: str | None
    baseline_value: float
    best_value: float
    total_improvement_abs: float
    total_improvement_percent: float

    def to_text(self) -> str:
        lines = [
            f"Run ID: {self.run_id}",
            f"Successes: {self.success_count}",
            f"Failures: {self.failure_count}",
            f"Session: {self.current_session_id or 'none'}",
            f"Best benchmark: {format_number(self.best_value)}",
            (
                "Total improvement: "
                f"{format_number(self.total_improvement_abs)} "
                f"({format_number(self.total_improvement_percent)}%)"
            ),
        ]
        return "\n".join(lines)


Logger = Callable[[str], None]
BenchmarkExecutor = Callable[[Path, Path, Logger], BenchmarkResult]
AgentExecutor = Callable[[str, str, Path, str | None, Logger], AgentResult]
CommitExecutor = Callable[[Path, str, set[Path], Logger], str | None]


def positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=(
            "Run a benchmark-driven agent loop.\n\n"
            "How it works:\n"
            "1. Run the benchmark once to capture the baseline.\n"
            "2. Ask the selected agent to improve the project.\n"
            "3. Run the benchmark again and compare the result.\n"
            "4. If the result is better, keep it and commit eligible changes.\n"
            "5. If the result is worse or unchanged, revert non-protected agent changes.\n"
            "6. If the benchmark returns an error text, ask the agent to fix the error first.\n"
            "7. Repeat until -iter-count iterations are completed."
        ),
        epilog=(
            "Benchmark contract: the benchmark must be a .py or .sh file. "
            "On success it should print a single numeric value to stdout, where smaller is better. "
            "If it prints non-numeric text or exits non-zero, looper treats that as a benchmark error "
            "and asks the agent to fix it."
        ),
    )
    parser.add_argument(
        "-agent",
        required=True,
        choices=("codex", "opencode"),
        help="Agent CLI to run for each iteration.",
    )
    parser.add_argument(
        "-benchmark",
        required=True,
        help=(
            "Path to a .py or .sh benchmark script. It must print one number to stdout when the "
            "benchmark is healthy. Smaller numbers are better. Any text output or non-zero exit "
            "is treated as a benchmark error that the agent should fix."
        ),
    )
    parser.add_argument(
        "-iter-count",
        required=True,
        type=positive_int,
        help="How many main loop iterations to run in this invocation.",
    )
    parser.add_argument(
        "-prompt",
        required=True,
        help="Either inline prompt text or a path to a .md file whose contents will be used as the prompt.",
    )
    parser.add_argument(
        "-session",
        help="Optional existing agent session id to continue from. Valid only when prior attempts already exist.",
    )
    if argv is not None and len(argv) == 0:
        parser.print_help()
        raise SystemExit(1)
    return parser.parse_args(argv)


def resolve_path(value: str, cwd: Path) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = cwd / path
    return path.resolve()


def load_prompt_source(value: str, cwd: Path) -> tuple[str, Path | None]:
    candidate = resolve_path(value, cwd)
    if candidate.exists() and candidate.suffix == ".md":
        return candidate.read_text(encoding="utf-8"), candidate
    if Path(value).suffix == ".md":
        raise LoopError(f"Prompt file does not exist: {value}")
    return value, None


def build_config(args: argparse.Namespace, cwd: Path) -> LoopConfig:
    benchmark = resolve_path(args.benchmark, cwd)
    if not benchmark.exists():
        raise LoopError(f"Benchmark file does not exist: {args.benchmark}")
    if benchmark.suffix not in {".py", ".sh"}:
        raise LoopError("Benchmark must be a .py or .sh file")
    prompt_text, prompt_path = load_prompt_source(args.prompt, cwd)
    return LoopConfig(
        agent=args.agent,
        benchmark=benchmark,
        iter_count=args.iter_count,
        prompt_text=prompt_text,
        prompt_path=prompt_path,
        session=args.session,
    )


def strip_ansi(text: str) -> str:
    return ANSI_ESCAPE_RE.sub("", text)


def format_number(value: float) -> str:
    return format(value, ".15g")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def default_logger(message: str) -> None:
    print(f"[{now_iso()}] {message}", file=sys.stderr, flush=True)


def log_multiline(logger: Logger, label: str, text: str) -> None:
    if not text:
        logger(f"{label}: <empty>")
        return
    logger(f"{label}:")
    for line in text.rstrip().splitlines():
        logger(f"  {line}")


def command_error(command: Sequence[str], result: subprocess.CompletedProcess[str]) -> str:
    details = result.stderr.strip() or result.stdout.strip() or f"exit code {result.returncode}"
    return f"{shlex.join(command)} failed: {details}"


def run_command(
    command: Sequence[str],
    cwd: Path,
    *,
    check: bool = True,
    logger: Logger = default_logger,
) -> subprocess.CompletedProcess[str]:
    logger(f"Running command: {shlex.join(command)}")
    result = subprocess.run(
        list(command),
        cwd=cwd,
        capture_output=True,
        text=True,
    )
    logger(f"Command exit code: {result.returncode}")
    log_multiline(logger, "Command stdout", result.stdout)
    log_multiline(logger, "Command stderr", result.stderr)
    if check and result.returncode != 0:
        raise LoopError(command_error(command, result))
    return result


def ensure_git_repo(cwd: Path, logger: Logger = default_logger) -> None:
    logger(f"Checking Git repository in {cwd}")
    result = run_command(["git", "rev-parse", "--is-inside-work-tree"], cwd, check=False, logger=logger)
    if result.returncode != 0 or result.stdout.strip() != "true":
        raise LoopError("This script requires an existing Git repository")


def history_path(cwd: Path, filename: str) -> Path:
    return cwd / filename


def load_history(path: Path, logger: Logger = default_logger) -> dict[str, Any]:
    if not path.exists():
        logger(f"History file {path.name} does not exist yet; starting with empty records")
        return {"schema_version": SCHEMA_VERSION, "records": []}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise LoopError(f"Unsupported schema version in {path.name}")
    records = payload.get("records")
    if not isinstance(records, list):
        raise LoopError(f"Invalid records payload in {path.name}")
    logger(f"Loaded {len(records)} records from {path.name}")
    return payload


def write_history(path: Path, payload: dict[str, Any], logger: Logger = default_logger) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        dir=path.parent,
        delete=False,
    ) as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
        temp_name = handle.name
    Path(temp_name).replace(path)
    logger(f"Wrote {len(payload['records'])} records to {path.name}")


def has_prior_attempts(success_payload: dict[str, Any], failure_payload: dict[str, Any]) -> bool:
    success_records = success_payload.get("records", [])
    failure_records = failure_payload.get("records", [])
    return any(record.get("status") != "baseline" for record in success_records) or bool(failure_records)


def build_prompt(
    prompt_text: str,
    result_feedback: str | None,
    *,
    output_prompt: str = OUTPUT_PROMPT,
    include_main_prompt: bool = True,
) -> str:
    parts: list[str] = []
    if result_feedback:
        parts.append(result_feedback)
    if include_main_prompt:
        parts.append(prompt_text.strip())
    parts.append(output_prompt)
    return "\n\n".join(part for part in parts if part)


def run_benchmark(benchmark_path: Path, cwd: Path, logger: Logger = default_logger) -> BenchmarkResult:
    logger(f"Starting benchmark using {benchmark_path}")
    if benchmark_path.suffix == ".py":
        command = ["python3", str(benchmark_path)]
    elif benchmark_path.suffix == ".sh":
        command = ["bash", str(benchmark_path)]
    else:
        raise LoopError("Benchmark must be a .py or .sh file")

    result = run_command(command, cwd, check=False, logger=logger)
    output = result.stdout.strip()
    error_text = output or result.stderr.strip()
    if result.returncode != 0:
        message = error_text or f"benchmark exited with code {result.returncode}"
        logger(f"Benchmark returned an error: {message}")
        return BenchmarkResult(kind="error", error=message)
    if not output:
        logger("Benchmark returned an error: Benchmark did not output a value")
        return BenchmarkResult(kind="error", error="Benchmark did not output a value")
    try:
        value = float(output)
    except ValueError:
        logger(f"Benchmark returned an error: {output}")
        return BenchmarkResult(kind="error", error=output)
    logger(f"Benchmark numeric result: {format_number(value)}")
    return BenchmarkResult(kind="number", value=value)


def parse_json_lines(text: str) -> list[dict[str, Any]]:
    parsed: list[dict[str, Any]] = []
    for line in strip_ansi(text).splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            value = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            parsed.append(value)
    return parsed


def find_json_values(text: str) -> list[Any]:
    clean = strip_ansi(text)
    lines = clean.splitlines()
    decoder = json.JSONDecoder()
    values: list[Any] = []
    for index, line in enumerate(lines):
        stripped = line.lstrip()
        if not (stripped.startswith("{") or stripped.startswith("[")):
            continue
        candidate = "\n".join(lines[index:]).lstrip()
        try:
            value, _ = decoder.raw_decode(candidate)
        except json.JSONDecodeError:
            continue
        values.append(value)
    if values:
        return values
    stripped = clean.strip()
    if not stripped:
        return []
    try:
        return [json.loads(stripped)]
    except json.JSONDecodeError:
        return []


def find_json_value(text: str) -> Any | None:
    values = find_json_values(text)
    if not values:
        return None
    return values[0]


def extract_codex_session_id(output: str) -> str | None:
    for event in parse_json_lines(output):
        if event.get("type") == "thread.started" and isinstance(event.get("thread_id"), str):
            return event["thread_id"]
    return None


def normalize_summary(text: str) -> str:
    summary = text.replace("\r\n", "\n").strip()
    if not summary:
        raise LoopError("Agent did not return a final summary")
    return summary


def read_summary_file(path: Path) -> str:
    if not path.exists():
        raise LoopError("Agent did not write the summary output file")
    return normalize_summary(path.read_text(encoding="utf-8"))


def execute_codex(prompt: str, cwd: Path, session_id: str | None, logger: Logger = default_logger) -> AgentResult:
    logger(f"Executing codex with session {session_id or 'new'}")
    log_multiline(logger, "Agent prompt", prompt)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as handle:
        summary_path = Path(handle.name)
    try:
        if session_id:
            command = [
                "codex",
                "exec",
                "resume",
                "--json",
                "--output-last-message",
                str(summary_path),
                session_id,
                prompt,
            ]
        else:
            command = [
                "codex",
                "exec",
                "--json",
                "--output-last-message",
                str(summary_path),
                prompt,
            ]
        result = run_command(command, cwd, check=False, logger=logger)
        if result.returncode != 0:
            raise LoopError(command_error(command, result))
        summary = read_summary_file(summary_path)
        resolved_session = extract_codex_session_id(result.stdout) or session_id
        logger(f"Codex session after run: {resolved_session or 'none'}")
        log_multiline(logger, "Agent summary", summary)
        return AgentResult(
            session_id=resolved_session,
            summary=summary,
        )
    finally:
        summary_path.unlink(missing_ok=True)


def extract_session_id_from_listing(payload: Any) -> str | None:
    if isinstance(payload, list):
        for item in payload:
            if isinstance(item, dict):
                for key in ("sessionID", "sessionId", "id"):
                    value = item.get(key)
                    if isinstance(value, str) and value:
                        return value
        return None
    if isinstance(payload, dict):
        for key in ("sessions", "items", "data"):
            if key in payload:
                return extract_session_id_from_listing(payload[key])
        for direct_key in ("sessionID", "sessionId", "id"):
            direct_value = payload.get(direct_key)
            if isinstance(direct_value, str) and direct_value:
                return direct_value
    return None


def extract_text_from_parts(parts: Any) -> str:
    if not isinstance(parts, list):
        return ""
    text_parts: list[str] = []
    for part in parts:
        if not isinstance(part, dict):
            continue
        if part.get("type") != "text":
            continue
        text = part.get("text")
        if isinstance(text, str):
            text_parts.append(text)
        elif isinstance(text, dict):
            nested = text.get("value") or text.get("text")
            if isinstance(nested, str):
                text_parts.append(nested)
    return "\n".join(piece.strip() for piece in text_parts if piece and piece.strip()).strip()


def extract_text_from_message(node: dict[str, Any]) -> str:
    if "parts" in node:
        return extract_text_from_parts(node["parts"])
    content = node.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        return extract_text_from_parts(content)
    return ""


def is_assistant_message(node: dict[str, Any]) -> bool:
    candidates = [node]
    info = node.get("info")
    if isinstance(info, dict):
        candidates.append(info)
    for candidate in candidates:
        if candidate.get("role") == "assistant":
            return True
        if candidate.get("kind") == "assistant":
            return True
        if candidate.get("type") in {"assistant", "assistant_message"}:
            return True
    return False


def is_user_message(node: dict[str, Any]) -> bool:
    candidates = [node]
    info = node.get("info")
    if isinstance(info, dict):
        candidates.append(info)
    for candidate in candidates:
        if candidate.get("role") == "user":
            return True
        if candidate.get("kind") == "user":
            return True
        if candidate.get("type") in {"user", "user_message"}:
            return True
    return False


def extract_latest_assistant_summary_from_messages(messages: Any) -> tuple[bool, str | None]:
    if not isinstance(messages, list):
        return False, None
    message_nodes = [item for item in messages if isinstance(item, dict)]
    if not message_nodes:
        return True, None

    last_user_index = -1
    for index, node in enumerate(message_nodes):
        if is_user_message(node):
            last_user_index = index

    latest_assistant: dict[str, Any] | None = None
    for node in message_nodes[last_user_index + 1 :]:
        if is_assistant_message(node):
            latest_assistant = node

    if latest_assistant is None:
        return True, None

    text = extract_text_from_message(latest_assistant)
    if not text:
        return True, None
    return True, normalize_summary(text)


def collect_assistant_messages(payload: Any, collected: list[str]) -> None:
    if isinstance(payload, dict):
        if "parts" in payload and is_assistant_message(payload):
            text = extract_text_from_parts(payload["parts"])
            if text:
                collected.append(text)
        for value in payload.values():
            collect_assistant_messages(value, collected)
    elif isinstance(payload, list):
        for item in payload:
            collect_assistant_messages(item, collected)


def extract_assistant_summary(payload: Any) -> str | None:
    recognized, summary = extract_latest_assistant_summary_from_messages(payload)
    if recognized:
        return summary
    if isinstance(payload, dict) and "messages" in payload:
        recognized, summary = extract_latest_assistant_summary_from_messages(payload["messages"])
        if recognized:
            return summary

    collected: list[str] = []
    collect_assistant_messages(payload, collected)
    if not collected:
        return None
    return normalize_summary(collected[-1])


def extract_opencode_summary_from_output(text: str) -> str | None:
    for payload in find_json_values(text):
        recognized, summary = extract_latest_assistant_summary_from_messages(payload)
        if recognized:
            return summary
        if isinstance(payload, dict) and "messages" in payload:
            recognized, summary = extract_latest_assistant_summary_from_messages(payload["messages"])
            if recognized:
                return summary

    latest_summary: str | None = None
    for payload in find_json_values(text):
        summary = extract_assistant_summary(payload)
        if summary:
            latest_summary = summary
    return latest_summary


def resolve_opencode_session_id(cwd: Path, current_session_id: str | None, logger: Logger = default_logger) -> str | None:
    if current_session_id:
        logger(f"Reusing existing opencode session id: {current_session_id}")
        return current_session_id
    result = run_command(
        ["opencode", "session", "list", "--format", "json", "--max-count", "1"],
        cwd,
        check=False,
        logger=logger,
    )
    if result.returncode != 0:
        if current_session_id:
            return current_session_id
        raise LoopError(command_error(["opencode", "session", "list", "--format", "json", "--max-count", "1"], result))
    payload = find_json_value(result.stdout)
    return extract_session_id_from_listing(payload) or current_session_id


def export_opencode_summary(session_id: str, cwd: Path, logger: Logger = default_logger) -> str:
    command = ["opencode", "export", session_id]
    result = run_command(command, cwd, check=False, logger=logger)
    if result.returncode != 0:
        raise LoopError(command_error(command, result))
    summary = extract_opencode_summary_from_output(result.stdout)
    if summary is None:
        raise LoopError("Unable to extract the final assistant reply from opencode export")
    return summary


def execute_opencode(prompt: str, cwd: Path, session_id: str | None, logger: Logger = default_logger) -> AgentResult:
    logger(f"Executing opencode with session {session_id or 'new'}")
    log_multiline(logger, "Agent prompt", prompt)
    command = ["opencode", "run", "--format", "json", "--dir", str(cwd)]
    if session_id:
        command.extend(["--session", session_id])
    command.append(prompt)
    result = run_command(command, cwd, check=False, logger=logger)
    if result.returncode != 0:
        raise LoopError(command_error(command, result))

    resolved_session_id = resolve_opencode_session_id(cwd, session_id, logger=logger)
    if not resolved_session_id:
        raise LoopError("opencode did not return a session id")
    summary = export_opencode_summary(resolved_session_id, cwd, logger=logger)
    logger(f"OpenCode session after run: {resolved_session_id}")
    log_multiline(logger, "Agent summary", summary)
    return AgentResult(session_id=resolved_session_id, summary=summary)


def execute_agent(
    agent: str,
    prompt: str,
    cwd: Path,
    session_id: str | None,
    logger: Logger = default_logger,
) -> AgentResult:
    if agent == "codex":
        return execute_codex(prompt, cwd, session_id, logger=logger)
    if agent == "opencode":
        return execute_opencode(prompt, cwd, session_id, logger=logger)
    raise LoopError(f"Unsupported agent: {agent}")


def compute_delta(current_value: float, reference_value: float) -> tuple[float, float]:
    absolute = reference_value - current_value
    if reference_value == 0:
        return absolute, 0.0
    return absolute, (absolute / reference_value) * 100.0


def build_initial_result_feedback(benchmark_value: float) -> str:
    return INITIAL_RESULT_TEMPLATE.format(benchmark_result=format_number(benchmark_value))


def build_success_result_feedback(current_value: float, reference_value: float) -> str:
    _, percent = compute_delta(current_value, reference_value)
    return SUCCESS_RESULT_TEMPLATE.format(
        benchmark_result=format_number(current_value),
        percent=format_number(percent),
    )


def build_failure_result_feedback(current_value: float, reference_value: float) -> str:
    if reference_value == 0:
        percent = 0.0
    else:
        percent = ((current_value - reference_value) / reference_value) * 100.0
    return FAILURE_RESULT_TEMPLATE.format(
        benchmark_result=format_number(current_value),
        percent=format_number(percent),
    )


def build_error_result_feedback(error_text: str) -> str:
    return ERROR_RESULT_TEMPLATE.format(error=error_text)


def build_record(
    *,
    run_id: str,
    attempt_index: int,
    status: str,
    agent: str,
    benchmark_path: Path,
    benchmark_value: float | None,
    benchmark_error: str | None,
    session_in: str | None,
    session_out: str | None,
    agent_summary: str | None,
    delta_abs: float | None,
    delta_percent: float | None,
    commit_sha: str | None = None,
) -> dict[str, Any]:
    record = {
        "run_id": run_id,
        "attempt_index": attempt_index,
        "status": status,
        "agent": agent,
        "benchmark_path": str(benchmark_path),
        "benchmark_value": benchmark_value,
        "benchmark_error": benchmark_error,
        "session_in": session_in,
        "session_out": session_out,
        "agent_summary": agent_summary,
        "delta_abs": delta_abs,
        "delta_percent": delta_percent,
        "created_at": now_iso(),
    }
    if status == "success":
        record["commit_sha"] = commit_sha
    return record


def has_staged_changes(cwd: Path, logger: Logger = default_logger) -> bool:
    result = run_command(["git", "diff", "--cached", "--quiet", "--exit-code"], cwd, check=False, logger=logger)
    if result.returncode == 0:
        return False
    if result.returncode == 1:
        return True
    raise LoopError(command_error(["git", "diff", "--cached", "--quiet", "--exit-code"], result))


def as_repo_relative_path(path: Path, cwd: Path) -> str | None:
    try:
        return path.resolve().relative_to(cwd.resolve()).as_posix()
    except ValueError:
        return None


def build_protected_paths(cwd: Path, config: LoopConfig) -> set[Path]:
    protected = {
        history_path(cwd, SUCCESS_FILE),
        history_path(cwd, FAILURE_FILE),
        config.benchmark,
        Path(__file__).resolve(),
    }
    if config.prompt_path is not None:
        protected.add(config.prompt_path)
    return {path.resolve() for path in protected}


def repo_has_head(cwd: Path, logger: Logger = default_logger) -> bool:
    result = run_command(["git", "rev-parse", "--verify", "HEAD"], cwd, check=False, logger=logger)
    return result.returncode == 0


def list_untracked_paths(cwd: Path, logger: Logger = default_logger) -> list[Path]:
    result = run_command(
        ["git", "ls-files", "--others", "--exclude-standard", "-z"],
        cwd,
        check=False,
        logger=logger,
    )
    if result.returncode != 0:
        raise LoopError(command_error(["git", "ls-files", "--others", "--exclude-standard", "-z"], result))
    return [cwd / path for path in result.stdout.split("\0") if path]


def revert_agent_changes(cwd: Path, protected_paths: set[Path], logger: Logger = default_logger) -> None:
    logger("Reverting non-protected agent changes")
    command = ["git", "restore", "--source=HEAD", "--staged", "--worktree", "--", "."]
    for path in sorted(protected_paths, key=lambda candidate: str(candidate)):
        relative = as_repo_relative_path(path, cwd)
        if relative:
            command.append(f":(exclude){relative}")
    if repo_has_head(cwd, logger=logger):
        run_command(command, cwd, check=False, logger=logger)
    else:
        logger("Repository has no HEAD commit yet; skipping git restore and only cleaning untracked files")

    for path in list_untracked_paths(cwd, logger=logger):
        if path.resolve() in protected_paths:
            continue
        logger(f"Removing untracked path after revert: {path}")
        if path.is_dir():
            shutil.rmtree(path)
        elif path.exists():
            path.unlink()


def commit_all_changes(
    cwd: Path,
    summary: str,
    excluded_paths: set[Path],
    logger: Logger = default_logger,
) -> str | None:
    command = ["git", "add", "-A", "--", "."]
    for path in sorted(excluded_paths):
        relative = as_repo_relative_path(path, cwd)
        if relative:
            command.append(f":(exclude){relative}")
    logger("Preparing Git commit for improved result")
    logger(f"Excluded commit paths: {', '.join(sorted(path.name for path in excluded_paths))}")
    run_command(command, cwd, logger=logger)
    if not has_staged_changes(cwd, logger=logger):
        logger("No staged changes remain after exclusions; skipping commit")
        return None

    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as handle:
        handle.write(summary)
        handle.write("\n")
        message_path = Path(handle.name)
    try:
        run_command(["git", "commit", "--file", str(message_path)], cwd, logger=logger)
    finally:
        message_path.unlink(missing_ok=True)

    result = run_command(["git", "rev-parse", "HEAD"], cwd, logger=logger)
    logger(f"Created commit {result.stdout.strip()}")
    return result.stdout.strip()


def latest_success_value(success_payload: dict[str, Any], run_id: str) -> float:
    records = [
        record
        for record in success_payload["records"]
        if record.get("run_id") == run_id and record.get("status") in {"baseline", "success"}
    ]
    if not records:
        raise LoopError("Current run has no baseline benchmark record")
    return float(records[-1]["benchmark_value"])


def update_success_commit_sha(
    success_payload: dict[str, Any],
    success_path: Path,
    run_id: str,
    attempt_index: int,
    commit_sha: str,
) -> None:
    for record in reversed(success_payload["records"]):
        if record.get("run_id") == run_id and record.get("attempt_index") == attempt_index:
            record["commit_sha"] = commit_sha
            write_history(success_path, success_payload)
            return
    raise LoopError("Unable to update success record with commit SHA")


def resolve_benchmark_after_attempt(
    *,
    config: LoopConfig,
    cwd: Path,
    attempt_index: int,
    session_in: str | None,
    session_out: str | None,
    attempt_summary: str,
    attempt_feedback_used: str | None,
    benchmark_executor: BenchmarkExecutor,
    agent_executor: AgentExecutor,
    protected_paths: set[Path],
    logger: Logger,
) -> tuple[BenchmarkResult, str | None, str | None, bool]:
    benchmark_result = benchmark_executor(config.benchmark, cwd, logger=logger)
    if benchmark_result.kind == "number":
        return benchmark_result, session_out, attempt_summary, False

    logger(
        f"Iteration {attempt_index} benchmark returned an error; "
        f"starting up to {MAX_ERROR_FIX_ATTEMPTS} error-fix retries"
    )
    current_session = session_out
    for fix_attempt in range(1, MAX_ERROR_FIX_ATTEMPTS + 1):
        if current_session is None:
            raise LoopError("Unable to run benchmark error fix without an active session")
        error_prompt = build_prompt(
            "",
            build_error_result_feedback(benchmark_result.error or "unknown benchmark error"),
            output_prompt=ERROR_OUTPUT_PROMPT,
            include_main_prompt=False,
        )
        logger(f"Starting benchmark error-fix attempt {fix_attempt} of {MAX_ERROR_FIX_ATTEMPTS}")
        fix_result = agent_executor(config.agent, error_prompt, cwd, current_session, logger=logger)
        current_session = fix_result.session_id or current_session
        benchmark_result = benchmark_executor(config.benchmark, cwd, logger=logger)
        if benchmark_result.kind == "number":
            logger("Benchmark error fix succeeded")
            return benchmark_result, current_session, attempt_summary, False

    logger("Benchmark error persisted after maximum error-fix retries; reverting attempt")
    revert_agent_changes(cwd, protected_paths, logger=logger)
    fallback_summary = attempt_feedback_used
    return benchmark_result, None, fallback_summary, True


def run_loop(
    config: LoopConfig,
    cwd: Path,
    *,
    benchmark_executor: BenchmarkExecutor = run_benchmark,
    agent_executor: AgentExecutor = execute_agent,
    commit_executor: CommitExecutor = commit_all_changes,
    logger: Logger = default_logger,
) -> RunSummary:
    logger(f"Starting looper in {cwd}")
    logger(
        "Configuration: "
        f"agent={config.agent}, benchmark={config.benchmark}, iter_count={config.iter_count}, "
        f"prompt_path={config.prompt_path or 'inline'}, session={config.session or 'none'}"
    )
    ensure_git_repo(cwd, logger=logger)

    success_path = history_path(cwd, SUCCESS_FILE)
    failure_path = history_path(cwd, FAILURE_FILE)
    success_payload = load_history(success_path, logger=logger)
    failure_payload = load_history(failure_path, logger=logger)

    if config.session and not has_prior_attempts(success_payload, failure_payload):
        raise LoopError("-session can only be used when prior attempts already exist")

    run_id = uuid.uuid4().hex
    logger(f"Generated run id {run_id}")
    baseline_result = benchmark_executor(config.benchmark, cwd, logger=logger)
    if baseline_result.kind != "number" or baseline_result.value is None:
        raise LoopError(f"Initial benchmark must be numeric, got error: {baseline_result.error}")
    baseline_value = baseline_result.value
    baseline_record = build_record(
        run_id=run_id,
        attempt_index=0,
        status="baseline",
        agent=config.agent,
        benchmark_path=config.benchmark,
        benchmark_value=baseline_value,
        benchmark_error=None,
        session_in=config.session,
        session_out=config.session,
        agent_summary=None,
        delta_abs=0.0,
        delta_percent=0.0,
    )
    success_payload["records"].append(baseline_record)
    write_history(success_path, success_payload, logger=logger)
    logger(f"Baseline benchmark recorded: {format_number(baseline_value)}")

    protected_paths = build_protected_paths(cwd, config)
    active_session_id = config.session
    next_attempt_feedback = build_initial_result_feedback(baseline_value) if config.session else None

    for attempt_index in range(1, config.iter_count + 1):
        logger(f"Starting iteration {attempt_index} of {config.iter_count}")
        attempt_feedback_used = next_attempt_feedback
        prompt = build_prompt(config.prompt_text, attempt_feedback_used)
        session_in = active_session_id
        agent_result = agent_executor(config.agent, prompt, cwd, session_in, logger=logger)
        session_out = agent_result.session_id or session_in
        if session_in is None and session_out is None:
            raise LoopError("The first agent run did not return a reusable session id")

        benchmark_result, session_out, fallback_feedback, benchmark_error_exhausted = resolve_benchmark_after_attempt(
            config=config,
            cwd=cwd,
            attempt_index=attempt_index,
            session_in=session_in,
            session_out=session_out,
            attempt_summary=agent_result.summary,
            attempt_feedback_used=attempt_feedback_used,
            benchmark_executor=benchmark_executor,
            agent_executor=agent_executor,
            protected_paths=protected_paths,
            logger=logger,
        )

        if benchmark_result.kind != "number" or benchmark_result.value is None:
            record = build_record(
                run_id=run_id,
                attempt_index=attempt_index,
                status="failure",
                agent=config.agent,
                benchmark_path=config.benchmark,
                benchmark_value=None,
                benchmark_error=benchmark_result.error,
                session_in=session_in,
                session_out=session_out,
                agent_summary=agent_result.summary,
                delta_abs=None,
                delta_percent=None,
                commit_sha=None,
            )
            failure_payload["records"].append(record)
            write_history(failure_path, failure_payload, logger=logger)
            logger(
                "Benchmark error attempt recorded as failure after retries: "
                f"{benchmark_result.error or 'unknown error'}"
            )
            active_session_id = None if benchmark_error_exhausted else session_out
            next_attempt_feedback = fallback_feedback
            logger(
                f"Iteration {attempt_index} complete after benchmark error; "
                f"active session is {active_session_id or 'none'}"
            )
            continue

        benchmark_value = benchmark_result.value
        previous_best = latest_success_value(success_payload, run_id)
        delta_abs, delta_percent = compute_delta(benchmark_value, previous_best)
        improved = benchmark_value < previous_best
        logger(
            "Benchmark comparison: "
            f"previous_best={format_number(previous_best)}, "
            f"current={format_number(benchmark_value)}, "
            f"delta_abs={format_number(delta_abs)}, "
            f"delta_percent={format_number(delta_percent)}%, "
            f"improved={'yes' if improved else 'no'}"
        )

        record = build_record(
            run_id=run_id,
            attempt_index=attempt_index,
            status="success" if improved else "failure",
            agent=config.agent,
            benchmark_path=config.benchmark,
            benchmark_value=benchmark_value,
            benchmark_error=None,
            session_in=session_in,
            session_out=session_out,
            agent_summary=agent_result.summary,
            delta_abs=delta_abs,
            delta_percent=delta_percent,
            commit_sha=None,
        )

        if improved:
            success_payload["records"].append(record)
            write_history(success_path, success_payload, logger=logger)
            logger("Improved benchmark detected; attempting commit")
            commit_sha = commit_executor(cwd, agent_result.summary, protected_paths, logger=logger)
            if commit_sha is not None:
                update_success_commit_sha(success_payload, success_path, run_id, attempt_index, commit_sha)
                logger(f"Stored commit SHA on success record: {commit_sha}")
            else:
                logger("Improvement recorded without commit because no eligible file changes were staged")
            next_attempt_feedback = build_success_result_feedback(benchmark_value, previous_best)
        else:
            revert_agent_changes(cwd, protected_paths, logger=logger)
            failure_payload["records"].append(record)
            write_history(failure_path, failure_payload, logger=logger)
            logger("No improvement; recorded failure entry")
            next_attempt_feedback = build_failure_result_feedback(benchmark_value, previous_best)

        active_session_id = session_out
        logger(f"Iteration {attempt_index} complete; active session is {active_session_id or 'none'}")

    run_successes = [
        record
        for record in success_payload["records"]
        if record.get("run_id") == run_id and record.get("status") == "success"
    ]
    run_failures = [
        record
        for record in failure_payload["records"]
        if record.get("run_id") == run_id and record.get("status") == "failure"
    ]
    best_value = latest_success_value(success_payload, run_id)
    total_abs, total_percent = compute_delta(best_value, baseline_value)
    summary = RunSummary(
        run_id=run_id,
        success_count=len(run_successes),
        failure_count=len(run_failures),
        current_session_id=active_session_id,
        baseline_value=baseline_value,
        best_value=best_value,
        total_improvement_abs=total_abs,
        total_improvement_percent=total_percent,
    )
    log_multiline(logger, "Final summary", summary.to_text())
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    cwd = Path.cwd()
    try:
        cli_args = list(argv) if argv is not None else sys.argv[1:]
        args = parse_args(cli_args)
        config = build_config(args, cwd)
        summary = run_loop(config, cwd)
    except LoopError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(summary.to_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
