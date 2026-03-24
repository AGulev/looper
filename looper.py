from __future__ import annotations

import argparse
import json
import re
import shlex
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
REPEAT_TEMPLATE = (
    "The result for this attempt is {benchmark_result}. "
    "Let's try the next best solution you have in mind:"
)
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


BenchmarkExecutor = Callable[[Path, Path], float]
AgentExecutor = Callable[[str, str, Path, str | None], AgentResult]
CommitExecutor = Callable[[Path, str, set[Path]], str | None]


def positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a benchmark-driven agent loop.")
    parser.add_argument("-agent", required=True, choices=("codex", "opencode"))
    parser.add_argument("-benchmark", required=True)
    parser.add_argument("-iter-count", required=True, type=positive_int)
    parser.add_argument("-prompt", required=True)
    parser.add_argument("-session")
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


def command_error(command: Sequence[str], result: subprocess.CompletedProcess[str]) -> str:
    details = result.stderr.strip() or result.stdout.strip() or f"exit code {result.returncode}"
    return f"{shlex.join(command)} failed: {details}"


def run_command(
    command: Sequence[str],
    cwd: Path,
    *,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        list(command),
        cwd=cwd,
        capture_output=True,
        text=True,
    )
    if check and result.returncode != 0:
        raise LoopError(command_error(command, result))
    return result


def ensure_git_repo(cwd: Path) -> None:
    result = run_command(["git", "rev-parse", "--is-inside-work-tree"], cwd, check=False)
    if result.returncode != 0 or result.stdout.strip() != "true":
        raise LoopError("This script requires an existing Git repository")


def history_path(cwd: Path, filename: str) -> Path:
    return cwd / filename


def load_history(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"schema_version": SCHEMA_VERSION, "records": []}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise LoopError(f"Unsupported schema version in {path.name}")
    records = payload.get("records")
    if not isinstance(records, list):
        raise LoopError(f"Invalid records payload in {path.name}")
    return payload


def write_history(path: Path, payload: dict[str, Any]) -> None:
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


def has_prior_attempts(success_payload: dict[str, Any], failure_payload: dict[str, Any]) -> bool:
    success_records = success_payload.get("records", [])
    failure_records = failure_payload.get("records", [])
    return any(record.get("status") != "baseline" for record in success_records) or bool(failure_records)


def build_prompt(prompt_text: str, benchmark_value: float, session_id: str | None) -> str:
    parts: list[str] = []
    if session_id:
        parts.append(REPEAT_TEMPLATE.format(benchmark_result=format_number(benchmark_value)))
    parts.append(prompt_text.strip())
    parts.append(OUTPUT_PROMPT)
    return "\n\n".join(part for part in parts if part)


def run_benchmark(benchmark_path: Path, cwd: Path) -> float:
    if benchmark_path.suffix == ".py":
        command = ["python3", str(benchmark_path)]
    elif benchmark_path.suffix == ".sh":
        command = ["bash", str(benchmark_path)]
    else:
        raise LoopError("Benchmark must be a .py or .sh file")

    result = run_command(command, cwd, check=False)
    if result.returncode != 0:
        raise LoopError(command_error(command, result))

    output = result.stdout.strip()
    if not output:
        raise LoopError("Benchmark did not output a numeric value")
    try:
        return float(output)
    except ValueError as exc:
        raise LoopError(f"Benchmark output is not numeric: {output}") from exc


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


def find_json_value(text: str) -> Any | None:
    clean = strip_ansi(text)
    lines = clean.splitlines()
    decoder = json.JSONDecoder()
    for index, line in enumerate(lines):
        stripped = line.lstrip()
        if not (stripped.startswith("{") or stripped.startswith("[")):
            continue
        candidate = "\n".join(lines[index:]).lstrip()
        try:
            value, _ = decoder.raw_decode(candidate)
        except json.JSONDecodeError:
            continue
        return value
    return None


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


def execute_codex(prompt: str, cwd: Path, session_id: str | None) -> AgentResult:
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
        result = run_command(command, cwd, check=False)
        if result.returncode != 0:
            raise LoopError(command_error(command, result))
        summary = read_summary_file(summary_path)
        return AgentResult(
            session_id=extract_codex_session_id(result.stdout) or session_id,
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
    collected: list[str] = []
    collect_assistant_messages(payload, collected)
    if not collected:
        return None
    return normalize_summary(collected[-1])


def resolve_opencode_session_id(cwd: Path, current_session_id: str | None) -> str | None:
    result = run_command(
        ["opencode", "session", "list", "--format", "json", "--max-count", "1"],
        cwd,
        check=False,
    )
    if result.returncode != 0:
        if current_session_id:
            return current_session_id
        raise LoopError(command_error(["opencode", "session", "list", "--format", "json", "--max-count", "1"], result))
    payload = find_json_value(result.stdout)
    return extract_session_id_from_listing(payload) or current_session_id


def export_opencode_summary(session_id: str, cwd: Path) -> str:
    command = ["opencode", "export", session_id]
    result = run_command(command, cwd, check=False)
    if result.returncode != 0:
        raise LoopError(command_error(command, result))
    payload = find_json_value(result.stdout)
    summary = extract_assistant_summary(payload)
    if summary is None:
        raise LoopError("Unable to extract the final assistant reply from opencode export")
    return summary


def execute_opencode(prompt: str, cwd: Path, session_id: str | None) -> AgentResult:
    command = ["opencode", "run", "--format", "json", "--dir", str(cwd)]
    if session_id:
        command.extend(["--session", session_id])
    command.append(prompt)
    result = run_command(command, cwd, check=False)
    if result.returncode != 0:
        raise LoopError(command_error(command, result))

    resolved_session_id = resolve_opencode_session_id(cwd, session_id)
    if not resolved_session_id:
        raise LoopError("opencode did not return a session id")
    summary = export_opencode_summary(resolved_session_id, cwd)
    return AgentResult(session_id=resolved_session_id, summary=summary)


def execute_agent(agent: str, prompt: str, cwd: Path, session_id: str | None) -> AgentResult:
    if agent == "codex":
        return execute_codex(prompt, cwd, session_id)
    if agent == "opencode":
        return execute_opencode(prompt, cwd, session_id)
    raise LoopError(f"Unsupported agent: {agent}")


def compute_delta(current_value: float, reference_value: float) -> tuple[float, float]:
    absolute = reference_value - current_value
    if reference_value == 0:
        return absolute, 0.0
    return absolute, (absolute / reference_value) * 100.0


def build_record(
    *,
    run_id: str,
    attempt_index: int,
    status: str,
    agent: str,
    benchmark_path: Path,
    benchmark_value: float,
    session_in: str | None,
    session_out: str | None,
    agent_summary: str | None,
    delta_abs: float,
    delta_percent: float,
    commit_sha: str | None = None,
) -> dict[str, Any]:
    record = {
        "run_id": run_id,
        "attempt_index": attempt_index,
        "status": status,
        "agent": agent,
        "benchmark_path": str(benchmark_path),
        "benchmark_value": benchmark_value,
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


def has_staged_changes(cwd: Path) -> bool:
    result = run_command(["git", "diff", "--cached", "--quiet", "--exit-code"], cwd, check=False)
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


def build_commit_excluded_paths(cwd: Path, config: LoopConfig) -> set[Path]:
    excluded = {
        history_path(cwd, SUCCESS_FILE),
        history_path(cwd, FAILURE_FILE),
        config.benchmark,
    }
    if config.prompt_path is not None:
        excluded.add(config.prompt_path)
    return {path.resolve() for path in excluded}


def commit_all_changes(cwd: Path, summary: str, excluded_paths: set[Path]) -> str | None:
    command = ["git", "add", "-A", "--", "."]
    for path in sorted(excluded_paths):
        relative = as_repo_relative_path(path, cwd)
        if relative:
            command.append(f":(exclude){relative}")
    run_command(command, cwd)
    if not has_staged_changes(cwd):
        return None

    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as handle:
        handle.write(summary)
        handle.write("\n")
        message_path = Path(handle.name)
    try:
        run_command(["git", "commit", "--file", str(message_path)], cwd)
    finally:
        message_path.unlink(missing_ok=True)

    result = run_command(["git", "rev-parse", "HEAD"], cwd)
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


def run_loop(
    config: LoopConfig,
    cwd: Path,
    *,
    benchmark_executor: BenchmarkExecutor = run_benchmark,
    agent_executor: AgentExecutor = execute_agent,
    commit_executor: CommitExecutor = commit_all_changes,
) -> RunSummary:
    ensure_git_repo(cwd)

    success_path = history_path(cwd, SUCCESS_FILE)
    failure_path = history_path(cwd, FAILURE_FILE)
    success_payload = load_history(success_path)
    failure_payload = load_history(failure_path)

    if config.session and not has_prior_attempts(success_payload, failure_payload):
        raise LoopError("-session can only be used when prior attempts already exist")

    run_id = uuid.uuid4().hex
    baseline_value = benchmark_executor(config.benchmark, cwd)
    baseline_record = build_record(
        run_id=run_id,
        attempt_index=0,
        status="baseline",
        agent=config.agent,
        benchmark_path=config.benchmark,
        benchmark_value=baseline_value,
        session_in=config.session,
        session_out=config.session,
        agent_summary=None,
        delta_abs=0.0,
        delta_percent=0.0,
    )
    success_payload["records"].append(baseline_record)
    write_history(success_path, success_payload)

    excluded_paths = build_commit_excluded_paths(cwd, config)
    active_session_id = config.session
    last_attempt_benchmark = baseline_value

    for attempt_index in range(1, config.iter_count + 1):
        prompt = build_prompt(config.prompt_text, last_attempt_benchmark, active_session_id)
        session_in = active_session_id
        agent_result = agent_executor(config.agent, prompt, cwd, session_in)
        session_out = agent_result.session_id or session_in
        if session_in is None and session_out is None:
            raise LoopError("The first agent run did not return a reusable session id")

        benchmark_value = benchmark_executor(config.benchmark, cwd)
        previous_best = latest_success_value(success_payload, run_id)
        delta_abs, delta_percent = compute_delta(benchmark_value, previous_best)
        improved = benchmark_value < previous_best

        record = build_record(
            run_id=run_id,
            attempt_index=attempt_index,
            status="success" if improved else "failure",
            agent=config.agent,
            benchmark_path=config.benchmark,
            benchmark_value=benchmark_value,
            session_in=session_in,
            session_out=session_out,
            agent_summary=agent_result.summary,
            delta_abs=delta_abs,
            delta_percent=delta_percent,
            commit_sha=None,
        )

        if improved:
            success_payload["records"].append(record)
            write_history(success_path, success_payload)
            commit_sha = commit_executor(cwd, agent_result.summary, excluded_paths)
            if commit_sha is not None:
                update_success_commit_sha(success_payload, success_path, run_id, attempt_index, commit_sha)
        else:
            failure_payload["records"].append(record)
            write_history(failure_path, failure_payload)

        active_session_id = session_out
        last_attempt_benchmark = benchmark_value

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
    return RunSummary(
        run_id=run_id,
        success_count=len(run_successes),
        failure_count=len(run_failures),
        current_session_id=active_session_id,
        baseline_value=baseline_value,
        best_value=best_value,
        total_improvement_abs=total_abs,
        total_improvement_percent=total_percent,
    )


def main(argv: Sequence[str] | None = None) -> int:
    cwd = Path.cwd()
    try:
        args = parse_args(argv)
        config = build_config(args, cwd)
        summary = run_loop(config, cwd)
    except LoopError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(summary.to_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
