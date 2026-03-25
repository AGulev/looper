from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from collections import deque
from pathlib import Path

import looper


class LooperTests(unittest.TestCase):
    def make_tempdir(self) -> Path:
        tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(tempdir.cleanup)
        return Path(tempdir.name)

    def make_git_repo(self) -> Path:
        cwd = self.make_tempdir()
        subprocess.run(["git", "init"], cwd=cwd, check=True, capture_output=True, text=True)
        subprocess.run(["git", "config", "user.name", "Test User"], cwd=cwd, check=True, capture_output=True, text=True)
        subprocess.run(
            ["git", "config", "user.email", "test@example.com"],
            cwd=cwd,
            check=True,
            capture_output=True,
            text=True,
        )
        return cwd

    def write_file(self, cwd: Path, name: str, content: str) -> Path:
        path = cwd / name
        path.write_text(content, encoding="utf-8")
        return path

    def test_run_benchmark_with_python_script(self) -> None:
        cwd = self.make_tempdir()
        benchmark = self.write_file(cwd, "bench.py", "print('12.5')\n")

        result = looper.run_benchmark(benchmark, cwd)

        self.assertEqual(result.kind, "number")
        self.assertEqual(result.value, 12.5)

    def test_run_benchmark_returns_error_for_non_numeric_output(self) -> None:
        cwd = self.make_tempdir()
        benchmark = self.write_file(cwd, "bench.py", "print('slow')\n")

        result = looper.run_benchmark(benchmark, cwd)

        self.assertEqual(result.kind, "error")
        self.assertEqual(result.error, "slow")

    def test_run_benchmark_returns_error_for_non_zero_exit(self) -> None:
        cwd = self.make_tempdir()
        benchmark = self.write_file(cwd, "bench.sh", "echo 12\nexit 4\n")

        result = looper.run_benchmark(benchmark, cwd)

        self.assertEqual(result.kind, "error")

    def test_load_prompt_text_reads_markdown_file(self) -> None:
        cwd = self.make_tempdir()
        prompt_file = self.write_file(cwd, "prompt.md", "# Prompt\n")

        prompt_text, prompt_path = looper.load_prompt_source(str(prompt_file), cwd)

        self.assertEqual(prompt_text, "# Prompt\n")
        self.assertEqual(prompt_path, prompt_file.resolve())

    def test_load_prompt_text_rejects_missing_markdown_file(self) -> None:
        cwd = self.make_tempdir()

        with self.assertRaises(looper.LoopError):
            looper.load_prompt_source("missing.md", cwd)

    def test_parse_args_rejects_invalid_agent(self) -> None:
        with self.assertRaises(SystemExit):
            looper.parse_args(
                [
                    "-agent",
                    "invalid",
                    "-benchmark",
                    "bench.py",
                    "-iter-count",
                    "1",
                    "-prompt",
                    "hi",
                ]
            )

    def test_run_loop_requires_prior_attempts_for_session(self) -> None:
        cwd = self.make_git_repo()
        benchmark = self.write_file(cwd, "bench.py", "print('1')\n")
        config = looper.LoopConfig(
            agent="codex",
            benchmark=benchmark,
            iter_count=1,
            prompt_text="Improve things.",
            prompt_path=None,
            session="existing-session",
        )

        with self.assertRaises(looper.LoopError):
            looper.run_loop(
                config,
                cwd,
                benchmark_executor=lambda path, workdir, logger: looper.BenchmarkResult("number", 1.0),
                agent_executor=lambda agent, prompt, workdir, session, logger: looper.AgentResult("session", "Summary."),
                commit_executor=lambda workdir, summary, excluded, logger: "sha",
                logger=lambda message: None,
            )

    def test_run_loop_reuses_the_same_session_after_first_attempt(self) -> None:
        cwd = self.make_git_repo()
        benchmark = self.write_file(cwd, "bench.py", "print('1')\n")
        config = looper.LoopConfig(
            agent="codex",
            benchmark=benchmark,
            iter_count=2,
            prompt_text="Make it faster.",
            prompt_path=None,
            session=None,
        )

        benchmark_values = deque(
            [
                looper.BenchmarkResult("number", 10.0),
                looper.BenchmarkResult("number", 12.0),
                looper.BenchmarkResult("number", 8.0),
            ]
        )
        seen_sessions: list[str | None] = []
        prompts: list[str] = []

        def fake_benchmark(path: Path, workdir: Path, logger: looper.Logger) -> looper.BenchmarkResult:
            return benchmark_values.popleft()

        def fake_agent(
            agent: str,
            prompt: str,
            workdir: Path,
            session: str | None,
            logger: looper.Logger,
        ) -> looper.AgentResult:
            seen_sessions.append(session)
            prompts.append(prompt)
            return looper.AgentResult("session-1", "Improved the code path. Left the benchmark cleaner.")

        summary = looper.run_loop(
            config,
            cwd,
            benchmark_executor=fake_benchmark,
            agent_executor=fake_agent,
            commit_executor=lambda workdir, text, excluded, logger: "sha-123",
            logger=lambda message: None,
        )

        self.assertEqual(seen_sessions, [None, "session-1"])
        self.assertIn("The result for this attempt is 12", prompts[1])
        self.assertEqual(summary.success_count, 1)
        self.assertEqual(summary.failure_count, 1)
        self.assertEqual(summary.current_session_id, "session-1")

        successes = json.loads((cwd / looper.SUCCESS_FILE).read_text(encoding="utf-8"))
        failures = json.loads((cwd / looper.FAILURE_FILE).read_text(encoding="utf-8"))
        self.assertEqual([record["status"] for record in successes["records"]], ["baseline", "success"])
        self.assertEqual([record["status"] for record in failures["records"]], ["failure"])
        self.assertEqual((cwd / "feature.txt").exists(), False)

    def test_commit_all_changes_returns_none_when_nothing_is_staged(self) -> None:
        cwd = self.make_git_repo()

        sha = looper.commit_all_changes(cwd, "No-op commit. Nothing changed.", set(), logger=lambda message: None)

        self.assertIsNone(sha)

    def test_commit_all_changes_creates_commit(self) -> None:
        cwd = self.make_git_repo()
        self.write_file(cwd, "feature.txt", "hello\n")

        sha = looper.commit_all_changes(cwd, "Add a feature. Keep it simple.", set(), logger=lambda message: None)

        self.assertIsNotNone(sha)
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        self.assertEqual(sha, head)

    def test_commit_all_changes_skips_parameter_and_result_files(self) -> None:
        cwd = self.make_git_repo()
        benchmark = self.write_file(cwd, "bench.py", "print('1')\n")
        prompt = self.write_file(cwd, "prompt.md", "# Prompt\n")
        success_path = self.write_file(cwd, looper.SUCCESS_FILE, "{}\n")
        failure_path = self.write_file(cwd, looper.FAILURE_FILE, "{}\n")
        self.write_file(cwd, "feature.txt", "hello\n")

        sha = looper.commit_all_changes(
            cwd,
            "Add a feature. Keep it simple.",
            {benchmark, prompt, success_path, failure_path},
            logger=lambda message: None,
        )

        self.assertIsNotNone(sha)
        committed_files = subprocess.run(
            ["git", "show", "--pretty=", "--name-only", "HEAD"],
            cwd=cwd,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.splitlines()
        self.assertEqual(committed_files, ["feature.txt"])

    def test_run_loop_success_creates_commit_and_records_sha(self) -> None:
        cwd = self.make_git_repo()
        benchmark = self.write_file(cwd, "bench.py", "print('1')\n")
        prompt_file = self.write_file(cwd, "prompt.md", "# Prompt\n")
        config = looper.LoopConfig(
            agent="codex",
            benchmark=benchmark,
            iter_count=1,
            prompt_text=prompt_file.read_text(encoding="utf-8"),
            prompt_path=prompt_file,
            session=None,
        )
        benchmark_values = deque(
            [
                looper.BenchmarkResult("number", 10.0),
                looper.BenchmarkResult("number", 8.0),
            ]
        )

        def fake_benchmark(path: Path, workdir: Path, logger: looper.Logger) -> looper.BenchmarkResult:
            return benchmark_values.popleft()

        def fake_agent(
            agent: str,
            prompt: str,
            workdir: Path,
            session: str | None,
            logger: looper.Logger,
        ) -> looper.AgentResult:
            self.write_file(workdir, "feature.txt", "optimized\n")
            return looper.AgentResult("session-1", "Optimized the hot path. Reduced the benchmark.")

        summary = looper.run_loop(
            config,
            cwd,
            benchmark_executor=fake_benchmark,
            agent_executor=fake_agent,
            logger=lambda message: None,
        )

        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        successes = json.loads((cwd / looper.SUCCESS_FILE).read_text(encoding="utf-8"))
        success_record = successes["records"][-1]
        committed_files = subprocess.run(
            ["git", "show", "--pretty=", "--name-only", "HEAD"],
            cwd=cwd,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.splitlines()

        self.assertEqual(summary.success_count, 1)
        self.assertEqual(success_record["commit_sha"], head)
        self.assertEqual(committed_files, ["feature.txt"])

    def test_run_loop_reverts_non_improving_changes(self) -> None:
        cwd = self.make_git_repo()
        benchmark = self.write_file(cwd, "bench.py", "print('1')\n")
        self.write_file(cwd, "feature.txt", "base\n")
        subprocess.run(["git", "add", "feature.txt"], cwd=cwd, check=True, capture_output=True, text=True)
        subprocess.run(["git", "commit", "-m", "initial"], cwd=cwd, check=True, capture_output=True, text=True)
        config = looper.LoopConfig(
            agent="codex",
            benchmark=benchmark,
            iter_count=1,
            prompt_text="Make it faster.",
            prompt_path=None,
            session=None,
        )
        benchmark_values = deque(
            [
                looper.BenchmarkResult("number", 10.0),
                looper.BenchmarkResult("number", 12.0),
            ]
        )

        def fake_benchmark(path: Path, workdir: Path, logger: looper.Logger) -> looper.BenchmarkResult:
            return benchmark_values.popleft()

        def fake_agent(
            agent: str,
            prompt: str,
            workdir: Path,
            session: str | None,
            logger: looper.Logger,
        ) -> looper.AgentResult:
            self.write_file(workdir, "feature.txt", "changed\n")
            self.write_file(workdir, "scratch.txt", "temporary\n")
            return looper.AgentResult("session-1", "Changed the file. It did not help.")

        summary = looper.run_loop(
            config,
            cwd,
            benchmark_executor=fake_benchmark,
            agent_executor=fake_agent,
            logger=lambda message: None,
        )

        self.assertEqual(summary.success_count, 0)
        self.assertEqual(summary.failure_count, 1)
        self.assertEqual((cwd / "feature.txt").read_text(encoding="utf-8"), "base\n")
        self.assertFalse((cwd / "scratch.txt").exists())

    def test_run_loop_retries_benchmark_errors_without_counting_extra_attempts(self) -> None:
        cwd = self.make_git_repo()
        benchmark = self.write_file(cwd, "bench.py", "print('1')\n")
        config = looper.LoopConfig(
            agent="codex",
            benchmark=benchmark,
            iter_count=1,
            prompt_text="Make it faster.",
            prompt_path=None,
            session=None,
        )
        benchmark_values = deque(
            [
                looper.BenchmarkResult("number", 10.0),
                looper.BenchmarkResult("error", error="missing dependency"),
                looper.BenchmarkResult("number", 8.0),
            ]
        )
        prompts: list[str] = []

        def fake_benchmark(path: Path, workdir: Path, logger: looper.Logger) -> looper.BenchmarkResult:
            return benchmark_values.popleft()

        def fake_agent(
            agent: str,
            prompt: str,
            workdir: Path,
            session: str | None,
            logger: looper.Logger,
        ) -> looper.AgentResult:
            prompts.append(prompt)
            return looper.AgentResult("session-1", "Optimized the hot path. Reduced the benchmark.")

        summary = looper.run_loop(
            config,
            cwd,
            benchmark_executor=fake_benchmark,
            agent_executor=fake_agent,
            commit_executor=lambda workdir, text, excluded, logger: "sha-123",
            logger=lambda message: None,
        )

        successes = json.loads((cwd / looper.SUCCESS_FILE).read_text(encoding="utf-8"))
        self.assertEqual(summary.success_count, 1)
        self.assertEqual(summary.failure_count, 0)
        self.assertEqual(len(prompts), 2)
        self.assertNotIn("Make it faster.", prompts[1])
        self.assertIn("missing dependency", prompts[1])
        self.assertIn(looper.ERROR_OUTPUT_PROMPT, prompts[1])
        self.assertEqual(successes["records"][-1]["agent_summary"], "Optimized the hot path. Reduced the benchmark.")

    def test_run_loop_logs_key_steps(self) -> None:
        cwd = self.make_git_repo()
        benchmark = self.write_file(cwd, "bench.py", "print('1')\n")
        config = looper.LoopConfig(
            agent="codex",
            benchmark=benchmark,
            iter_count=1,
            prompt_text="Make it faster.",
            prompt_path=None,
            session=None,
        )
        benchmark_values = deque(
            [
                looper.BenchmarkResult("number", 10.0),
                looper.BenchmarkResult("number", 8.0),
            ]
        )
        messages: list[str] = []

        def fake_benchmark(path: Path, workdir: Path, logger: looper.Logger) -> looper.BenchmarkResult:
            logger(f"fake benchmark returning {benchmark_values[0].value}")
            return benchmark_values.popleft()

        def fake_agent(
            agent: str,
            prompt: str,
            workdir: Path,
            session: str | None,
            logger: looper.Logger,
        ) -> looper.AgentResult:
            logger("fake agent ran")
            return looper.AgentResult("session-1", "Optimized the hot path. Reduced the benchmark.")

        looper.run_loop(
            config,
            cwd,
            benchmark_executor=fake_benchmark,
            agent_executor=fake_agent,
            commit_executor=lambda workdir, text, excluded, logger: None,
            logger=messages.append,
        )

        joined = "\n".join(messages)
        self.assertIn("Starting looper", joined)
        self.assertIn("Starting iteration 1 of 1", joined)
        self.assertIn("fake agent ran", joined)
        self.assertIn("Benchmark comparison:", joined)
        self.assertIn("Final summary:", joined)

    def test_extract_codex_session_id(self) -> None:
        output = "\n".join(
            [
                "warning line",
                '{"type":"thread.started","thread_id":"abc-123"}',
                '{"type":"turn.started"}',
            ]
        )

        self.assertEqual(looper.extract_codex_session_id(output), "abc-123")

    def test_extract_assistant_summary(self) -> None:
        payload = {
            "messages": [
                {
                    "info": {"role": "assistant"},
                    "parts": [{"type": "text", "text": "First summary. Second sentence."}],
                }
            ]
        }

        self.assertEqual(looper.extract_assistant_summary(payload), "First summary. Second sentence.")

    def test_extract_opencode_summary_from_output_uses_latest_assistant_text(self) -> None:
        payload = {
            "messages": [
                {
                    "info": {"role": "assistant"},
                    "parts": [
                        {"type": "step-start"},
                        {"type": "tool", "tool": "apply_patch"},
                        {"type": "step-finish"},
                    ],
                },
                {
                    "info": {"role": "assistant"},
                    "parts": [
                        {"type": "step-start"},
                        {
                            "type": "text",
                            "text": "I updated `result.md` with generated ASCII content sized to stay within the requested 1 to 1000 symbol range. I did not run any tests.",
                        },
                        {"type": "step-finish"},
                    ],
                },
            ]
        }
        output = '\n'.join(
            [
                "noise line",
                json.dumps(payload, indent=2),
            ]
        )

        summary = looper.extract_opencode_summary_from_output(output)

        self.assertEqual(
            summary,
            "I updated `result.md` with generated ASCII content sized to stay within the requested 1 to 1000 symbol range. I did not run any tests.",
        )

    def test_extract_opencode_summary_from_output_uses_latest_attempt_only(self) -> None:
        payload = {
            "messages": [
                {
                    "info": {"role": "user"},
                    "parts": [{"type": "text", "text": "first prompt"}],
                },
                {
                    "info": {"role": "assistant"},
                    "parts": [{"type": "text", "text": "Old summary. Previous attempt only."}],
                },
                {
                    "info": {"role": "user"},
                    "parts": [{"type": "text", "text": "second prompt"}],
                },
                {
                    "info": {"role": "assistant"},
                    "parts": [{"type": "text", "text": "New summary. Latest attempt only."}],
                },
            ]
        }
        output = '\n'.join(
            [
                "noise line",
                json.dumps(payload, indent=2),
            ]
        )

        summary = looper.extract_opencode_summary_from_output(output)

        self.assertEqual(summary, "New summary. Latest attempt only.")

    def test_extract_opencode_summary_from_output_does_not_fall_back_to_older_attempt(self) -> None:
        payload = {
            "messages": [
                {
                    "info": {"role": "user"},
                    "parts": [{"type": "text", "text": "first prompt"}],
                },
                {
                    "info": {"role": "assistant"},
                    "parts": [{"type": "text", "text": "Old summary. Previous attempt only."}],
                },
                {
                    "info": {"role": "user"},
                    "parts": [{"type": "text", "text": "second prompt"}],
                },
                {
                    "info": {"role": "assistant"},
                    "parts": [
                        {"type": "step-start"},
                        {"type": "tool", "tool": "read"},
                        {"type": "step-finish"},
                    ],
                },
            ]
        }
        output = json.dumps(payload, indent=2)

        summary = looper.extract_opencode_summary_from_output(output)

        self.assertIsNone(summary)

    def test_resolve_opencode_session_id_keeps_current_session(self) -> None:
        messages: list[str] = []

        original_run_command = looper.run_command
        try:
            def unexpected_run_command(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
                raise AssertionError("run_command should not be called when a session id is already known")

            looper.run_command = unexpected_run_command  # type: ignore[assignment]
            session_id = looper.resolve_opencode_session_id(
                Path("/tmp"),
                "existing-session",
                logger=messages.append,
            )
        finally:
            looper.run_command = original_run_command

        self.assertEqual(session_id, "existing-session")
        self.assertTrue(any("existing-session" in message for message in messages))


if __name__ == "__main__":
    unittest.main()
