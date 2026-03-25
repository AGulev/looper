# Looper

<img width="1363" height="531" alt="Image" src="https://github.com/user-attachments/assets/2fadec23-7f18-4462-95eb-5d3b2778cccd" />

Looper is a benchmark-driven agent loop for `codex` or `opencode`. It runs a benchmark, asks the agent to improve the project, measures the result, commits improvements, and reverts regressions.

No Git branches are created by the script. The "branches" in the flow are decision branches inside the loop: success, failure, and benchmark-error recovery.

## What It Does

1. Runs the benchmark once to capture a numeric baseline.
2. Builds a prompt for the selected agent.
3. Runs the agent in the current repository.
4. Runs the benchmark again.
5. Commits eligible changes if the benchmark improves.
6. Reverts non-protected changes if the benchmark gets worse or stays the same.
7. Retries benchmark errors with a fix-only prompt before giving up on that attempt.

## Requirements

- A Git repository already initialized in the working directory.
- A benchmark script ending in `.py` or `.sh`.
- A benchmark that prints a single numeric value on success.
- An installed agent CLI: `codex` or `opencode`.

## Usage

```bash
python3 looper.py \
  -agent codex \
  -benchmark ./bench.py \
  -iter-count 3 \
  -prompt ./prompt.md
```

Arguments:

- `-agent`: `codex` or `opencode`.
- `-benchmark`: path to a `.py` or `.sh` benchmark script.
- `-iter-count`: number of loop iterations to run.
- `-prompt`: inline prompt text or a path to a `.md` file.
- `-session`: optional existing session id to resume, only valid after prior attempts already exist.

## Benchmark Contract

- Success means the benchmark exits with code `0` and prints one numeric value to stdout.
- Smaller numbers are considered better.
- Non-numeric output is treated as a benchmark error.
- Non-zero exit status is treated as a benchmark error.
- The initial baseline must be numeric or the run stops immediately.

## Prompt Rules

- Normal attempt prompt:
  optional result feedback + main prompt text + `OUTPUT_PROMPT`
- Error-fix prompt:
  benchmark error feedback + `ERROR_OUTPUT_PROMPT`
- During benchmark-error recovery, the main user prompt is intentionally omitted.
- After the first successful agent invocation, the session id is reused on later iterations.

## Vertical Flow Diagram

```mermaid
flowchart TD
    A["Start run_loop"] --> B["Load history and protected paths"]
    B --> C["Run baseline benchmark"]
    C --> D["Write baseline record to successes.json"]
    D --> E{"Next iteration"}

    E --> F["Build main prompt:
    result_feedback? +
    prompt_text +
    OUTPUT_PROMPT"]

    F --> G["Run agent
    new session first time,
    then resume same session"]
    G --> H["Run benchmark after agent changes"]
    H --> I{"Benchmark numeric?"}

    I -- Yes --> J{"Better than previous best?"}

    J -- Yes --> K["Record success"]
    K --> L["Commit eligible changes"]
    L --> M["Set next feedback:
    SUCCESS_RESULT_TEMPLATE"]
    M --> E

    J -- No --> N["Revert non-protected changes"]
    N --> O["Record failure"]
    O --> P["Set next feedback:
    FAILURE_RESULT_TEMPLATE"]
    P --> E

    I -- No --> Q["Build error-fix prompt:
    error_feedback +
    ERROR_OUTPUT_PROMPT
    main prompt omitted"]
    Q --> R["Retry same session
    up to 5 times"]
    R --> S{"Benchmark fixed?"}

    S -- Yes --> J
    S -- No --> T["Revert changes"]
    T --> U["Record failure"]
    U --> V["Drop active session
    and reuse previous feedback"]
    V --> E
```

## Generated Files

- `successes.json`: baseline and successful attempt records.
- `failures.json`: failed attempts and exhausted benchmark-error attempts.

Successful attempts may also create a Git commit. Protected files such as the benchmark, prompt file, history files, and `looper.py` are excluded from those commits.
