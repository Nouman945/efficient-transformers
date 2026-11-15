# Server task file

This file is the hand-off between two agents. One agent (remote, no access to this server)
writes it. You, the agent on the server, read it after each `git pull` and do the task
under "Current task". The user photographs your final report and sends it back, so the
report must be short and complete on one screen.

This file is working material. It is not part of any pull request.

## Standing rules (apply to every task)

- Work in `/usr2/nrasheed/efficient-transformers-GPTOSS-120B`, branch `gpt-oss-ttft-diagnosis`.
  This branch is upstream `main` plus this file only. It has no fix and no test code of
  ours. Do not bring files over from other branches.
- Do not commit, push, or open pull requests. Do not edit `pyproject.toml`.
- Do not modify, upgrade or uninstall anything in the venv
  `/local/mnt/workspace/nrasheed/qeff_env_latest`.
- Do not edit files under `/usr2/nrasheed/efficient-transformers-latest`.
- Do not change library or example code to make a step pass. If a step fails, stop that
  step, report the error, and continue with the next independent step.
- The login shell is tcsh. Use tcsh syntax in anything you ask the user to run.
- Before a compile, check free disk space. Put large outputs under
  `/local/mnt/workspace/nrasheed`. Stop and report if space is short.
- Before a run, check that enough devices are free with `/opt/qti-aic/tools/qaic-util -q`.
- Reuse the existing Hugging Face cache and `QEFF_HOME` (see `~/.cshrc`). Do not download
  a model that is already cached.
- Do not put customer names, server addresses or internal project names in any file.

## Report format (every task)

End with one block titled `REPORT task <id>`, at most 30 lines, plain text, no tables wider
than 100 characters. Give numbers, not descriptions. For any error give the exception line
and the last 10 lines of the traceback. Say clearly which steps were done, skipped or failed.

---

## The bug this work is for

This repository copy is public. The description here is kept generic on purpose. The full
bug report is confidential and must stay out of git: no customer name, no report numbers,
no report text in any tracked file, commit message or branch name.

**Full details are on this machine, not in this file.** At the start of a task, ask the user
for the path of the bug report if you have not read it in this session, and read it there.
Use it to understand the work. Do not copy from it into the repository.

Generic statement of the bug:

- Model and mode: `openai/gpt-oss-120b`, disaggregated serving (separate prefill and decode
  workers, KV handed from prefill to decode).
- Symptom: every request pays a fixed first-token cost that does not depend on prompt
  length, on top of the per-chunk prefill time.
- Question to answer: where does the fixed part go (scheduling, KV hand-off), and can it be
  reduced?

What has been found so far on this server (public example code, gpt-oss-20b, reduced depth):

- The KV hand-off moves the full compiled context for every slot, whatever the prompt
  length. Its cost grows with context length and slot count.
- Handing off only the joining slot's row, inputs only, and only the prompt's positions
  removed almost all of that cost with identical tokens for 1, 3 and 10 chunk prompts.
  This is mode `prompt_ctx` in `examples/disagg_serving/gpt_oss_ttft_breakdown.py`.
- Re-wiring all rows only when a request joins (mode `all_once`) gives wrong tokens for the
  request that was already running. Do not use it.
- Prefill time is the same per chunk at every prompt length, so prefill has no fixed cost
  of its own in these runs.

Result of task 2026-11-10-b, step 2: with six prompts on four slots, the old and new example
code each give repeatable text, but prompts 3 and 5 differ between them late in the answer.
Speed went from about 32 to about 43 tok/sec. Which version is right is not known yet.
One suspicion: rows that are idle for a step (inputs set to -1) may not be harmless and may
disturb another row, for example the last one.

Results of task 2026-11-10-c:

- The example change at the branch head is wrong when several requests are in flight.
  Single-prompt runs of prompts 3 and 5 give run A's text with both old and new code.
- In `gpt_oss_ttft_breakdown.py`, `prompt_ctx` gives exactly the tokens of `every_step` in
  every run, including with the requests in different slots. So the hand-off itself is not
  shown to be wrong; the join timing in the example differs from upstream (one slot per
  step, with a pending slot idle for a step).
- On the 8-layer model, tokens depend on the slot in both modes. This may be numeric noise
  on a cut-down model. Not seen on the 24-layer model.
- Memory per request: about 257 MB with `every_step`, about 0.08 MB with `prompt_ctx`
  (100-token prompt), about 6 MB at 5000 tokens.
- Four prefill chunks in flight is 3.0x faster but gives wrong tokens. Not usable as is.

Results of task 2026-11-10-d:

- Run C (upstream wiring, new join timing) and run D (new wiring, full-context row) both
  give run B's text. So the wiring change and the prompt-sized row change no text. The
  difference between A and B comes only from when each request joins.
- Run E (old code, prompts reordered) changes the answers of prompts 0 and 1. So upstream
  itself gives different text when the neighbours change. Run A is not a fixed reference.
- Speed comes from the wiring: about 32 tok/sec with upstream wiring, about 43 with the new.

Results of task 2026-11-10-e:

- Two requests can join decode on the same step with the new hand-off (two wire calls, then
  one decode step). `new_in` and `prompt_ctx` give exactly the tokens of `every_step`.
- Runs F and G (new code, prompts reordered) differ only on prompt 3, at the last token. The
  top-2 margins there are 0.27 and 0.97, so the gap between the two logits moved by at least
  1.23 with identical earlier tokens. That is not a near-tie. Decode output depends on slot
  or schedule in upstream code too. Per-row drift or a cross-row effect: not known.

Important limit of all results above: they are from the single-process Python example in
this repository. The deployment in the bug report is a different code path: a vLLM based
disaggregated serving container with separate prefill and decode worker processes, a
request proxy, and a KV hand-off service between them, at decode batch size 1. None of that
code is in this repository. It is not yet shown that anything measured here applies there.

Results of task 2026-11-11-f (read from code of nearby versions, not the deployed build):

- The exact serving build from the bug report is not on this machine. A newer disaggregated
  serving image and the SDK's serving patches (an older and a newer version) are.
- The serving stack uses this repository only to export and compile. Its KV hand-off is its
  own code. It already hands off only the joining slot's row and the prompt's positions,
  inputs only, through shared memory. So the hand-off change made in this repository is not
  a fix for the bug report. It only speeds up the example here.
- The first-token path there is: proxy sends the request to a prefill worker and waits for
  the full reply, then sends it to a decode worker, which fetches the KV, binds it and runs
  the first step. Two HTTP round trips in a row, a new connection per hop. No long sleep
  was seen in the code.
- Shared-memory segments that a decode worker never fetches are freed only when the
  hand-off service shuts down. Possible link to the memory growth. Not checked on a
  running system.

Results of task 2026-11-11-g (gpt-oss-20b, newer serving image, 1 prefill + 1 decode,
context 32768, 256-token chunk, 4 devices per worker, decode batch 1):

- First token through the proxy: 0.98 s (1 chunk), 1.22 s (2 chunks), 2.14 s (4 chunks).
- Almost all of it is prefill device time. The proxy adds about 0. Hand-off, bind and the
  first decode step together are about 20 ms.
- The prefill worker runs as a 4-stage pipeline, about 0.235 s per stage per chunk. One
  chunk must pass all 4 stages before anything comes out, so 1 chunk costs 4 stage times.
  A second chunk overlaps and adds 1 stage time. At most 2 chunks were in flight, so
  4 chunks cost 9 stage times.
- So the "fixed" part seen here is the pipeline depth (stages - 1) times the stage time.
  It is not scheduling and not the KV hand-off.
- Side finding, not followed up: decode text was wrong for prompts of 136 tokens and more
  (fine at 118). Timing unaffected. May come from the start-up override that was needed.

Results of task 2026-11-11-k (same setup as task g; run from the older branch, but the
serving path is the image's own code, so the numbers stand):

- First token by prompt tokens, 256 chunk: 100 0.97 s, 250 0.99, 260 1.21, 510 1.22,
  520 1.86, 765 1.91, 775 2.12, 1020 2.14, 1030 2.75, 4000 7.52. Flat inside a chunk.
  Stage time 0.226 s.
- At most 2 chunks are in flight. 2k chunks cost 4k+1 stage times, 2k+1 chunks cost 4k+4.
  With every chunk overlapped it would be chunks+3 stage times.
- Smaller chunk, fresh export: 128 chunk has stage 0.124 s and 0.54 s first token at 100
  tokens; 64 chunk has stage 0.072 s and 0.41 s. At 1000 tokens: 2.14 s (256), 2.14 s
  (128), 2.42 s (64).
- 2 devices per prefill worker: stage 0.46 s, first token 0.97 s at 100 tokens. Fewer
  stages do not help; one chunk costs the same total device time.
- Decode text is right up to 128 prompt tokens and wrong from 129 on (first decode token
  already wrong). The break follows the model's sliding window of 128, not the chunk size.
  Decode override `retain_full_kv: true` makes it right at all sizes, same speed.
- The export hash does not include the chunk length, so a different chunk needs a fresh
  export in a scratch `QEFF_HOME`.

Open questions now:

1. What limits the prefill worker to 2 chunks in flight, and is there a supported setting
   that lets every chunk overlap?
2. How does first token grow for long prompts (8K to 28K) on this build?
3. Is `retain_full_kv` part of the stack's documented settings for this model, or is the
   wrong text a defect of the build?

---

## Current task

**Task id: 2026-11-15-n**

This replaces task m. Task m (20B) is dropped, because the user has now given you the real
pieces: the older serving image, the launch command and prebuilt 120B prefill and decode
builds. Finish the set-up you already planned with the user (3 prefill + 3 decode workers,
4 devices each, your own container, offline). Then measure the bug on that build.

Rules for this task:

- Keep the launch command as given, apart from the host changes you already listed. List
  every flag and environment variable of the final command in the results file, and mark
  the ones you changed. Say if `VLLM_QAIC_USE_FULL_KV_TRANSFER` is set.
- Freeing Docker space that is not yours is the user's or an admin's call. Do not prune.
- No fix and no tuning in steps 1 to 4. Do not patch code in the image.
- Read the bug report on this machine for the sizes and times to compare with. Keep its
  numbers out of tracked files.

### Step 1. Start-up

Time from launch to each worker ready. Which worker is slowest and what its log shows in
that time. Chunk length and pipeline stages per prefill worker, read from the logs.

### Step 2. Reproduce

Through the proxy, streaming, temperature 0, unique prefix, one request at a time,
5 requests per size, median and min-max. Sizes by server `prompt_tokens`: about 100, 250,
260, 510, 520, 765, 775, 1020, 1030, then 3 requests each at 4000, 8000, 16000, 28000.
Give chunks, first token, and first token divided by chunks. Also decode tokens per second
at 100 and at 28000. Is the text right at 100, 140, 1030 and 8000?

### Step 3. Where the time goes

For one request at 100, 1030 and 8000 tokens, a timeline in ms from the client send, from
the worker and proxy logs (raise log level by flag or environment variable if needed):
proxy receives; prefill worker receives; each chunk enters and leaves the device pipeline
(per stage if the logs give it); KV written and registered; prefill reply at the proxy;
decode worker receives; KV fetched and bound; first decode step done; first token at the
client. Then one line each: scheduling, KV hand-off, prefill device time, first decode
step. State the stage time and how many chunks are in flight at once.

### Step 4. Memory and repeatability, short

- Worker and hand-off service memory (RSS) and `/dev/shm` use before and after 200 short
  requests. Growth per request.
- The same 500-token prompt 20 times at temperature 0: how many distinct answers.

### Step 5. Only if steps 1 to 4 are done

If the launch command has a prefill chunk flag, restart with half the chunk and repeat
sizes 100, 520, 1030 and 8000. If the prebuilt prefill build cannot run at that chunk,
give the error line and stop.

### Report for this task

Up to 45 lines, split into `PART 1/2` and `PART 2/2`.

- Set-up: workers, devices, what differs from the given command.
- Step 1: ready times, chunk length, stages.
- Step 2: table; flat inside a chunk or not; size of the step at each boundary; text.
- Step 3: three timelines as compact rows, the four shares, stage time, chunks in flight.
- Step 4: growth per request, distinct answers.
- Step 5: table or the error.
- Cleanup state and disk left.
