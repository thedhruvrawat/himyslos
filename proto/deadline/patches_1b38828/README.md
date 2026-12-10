# The engine look-ahead shed on SGLang 1b38828 (DESIGN_ENGINE_SHED v1.1 section 9, D154 to D157)

Status: written on the laptop on 2026-11-26 without a GPU. Nothing here has run on an engine. Every runtime claim
below is a design claim from reading the code, until E0 and the A/A check it. The 81c9980 patches in `../patches/`
stay as the record of the first patch; this directory is new and targets
1b38828feaae401bf1efeca6bf920cb609b7d009 (SGLang main, 2026-11-25).

Line numbers are stock 1b38828 unless marked otherwise. Paths are under `python/sglang/srt/`. Tags:
- [read; high]: the path was read end to end.
- [read; medium]: the key lines were read, but not every caller.
- [inferred]: a conclusion drawn from the code, not traced to the end.
- UNVERIFIED: not confirmed.

## Apply

```
git -C <sglang clone> -c core.hooksPath=/dev/null checkout 1b38828feaae401bf1efeca6bf920cb609b7d009
git -C <sglang clone> apply --check proto/deadline/patches_1b38828/*.patch     # laptop: check only
git -C <sglang clone> apply proto/deadline/patches_1b38828/*.patch             # GPU node
```

Server environment, the same on both roles:
- `SGLANG_ENABLE_REQUEST_HEADER_OVERRIDES=1` (stock, environ.py L365).
- `SGLANG_DEADLINE_SHED_ENABLE=1` turns the shed on.
- `SGLANG_DEADLINE_SHED_COEF=<E0 file>` is required when the shed is on; a missing or bad file fails start-up.
- `SGLANG_DEADLINE_SHED_FORM=co|idle` (default co). `idle` is the D156 switch: T_hat = T_idle(n) and ignores B.
- `SGLANG_DEADLINE_SHED_B_FILE` (default `/dev/shm/himyslos_deadline_shed_b`) is the B board below.

Coefficient file (JSON, `ShedModel` in src/deadline_shed.py):

```
{"tn": {"a", "b", "c"}, "co": {"k"} or {"table": [[B, m], ...]}, "step": {"s0", "s1"}, "b_fixed": B_med}
```

- T_idle(n) = a + b n + c n^2.
- T_co(n, B) = T_idle(n) (1 + k B), or T_idle(n) times m(B), interpolated linearly from the table. The table is v1.1
  open item 2's fallback.
- step(B) = s0 + s1 B, from the same file (PI item 2).
- T_hat = T_co(n, B) times the request's scale.

Tests: `tests/test_deadline_shed_1b38828.py`. Set `HIMYSLOS_SGLANG_1B38828=<a git clone holding 1b38828>` to add the
apply and `ast.parse` test. That test only runs `git show` and `git apply` on copies; no SGLang code is imported or
run.

## Per request (PI item 1): all patched arms share one server lifetime

| Header (or the same-named `/generate` body field) | Req field | Values |
|---|---|---|
| `x-override-deadline` | `deadline` | absolute Unix seconds (arrival + class budget) |
| `x-override-deadline-shed` | `deadline_shed` | off, late, late_nodw, late_pa, late_pq, late_dw, edf |
| `x-override-deadline-that-scale` | `deadline_that_scale` | T_hat factor, positive (0.75, 1, 1.25 for the injection rows) |

A request with no deadline or with mode off is stock. A bad header value returns 400. A bad body value makes the
request stock (`request_fields`), because SGLang does not check body fields. The class reaches the engine as the
stock `priority` field or the `x-override-priority` header, unchanged.

## Files and lines touched (patch 0001: carriage and module)

- New: `disaggregation/deadline_shed.py`, a verbatim copy of `proto/deadline/src/deadline_shed.py` (a test checks
  the two match).
- `entrypoints/request_headers.py` L7 (import) and L18 (three entries in `_HEADER_OVERRIDES`, L10-L19). The stock
  mechanism is unchanged since the pin: `apply_header_overrides` (L22-L33) runs on `/generate`
  (entrypoints/http_server.py L993-L994) and on chat (entrypoints/openai/serving_chat.py L1366-L1368) when the env is
  set. [read; high]
- `managers/io_struct.py` L377: three fields on `GenerateReqInput`. L1181: copied in the per-item split. L1330:
  three tail fields on `TokenizedGenerateReqInput`, after `filler_seed`. That struct is a positional msgspec array
  (`BaseReq`, `array_like=True`, L97), so the fields must be appended at the tail.
- `managers/tokenizer_manager.py` L1912: copied into the tokenized request.
- `managers/schedule_batch.py` L627: `Req` defaults (None, "off", 1.0).
- `managers/scheduler.py` L94 (import) and L3459: the fields are set on `Req` in the generate path.

How the fields reach both legs:
- The plan's client sends both legs directly with the same headers (v1.1 section 2). [read; high]
- sgl-router does not forward `x-override-*`. Its allowlist is sgl-router/src/server/header_utils.rs L10-L26. Through
  the router the values must ride in the body. `/generate` accepts the body fields once they are in the dataclass:
  FastAPI parses `GenerateReqInput` (http_server.py L971-L986), and the schema check ignores unknown keys
  (python/sglang/api/v1/api_types.py L1505). Whether the router passes these keys through is UNVERIFIED.
- E0 step 7b should check this from the decision log on both servers.

## Files and lines touched (patch 0005: the three sites)

- `disaggregation/decode.py`:
  - L50: import.
  - L540: `DecodePreallocQueue.shed`.
  - New `_shed_prealloc`, before `move_preallocated` (L1659).
  - Site pa runs after the stock priority sort (L1709-L1716) and before the abort scan (L1718). EDF order applies
    only to mode-edf requests.
  - At L1908-L1911, the misfit `break` becomes `continue` for mode edf only.
  - Site dw sits in `_get_new_prebuilt_batch` after the admission loop (L4414-L4441).
  - New `_shed_waiting`.
  - B is published at the top of `process_decode_queue` (L4547), which runs every pass in both decode loops (L4086,
    L4140).
- `disaggregation/prefill.py`:
  - L31: import.
  - L58: `all_reduce_flags`.
  - L292: `PrefillBootstrapQueue.shed`.
  - Site pq is called right after `resolve_waiting_queue_bootstrap()` (L872) in `get_next_disagg_prefill_batch_to_run`.
  - New `shed_prefill_queue`.

The rules (kvsim `sglang_early_prio_late`, `Handoff._drops`, drop='late'):

| Site | Where | Drops when |
|---|---|---|
| pa | decode prealloc queue | now + T_hat(n, B) + step(B) > deadline |
| pq | prefill waiting queue, first chunk not yet in a forward | the same |
| dw | decode waiting queue, not admitted this pass | the batch is full and now + step(B) > deadline |

- Mode edf is patch 0003 (kvsim drop='admission'). It applies EDF order and skip at pa, and drops a ready request
  once now + step(B) > deadline.
- n = `len(req.origin_input_ids)`, the full prompt. With random ids there is no prefix hit.
- Each site MAX-reduces its flags over the attention-TP group (pq also over CP), as patch 0003 did. The drops are off
  under PP.

How each site drops: SGLang's own per-request steps, not `abort_request(AbortReq(rid))`. `AbortReq.matches` is a
prefix match (io_struct.py L2559-L2561), so a rid-based abort could hit other requests.
- pa: as `_abort_prealloc` (L1306-L1312) does, `kv_receiver.abort()` sends ABORT to the prefill. FINISH_ABORT 410 is
  added, so the abort scan streams the failure in the same pass.
- dw: as `_abort_waiting` on decode (scheduler.py L6622-L6635): `request_retirer.abort(..., checkpoint=True)`, 410.
- pq: `kv_mgr.conclude_failure(room, message)` first (disaggregation/common/conn.py L1172-L1185, "mark the room
  Failed and tell decode"; it sends under a lock, L1051-L1075).
  - Then the step `_abort_waiting` takes for a prefill request: `release_prefill_sender(abort_sender=True)` and
    `request_retirer.abort`.
  - Why the first call is needed: a prefill-side abort alone does not reach the decode under `early`.
    `CommonKVSender.abort` only marks the room locally (common/conn.py L2798-L2824), and `update_status` notifies the
    peer only under deferred bootstrap (L889-L913). Without the notice, the decode would hold the preallocation until
    the 300 s waiting timeout. [read; medium]
  - The decode then fails the transfer with status 500, and the error text contains our `deadline_exceeded` message
    (decode.py L3698-L3730). The prefill leg gets 410. The client and scorer should match the message, not the
    status. [inferred]
  - When the decode's pages come back: deferred decode KV release is on by default (environ.py L867-L868, 30 s
    timeout). The decode sends ABORT and waits for the ACK (decode.py L3731-L3760). The prefill registers the ACK
    target and calls `_maybe_ack_drained_abort` (mooncake/conn.py L3843-L3857). A pq request has queued no send, so
    the ACK should go out at once. That is [inferred], and the worst case is the 30 s timeout. E0 should check that a
    pq drop frees the decode pages within one pass or so.

### Chunked prefill (D155, PI item 5)

Site pq scans only `waiting_queue` entries whose `time_stats.forward_entry_time` (SchedulerReqTimeStats,
observability/req_time_stats.py L677-L694) is still unset. The scheduler sets that
stamp once, when the request first joins a prefill batch (scheduler.py L4996; set-once at
observability/req_time_stats.py L845-L850). A chunked request has by then moved to `chunked_reqs` (scheduler.py
L4982). So a request is never dropped once its first chunk has entered a forward, and that includes a request put back
in the queue by optimistic requeue. The decode sites use the same set-once stamp (decode.py L4450, set when a
request first joins a decode batch). So dw never scans a resumed retracted request (`is_retracted` is reset on resume,
decode.py L1397), and pa skips rebootstrap entries (`DecodeRequest.is_rebootstrap`) and anything already stamped.

## B_now (D156 item 5, PI item 3, item 4)

- Decode: `self.scheduler.running_batch.reqs` (decode.py L1687 reads it already) at pa, and `curr_batch_size =
  running_batch.batch_size()` (L4409) at dw. Both are read on the scheduler thread with no extra synchronization.
- Prefill: the prefill process holds no decode state. Its own `running_batch` is the prefill's, not the B that E0
  fits. Mechanism (least intrusive, one host only): the decode's first attention-TP rank writes (B, time) to a 32-byte
  seqlock file on /dev/shm every pass (`BBoard`). Site pq reads it, uses that B and logs its age. If nothing is
  readable, it falls back to the file's `b_fixed` and logs the age as nan.
  - On the twin, a pass is one decode step (about 20 to 30 ms), so B is under 100 ms old while the decode runs. When
    the decode sits idle in its loop, B stays at its last value. UNVERIFIED on the engine.
  - Across hosts, or with DP attention (several decode DP ranks would write one file), this mechanism does not work.
- /metrics for prio_ptout's client:
  - Stock `sglang:num_running_reqs` (observability/metrics_collector.py L376-L377) updates only every
    `--decode-log-interval` passes (default 40; arg_groups/fields/observability.py L131-L134). With
    `--decode-log-interval 1 --enable-metrics` it is per pass, but that also writes one log line per pass. That route
    is UNVERIFIED.
  - Cheaper, and on the same host: the client reads the same board with
    `deadline_shed.BBoard(path, writer=False).read()`.
  - Open: no new Prometheus gauge was added, so PI item 4 is not built as a /metrics series. The board file is the
    interface until it is.

## Decision log (PI item 6)

One line per decision, `DEADLINE_SHED rid= site= mode= now= n= B= B_age= that= step= deadline= verdict=`, at INFO
level on the first attention-TP rank, after the reduce. Every drop is logged, plus the first keep per (request,
site), so a request waiting many passes does not log once per pass. If F3 needs every keep, the filter is
`LogOnce`, one line to change.

## A/A: with every switch off the engine behaves as stock

- Server switch off (`SGLANG_DEADLINE_SHED_ENABLE` not 1): `shed.enabled` is False. Every hook (the EDF sort, pa,
  the edf skip, dw, pq) returns before it does anything, `publish_b` does nothing, and no file is read.
- Server on, request with no deadline or mode off: `decide` returns None for every site, so no flag is set. The EDF
  sort runs only when some request is in mode edf, and the skip applies only to mode edf.
- What remains in that case: one all-reduce of zero flags per non-empty queue per pass (a no-op with one rank), the
  B-board write, and the three tail fields on the IPC struct.
- Unit tests cover these paths (`test_inert_without_deadline_or_mode`, `test_hooks_are_guarded`,
  `test_engine_shed_from_env`). The engine A/A (v1.1 6.6) is the measured check.

## PI questions answered from the 1b38828 source

(a) Queue cap. `--max-queued-requests` exists (arg_groups/fields/schedule.py L42-L45, help: "This option is ignored
when using disaggregation-mode"). The only check, `_abort_on_queued_limit`, is called only when
`disaggregation_mode == NULL` (scheduler.py L3956-L3958). The prefill and decode branches (L3968-L3977) never consult
it. [read; high]
- So prio_qcap is inert on both P/D servers. E0's flag-presence check would pass anyway, so the arm is not reachable
  as a rival.
- A related shipped knob that does apply in P/D: `SGLANG_REQ_WAITING_TIMEOUT` (environ.py L750). It aborts a
  waiting-queue request by its age since queue entry (scheduler.py L4069-L4090, polled at L2376-L2382). That is the
  post-bootstrap queue on the prefill and the post-transfer queue on the decode. It is an age timeout, not a deadline
  rule. [read; medium]

(b) Mid-chunked prefill:
- Prefill-leg abort (AbortReq on the prefill):
  - `_abort_chunked` only marks the request (scheduler.py L6637-L6642).
  - `process_pending_chunked_abort` (L4256-L4295) runs at the top of the next prefill scheduling step (prefill.py
    L861). It clears the chunked slot, so no further chunk launches.
  - The chunk already launched drains, and its result is skipped.
  - The pages go back through `release_prefill_sender` and `request_retirer.abort`, which call `release` and then
    `tree_cache.finish`, in that step. [read; medium]
- The plan's path, a timeout that closes only the decode leg:
  - The decode sends ABORT, and the prefill marks the room Failed (mooncake/conn.py L3826).
  - For a non-optimistic chunked request, `check_bootstrap` returns True without polling (prefill.py L1675-L1680).
    So `process_prefill_chunk` keeps launching chunks (L1693-L1722), and the room's failure is seen only at send or
    transfer time. [inferred]
  - The rest of the prefill is probably not cancelled, and its pages are freed when the transfer path retires the
    failed room. UNVERIFIED; E2 measures it.

(c) Under `early`, the prefill waits for the decode grant. [read; medium]
- A new prefill request waits in the bootstrap queue while its room is Bootstrapping. It moves to the waiting queue
  only on WaitingForInput (prefill.py L655-L686), unless `can_prefill_before_bootstrap` holds (L620-L631).
  `optimistic_prefill_attempts` defaults to 0 (arg_groups/fields/disagg.py L131-L133). It is set to 1 only for
  `prefill_complete` (arg_groups/pd_disaggregation_hook.py L47-L55).
- WaitingForInput is set when every decode rank's per-room frame has arrived (mooncake/conn.py L3955-L3977). That
  frame carries the KV indices (`build_receiver_metadata_message`, mooncake/conn.py L4237-L4250, sent by
  `send_metadata`, common/conn.py L3196). The decode sends it from `_publish_destination` after `_pre_alloc`, in
  `move_preallocated`. The "None" frame from receiver init only registers KV args (mooncake/conn.py L3917-L3949).
- So pa is kvsim's waiting_grant_pre. E0 step 7d remains the measured check.

## Differences from kvsim that remain

- Timing: the engine checks once per scheduler pass, not at the instant the deadline passes.
- B: kvsim's T(n) does not depend on B until the section 4 fixes land. The test drives kvsim with T(n) set to T_hat
  at the same B.
- Timeout rivals: they are client-side in v1.1. `timeout_at` and `ptimeout_at` give their fire times from the same
  T_hat and match kvsim's `_timeout_at` (tested). A real client timeout also reaches running prefills and transfers
  in flight, through ABORT, and kvsim does not model that.
- dw "full": the engine means no slot is left after this pass's admissions, with slots = min(req_to_token_pool size,
  max_running_requests) - running (L4411-L4413). kvsim compares d_slots with batch_cap.
- Not covered: PP, DP attention (the B board), the Rust server path (the tail fields decode as None, so stock), hicache
  host-receive admission, and `prefill_complete` (pq assumes `early`).

## Not verifiable without a GPU

- Every runtime behaviour: aborts at the three sites, what the client sees, and pages freed.
- The `conclude_failure` notice from the scheduler thread.
- Cross-rank reduce timing, B-board freshness, the overhead per pass, and the A/A on the engine.
- Header and body carriage through the real servers, and sgl-router's body passthrough.

## Patch 0006: the transfer order in the Mooncake send queues (E5; D163, D164, D166)

Status: written on the laptop on 2026-11-26 without a GPU; nothing here has run on an engine. Apply after 0001 and
0005 (`git apply` of `*.patch` in name order; prefill.py line numbers below are after 0005, conn.py's are stock).
Module: `disaggregation/transfer_order.py`, a verbatim copy of `proto/deadline/src/transfer_order.py` (tested).

Server environment (prefill role; read once at KV-manager start, a bad value fails start-up):

| Variable | Values | Default |
|---|---|---|
| `SGLANG_TRANSFER_ORDER` | fifo, class, srpt, edf, mh | fifo |
| `SGLANG_TRANSFER_ORDER_THROTTLE_BPS` | bytes per second per send worker; empty or 0 is off | off |
| `SGLANG_TRANSFER_ORDER_EWMA_ALPHA` | (0, 1] | 0.2 |
| `SGLANG_TRANSFER_ORDER_POLL_S` | re-check interval when no queued head is ready | 0.001 |
| `SGLANG_TRANSFER_ORDER_LOG_PERIOD_S` | window summary period | 10 |
| `SGLANG_TRANSFER_ORDER_DECODE_STEP_S` | MH's decode step in seconds; required when the order is mh | none |
| `SGLANG_TRANSFER_ORDER_EWMA_INIT_BPS` | prior of the rate EWMA: one pseudo-sample of one second at this rate (E5 v3, D189 item 2: 4.77e8) | none (no prior) |

For D164's primary, `SGLANG_TRANSFER_ORDER_THROTTLE_BPS=3e8` (0.3 GB/s). The decode step is the PI's to set from E0
(10.2 to 13.8 ms idle, 23 to 32 ms during a 16K prefill, D161); it is logged in the config line.

Client and server flags for E5 (D166 H1):
- `proto/engine_shed/replay_direct.py --order-keys`, in every arm. It sends the body fields `deadline` (absolute
  Unix seconds, t0 + arrival + budget; patch 0001's field, which reaches `Req.deadline` with shed mode off) and
  `priority` = class rank (short 0, long 1, very_long 2). Without it, class, edf and mh have no keys and reduce to
  FIFO among ready heads.
- Servers run without `--enable-priority-scheduling`, so the prefill queue stays FCFS and the class arm is not
  confounded with prefill order. Stock keeps a sent priority on `Req` when priority scheduling is off, unless
  `--abort-on-priority-when-disabled` is set (scheduler.py L4007-L4016), so that flag must stay off.
- The class direction is fixed in `transfer_order.py`: a smaller priority goes first, whatever SGLang's priority
  flags say.
- Hard preflight: `replay_direct.py --transfer-order <order>` (the servers' `SGLANG_TRANSFER_ORDER`) refuses to
  start a non-fifo arm without `--order-keys`, before any request is sent. On the engine side, each `window` line
  counts `nokey`, the picks whose arm key is missing (class: no priority; edf and mh: no deadline); a run with
  `nokey` above 0 in a non-fifo arm fails its check.

Lines touched:
- `disaggregation/mooncake/conn.py`:
  - L19: import.
  - L466-L468: each shard's `FastQueue()` becomes `tord.OrderedTransferQueue` (a drop-in: `put`, `get`, the None
    teardown sentinel), with a shared per-room `MetaTable`, `page_bytes = sum(kv_args.kv_item_lens)` (item lengths
    are bytes per page, mem_cache/memory_pool.py L2901), `failed_fn = request_status.get(room, KVPoll.Failed) ==
    KVPoll.Failed` (one read, the stock L3700 form, so a room the scheduler clears between two reads cannot raise in
    the worker; D166 H2), and `conclude_failure` as `fail_fn`. One config log line.
  - After the `ret != 0` block of the per-destination send (stock L3666-L3668, inside the request loop, before the
    `is_last_chunk` block): `queue.after_send(kv_chunk, start_ts)`, with `start_ts` the stock L3450 stamp. It
    records the rate sample, sleeps for the throttle, and logs the send. Pacing sits before the chunk concludes, so a
    throttled last chunk lands at its slot's end, not at the real send rate.
  - New `note_transfer_order_meta` beside `add_transfer_request` (L4080).
  - The worker's `kv_chunk = queue.get()` (L3377) and everything after it are unchanged. The stock
    `wait_event.synchronize()` still runs, and it returns at once for any chunk the queue judged ready.
- `disaggregation/prefill.py` L1926 (post-0005; stock L1845), `_send_kv_chunk`. Before each send, the room's
  deadline, priority as sent and token count (`len(origin_input_ids) - disagg_decode_prefix_len`) go to the manager
  when it has `note_transfer_order_meta`; other backends skip.

Orders (one deque per room; only each room's head chunk is a candidate, so a request's chunks stay in order):
- fifo: the global head by enqueue sequence, ready or not, which is stock `FastQueue` order exactly. A staging
  re-put goes to the tail and the teardown sentinel waits behind earlier chunks, both as stock.
- class: smallest priority (class rank), FIFO within a class; no priority sorts last.
- srpt: least remaining request bytes. Remaining is (request pages minus pages already dequeued) times page bytes, so
  a long prompt's first small chunk counts its later chunks. This is an estimate for one destination at equal TP.
- edf: earliest `x-override-deadline`; no deadline sorts last.
- mh: edf order. At each pick (the worker is idle, so the walk starts at now), walk this shard's queued, non-Failed
  rooms in deadline order, adding remaining bytes over the rate r. When one would land later than its deadline minus
  one decode step, fail the largest kept so far via `conclude_failure` (mark the room Failed, tell decode, which
  frees its pages as for patch 0005's pq drop) and go on. r is min(throttle, EWMA) with the throttle on, so a
  throttle that does not bind uses the measured rate (D166 H3; the throttle alone before the first sample), and the
  EWMA with it off. With the throttle on, mh uses the throttle rate before any sample exists; with it off, nothing
  fails before the first rate sample. The message starts with `deadline_exceeded`.
  - Differences from kvsim's `Scheme.moore_hodgson`: it is the `mh_compute_test=False` form (no prefill-end term),
    over one shard, not the whole backlog. A test checks the victim set against kvsim's code, decode step included,
    on random instances.
  - Rooms with a forward still running count in the walk.

Readiness without blocking (non-fifo orders): a head is ready when `wait_event` and `indices_event` are None or their
`query()` is True. `torch.cuda.Event.query()` is non-blocking. An event without `query()` counts as ready, so the
stock synchronize blocks on it, logged once. The queries run in `get()` on the device-bound worker thread only. A
Failed or missing room's head counts as ready and is served first, so its chunks drain through the stock skip path
(drain ACK, page release). With no ready head, the worker waits on the queue's condition for `POLL_S` and checks
again. A `put` wakes it at once.

Logs (prefix `TRANSFER_ORDER`, INFO, through SGLang's logger; `now`, `t0`, `t1`, `first_t0`, `last_t1` are Unix
seconds):
- `pick shard= order= room= seq= bytes= remaining= deadline= class= rate= rooms= ready= last= now= thread=`, one
  per pick. `remaining` includes the picked chunk.
- `send shard= room= last= bytes= t0= t1= send_s= paced_s= slot_s= slower_than_throttle= ewma= thread=`, one per
  destination send. `t0` is stock's `start_ts`, taken after the event wait and the status check, so pick `now` to
  `t0` is the wait for the forward; `t1` is the real send end; `slot_s` includes the pacing sleep and its overshoot.
- `mh_fail shard= room= remaining= deadline= rate= step= now= late_room= t_late=`, one per MH failure. `t_late` is
  the walk's landing time of `late_room`, the room found late.
- `window shard= wall_s= sends= bytes= send_s= busy_s= first_t0= last_t1= span_s= rate_span= rate_send= rate_busy=
  ready_wait_s= rate_backlog= binding= rate_wall= ewma= throttle= polls= poll_s= scan_s= cpu_s= meta= mh_failed=
  nokey= now=`, once per log period with traffic and once at teardown. `polls` and `poll_s` count the 1 ms
  readiness waits, `scan_s` the time in the order scans (under the queue lock), `cpu_s` the worker thread's CPU time
  (`time.thread_time`), so the A/A and the arms show the poll's cost (D166).

Implemented forms (D166 rules these as the forms in use, in place of DESIGN 12.4 and section 9 (b)):
- EWMA: smoothed bytes over smoothed send seconds, per send with alpha 0.2, over sends with bytes > 0. With no
  prior by default. It is not a 2 s half-life from 1.372 GB/s. E5 v3 (D189) seeds it with
  `SGLANG_TRANSFER_ORDER_EWMA_INIT_BPS` = 4.77e8 (one pseudo-sample of 1 s), and every real send updates it as
  before. This changed transfer_order.py and the module section of 0006 after review round 3; the conn.py and
  prefill.py hunks are unchanged. Send seconds run from `t0` to `t1`, excluding the event wait
  and the pacing sleep, so the EWMA is the real send rate.
- Throttle: zero-burst pacing, not a bucket one slice deep. Each send's slot lasts at least bytes / rate from `t0`.
  A send slower than the throttle is not made up, so the mean rate can sit below the throttle.
- Throttle-binding check (D166 round 2, N1; stated before the pilot). Two rates are logged per window:
  - `rate_span`: bytes over the wall span from the first send's start to the last slot's end. It counts idle time,
    so at compress 0.1 (offered 0.196 GB/s under a 0.3 GB/s throttle) it reads far below the throttle even when the
    throttle binds. It is reported, not used for the check.
  - `rate_busy`: bytes over the summed send slots (`slot_s`: the send plus the pacing sleep).
  - `ready_wait_s`: the summed gaps from a slot's end to the next send's start, counted only when the next chunk was
    servable at once (other orders: a ready head; fifo: any queued chunk, since fifo never reads readiness, so it is
    an upper bound there). `rate_backlog` = bytes / (busy_s + ready_wait_s).
  - `binding=1` when the throttle is on, `rate_busy` is within 10% of the throttle, and `ready_wait_s` is at most
    10% of (busy_s + ready_wait_s). A send slower than the throttle lowers `rate_busy`, and time lost between slots
    with work waiting raises `ready_wait_s`; idle time with nothing servable counts against neither. DESIGN 12.6's
    "throttle not binding" label applies to a pilot run with `binding=0` in any window with traffic.

A/A (fifo against the unpatched engine):
- By construction, fifo serves chunks in the same order as stock. `test_fifo_equals_stock_fastqueue_on_random_streams`
  checks this against FastQueue's logic on random put, re-put and get streams, and the test also shows that fifo
  never queries readiness.
- What fifo adds: two log lines per chunk (written outside the queue lock), the rate meter, one `MetaTable.note` per
  send on the scheduler thread, and a scan of the room heads per pick. With the throttle off it never sleeps. fifo
  never polls, so the poll's cost shows only in the other arms' `polls`, `scan_s` and `cpu_s`.
- With 0006 applied there is no switch back to `FastQueue`: "stock" in the A/A means an engine without 0006.
- D164 item 3's engine A/A (three windows) is the measured check. For the per-chunk order comparison of DESIGN 12.7,
  the unpatched side applies `proto/engine_shed/diag_0001_xfer_log.patch` (`patch -p0` inside
  `disaggregation/mooncake/`; one line per chunk with `HIMYSLOS_XFER_LOG=1`, as in E0's diagnosis), so both sides
  log each chunk's room and send times. The patched side has the `pick` and `send` lines. diag_0001 also applies on
  top of 0001, 0005 and 0006 (dry run: offset 19 lines), if the same line format is wanted on both sides.

Tests: `tests/test_transfer_order.py`, CPU only. With `HIMYSLOS_SGLANG_1B38828` set,
`tests/test_deadline_shed_1b38828.py` applies all three patches to stock copies and parses every patched file.

Not verifiable without a GPU:
- `Event.query()` on the build's `device_module.Event`, and the 1 ms poll's cost.
- That MH's `conclude_failure` from the worker frees decode pages within the 30 s deferred-release timeout, including
  mid-transfer (D164 item 4's pilot).
- The throttle's realized rate (window lines), and that `page_bytes` per page equals the bytes a send really moves.
  The throttle is the one place where a wrong nominal byte count does not cancel. Check the logged `bytes=` per
  chunk against the model's KV bytes per token (Qwen2.5-7B: 28 layers x 2 x 4 KV heads x 128 x 2 B = 57,344 B).
- `after_send` runs once per destination send, so with decode attention TP above 1 the pacing applies per
  destination rank and the worker's service time multiplies. E5 runs TP 1.
- The log volume, and the A/A on the engine.
- Whether `priority` and `deadline` are set on prefill `Req`s for every request path (direct legs: yes by 0001).
