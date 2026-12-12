# How I Met Your SLOs (himyslos): interactive demo

An interactive, single-page demo of how the order of the KV send queue changes outcomes in disaggregated
(prefill/decode) LLM serving.

Live page: https://thedhruvrawat.github.io/himyslos/

Blog version of the final paper: https://thedhruvrawat.github.io/himyslos/blog.html (`blog.html`, a condensed
reading of the paper with its figures redrawn inline; no external fonts or scripts, works offline).

![Demo screenshot](screenshot.png)

## What it shows

In disaggregated serving, a prefill node builds each request's KV cache and sends it to a decode node, one transfer at
a time. When the sender falls behind, requests that are already past their deadline hold up requests that can still
make it (head-of-line blocking).

The page runs five send orders side by side on the same arrivals:

| Lane | Send order |
|---|---|
| Stock engine default | FIFO, in arrival order |
| FIFO + low-priority queue | on-time requests first; late ones move to a low-priority queue, in arrival order |
| EDF | earliest deadline first, even if already passed |
| srpt-cap (ours) | requests past a cap first, then fewest KV bytes first; never drops |
| hot-first (ours) | requests past a cap first, then the most utility lost per unit of send time; never drops |

Each lane reports deadlines met, utility delivered (1 if on time, then exponential decay after the deadline, with the
time constant equal to the request's budget) and dead work: the share of the sender's busy time spent on requests already past their deadline.

This is a toy model of one KV sender with fixed prefill, link and decode delays.

## Run it

Open `index.html` in any modern browser. It has no dependencies and works offline.

Keys: Space play or pause, S step, R reset, P replay, E skip to the end, left and right arrows change speed, up and
down arrows change the lane shown in the pipeline view, 1/2/3 load presets, B scoreboard at the end.

URL parameters: `seed`, `load`, `budget`, `run`, `speed`, `lane`, for example `index.html?load=1.5&seed=3`.
`index.html?test=1` runs the built-in self-test, which checks the scheduling invariants and confirms the checker
catches deliberately broken policies.

Part of a CSE 589 (University of Michigan, Fall 2026) course project.
