# API chat view

What the web page does with a program's API requests: they appear in its chat list as chats, read only, and an
answer in flight streams in. Also: why the Monitor's speed needles did not move for short requests.

## What existed (before this change)

- **Where the page keeps chats.** In the browser: IndexedDB `strata` / `chats` (`serve/web/chatstore.js:10-63`), one
  record per chat, written by `saveChat` (`serve/web/chats-ui.js:46-52`). The server has no chat endpoint and
  never sees a title. Small keys (open chat, settings) are in localStorage with the `strata.` prefix
  (`serve/web/app.js:15-18`).
- **How a chat request streams and renders.** `generateReply` posts to `v1/chat/completions` and reads the SSE
  `data:` lines (`serve/web/app.js:2065`, fetch at `:2103`); it fills the assistant message `m` and paints it with
  `updateAssistant` (`:1742`). A user message is drawn by `msgEl` (`:1611`). `send` (`:1995`) pushes the user message
  and calls `generateReply`. The saved-chat list is `renderSidebar` (`serve/web/chats-ui.js:106`), opened by
  `initChats` (`:568`).
- **A live view of a request in flight.** The server has the Monitor's `/metrics` (polled every second by the page,
  `serve/web/app.js:192-216`) and the request record of `/api/requests` (the opt-in `api_monitor`,
  `serve/server.py:6591`, `begin_request` at `serve/server.py:4633`). Nothing streams a request to a second
  client; the capture hook `_capture` (`serve/server.py:7203`) already copies every item of each dialect (OpenAI,
  Responses, Anthropic) to a record, unchanged for the client.
- **Page or API client.** Nothing marked the page's requests before this change; the page's only chat call is
  `generateReply` (`app.js:2103`). No session id.
- **API key.** `_authorized` (`serve/server.py:6513`) checks Bearer or `x-api-key` for every
  route; the page sends `Authorization: Bearer` from `headers()` (`app.js:92`). An EventSource cannot send that
  header, so the page reads its streams with `fetch` (as `generateReply` does).
- **Several requests.** Each request has its own `Service` slot and queue (`serve/server.py`, `_run`); the page
  keeps one `busy` object and parks or refuses a second send (`app.js:1910`, `setBusy`).

## What was added

- `serve/apichat.py`: the bounded record (`ApiChats`), the copy of a request's messages (`request_messages`: text as
  sent, `[image]` / `[tool call: name]` / `[file]` for non-text parts; no regex), and the reply copy (`absorb`).
- `serve/server.py`:
  - `Service.api_chats` (the record), set from the config at startup (`api_chat_view`, `api_chat_view_size`).
  - `Handler._post` (`serve/server.py:6704`): a chat request not sent by the page gets an entry (`X-Strata-Page`
    absent, `:6826`); the entry ends when the request ends (`:6896`).
  - `Handler._captured` (`:7210`): each item the client gets is also copied to the entry. The client's bytes are untouched.
  - `Handler._json` / `Handler._note`: an error reply is copied to the entry.
  - `Handler._api_chats`: `GET /api/chats`, `GET /api/chats/<id>`, `GET /api/chats/<id>/live` (SSE).
- `serve/web/app.js`: `generateReply` sends `X-Strata-Page: 1`; `setBusy` and `send` respect the read-only view.
- `serve/web/chats-ui.js`: the "API requests" section (`apiItem`, `loadApiList`), the read-only view (`openApi`,
  `followApi`, `apiEvent`, `clearApi`), and the `msgActions` guard.
- Tests: `serve/test_apichat.py` (record, bound, switch, copy of messages, reply unchanged on and off, page requests
  not listed, error listed, live stream, key).
- Config: `docs/DETAILS.md`, section "API chat view".

## How the API reply is kept unchanged

- The record only reads what the handler yields (`_captured` yields the same items, in the same order, before and
  after). `absorb` never raises (it catches its own parsing errors) and takes the record's lock for memory work only.
- No thread waits for a reader: a follower (the page's stream) reads the record after the writer has written; a slow
  or gone follower is not waited for (`follow` waits on a condition with a timeout, and a dead socket ends that
  follower only).
- `test_apichat.Over.test_reply_is_the_same_with_the_record_on_and_off` (`serve/test_apichat.py:191`) and the streamed
  variant (`:198`) compare the bodies
  with the record on and off.

## Monitor speed needles: why they did not move

- The Speed card reads `/metrics` `live` (`serve/server.py:4700`: `tok_s`, `prefill_tok_s_mean`) and the
  `history` series. The needles (`serve/web/recorder.js`, `onMetrics` at `:68`) read the **history**: one sample per
  second from the telemetry (`serve/telemetry.py:600-609`), whose `tok_s` / `prefill_tok_s_now` come from
  `_tok_s` (`serve/server.py:4483`) / `_prefill_tok_s_now` (`:4554`), passed as the telemetry `extra` (`:4461`).
- Those live values are 0 when no request runs. A request that ends inside a second (a one-line answer, or
  `max_tokens` 1) is never sampled, so its speed never reached the needles. Streamed and non-streamed requests were
  the same here: both moved the live numbers (measured on the fake engine, 49-50 tok/s for both).
- Fix (`serve/server.py`, `_note_done_speed`, `_sample_tok_s`, `_sample_prefill`): the engine's own timing of the
  request that just ended is kept for the next second and used for that sample, only while the server is idle.
  A decode span under 50 ms, or a prompt under 50 ms, is not a speed (not invented). The history entry's
  `decode_tok_s` has the same floor: a one-token answer reported 38,000 tok/s from a sub-millisecond span.
- Not checked: the real engine's DONE numbers (the fake engine publishes them the same way in a scratch subclass).
