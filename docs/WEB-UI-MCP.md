# MCP tools in the web page

The chat page can use tools from MCP servers. The tools run from the browser, not from the server: the page connects to
each server itself, lists its tools, and runs the calls the model asks for. This document says what the page does with
MCP, what it sends, and what it does not do. The code is `serve/web/browser-mcp.js` (the client), `serve/web/app.js`
(the tool loop and the consent dialog) and the tests in `serve/web_tests/browser_mcp.test.js`.

## What the page sends, and to whom

- Nothing is sent to any MCP server until the user presses Connect on it. Connect asks first, and the question names the
  server, its host and says that the queries and arguments the model chooses are sent to that host.
- The built-in server is Exa web search (`https://mcp.exa.ai/mcp?tools=web_search_exa`). It is listed, not connected.
- A connect sends `initialize` (client name "Strata Web", version 1.0.0), `notifications/initialized` and `tools/list`.
  The browser also sends the user's IP address and User-Agent, as any request does.
- A tool call sends the arguments the model wrote, as JSON, to the server the tool belongs to. Nothing else of the chat
  leaves the page through MCP. Strata's own API key is never added to an MCP request.
- Requests are made without cookies or credentials, with no referrer, and without a cache. A redirect is refused.

## Consent

Every round of tool calls asks before anything is sent, for built-in and user servers alike:

- The dialog names the tool's server and host, and lists each call with the arguments it will send.
- Three answers: **Allow once** (this round only), **Allow for this chat** (this server, in this chat), **Deny**.
  Escape, Stop and closing the dialog count as Deny.
- A round asks once per server, not once per call.
- "Allow for this chat" is kept in memory only, per chat and per server. A reload forgets it, and a server that was
  allowed in one chat is asked about again in another.
- A denied call is not sent. The model receives "Tool call declined by user" as the result of that call.

## Server addresses

- The address must be `https://`. `http://` is accepted only for `localhost`, `127.0.0.1` and `[::1]`, which never leave
  this PC. Plain `http://` to another host would send the conversation unencrypted, so it is refused with the reason.
- An address may not carry a username, a password or a `#` fragment.
- The saved list keeps each server's name and its address without the query string (`?key=...` can hold a secret). A
  server whose address had a query asks for the whole address again when it is connected; the origin and path must
  match the saved ones. The path itself is saved, so a secret inside the path needs the same care from the user.
- Up to ten custom servers. Extra headers (for example `Authorization`) can be typed for a connection; they are kept for
  the session only, are not saved, and the headers that the protocol or the browser controls (cookie, host, origin,
  referer, content-type, accept, the MCP session and version headers) are refused.

## Transports and protocol

- **Streamable HTTP** (the current transport): every message is a POST. The answer is JSON or an event stream. The
  session id the server gives at `initialize` is sent back on each request, and the page ends the session with DELETE on
  disconnect. Revisions accepted: 2025-03-26, 2025-06-18 and 2025-11-25. The page asks for 2025-06-18 and sends
  `MCP-Protocol-Version` after the handshake. Any other revision in the answer is refused.
- **HTTP+SSE** (the 2024-11-05 transport, older servers): used only when the Streamable start fails with HTTP 400, 404 or
  405. The page then opens the event stream with a GET, reads the `endpoint` event, and sends requests to that address.
  The endpoint must be on the same origin as the server's address; another site is refused. An address that does not
  open an event stream is not taken for an old server.
- Answers that carry a method (a request or notification from the server) are never taken for the answer to a request
  of the page, even with the same id.
- Pagination of `tools/list` stops after 8 pages or 100 tools, whichever comes first.
- When the user presses Stop, or a request runs past 30 seconds, the page sends `notifications/cancelled` for that
  request id (fire and forget, 3-second limit), so the server can stop working on it.

## Limits

| What | Limit |
| --- | --- |
| Each request | 30 seconds |
| One response (or the event stream, or one event) | 1 MiB |
| Tools kept per server | 16 (and 16 across all servers offered to the model) |
| A tool's inputSchema | 8 KB as JSON; a larger tool is left out and the panel says how many |
| A tool's description | 2,000 characters |
| Tool name the model sees | `bm_<server>_<index>_<name>`, at most 64 characters |
| Arguments the model writes for one call | 8 KB |
| Tool rounds per answer | 3 (after the third round the tools are no longer offered) |
| Calls executed per round | 2 (any further call gets an error result) |
| Text of one tool result | 6,000 characters (the rest is cut; the chat shows "cut for the model") |
| Tool text per message | 12,000 characters |
| Tool text re-sent over the whole chat | 24,000 characters; older results become a marker: "[Tool output dropped from this chat's history to save context ...]" |

The history budget keeps the newest results in full. The chat still shows every result as it arrived; only the copy sent
to the model is shortened.

## What is not supported

- **Non-text results.** Image, audio and resource blocks are not forwarded. A result with no text is reported as
  "No text result (binary content is not forwarded)", unless the server sent `structuredContent`, which is sent as JSON.
- **Server requests.** A server that asks the client for something (sampling, roots, elicitation, ping) gets no answer
  from the page. Most servers do not wait for one; a server that does will time out after 30 seconds.
- **Change notifications.** A server's `tools/list_changed` is not acted on. The tool list is the one from the connect;
  disconnect and connect again to refresh it.
- **Resources and prompts.** Not used.
- **Batched JSON-RPC.** Not sent and not read (batching is gone from the 2025-06-18 revision).
- **CORS.** A server must answer the page's origin with CORS headers. A server without them cannot be reached from
  the page at all; the message says "network, CORS or mixed content". See the design below for the server-side route
  that would reach such servers.
- **Servers configured on the Strata server** (`--mcp-config`, the run config) are not offered to the page. They run in
  the server's own tool loop, which is a separate path (`strata_mcp` in a request; see `serve/mcp.py`).
- **Sessions after a reload.** Connections are not kept across a reload; the user connects again.
- **Persistence of consent.** None: consent is asked again after every reload, and "Allow for this chat" is kept only
  until then.

## Decisions on the limitations listed for the first version

**a. HTTP+SSE (older servers): implemented.** The fallback is described above and tested against a stub in
`serve/web_tests/browser_mcp.test.js` (a working list and call, an endpoint on another site refused, a non-stream answer
refused, and a plain 404 reported as such). It has not been run against a real old server in a browser.

**b. Untranslated text: done in part.** The keys whose value equalled the English in some language, and the visible
strings that had no key (API-key notices, engine messages, the reload button title, the saved-settings message, the
tool image text), are translated for all ten languages. Left in English on purpose: the tool text the model reads
(for example "Tool call declined by user"), the names of the engine's internal settings (`ENG_PLATE` in `app.js`), and
the labels in `controls.js` (Model, Night, Record, Freeze, All laps), which are not keyed yet. The Latin terms tokens,
tok/s, VRAM, MCP and the protocol name stay as they are.

**c. Using the server's own MCP servers from the page (CORS): not implemented; design below.** The server already runs
the servers in its config, but only inside its own tool loop, which runs tools without asking. That loop cannot give the
per-call consent this page promises. Reusing it would mean either asking the user inside the server's stream (a new
protocol between the page and the server) or running tools without consent. A separate route would work, but it adds an
endpoint to the server's API, with its own cancellation, timeout and authorization rules, and it changes the page's tool
list and consent flow. That is more than a contained change, so it is left as a design for a separate decision.

Design, for when it is taken up:
1. `GET /mcp` (exists) lists the configured servers and their tool names for the page.
2. A new `POST /mcp/call` takes `{server, tool, arguments}`. It only calls a tool that the hub already lists (the names
   come from the config, never from the request), requires `_own_page` (JSON and no foreign Origin) and the API key,
   and returns the result text. The page only calls it after its own consent dialog.
3. Cancellation: a Stop from the page aborts the request, and the server sends `notifications/cancelled` to the
   stdio or HTTP server as it does on a timeout. The 30-second limit stays the server's own (`timeout_s`).
4. Risks: a second path that runs tools (it must not be reachable without the page's consent, or with a key only);
   the server's `--mcp-config` is trusted, so the new route must not widen what the config allows.

**d. OAuth: not implemented.** Assessed honestly. A static page would need: a redirect back to the page with a code,
PKCE (a verifier kept in the page), discovery of the authorization server (RFC 9728 and RFC 8414), dynamic client
registration (RFC 7591, a POST from the page that needs CORS on the registration endpoint), resource indicators
(RFC 8707), and refresh tokens. Tokens would be kept in the browser's storage, where any script on the page can read
them, and the page renders model output, so one rendering bug would expose them. The supported path is the session-only
`Authorization` header (see Server addresses), which the user copies from the provider. Revisit when a server the users
need requires OAuth and a token-free route is not possible.

**e. Compatibility with `serve/mcp.py`.** The differences are listed below. Fixed in this change: the revision check
(the server now refuses a revision it does not speak, as the page does), the cancellation on Stop (the page sends it
now), and answers carrying a method (both sides skip them now).

| Topic | Page (`browser-mcp.js`) | Server (`serve/mcp.py`) |
| --- | --- | --- |
| Revisions | 2024-11-05 (legacy only), 2025-03-26, 2025-06-18, 2025-11-25 | 2025-03-26, 2025-06-18, 2025-11-25 |
| HTTP+SSE (2024-11-05) | Yes, as the fallback above | No: a server that only speaks it is not usable from the server side |
| Server requests (ping and others) | Not answered | stdio answers `ping` and refuses others with -32601; HTTP does not answer |
| Cancellation | `notifications/cancelled` on Stop and on the 30-second limit | Sent on its timeouts and cancels |
| Answers with a method | Skipped | Skipped |
| Session ends | DELETE on disconnect | DELETE on close |
| Session expired (404) | Reported; the user connects again | The server is marked broken and started again on the next call |
| Redirects | Refused | Followed (the standard library's default) |
| Non-text content | Not forwarded | Described as text ("[image ... not shown]") |
| `inputSchema` size | Capped at 8 KB | Not capped (the config's servers are trusted) |
| Pages of `tools/list` | 8 pages, 100 tools | 100 pages |
| Batches | Not sent or read | Read where a server sends a list |

## Tests

- `node --test serve/web_tests/*.test.js` (no browser, no network): the URL rules, the schema cap, the query string, the
  consent memory, the history budget, the language race, the prose direction, both transports against local stubs, the
  answer rule, and the cancellation.
- `python -m unittest serve.test_web_i18n`: the catalogs (same keys, same placeholders, every used key present, no dead
  keys), the locale route (served; traversal and other names refused), and the node tests above when node is installed.
- `python -m unittest serve.test_mcp`: the server's MCP client, including the revision check.
- The consent dialog, the per-chat memory and the Monitor's numbers in Persian were checked in Firefox with a scripted
  browser run (not part of the repository).
