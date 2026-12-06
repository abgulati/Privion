*Hi! I'd like to set up a sandboxed shell for secure code execution for use by future agents in this harness, however I'm overwhelmed looking at the many options and ways for setting this up. This harness has a Python backend and I'd like the shell tool to be platform agnostic. Could you make some recommendations? So far the tools in the harness are all read-only types so this would be a major update, so some background research would go a long way before setting down this path. Do note though that the search tool is sufferring some backend issues and may not work, requiring you to answer this from your own knowledge base. Thanks!*

# Sandboxed Shell for the Agent Harness — Background Research & Recommendations

> Provenance note: web search was only partially available during this research. The landscape
> below is grounded in two sources (a 2026 comparison of sandboxing approaches, and a
> Kata/Firecracker/gVisor isolation comparison) plus the gVisor project site; the remainder is
> from prior knowledge and should be re-verified against live docs before implementation.

---

## TL;DR

**Don't try to find one sandbox that's "platform agnostic." Instead, make the *host* irrelevant by
pushing the OS dependency into an ephemeral Linux container, and put a thin `Sandbox` protocol in
front so you can swap backends.**

Recommended tiering for a Python harness whose tool surface is currently read-only:

| Tier | Backend | Purpose |
|---|---|---|
| **0 (build this first)** | `Sandbox` ABC / Protocol in your codebase | Decouples tool layer from implementation — this is the actual deliverable |
| **1 (primary)** | **Ephemeral Docker/Podman container** via `docker-py` | Works on Win/macOS/Linux; arbitrary binaries; fast; you control the image |
| **2 (escape hatch)** | **Hosted microVM API** (E2B, Modal, Daytona, Beam) | Zero daemon on the host; hardware-level isolation; ~1–3 s cold start |
| **3 (optional)** | **WASM** (wasmtime + CPython/WASI, or Pyodide) | Pure-Python snippets, no runtime dependency, ~ms startup |

Skip gVisor / Kata / Firecracker-as-primary *for now* — all three are Linux-host-only, which breaks
the platform-agnostic requirement ([dev.to](https://dev.to/mohameddiallo/4-ways-to-sandbox-untrusted-code-in-2026-1ffb),
[edera](https://edera.dev/stories/kata-vs-firecracker-vs-gvisor-isolation-compared)). They belong in
Tier 1.5 if execution is later pinned to Linux servers.

---

## 1. The landscape, honestly

| Approach | Isolation | Host OS support | Ops burden | Cold start | Arbitrary binaries? |
|---|---|---|---|---|---|
| `subprocess` + `ulimit`/RestrictedPython | **none** | all | trivial | ~0 | unsafe to allow |
| WASM (wasmtime/Pyodide) | strong (memory-safe, no syscalls by default) | **all, zero deps** | low | ~ms | ❌ (no C extensions) |
| Container (Docker/Podman) | medium (shared kernel) | all, *via a VM layer on Win/macOS* | low–med | ~0.3–1 s | ✅ |
| Container + gVisor (`runsc`) | high | **Linux host only** | med | ~0.5 s | ✅ mostly |
| Container + Kata | high | Linux + nested virt | high | ~1 s | ✅ |
| Firecracker (DIY) | highest | Linux + KVM only | very high | ~125 ms | ✅ |
| Hosted microVM (E2B/Modal/Beam) | highest | all (it's just an HTTP API) | ~zero | ~1–3 s | ✅ |

The key structural insight: **gVisor, Firecracker, and Kata all assume a Linux host underneath** —
gVisor intercepts Linux syscalls in userspace, Firecracker needs KVM
([gvisor.dev](https://gvisor.dev/),
[dev.to](https://dev.to/mohameddiallo/4-ways-to-sandbox-untrusted-code-in-2026-1ffb)).
So the strongest-isolation options are also the least portable. The only genuinely dependency-free
cross-platform sandboxes are **WASM** and **remote APIs**.

⚠️ Bias note: the Kata/Firecracker/gVisor comparison is published by a vendor selling an
alternative, so read its "beyond microVMs" conclusion as marketing. Its technical descriptions of
each option are accurate and corroborated elsewhere.

**The real trade-off triangle** is security vs. performance vs. operational complexity — you can't
get all three, and "runs on my Windows laptop and a Linux server" is a fourth constraint that
narrows it further
([edera](https://edera.dev/stories/kata-vs-firecracker-vs-gvisor-isolation-compared)).

---

## 2. Why a container is the right primary

The host then has exactly one dependency: a container runtime, which ships on all three OSes via
Docker Desktop, Rancher Desktop, or Podman Desktop. Windows/macOS get a Linux VM behind the scenes
automatically, so all the path-handling, line-ending, and `bash`-vs-`cmd` problems evaporate — the
sandbox sees `bash` and `/` regardless of host.

Caveats to flag now:

- **Docker Desktop licensing**: paid above 250 employees or $10M revenue. Podman Desktop is
  Apache-2.0 and rootless by default on Linux — worth defaulting to if licensing is uncertain.
- **Containers share the host kernel.** For LLM-generated code, many security teams consider a
  plain container insufficient as a *true* sandbox
  ([dev.to](https://dev.to/mohameddiallo/4-ways-to-sandbox-untrusted-code-in-2026-1ffb)).
  Mitigation: acceptable for blast-radius containment on dev laptops; for multi-tenant server
  deployment, put a microVM backend behind the same interface, or run Tier 1 on Linux with `runsc`.
- Worth watching: Docker has been shipping agent-oriented sandbox images/templates
  (`dhi/sbx-templates` on Docker Hub), which may save image-hardening work later.

---

## 3. Concrete Tier-1 implementation

### The protocol (this is the actual deliverable)

```python
from typing import Protocol
from dataclasses import dataclass

@dataclass
class ExecResult:
    exit_code: int
    stdout: str
    stderr: str
    duration_ms: int
    truncated: bool

class Sandbox(Protocol):
    def start(self, *, session_id: str) -> None: ...
    def exec(self, cmd: str, *, timeout_s: float = 30,
             cwd: str = "/work", stdin: bytes | None = None) -> ExecResult: ...
    def put_file(self, path: str, data: bytes) -> None: ...
    def get_file(self, path: str) -> bytes: ...
    def stop(self) -> None: ...
```

Implementations: `DockerSandbox`, `RemoteSandbox` (E2B/Modal), `WasmSandbox`. Selection at startup:
ping Docker → ping Podman socket → fall back to remote → degrade to a stub that returns a clear
"no sandbox available" error. **Never** silently fall back to `subprocess`.

### Hardened one-shot run

```python
import docker
from docker.types import Ulimit

client = docker.from_env()

def run(cmd: str, timeout_s: int = 30) -> ExecResult:
    c = client.containers.run(
        "agent-sandbox:py312",
        command=["bash", "-lc", cmd],
        detach=True,
        network_disabled=True,          # default deny; see egress note below
        mem_limit="512m",
        memswap_limit="512m",           # == mem_limit disables swap
        nano_cpus=1_000_000_000,        # 1 vCPU
        pids_limit=128,                 # fork-bomb defence
        read_only=True,                 # immutable rootfs
        tmpfs={"/tmp": "size=64m,mode=1777",
               "/work": "size=256m,mode=1777"},
        working_dir="/work",
        user="10001:10001",             # non-root, no passwd entry
        cap_drop=["ALL"],
        security_opt=["no-new-privileges:true"],
        ulimits=[Ulimit(name="nofile", soft=256, hard=256),
                 Ulimit(name="fsize", soft=16 << 20, hard=16 << 20)],
        environment={"HOME": "/work", "LANG": "C.UTF-8",
                     "PYTHONUNBUFFERED": "1"},
        ipc_mode="none",
        labels={"harness.sandbox": "1"},
        auto_remove=False,              # detach+auto_remove races; reap yourself
    )
    try:
        try:
            c.wait(timeout=timeout_s)
        except Exception:               # ReadTimeout/ConnectionError by version
            c.kill()
            return ExecResult(-1, "", f"timed out after {timeout_s}s", ..., False)
        return ExecResult(
            exit_code=c.attrs["State"]["ExitCode"],
            stdout=_cap(c.logs(stdout=True, stderr=False)),
            stderr=_cap(c.logs(stdout=False, stderr=True)),
            ...
        )
    finally:
        c.remove(force=True)
```

Notes that will bite:

- **Docker's default seccomp profile already blocks ~44 syscalls** — keep it. Don't use
  `--privileged`, `--pid=host`, `--net=host`, or mount `/var/run/docker.sock`. Socket mounting is
  root-equivalent on the host; if the harness itself runs containerized, use rootless Podman's
  socket or a restricted socket proxy.
- **Output budget**: the cap function must truncate at e.g. 64 KiB with an explicit `[truncated]`
  marker, or a `yes` command will OOM the backend.
- **Wrap in `timeout -k 5 30`** *inside* the container as well, so you get partial output instead
  of a bare SIGKILL.
- **Persistence**: `docker exec` doesn't persist env or cwd between calls. Keep `/work/.env` and
  `/work/.cwd` sourced by the wrapper. Per-exec `ulimit`/timeout don't exist — limits are
  container-wide, timeouts must be enforced by the caller.
- **File I/O**: prefer `put_archive` / named volumes over host bind mounts — a bind mount
  reintroduces host path traversal and symlink escapes.

### Session model

Start with **one-shot container per command**. It's stateless, self-cleaning, and impossible to
leave a long-lived compromised container behind. Move to a persistent `sleep infinity` container
only when installed packages or background processes are needed — then add a TTL reaper keyed on
the `harness.sandbox` label.

---

## 4. The risk surface being added

The harness is currently read-only, which is a meaningful security property. A shell tool converts
**every prompt-injection into potential RCE** — the canonical demo being a hidden instruction on a
scraped page that exfiltrates the agent's `.env`
([dev.to](https://dev.to/mohameddiallo/4-ways-to-sandbox-untrusted-code-in-2026-1ffb)).
Mitigations, in priority order:

1. **No network by default.** `network_disabled=True`. If egress is needed, use an internal Docker
   network plus an allowlisting proxy container (Squid/Envoy), so the sandbox's only path out is a
   hostname allowlist.
2. **No secrets inside the sandbox.** Don't inherit the harness's `os.environ`. Pass an explicit
   allowlist of vars; scrub anything matching `*_KEY`, `*_TOKEN`, `AWS_*`.
3. **Approval gating.** Even with a sandbox, add a policy layer: command allowlist/denylist, a
   `dry_run` mode, and per-agent trust tiers. Log *every* command + exit code + resource usage to
   an append-only audit table **before** execution — the log is the forensic trail.
4. **Confine writes.** Read-only rootfs + size-capped tmpfs means a runaway process cannot fill the
   disk.
5. **Don't block the event loop.** Run sandbox calls through `asyncio.to_thread` or a worker
   process; a hung container must not stall the whole harness.

---

## 5. Suggested rollout

**Week 1 — spike, no commitments.** Build the `Sandbox` Protocol and a `DockerSandbox` with the
flags above. Test the four things that kill these projects: (a) does it work on a Windows box, a
Mac, and a Linux box in CI; (b) cold-start latency; (c) behaviour when Docker isn't running;
(d) does `yes` / a fork bomb / a 2 GB malloc take down the backend. Contract-test the interface
across the OS matrix with `testcontainers-python`.

**Week 2–3 — harden + gate.** Add the audit log, allowlist policy, output caps, and the
"no sandbox available" degraded path. Ship behind a feature flag with **network disabled** and an
approval prompt for every callable command.

**Later — decide on Tier 2 based on deployment target.** If execution only ever happens on Linux
servers, enable gVisor (`--runtime=runsc`, ~10–30% syscall overhead on I/O-heavy work) or point the
same interface at a microVM provider — the seam built in week 1 makes this a config change instead
of a rewrite. E2B/Modal/Daytona/Beam all abstract Firecracker or gVisor behind a Python SDK at
1–3 s cold start ([dev.to](https://dev.to/mohameddiallo/4-ways-to-sandbox-untrusted-code-in-2026-1ffb),
[Beam](https://www.beam.cloud/sandbox)).

**Worth a look before writing anything:** `llm-sandbox` (PyPI) already wraps Docker/Podman backends
for LLM code execution — might be ~80% of Tier 1 for free.

---

## 6. Open questions that would change the recommendation

- **Where does the harness actually run** — dev laptops only, or a server? If server-only and Linux,
  gVisor becomes the primary and the recommendation shifts.
- **Do agents need `pip install` / arbitrary binaries,** or just Python snippets? Snippets-only makes
  the WASM tier attractive: no runtime dependency at all.
- **Long-running processes** (servers, notebooks) or only short commands? Changes one-shot vs.
  persistent session.
- **Single-user or multi-tenant?** Multi-tenant ⇒ shared-kernel containers are not defensible; go
  microVM.
- **Egress needed?** Determines how much proxy work is in scope.

---

## Appendix — fastest sanity check

Run this on a Windows, Mac, and Linux box:

```bash
docker run --rm --network=none --read-only --user 10001:10001 --cap-drop=ALL alpine echo ok
```

If it behaves identically on all three, Tier 1 is viable and the remainder is hardening detail.

---

## Sources

- [4 ways to sandbox untrusted code in 2026 — dev.to](https://dev.to/mohameddiallo/4-ways-to-sandbox-untrusted-code-in-2026-1ffb)
- [Kata vs Firecracker vs gVisor: Isolation Compared — Edera](https://edera.dev/stories/kata-vs-firecracker-vs-gvisor-isolation-compared) *(vendor-published; treat conclusions as marketing)*
- [gVisor — the container security platform](https://gvisor.dev/)
- [Beam — secure code sandboxes](https://www.beam.cloud/sandbox)