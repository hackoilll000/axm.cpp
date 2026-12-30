# Security Policy

## Supported Versions

| Version | Supported |
| :--- | :--- |
| `0.3.x` | Yes |
| `< 0.3.0` | No (upgrade to `0.3.0`) |

## Reporting a Vulnerability

Please do **not** open a public GitHub issue for security vulnerabilities (for example, malformed GGUF parser crashes/OOB reads, HTTP/SSE request parsing bugs, or C-ABI memory safety issues).

Instead, report privately via **GitHub Security Advisories** (`https://github.com/hackoilll000/axm.cpp/security/advisories/new`).

Include:
- Affected version and commit SHA
- Minimal reproduction steps (command, flags, or small synthetic GGUF/HTTP payload)
- Expected vs actual behavior and impact

## Threat Model Notes

- `axmcpp serve` binds to `127.0.0.1` by default and does **not** include TLS or authentication. Place it behind a reverse proxy if exposing it beyond localhost.
- `axmcpp` loads GGUF files via read-only `mmap`; always validate untrusted model files in isolated environments.
- Zero telemetry or phone-home code is included (`forbid_telemetry = true` in `axm.toml`).
