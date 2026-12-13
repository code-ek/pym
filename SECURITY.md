# Security Policy

## Server Security Defaults

- `pym-server` and `pym-serve` bind to loopback (`127.0.0.1:8080`) by default so the inference API is not exposed to external networks unless explicitly configured via `--listen`.
- When exposing the server on a non-loopback interface, always configure authentication with `--api-key-file` (or `PYM_API_KEY_FILE`) and place the server behind TLS. Key contents are read from disk and never printed to logs.

## Reporting a Vulnerability

Please do not open a public GitHub issue for security vulnerabilities (such as memory safety bugs in the GGUF parser, CUDA FFI, or HTTP server). Instead, report the issue privately via GitHub Security Advisories on this repository so maintainers can investigate and patch it before public disclosure.
