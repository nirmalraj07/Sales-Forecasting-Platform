# Security Policy

## Supported Versions

| Version | Supported  |
|---------|------------|
| 1.0.x   |   Active   |

## Reporting a Vulnerability

**Please do NOT open a public GitHub Issue for security vulnerabilities.**

If you discover a security vulnerability, report it privately:

1. **Email:** [dnirmalraj07@example.com] 
2. **GitHub:** Use [GitHub's private vulnerability reporting](https://docs.github.com/en/code-security/security-advisories/guidance-on-reporting-and-writing/privately-reporting-a-security-vulnerability) on this repository

Please include:
- A description of the vulnerability
- Steps to reproduce it
- The potential impact
- Any suggested fixes (optional)

**Response time:** We aim to acknowledge reports within 48 hours and provide a fix timeline within 7 days for critical issues.

## Security Considerations for Deployment

### Environment variables
- Never commit `.env` to source control
- Use a strong, unique `SECRET_KEY` (minimum 32 characters): `python -c "import secrets; print(secrets.token_hex(32))"`
- Rotate secrets immediately if they are exposed

### Database
- Change the default PostgreSQL password (`forecast`) before production deployment
- Use a strong, unique database password
- Restrict database network access to the application server only (do not expose port 5432 publicly)
- Enable PostgreSQL SSL in production

### API
- Set `ALLOWED_ORIGINS` to your specific frontend domain in production (not `*`)
- Run behind Nginx (rate limiting, request size limits, HTTPS termination)
- Keep `ENVIRONMENT=production` which disables debug mode

### Docker
- The Dockerfile runs the application as a non-root user (`forecast`) — do not override this
- Keep base images updated: `docker pull python:3.12-slim`

### Dependency security
- Dependencies are pinned in `requirements.txt` — update regularly
- Run `pip audit` to check for known CVEs in dependencies:
  ```bash
  pip install pip-audit
  pip-audit
  ```

### Known limitations (not vulnerabilities)
- The API currently has no authentication — all endpoints are publicly accessible. If deploying publicly, add an API key or JWT auth layer.
- Model files (`.joblib`) are not cryptographically signed — only load models from trusted sources.
