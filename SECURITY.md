# Security Policy

## Reporting Vulnerabilities

**Do not open a public GitHub issue for security vulnerabilities.**

Report vulnerabilities by emailing the maintainer directly (see your GitHub profile) with:
- A description of the vulnerability and its potential impact
- Steps to reproduce
- Suggested fix (if available)

We aim to acknowledge reports within 48 hours and release a patch within 14 days for confirmed issues.

## Supported Versions

| Version | Supported |
|---------|-----------|
| 1.x     | Yes       |

## Security Considerations for Deployment

### API Authentication
- Always set `EYE_API_KEY` in production (`docker run -e EYE_API_KEY=...`)
- If unset, the server accepts all requests (intended for local dev only)
- Use a randomly generated key of at least 32 characters

### Medical Data (Fundus Images)
- Uploaded images are written to a temp file, processed, and immediately deleted
- Images are **never stored persistently** by the server
- Temp files use UUID names to prevent enumeration
- Use HTTPS/TLS in production — never expose the HTTP server directly to the internet

### Transport Security
- Deploy behind a reverse proxy (nginx, Caddy) with TLS termination
- Use mutual TLS for clinic-to-server communication where possible

### Model Files
- Model weights are downloaded from HuggingFace Hub at startup
- Verify model checksums if your deployment has supply-chain requirements
- Store `HF_TOKEN` as an environment secret, never in code or config files

### Logging
- Production logs use structured JSON format — avoid logging patient-identifiable data
- `image_id` in logs is a SHA-256 hash of the image bytes (not the image itself)
- Audit logs record: timestamp, image_id hash, diagnosis, confidence, model_version

### Known Limitations
- This is a **clinical decision-support tool**, not a certified medical device
- Not FDA 510(k) cleared or CE marked
- Dataset bias: trained primarily on Bangladeshi patient data; performance on other demographics is untested
