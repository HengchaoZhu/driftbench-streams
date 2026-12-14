# Data handling and security

All included configurations generate synthetic streams. CSV helpers read only user-supplied files. Tests create temporary fixtures. No example needs an external model.

The optional Anthropic adapter sends controller summaries to a provider. It requires explicit selection and AAS_ANTHROPIC_API_KEY. Never put keys in YAML. The output directory contains the effective configuration, a Git revision when available, action logs and potentially model prompts and responses. Keep that directory private. Review individual files before sharing any result.

## Reporting a problem

Use a private channel to contact the maintainers about sensitive issues. Avoid posting live credentials, identifying information or raw traces in a public issue. Reproduce the behavior with synthetic values.
