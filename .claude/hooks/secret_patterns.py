"""Key patterns shared by the PreToolUse hooks. Not named secrets.py: that would shadow the stdlib."""
import re

SECRET_RE = re.compile(
    r"AKIA[0-9A-Z]{16}"                                  # AWS access key id
    r"|-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP )?PRIVATE KEY"
    r"|\bsk-(?:ant-|proj-)?[A-Za-z0-9_-]{20,}"           # Anthropic / OpenAI style
    r"|\bgh[pousr]_[A-Za-z0-9]{36,}"                     # GitHub tokens
    r"|\bxox[abprs]-[A-Za-z0-9-]{10,}"                   # Slack tokens
    r"|\bAIza[0-9A-Za-z_-]{35}"                          # Google API key
    r"|\bhf_[A-Za-z0-9]{30,}"                            # Hugging Face token
)


def find_secret(text: str) -> str | None:
    m = SECRET_RE.search(text)
    return m.group(0)[:8] + "..." if m else None
