"""Section 1: normalization of shell sessions, shared by Tasks 4 and 5. Labels are never used."""
import re

# Ordered masking rules. Credentials and payloads come before the generic number
# rule, which would otherwise break them into pieces. Placeholders avoid shell
# metacharacters, so the Task 3 tokenizer keeps each one inside a single token.
NORMALIZATION_RULES = [
    # echo -e "old\nnew\nnew" | passwd      and      echo "user:pass" | chpasswd
    # The tempered dot allows ; and " inside a password but never crosses into another echo.
    ("credentials",
     re.compile(r'(\becho\s+(?:-e\s+)?)"(?:(?!\becho\s).)*?"(\s*\|\s*(?:ch)?passwd\b)', re.S),
     r"\1__CRED__\2"),
    # echo "user password" > /tmp/up.txt
    ("credentials_file",
     re.compile(r'(\becho\s+)"(?:(?!\becho\s).)*?"(\s*>\s*/tmp/up\.txt)', re.S),
     r"\1__CRED__\2"),
    ("url", re.compile(r"\b(?:https?|ftp|tftp)://[^\s;|&\"'<>)]+", re.I), "__URL__"),
    ("ip", re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?::\d{1,5})?(?![\d.])"), "__IP__"),
    # Byte strings such as \x7f\x45\x4c\x46
    ("hex_bytes", re.compile(r"(?:\\+x[0-9a-fA-F]{1,2}){2,}"), "__HEX__"),
    # Encoded payloads and keys: 40+ characters from the base64 alphabet, including a letter
    ("blob",
     re.compile(r"(?<![^\s\"'=(])(?=[^\s\"']*[A-Za-z])[A-Za-z0-9+=\\_\-]*(?:[A-Za-z0-9+/=]{40,})[A-Za-z0-9+/=]*"),
     "__BLOB__"),
    # Random applet name used as a probe: /bin/busybox SAEMW
    ("busybox_probe", re.compile(r"(busybox\s+)[A-Z]{4,10}\b"), r"\1__RAND__"),
    # Random file names such as ~/5ur8lzopxkwpndlmqd1j2sauq
    ("random_name",
     re.compile(r"(?<![A-Za-z0-9_.\-])(?=(?:[A-Za-z]*\d+[A-Za-z]+){2})[A-Za-z0-9]{12,}(?![A-Za-z0-9_.\-])"),
     "__RAND__"),
    # Remaining numbers, except file descriptors (2>, >&1) and names like base64, md5sum, sha256sum
    ("number", re.compile(r"(?<!\d)(?<!base)(?<!md)(?<!sha)(?<!>&)\d+(?![\d>])"), "__N__"),
]
_SPACES = re.compile(r"\s+")


def normalize_session(text: str) -> str:
    """Mask values that change between runs of one script; keep commands, flags, paths and case."""
    for _, pattern, replacement in NORMALIZATION_RULES:
        text = pattern.sub(replacement, text)
    return _SPACES.sub(" ", text).strip()
