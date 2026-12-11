"""Lightweight shell-aware lexical tokenizer.

This is a lexer, not a complete shell parser.
It preserves original token text and recognizes common shell operators.
"""

SHELL_OPERATORS = tuple(sorted([
    "2>&1", "1>&2",
    ";;&", "&>>", "<<<", "<<-", "&&", "||", ">>", "<<",
    ">&", "<&", ">|", "&>", ";;", ";&", "|&",
    ";", "|", "&", "<", ">", "(", ")"
], key=len, reverse=True))


def shell_tokenize(text):
    """Tokenize shell-like text while preserving quotes and escapes."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    tokens = []
    current = []
    quote = None
    escaped = False
    i = 0

    def flush():
        if current:
            tokens.append("".join(current))
            current.clear()

    while i < len(text):
        char = text[i]

        if escaped:
            current.append(char)
            escaped = False
            i += 1
            continue

        # Backslash outside quotes escapes the next character.
        if char == "\\" and quote is None:
            current.append(char)
            escaped = True
            i += 1
            continue

        # Inside double quotes, backslash is special only before
        # $, `, ", \, and newline.
        if char == "\\" and quote == '"':
            if i + 1 < len(text) and text[i + 1] in '$`"\\\n':
                current.append(char)
                escaped = True
            else:
                current.append(char)
            i += 1
            continue

        if quote is not None:
            current.append(char)
            if char == quote:
                quote = None
            i += 1
            continue

        if char in ("'", '"'):
            quote = char
            current.append(char)
            i += 1
            continue

        if char.isspace():
            flush()
            i += 1
            continue

        matched_operator = None
        for operator in SHELL_OPERATORS:
            if text.startswith(operator, i):
                matched_operator = operator
                break

        if matched_operator is not None:
            flush()
            tokens.append(matched_operator)
            i += len(matched_operator)
            continue

        current.append(char)
        i += 1

    flush()
    return tokens


def whitespace_tokenize(text):
    """Baseline whitespace tokenizer."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    return text.split()
