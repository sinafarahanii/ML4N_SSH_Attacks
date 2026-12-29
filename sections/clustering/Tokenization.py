# Shell-aware tokenizer for SSH command sessions

SHELL_OPERATORS = ['1>&2', '2>&1', '1>>', '2>>', '<<<', '&>>', '&&', '||', '>&', '>|', '<<', '1>', '2>', '&>', '<&', '>>', '<', '(', '&', ';', '|', ')', '>']


def _find_parenthesized_end(text, open_paren):
    """Find the matching closing parenthesis, accounting for nesting."""
    depth = 1
    quote = None
    escaped = False

    for i in range(open_paren + 1, len(text)):
        char = text[i]

        if escaped:
            escaped = False
            continue

        if char == "\\" and quote != "'":
            escaped = True
            continue

        if quote:
            if char == quote:
                quote = None
            continue

        if char in ("'", '"'):
            quote = char
        elif char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return i

    return -1


def _find_command_substitution_end(text, start):
    """Find the matching closing parenthesis in $(...)."""
    return _find_parenthesized_end(text, start + 1)


def _find_backtick_end(text, start):
    """Find the closing backtick of a command substitution."""
    for i in range(start + 1, len(text)):
        if text[i] == "`" and (i == 0 or text[i - 1] != "\\"):
            return i
    return -1


def shell_tokenize(text):
    """Return shell-aware tokens while preserving quoted and substituted units."""
    tokens = []
    current = []
    quote = None
    escaped = False
    i = 0

    while i < len(text):
        char = text[i]

        # Preserve escaped characters.
        if escaped:
            current.append(char)
            escaped = False
            i += 1
            continue

        # Handle backslash escaping.
        if char == "\\" and quote != "'":
            current.append(char)

            if quote is None:
                escaped = True
            elif i + 1 < len(text) and text[i + 1] in '$`"\\\n':
                escaped = True

            i += 1
            continue

        # Keep complete command substitutions atomic to preserve nested shell structure.
        if quote != "'" and text.startswith("$(", i):
            end = _find_command_substitution_end(text, i)
            if end != -1:
                current.append(text[i:end + 1])
                i = end + 1
                continue

        # Keep process substitutions atomic to preserve their nested shell structure.
        if quote is None and char in "<>" and i + 1 < len(text):
            if text[i + 1] == "(":
                end = _find_parenthesized_end(text, i + 1)
                if end != -1:
                    current.append(text[i:end + 1])
                    i = end + 1
                    continue

        # Preserve backtick command substitutions.
        if quote != "'" and char == "`":
            end = _find_backtick_end(text, i)
            if end != -1:
                current.append(text[i:end + 1])
                i = end + 1
                continue

        # Handle quoted strings.
        if char in ("'", '"'):
            if quote is None:
                quote = char
            elif quote == char:
                quote = None

            current.append(char)
            i += 1
            continue

        # Inside quotes, preserve all characters.
        if quote is not None:
            current.append(char)
            i += 1
            continue

        # Split tokens on whitespace.
        if char.isspace():
            if current:
                tokens.append("".join(current))
                current = []
            i += 1
            continue

        # Match predefined shell operators.
        matched_operator = None

        for operator in SHELL_OPERATORS:
            if text.startswith(operator, i):
                if operator in ("2>", "2>>", "1>", "1>>"):
                    if i > 0 and not (
                        text[i - 1].isspace()
                        or text[i - 1] in ";|&("
                    ):
                        continue

                matched_operator = operator
                break

        if matched_operator:
            if current:
                tokens.append("".join(current))
                current = []

            tokens.append(matched_operator)
            i += len(matched_operator)
            continue


        # Recognize numeric file descriptor redirections.
        if char.isdigit() and not current:
            j = i

            while j < len(text) and text[j].isdigit():
                j += 1

            # Handle file descriptor duplication, such as 3>&1 or 4<&0.
            if text.startswith((">&", "<&"), j):
                operator_end = j + 2
                target_end = operator_end

                while target_end < len(text) and text[target_end].isdigit():
                    target_end += 1

                if target_end == operator_end and target_end < len(text) and text[target_end] == "-":
                    target_end += 1

                if target_end > operator_end:
                    tokens.append(text[i:target_end])
                    i = target_end
                    continue

            # Handle ordinary numeric output redirections, such as 3> or 10>>.
            if text.startswith(">>", j):
                tokens.append(text[i:j + 2])
                i = j + 2
                continue

            if j < len(text) and text[j] == ">":
                tokens.append(text[i:j + 1])
                i = j + 1
                continue


        # Add ordinary characters to the current token.
        current.append(char)
        i += 1

    # Add the final token if one remains.
    if current:
        tokens.append("".join(current))

    return tokens


def whitespace_tokenize(text):
    """Provide a simple whitespace-based baseline tokenizer."""
    return text.split()


def has_unclosed_quote(text):
    """Check whether a single or double quote remains unclosed."""
    quote = None
    escaped = False

    for char in text:
        if escaped:
            escaped = False
            continue

        if char == "\\" and quote != "'":
            escaped = True
            continue

        if quote is None and char in ("'", '"'):
            quote = char
        elif quote == char:
            quote = None

    return quote is not None

