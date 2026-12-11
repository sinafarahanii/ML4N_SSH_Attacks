"""Lightweight shell-aware lexical tokenizer.

This is a lexer, not a complete shell parser.
It preserves quoted strings, escaped characters,
common shell operators, and command substitutions.
"""

# Define common shell operators.
# Longer operators are checked before shorter ones
# to avoid incorrect splitting.
SHELL_OPERATORS = tuple(sorted([
    "2>&1", "1>&2", "2>>", "2>", "1>>", "1>",
    ";;&", "&>>", "<<<", "<<-", "&&", "||",
    ">>", "<<", ">&", "<&", ">|", "&>",
    ";;", ";&", "|&", ";", "|", "&", "<", ">", "(", ")",
], key=len, reverse=True))


def _find_command_substitution_end(text, start):
    """Find the matching closing parenthesis in a $(...) expression.

    Nested parentheses and quoted strings are handled
    to avoid stopping at an inner closing parenthesis.
    """
    depth = 1
    quote = None
    escaped = False

    # Start scanning immediately after '$('.
    i = start + 2

    while i < len(text):
        char = text[i]

        # Ignore escaped characters.
        if escaped:
            escaped = False
            i += 1
            continue

        # Handle backslash escaping outside single quotes.
        if char == "\\" and quote != "'":
            escaped = True
            i += 1
            continue

        # Ignore parentheses inside quoted strings.
        if quote is not None:
            if char == quote:
                quote = None
            i += 1
            continue

        # Track the beginning of quoted strings.
        if char in ("'", '"'):
            quote = char

        # Account for nested command substitutions.
        elif text.startswith("$(", i):
            depth += 1
            i += 1

        # Account for ordinary nested parentheses.
        elif char == "(":
            depth += 1

        # Decrease nesting depth when a closing parenthesis is found.
        elif char == ")":
            depth -= 1

            # Return the position of the matching closing parenthesis.
            if depth == 0:
                return i

        i += 1

    # Return None if the substitution is not properly closed.
    return None


def _find_backtick_end(text, start):
    """Find the closing backtick of a command substitution.

    Escaped backticks are ignored.
    """
    i = start + 1

    while i < len(text):

        # Skip escaped characters.
        if text[i] == "\\":
            i += 2
            continue

        # Return the position of the closing backtick.
        if text[i] == "`":
            return i

        i += 1

    # Return None if no closing backtick is found.
    return None


def shell_tokenize(text):
    """Split shell text into words and operators.

    Quotes and escaped characters are preserved.
    Command substitutions are kept within their surrounding word.
    This function does not implement the complete Bash grammar.
    """

    # Validate the input type.
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    # Initialize the tokenizer state.
    tokens = []
    current = []
    quote = None
    escaped = False
    i = 0

    def flush():
        """Append the current word to the token list."""
        if current:
            tokens.append("".join(current))
            current.clear()

    # Process the input string character by character.
    while i < len(text):
        char = text[i]

        # Preserve the character following an escape character.
        if escaped:
            current.append(char)
            escaped = False
            i += 1
            continue

        # Handle backslash escaping outside single quotes.
        if char == "\\" and quote != "'":
            current.append(char)

            # Inside double quotes, only specific characters
            # are escaped by a backslash.
            if quote is None:
                escaped = True
            elif i + 1 < len(text) and text[i + 1] in '$`"\\\n':
                escaped = True

            i += 1
            continue

        # Preserve all characters inside quoted strings.
        if quote is not None:
            current.append(char)

            # Close the quoted string when its matching quote appears.
            if char == quote:
                quote = None

            i += 1
            continue

        # Detect the beginning of a single- or double-quoted string.
        if char in ("'", '"'):
            quote = char
            current.append(char)
            i += 1
            continue

        # Preserve $(...) command substitutions as one unit.
        if text.startswith("$(", i):
            end = _find_command_substitution_end(text, i)

            if end is not None:
                current.append(text[i:end + 1])
                i = end + 1
                continue

        # Preserve backtick command substitutions as one unit.
        if char == "`":
            end = _find_backtick_end(text, i)

            if end is not None:
                current.append(text[i:end + 1])
                i = end + 1
                continue

        # Whitespace separates tokens outside quoted strings.
        if char.isspace():
            flush()
            i += 1
            continue

        # Find the longest matching shell operator.
        matched_operator = None

        for operator in SHELL_OPERATORS:
            if text.startswith(operator, i):

                # Recognize numeric file descriptor redirections
                # only at a token boundary.
                if operator in ("2>", "2>>", "1>", "1>>"):
                    if i > 0 and not (
                        text[i - 1].isspace()
                        or text[i - 1] in ";|&"
                    ):
                        continue

                matched_operator = operator
                break

        # Separate recognized operators from ordinary words.
        if matched_operator is not None:
            flush()
            tokens.append(matched_operator)
            i += len(matched_operator)
            continue

        # Add ordinary characters to the current token.
        current.append(char)
        i += 1

    # Append the final token, if one remains.
    flush()

    return tokens


def has_unclosed_quote(text):
    """Check whether a shell-like string contains an unclosed quote."""

    # Track the current quote and escape state.
    quote = None
    escaped = False

    for char in text:

        # Ignore escaped characters.
        if escaped:
            escaped = False
            continue

        # Handle escaping outside single quotes.
        if char == "\\" and quote != "'":
            escaped = True
            continue

        # Detect opening and closing quotes.
        if quote is None:
            if char in ("'", '"'):
                quote = char
        elif char == quote:
            quote = None

    # Return True if a quote was opened but never closed.
    return quote is not None


def whitespace_tokenize(text):
    """Baseline tokenizer using ordinary whitespace splitting."""

    # Validate the input type.
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    # Split the text at whitespace characters.
    return text.split()
