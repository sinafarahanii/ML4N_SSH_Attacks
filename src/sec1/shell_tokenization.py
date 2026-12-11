# Shell-aware tokenizer for SSH command sessions

SHELL_OPERATORS = ['1>&2', '2>&1', '2>>', '<<<', '1>>', '&>>', '<&', '&&', '>>', '<<', '>|', '&>', '1>', '||', '>&', '2>', '>', '|', ';', '(', ')', '&', '<']

def _find_command_substitution_end(text, start):
    depth = 1
    quote = None
    escaped = False
    for i in range(start + 2, len(text)):
        char = text[i]
        if escaped:
            escaped = False
            continue
        if char == '\\' and quote != "'":
            escaped = True
            continue
        if quote:
            if char == quote:
                quote = None
            continue
        if char in ("'", '"'):
            quote = char
        elif char == '(':
            depth += 1
        elif char == ')':
            depth -= 1
            if depth == 0:
                return i
    return -1

def _find_backtick_end(text, start):
    for i in range(start + 1, len(text)):
        if text[i] == '`' and (i == 0 or text[i - 1] != '\\'):
            return i
    return -1

def shell_tokenize(text):
    tokens = []
    current = []
    quote = None
    escaped = False
    i = 0
    while i < len(text):
        char = text[i]
        if escaped:
            current.append(char)
            escaped = False
            i += 1
            continue
        if char == '\\' and quote != "'":
            current.append(char)
            if quote is None:
                escaped = True
            elif i + 1 < len(text) and text[i + 1] in '$`"\\\n':
                escaped = True
            i += 1
            continue
        if quote != "'" and text.startswith('$(', i):
            end = _find_command_substitution_end(text, i)
            if end != -1:
                current.append(text[i:end + 1])
                i = end + 1
                continue
        if quote != "'" and char == '`':
            end = _find_backtick_end(text, i)
            if end != -1:
                current.append(text[i:end + 1])
                i = end + 1
                continue
        if char in ("'", '"'):
            if quote is None:
                quote = char
            elif quote == char:
                quote = None
            current.append(char)
            i += 1
            continue
        if quote is not None:
            current.append(char)
            i += 1
            continue
        if char.isspace():
            if current:
                tokens.append(''.join(current))
                current = []
            i += 1
            continue
        matched = None
        for op in SHELL_OPERATORS:
            if text.startswith(op, i):
                if op in ('2>', '2>>', '1>', '1>>'):
                    if i > 0 and not (text[i-1].isspace() or text[i-1] in ';|&('):
                        continue
                matched = op
                break
        if matched:
            if current:
                tokens.append(''.join(current))
                current = []
            tokens.append(matched)
            i += len(matched)
            continue
        current.append(char)
        i += 1
    if current:
        tokens.append(''.join(current))
    return tokens

def whitespace_tokenize(text):
    return text.split()

def has_unclosed_quote(text):
    quote = None
    escaped = False
    for char in text:
        if escaped:
            escaped = False
            continue
        if char == '\\' and quote != "'":
            escaped = True
            continue
        if quote is None and char in ("'", '"'):
            quote = char
        elif quote == char:
            quote = None
    return quote is not None