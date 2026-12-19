*This project has been created as part of the 42 curriculum by fgallape.*

# call me maybe

Function calling with constrained decoding on a small language model.

## Description

Large language models are good at understanding language, but a small one
such as Qwen3-0.6B (about 0.6 billion parameters) is unreliable at writing
structured output: asked for JSON, it often produces text that cannot be
parsed. This project turns natural-language requests into **function calls**
instead of answers:

```
"What is the sum of 40 and 2?"
        |
        v
{"prompt": "What is the sum of 40 and 2?",
 "name": "fn_add_numbers",
 "parameters": {"a": 40.0, "b": 2.0}}
```

The program does not answer the question. It picks the right function from a
list of definitions and extracts the arguments with the correct types.

The model's weights are never changed. The reliability comes from
**constrained decoding**: at every generation step the program looks at the
model's scores (logits) for all possible next tokens, sets the score of every
token that would break the structure or the schema to minus infinity, and only
then picks a token. The fixed parts of the JSON are written by the program
itself, and the model only chooses the parts that need understanding of the
request: which function, and which values. As a result the output is always
valid JSON that follows the schema in `functions_definition.json`.

Overview of the result on the provided example set (11 prompts):

- the function is chosen correctly for 11 of 11 prompts
- 10 of 11 calls are fully correct (about 91%)
- the output is valid JSON and schema-compliant for 100% of prompts
- the whole run takes about 1 minute 16 seconds on a school computer (CPU)

## Instructions

### Requirements

- Python 3.10 or later
- [uv](https://docs.astral.sh/uv/) (the project is installed and run with it)
- about 2 GB of free disk space: the Qwen3-0.6B weights (about 1.5 GB) are
  downloaded from the Hugging Face Hub the first time the program runs

The `llm_sdk` package (the provided wrapper around the model) is copied into
the project folder and installed as a local dependency. Only `numpy` and
`pydantic` are used in the project's own code.

### Installation

```bash
make install        # runs: uv sync
```

### Running

```bash
make run            # runs: uv run python -m src
```

or directly, with optional paths:

```bash
uv run python -m src \
    --functions_definition data/input/functions_definition.json \
    --input data/input/function_calling_tests.json \
    --output data/output/function_calls.json
```

| Option | Default |
|---|---|
| `--functions_definition` | `data/input/functions_definition.json` |
| `--input` | `data/input/function_calling_tests.json` |
| `--output` | `data/output/function_calls.json` |

The output folder is created if it does not exist.

### Makefile rules

| Rule | What it does |
|---|---|
| `make install` | install the dependencies with `uv sync` |
| `make run` | run the program |
| `make debug` | run the program in Python's debugger (`pdb`) |
| `make clean` | remove `__pycache__`, `.mypy_cache` and `.pytest_cache` |
| `make lint` | `flake8 .` and `mypy .` with the flags required by the subject |
| `make lint-strict` | `flake8 .` and `mypy . --strict` |

### Input and output format

`functions_definition.json` is an array of function definitions (`name`,
`description`, `parameters` with a `type` each, and `returns`).
`function_calling_tests.json` is an array of objects with a `prompt` key.

The output file is an array with exactly three keys per entry:

```json
[
  {
    "prompt": "What is the sum of 2 and 3?",
    "name": "fn_add_numbers",
    "parameters": {"a": 2.0, "b": 3.0}
  }
]
```

Supported parameter types: `number` (written as a float), `integer`,
`string` and `boolean`.

## Algorithm explanation

### The generation loop

A language model generates text one token at a time. For a list of input
token IDs, `get_logits_from_input_ids` returns one score per token of the
vocabulary (about 152,000 scores). The basic loop is:

```
ids = encode(prompt)
repeat:
    logits = model(ids)
    logits[invalid tokens] = -infinity     <- constrained decoding
    next = argmax(logits)
    ids.append(next)
```

Everything in this project happens in the line that masks the logits. The
model itself is untouched.

### The vocabulary

The vocabulary file maps token strings to IDs. It is loaded once and inverted
to a table `ID -> text`, which answers the question "if I add this token, does
the text still fit?". The file uses byte-level BPE: a space is written as
`Ġ`, a newline as `Ċ`, and other bytes (for example the two bytes of `é`) as
stand-in characters. The project keeps two tables: one with text (spaces and
newlines converted, used for names, numbers and booleans) and one with the
real **bytes** of each token (used for strings, so that non-ASCII text such
as `José` is decoded correctly as UTF-8).

### Who writes what

The program writes the fixed structure, and the model only fills in the parts
that need understanding:

| Part of the output | Written by |
|---|---|
| `prompt` | copied from the input |
| function name | the model, restricted to the real function names |
| parameter names and the structure around them | the program |
| each parameter value | the model, restricted to its declared type |

### Choosing the function

The prompt lists the available functions and the request. The name is built
token by token. A token is allowed only if the text generated so far plus the
token is still the beginning of some real function name; all other tokens get
minus infinity. Two shortcuts keep this fast and do not change the result:
the model is not asked when only one token is allowed, and generation ends
when only one name still matches. The decision is always made by the model's
scores, never by keyword matching or any other heuristic.

### Number values

Allowed tokens are those made of `-`, `.` and digits (about 170 tokens, found
once), and only if the text so far stays a valid number prefix: an optional
single leading space, an optional minus sign first, digits, and at most one
decimal point followed by digits. `integer` parameters do not allow the
decimal point. Once the text is a complete number, generation stops when the
model's own favourite token is not a number token. Fixed delimiters such as
`,` or `}` do not have to be hard-coded for this. The text is converted with
`float(...)` (or `int(...)`), so `2` is written as `2.0` in the output.

### String values

Allowed tokens are those whose bytes contain no double quote and no control
character. Non-ASCII bytes are allowed. Generation stops when the model's
favourite token is a closing quote, a newline or the end of text, and the
collected bytes are decoded as UTF-8. The program writes the surrounding
quotes and JSON escaping itself (`json.dump`), so backslashes in regular
expressions are escaped correctly in the output file.

### Boolean values

The model chooses between `true` and `false` with the same prefix-masking
mechanism used for function names.

### How the string quality of the small model is improved

The 0.6B model is good at choosing functions and copying values, but weak at
tasks such as turning "numbers" into the regular expression `\d+`. Several
measures work together on string parameters:

1. **Code-style prompt.** The request is presented as a short Python snippet
   (a function definition, then a call `result = fn(...)`), because the
   model knows code idioms such as `\d+` better than an English instruction.
2. **Raw strings.** Each string value starts with `r"`, so backslashes in
   regular expressions are written naturally.
3. **Branching.** For every string parameter the top three first tokens are
   each completed, and the best complete candidate is kept.
4. **Scoring over all tokens.** Candidates are compared on the model's score
   for every token, including the first token and the closing quote.
   Counting every token fixed a bias where one-token candidates received a
   free perfect score.
5. **Validation of regular expressions.** For regex-like parameters,
   candidates that do not compile, or that match none of the earlier string
   values of the same call, are dropped.
6. **Case restoration.** If a generated value differs from a piece of the
   request only in capitalisation (for example `Shrek` against `shrek`), the
   spelling from the request is used, because the task is to copy values
   exactly.

Steps 5 and 6 are checks on the values after generation. They are never used
to choose the function, which stays entirely with the model.

## Design decisions

- **The model is never modified.** All control happens on the logits, which
  keeps the approach independent of the model's weights.
- **The program writes the structure.** The fixed JSON parts are written by
  code, not generated, so a structural error is impossible by construction.
- **Masking instead of retrying.** Invalid tokens are blocked before
  selection, so the output never needs to be re-parsed or repaired.
- **Candidate token lists are precomputed.** The set of number tokens, string
  tokens and name-fragment tokens is computed once, so each generation step
  only works on small lists instead of the whole vocabulary.
- **Chat format with thinking switched off.** The model is an instruction
  model. Prompts use its chat markers and an empty think block so that the
  answer starts immediately.
- **Only public SDK methods** (`encode`, `decode`, `get_logits_from_input_ids`,
  `get_path_to_vocab_file`) are used.
- **Validation of every input and output with pydantic.** All classes are
  pydantic models. `FunctionCall` has exactly the keys `prompt`, `name` and
  `parameters`, so no extra key can reach the output file.
- **Fail early, never crash.** The input files and the output path are checked
  before the model is loaded. A prompt that fails is reported and skipped,
  and the other prompts still run. Errors are printed as one clear line.
- **Separate modules.** `models.py` (data and files), `vocab.py`,
  `option_decoder.py`, `number_decoder.py`, `string_decoder.py` (the
  decoders), `engine.py` (prompts and pipeline) and `__main__.py` (command
  line) each have one job.

## Performance analysis

Measured on a school computer (CPU only, about 5 cores) with the provided
example files:

| Metric | Result |
|---|---|
| Function selection | 11 of 11 |
| Fully correct calls (name and all arguments) | 10 of 11 (about 91%) |
| Valid JSON, schema-compliant | 100% (guaranteed by the masks) |
| Total time, 11 prompts (including model loading) | about 1 min 16 s |

**Accuracy.** Numbers, integers, plain strings, the greeting and
reverse-string prompts and the substitution prompts with literal words are
all correct. The one remaining miss is the vowel prompt: the regular
expression is correct, but the replacement is `**` instead of `*`.

**Speed.** The SDK has no cache for earlier tokens, so every generated token
costs a full pass over the prompt. Most of the time is spent on the string
values of the regex function, which has three long string parameters and gets
the branching and validation steps. A plain run without branching took about
1 min 20 s for the same prompts, so these steps were kept mostly because they
raised accuracy. At roughly 7 seconds per prompt the 5-minute limit leaves room
for about 40 prompts.

**Reliability.** Structure and types cannot be wrong, because invalid tokens
are masked. What can be wrong is the model's judgement: which function it
prefers when descriptions are similar, or how it writes a regular
expression. That is where all the remaining errors come from.

## Challenges faced

- **Spaces and minus signs in the tokenizer.** The tokenizer writes a space
  before a digit as its own token, but a minus sign after a space as one
  token (`" -"`). A first version of the prompt ended with a space, so the
  model could not write a natural negative number and `-4.5` became `4.5`.
  Ending the prompt before the space and allowing one optional leading space
  in the number grammar fixed it.
- **Non-ASCII text.** An early version only allowed ASCII tokens, so `José`
  came out as `Josie`. The vocabulary is now converted back to real bytes and
  the result is decoded as UTF-8.
- **Speed.** Looping over all 151,643 tokens in Python at every step was too
  slow. Precomputing the candidate tokens and skipping the model when there is
  no choice nearly halved the run time.
- **Weak regular expressions and symbols from a 0.6B model.** The model often
  copied words from the request (`"34"` instead of `\d+`, `asterisk` instead of
  `*`). Rules written in the prompt, examples shown as chat turns and the
  model's own tool-call format did not change the result. What worked was the
  combination of the code-style prompt, raw strings, branching, scoring over
  all tokens, and the validation of regular expressions.
- **Capitalisation drift.** The model sometimes "corrected" `shrek` to
  `Shrek`; case restoration copies the user's spelling.
- **Type checking.** `mypy` found the outer `llm_sdk` project folder instead of
  the inner package, so the SDK is excluded from checking in `pyproject.toml`.

## Testing strategy

- **The provided example set.** Run end to end and compared by hand against
  the expected function and arguments.
- **Bad input files.** A missing file, invalid JSON, a JSON object instead of
  an array, entries with the wrong keys, an empty array and an unwritable
  output path were each checked: every case prints one clear error line, with
  no traceback, and the program exits with a non-zero code.
- **Edge-case prompts.** An empty prompt (skipped with a message), quotes in
  the request, very large numbers, negative and decimal numbers, a name with
  an accent (`José`) and a backslash in a string.
- **Static checks.** `make lint` (`flake8` and `mypy` with the flags required
  by the subject) passes.
- **Decoder unit tests (optional, not part of the grade).** The decoders can be
  tested without the real model by giving them a scripted fake model whose
  favourite token follows a list. <!-- TODO: keep this paragraph only if the
  tests/ folder exists; run with `uv run pytest -q`. -->

## Example usage

```bash
# default paths
make run

# custom paths
uv run python -m src --input my_prompts.json --output results.json

# stop at a breakpoint
make debug
```

Console output while running:

```
[1/11] What is the sum of 2 and 3?
[2/11] What is the sum of 265 and 345?
...
Wrote 11 calls to data/output/function_calls.json (0 skipped)
```

Excerpt of `data/output/function_calls.json`:

```json
[
  {
    "prompt": "Greet shrek",
    "name": "fn_greet",
    "parameters": {"name": "shrek"}
  },
  {
    "prompt": "Replace all numbers in \"Hello 34 I'm 233 years old\" with NUMBERS",
    "name": "fn_substitute_string_with_regex",
    "parameters": {
      "source_string": "Hello 34 I'm 233 years old",
      "regex": "(\\d+)",
      "replacement": "NUMBERS"
    }
  }
]
```

## Known limitations

- The regular expression and replacement quality of a 0.6B model is limited
  (see the performance analysis).
- A function whose name is the beginning of another function's name cannot be
  told apart from it.
- Values that contain a double quote character are not supported by the
  string decoder.

## Resources

**Constrained decoding and structured generation**

- Willard and Louf, [Efficient Guided Generation for Large Language Models](https://arxiv.org/abs/2307.09702)
- [XGrammar: constrained decoding](https://xgrammar.mlc.ai/docs/start/constrained_decoding.html)

**Tokenization and language models**

- Andrej Karpathy, [LLM Tokenization lecture notes](https://github.com/karpathy/minbpe/blob/master/lecture.md)
  and the video "Let's build the GPT Tokenizer"
- [Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B)

**Tools**

- [uv documentation](https://docs.astral.sh/uv/)
- [Pydantic documentation](https://docs.pydantic.dev/)
- [flake8](https://flake8.pycqa.org/) and [mypy](https://mypy.readthedocs.io/)

### How AI was used

- **Learning.** Explanations of tokens, logits, byte-level BPE and constrained
  decoding, and suggestions of articles and videos to study.
- **Debugging.** Help reading error messages and output (tokenizer space
  handling, `mypy` configuration, prompt problems).

All generated code was run, tested and reviewed by the author, and the
results quoted in this README come from the author's own runs.
