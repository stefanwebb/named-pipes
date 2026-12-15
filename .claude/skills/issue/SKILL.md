---
name: issue
description: Turn a description of a feature, fix or change into a GitHub issue written for the software factory to build, and file it with the factory's queue label. Use for /issue, and whenever the user asks to file, open or write up an issue, ticket or feature request that the factory should build.
argument-hint: <what should change, in your own words>
---

# Write an issue for the software factory

The user describes a change; you turn it into a GitHub issue the factory can build as one pull request, and file
it with the queue label.

The request: $ARGUMENTS

If that is empty, ask what should change and stop until you have an answer.

## What you are writing for

The issue is the only brief the factory gets. An intake agent reads it and accepts it, asks the author a question
(`needs-info`) or rejects it. A spec writer turns an accepted issue into a spec, a builder implements it and
reviewers check the result against it. None of them can ask the user what they meant except through a slow round
trip on the issue, so anything left vague is either guessed or comes back as a question.

The queue label is the approval. It tells the factory "build this text", and depending on the repository's
settings the result can be merged without anyone looking again. Running `/issue` is the user asking for that:
file the issue without waiting for a second go-ahead. That makes the wording your responsibility. Stay with what
the user asked for, settle the open points the way the code and the existing design point, and tell them
afterwards what you decided.

## Steps

### 1. Find the label and the house style

- The queue label is `[labels] queue` in `factory/config.toml`; it is `factory` when the file or the key is absent.
- Read two or three recent issues that carry it and match their shape and tone:
  `gh issue list --label <label> --state all --limit 8`, then `gh issue view <n>` on a couple of the fuller ones.
- Read `CLAUDE.md` for the repository's conventions: where tests go, what docs exist, what must not be touched.
  In this repository that means, for the **Acceptance** section:
  - Tests go in `tests/test_<area>_*.py` (pytest). Tests that need a model's package or weights skip when they
    are missing, so CI (Ubuntu and macOS, only `.[dev]` installed) runs everything else. Say which test group
    in `.github/workflows/python-tests.yml` the new tests belong to; a new test file must be added to one.
  - A new or changed command, event or field must be declared in an interface under
    `src/named_pipes/interfaces/` (`tests/test_interface_conformance.py` checks it).
  - Changes to the C# client (`src/MyClientConsole/`) need xUnit tests in `tests/ToolClient.Tests/`.
  - Docs that may need updating: the server's `HELP.md`, `named-pipe-tools.md` (the protocol), the Mintlify
    site under `docs/`, and `README.md`. `CHANGELOG.md` is written at release time, not per issue.

### 2. Research before writing

Read enough of the code to describe today's behaviour accurately and to name the real things: files, functions,
settings, endpoints, buttons, existing tests. An issue that says "`followups.issue_link` builds the link, capped
at `MAX_URL`" gets a better build than one that says "the link code". Check each claim you make about the code;
don't write one from the user's description alone.

Also check what the change runs into:

- **Existing issues.** `gh issue list --state open --search "<keywords>"`. If one already covers the request,
  tell the user and don't file a duplicate. If an open issue changes the same code, the new one should be built
  on top of it: see dependencies below.
- **Files a job can't change.** `protected_paths` and `forbidden_paths` in `factory/config.toml` (CI workflows
  and `.claude/` by default). If the change needs one of them, say so: that part is the user's to do by hand,
  and the issue should cover only the rest, or not be filed.
- **Size.** One issue is one focused pull request. If the request is several, propose a split into issues that
  are each useful alone, and file them in order so later ones can name earlier ones.

### 3. Settle what only the user can decide

Most requests need no question. Where the code or the existing design makes one reading sensible, take it, state
it in the issue, and list it in your report. Choosing an icon, a tooltip's wording or what a narrow screen shows
is yours to decide, not a reason to stop. Don't ask about things the spec writer can settle either: mark those
"for the spec" in the text.

Ask first, with your recommendation, only when the readings differ in what gets built and nothing favours one:
the request could mean two different features, it would delete or change existing data, or it would loosen one
of the factory's own guardrails. One question here is cheaper than a `needs-info` round trip later, but an
unneeded one holds up an issue the user expected to be filed.

### 4. Write the issue

**Title:** the area, a colon, then what changes, in sentence case with no full stop. For example
`Queue: one auto-refresh toggle in place of Run queue and Refresh queue`.

**Body:** these sections, in this order. A small fix can be a few lines under each; leave out **Unchanged**
when there is nothing nearby that could be mistaken for in scope.

```markdown
## Problem

What happens today and why that is wrong or missing. Give the concrete case that showed it, and name the
code involved.

## Proposal

What should happen instead, as behaviour someone could observe. Start with one or two sentences that say the
whole change, then the details as bullets or short subsections: each state, each failure, what the page shows,
what the API returns. Say what gets removed as well as what gets added.

## Unchanged

What stays as it is: neighbouring behaviour the builder might be tempted to "improve", and rules the change
must keep.

## Acceptance

1. Numbered checks, each one something a test or a look at the running app can confirm.
2. Where the tests go and how they are written, following the repository's conventions.
3. The docs that describe the changed behaviour, by file.
```

Writing it well:

- Describe behaviour and decisions. Name files and functions to anchor the request in the code, but leave the
  design to the spec writer; "for the spec" is a fine thing to say about a detail that doesn't matter to the user.
- Give reasons. "A held job doesn't block the merge queue, because the fix has to be able to get through" lets
  the builder handle the case you didn't think of.
- Cover the edges: failures, empty states, the second click, a restart in the middle, what existing data does.
- If the change reverses something the design documents record, say so and say the user asked for it, so intake
  and the reviewers don't take it for a mistake.
- **Dependencies:** when this issue must be built after another open one, put `Depends on #N` on a line of its
  own, outside any code block. The factory reads that line and holds the issue until #N has merged. A sentence
  after it can say why.
- Plain words, short sentences, the user's own terms for things. No filler, no praise of the idea.
- The issue is published on GitHub. Leave out secrets, tokens, private data and paths from the user's home
  folder.
- Don't begin the body with an HTML comment: the factory uses marker comments of its own.

### 5. File it

File the issue as soon as it is written. Don't show a draft and wait: the user asked for an issue, not a review.
Hold back only if their request asked to see it first ("draft", "show me before filing"), or if step 2 found a
reason not to file at all (a duplicate, or a change that needs files a job can't touch).

File with the label in the same call, so the label covers exactly this text. Write the body to a file in the
scratch folder and pass it with `--body-file`, which avoids shell quoting problems:

```bash
gh issue create --title "<title>" --body-file <path> --label "<label>"
```

If the label doesn't exist in the repository, stop and tell the user (`factory init` creates the labels) instead
of filing without it. Add another label (`bug`, `documentation`) only when the user asks.

### 6. Report

Keep it short; the issue itself is one click away. Give:

- the issue's number, title and link;
- the choices you made that the user didn't state, one line each: a reading you picked, something you left out,
  a dependency you added. These are what they would have caught in a draft, so don't bury or skip them;
- one line on what happens next: it is in the factory's queue and starts when the queue is next read and a slot
  is free, or after the issues it depends on.

Don't paste the body back.

If the user wants a change after filing, check first whether a job has started (`factory:` labels or a factory
comment on the issue). Before a job starts, an edit made from the account the factory runs as (the `gh` login
on the factory's machine) is built as edited; an edit by anyone else blocks the issue until the label is
re-applied. Once a job has started it is working from the text as it was, so the change belongs in a comment on
the issue or as feedback on the job, not in an edit.
