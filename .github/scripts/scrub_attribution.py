#!/usr/bin/env python3
"""Remove AI-assistant attribution from commit messages, issues, PRs and comments.

Modes
  msg                 stdin -> stdout (git filter-branch --msg-filter)
  is-dirty            exit 0 if stdin contains attribution, 1 otherwise
  event               scrub the issue / PR / comment of $GITHUB_EVENT_PATH
  backfill            scrub every issue, PR, comment and review of $GITHUB_REPOSITORY
API calls go through the `gh` CLI (needs GH_TOKEN / GITHUB_TOKEN).
"""
import json
import os
import re
import subprocess
import sys

LINE_PATTERNS = [
    r"co-authored-by:.*(claude|anthropic)",
    r"claude-session:",
    r"generated (with|by) \[?claude",
    r"claude\.ai/code",
    r"claude\.com/claude-code",
    r"noreply@anthropic\.com",
]
_LINE_RE = re.compile("|".join(LINE_PATTERNS), re.IGNORECASE)
IDENTITY_RE = re.compile(r"(^claude$|noreply@anthropic\.com)", re.IGNORECASE)


def scrub(text):
    if not text:
        return text
    lines = [ln for ln in text.splitlines() if not _LINE_RE.search(ln)]
    out = "\n".join(ln.rstrip() for ln in lines)
    out = re.sub(r"\n{3,}", "\n\n", out).strip()
    out = re.sub(r"(\n\s*(---+|\*\*\*+|___+)\s*)+$", "", out).strip()  # dangling rule
    return out + ("\n" if text.endswith("\n") and out else "")


def dirty(text):
    return bool(text) and any(_LINE_RE.search(ln) for ln in text.splitlines())


# ----------------------------------------------------------------- GitHub API
def gh(method, path, fields=None):
    cmd = ["gh", "api", "-X", method, path]
    inp = None
    if fields is not None:
        cmd += ["--input", "-"]
        inp = json.dumps(fields)
    r = subprocess.run(cmd, input=inp, capture_output=True, text=True)
    if r.returncode:
        print(f"::warning::{method} {path}: {r.stderr.strip()}")
        return None
    return json.loads(r.stdout) if r.stdout.strip() else None


def gh_paginate(path):
    r = subprocess.run(["gh", "api", "--paginate", path], capture_output=True, text=True,
                       check=True)
    # --paginate concatenates JSON arrays: "][" between pages
    return json.loads("[" + r.stdout.strip()[1:-1].replace("][", ",") + "]") \
        if r.stdout.strip() not in ("", "[]") else []


def fix(kind, repo, obj, num=None):
    """kind: issue | comment | review_comment | review"""
    body, title = obj.get("body") or "", obj.get("title")
    new = {}
    if dirty(body):
        new["body"] = scrub(body)
    if title and dirty(title):
        new["title"] = scrub(title)
    if not new:
        return False
    if kind == "issue":
        path, method = f"repos/{repo}/issues/{obj['number']}", "PATCH"
    elif kind == "comment":
        path, method = f"repos/{repo}/issues/comments/{obj['id']}", "PATCH"
    elif kind == "review_comment":
        path, method = f"repos/{repo}/pulls/comments/{obj['id']}", "PATCH"
    else:
        path, method = f"repos/{repo}/pulls/{num}/reviews/{obj['id']}", "PUT"
        new = {"body": new.get("body", "")}
    gh(method, path, new)
    print(f"scrubbed {kind} {obj.get('number', obj.get('id'))}")
    return True


def run_event():
    repo = os.environ["GITHUB_REPOSITORY"]
    ev = json.load(open(os.environ["GITHUB_EVENT_PATH"]))
    name = os.environ.get("GITHUB_EVENT_NAME", "")
    if name == "issues":
        fix("issue", repo, ev["issue"])
    elif name in ("pull_request", "pull_request_target"):
        fix("issue", repo, ev["pull_request"])
    elif name == "issue_comment":
        fix("comment", repo, ev["comment"])
    elif name == "pull_request_review_comment":
        fix("review_comment", repo, ev["comment"])
    elif name == "pull_request_review":
        fix("review", repo, ev["review"], ev["pull_request"]["number"])


def run_backfill():
    repo = os.environ["GITHUB_REPOSITORY"]
    n = 0
    for it in gh_paginate(f"repos/{repo}/issues?state=all&per_page=100"):
        n += fix("issue", repo, it)
    for c in gh_paginate(f"repos/{repo}/issues/comments?per_page=100"):
        n += fix("comment", repo, c)
    for c in gh_paginate(f"repos/{repo}/pulls/comments?per_page=100"):
        n += fix("review_comment", repo, c)
    for pr in gh_paginate(f"repos/{repo}/pulls?state=all&per_page=100"):
        for rv in gh_paginate(f"repos/{repo}/pulls/{pr['number']}/reviews?per_page=100"):
            n += fix("review", repo, rv, pr["number"])
    print(f"backfill: {n} item(s) scrubbed")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "msg"
    if mode == "msg":
        sys.stdout.write(scrub(sys.stdin.read()))
    elif mode == "is-dirty":
        data = sys.stdin.read()
        sys.exit(0 if dirty(data) or any(IDENTITY_RE.search(x) for x in data.splitlines()) else 1)
    elif mode == "event":
        run_event()
    elif mode == "backfill":
        run_backfill()
    else:
        sys.exit(f"unknown mode {mode}")
