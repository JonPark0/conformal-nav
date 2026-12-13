#!/usr/bin/env bash
# Rewrite commits in BASE..HEAD of the checked-out branch: drop attribution
# lines from messages and replace assistant author/committer identities.
# usage: scrub_commits.sh BASE NEW_NAME NEW_EMAIL   (BASE empty = whole history)
# prints "rewritten" if anything changed, "clean" otherwise.
set -euo pipefail
BASE="${1:-}"
export NEW_NAME="$2" NEW_EMAIL="$3"
SCRIPT="$(cd "$(dirname "$0")" && pwd)/scrub_attribution.py"
RANGE="${BASE:+$BASE..}HEAD"

dirty=0
for c in $(git rev-list "$RANGE"); do
  if git show -s --format='%an%n%ae%n%cn%n%ce%n%B' "$c" | python3 "$SCRIPT" is-dirty; then
    dirty=1; break
  fi
done
if [ "$dirty" = 0 ]; then echo clean; exit 0; fi

export FILTER_BRANCH_SQUELCH_WARNING=1
git filter-branch -f --env-filter '
  if printf "%s\n%s\n" "$GIT_AUTHOR_NAME" "$GIT_AUTHOR_EMAIL" | grep -qiE "^claude$|noreply@anthropic\.com"; then
    export GIT_AUTHOR_NAME="$NEW_NAME" GIT_AUTHOR_EMAIL="$NEW_EMAIL"
  fi
  if printf "%s\n%s\n" "$GIT_COMMITTER_NAME" "$GIT_COMMITTER_EMAIL" | grep -qiE "^claude$|noreply@anthropic\.com"; then
    export GIT_COMMITTER_NAME="$NEW_NAME" GIT_COMMITTER_EMAIL="$NEW_EMAIL"
  fi
' --msg-filter "python3 '$SCRIPT' msg" -- "$RANGE" >&2
echo rewritten
