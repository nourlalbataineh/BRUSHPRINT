#!/usr/bin/env bash
# Fail if any commit in a range credits an AI assistant as an author or co-author.
#
# Usage: scripts/check_attribution.sh [range]     (default: origin/main..HEAD)
#
# GitHub lists every commit author and every "Co-authored-by:" trailer as a
# contributor, so this check keeps the contributor list limited to people.

set -euo pipefail

range="${1:-origin/main..HEAD}"

# Message lines that tools add automatically to credit an assistant.
message_pattern='co-authored-by:.*(claude|anthropic)|claude-session:|generated with \[?claude code|noreply@anthropic\.com'

# Names or emails that must never appear as author or committer.
identity_pattern='claude|anthropic'

commits=$(git rev-list "$range")

if [ -z "$commits" ]; then
    echo "check_attribution: no commits in $range, nothing to check."
    exit 0
fi

failed=0
for commit in $commits; do
    short=$(git rev-parse --short "$commit")

    if git log -1 --format='%B' "$commit" | grep -qiE "$message_pattern"; then
        echo "check_attribution: commit $short has an assistant attribution line in its message:" >&2
        git log -1 --format='%B' "$commit" | grep -iE "$message_pattern" | sed 's/^/    /' >&2
        failed=1
    fi

    identity=$(git log -1 --format='%an <%ae> / %cn <%ce>' "$commit")
    if echo "$identity" | grep -qiE "$identity_pattern"; then
        echo "check_attribution: commit $short has an assistant author or committer: $identity" >&2
        failed=1
    fi
done

if [ "$failed" -ne 0 ]; then
    echo "check_attribution: FAILED for $range." >&2
    exit 1
fi

count=$(echo "$commits" | wc -l | tr -d ' ')
echo "check_attribution: OK ($count commit(s) in $range checked)."
