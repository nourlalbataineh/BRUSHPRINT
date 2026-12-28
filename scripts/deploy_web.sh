#!/bin/sh
# Publish the web console on GitHub Pages.
#
# Run from the project folder with:
#     sh scripts/deploy_web.sh
#
# It builds the site and replaces the gh-pages branch by one new commit that
# holds only the built site. The branch has no history: every deploy takes the
# place of the previous one, so the repository does not grow by the size of the
# site each time. The current branch and the working files are not touched.

set -eu

cd "$(dirname "$0")/.."

SITE="output/site"
BRANCH="gh-pages"
PYTHON=".venv/bin/python"

# The site must be reproducible from a commit.
if [ -n "$(git status --porcelain)" ]; then
    echo "commit or remove your changes first" >&2
    exit 1
fi
SOURCE=$(git rev-parse --short HEAD)
# The hooks folder can be set relative to the project folder; the full path
# makes the same hooks run in the temporary folder below.
HOOKS=$(cd "$(git rev-parse --git-path hooks)" && pwd)

"$PYTHON" scripts/build_web.py
# An optional command that looks at the built site; if it fails, nothing is published.
if [ -n "${CHECK_SITE:-}" ]; then
    sh -c "$CHECK_SITE"
fi

# A separate folder that shares this repository's objects and identity.
FOLDER=$(mktemp -d)
trap 'git worktree remove --force "$FOLDER/site" 2>/dev/null || true; rm -rf "$FOLDER"' EXIT
git worktree add --quiet --detach "$FOLDER/site"
(
    # A branch without history starts with the files of the current commit;
    # they are removed, so that only the site is published.
    cd "$FOLDER/site"
    git checkout --quiet --orphan "deploy-$SOURCE-$$"
    git rm -r --quiet --force .
)
cp -R "$SITE/." "$FOLDER/site/"

(
    cd "$FOLDER/site"
    git add --all --force .
    git -c core.hooksPath="$HOOKS" commit --quiet -m "Web console built from $SOURCE"
    # Only this branch is ever force-pushed.
    git -c core.hooksPath="$HOOKS" push --force origin "HEAD:refs/heads/$BRANCH"
)
# The temporary local branch is only needed for the push.
git worktree remove --force "$FOLDER/site"
git branch -D "deploy-$SOURCE-$$" >/dev/null

echo "published: https://nourlalbataineh.github.io/BRUSHPRINT/"
