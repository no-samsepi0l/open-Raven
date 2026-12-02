#!/usr/bin/env bash
# API key leak guard (executed automatically by .git/hooks/pre-commit and in CI)
set -euo pipefail

MODE="${1:---staged}"

# Pattern covering: Google/Gemini keys (AIza...), GitHub tokens (ghp_/github_pat_),
# real hexadecimal Mapillary tokens (MLY|<16+ hex>), OpenAI/Anthropic keys (sk-...),
# assigned 64-char hex SerpApi keys, and PEM private keys.
SECRET_REGEX='AIza[0-9A-Za-z_-]{30,}|(ghp|gho|ghu|ghs|ghr)_[0-9A-Za-z]{30,}|github_pat_[0-9A-Za-z_]{40,}|MLY\|[0-9a-fA-F]{16,}|sk-(proj-|ant-)?[0-9A-Za-z_-]{25,}|SERPAPI_API_KEY=[0-9a-fA-F]{32,}|GEMINI_API_KEYS?=AIza|-----BEGIN (RSA |EC |OPENSSH |PRIVATE )?KEY-----'

if [[ "$MODE" == "--all" ]]; then
  CANDIDATE_FILES=$(git ls-files --cached --others --exclude-standard)
  TRACKED_ENV=$(echo "$CANDIDATE_FILES" | grep -E '(^|/)(\.env|\.env\..*)$' | grep -vE '\.env\.example$' || true)
  if [[ -n "$TRACKED_ENV" ]]; then
    echo "❌ SECURITY ERROR: Tracked or unignored .env file detected in Git:"
    echo "$TRACKED_ENV"
    exit 1
  fi

  MATCHES=$(echo "$CANDIDATE_FILES" | grep -v '^scripts/check_secrets\.sh$' | xargs -r grep -nHE "$SECRET_REGEX" 2>/dev/null || true)
  if [[ -n "$MATCHES" ]]; then
    echo "❌ SECURITY ERROR: Potential API key or secret detected in the working tree:"
    echo "$MATCHES" | sed -E 's/(AIza[0-9A-Za-z_-]{6})[0-9A-Za-z_-]+/\1***REDACTED***/g'
    exit 1
  fi
  echo "✅ No secrets or .env files detected in the Git repository (tracked + untracked files)."
  exit 0
fi

# Default mode (--staged): executed before each git commit
STAGED_ENV=$(git diff --cached --name-only --diff-filter=ACMR | grep -E '(^|/)(\.env|\.env\..*)$' | grep -vE '\.env\.example$' || true)
if [[ -n "$STAGED_ENV" ]]; then
  echo "❌ COMMIT BLOCKED: Attempted to stage a secret environment file:"
  echo "$STAGED_ENV"
  echo "Run 'git reset HEAD <file>' to remove it from the commit."
  exit 1
fi

ADDED_LINES=$(git diff --cached -U0 -- . ':!scripts/check_secrets.sh' | grep -E '^\+[^+]' || true)
if echo "$ADDED_LINES" | grep -qE "$SECRET_REGEX"; then
  echo "❌ COMMIT BLOCKED: An API key or secret was detected in the staged lines!"
  echo "$ADDED_LINES" | grep -E "$SECRET_REGEX" | sed -E 's/(AIza[0-9A-Za-z_-]{6})[0-9A-Za-z_-]+/\1***REDACTED***/g'
  exit 1
fi

exit 0
