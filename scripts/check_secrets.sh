#!/usr/bin/env bash
# Garde-fou anti-fuite de clés API (exécuté automatiquement par .git/hooks/pre-commit et en CI)
set -euo pipefail

MODE="${1:---staged}"

# Motif couvrant : clés Google/Gemini (AIza...), tokens GitHub (ghp_/github_pat_),
# vrais tokens Mapillary hexadécimaux (MLY|<16+ hex>), clés OpenAI/Anthropic (sk-...),
# clés SerpApi hexadécimales 64 chars assignées et clés privées PEM.
SECRET_REGEX='AIza[0-9A-Za-z_-]{30,}|(ghp|gho|ghu|ghs|ghr)_[0-9A-Za-z]{30,}|github_pat_[0-9A-Za-z_]{40,}|MLY\|[0-9a-fA-F]{16,}|sk-(proj-|ant-)?[0-9A-Za-z_-]{25,}|SERPAPI_API_KEY=[0-9a-fA-F]{32,}|GEMINI_API_KEYS?=AIza|-----BEGIN (RSA |EC |OPENSSH |PRIVATE )?KEY-----'

if [[ "$MODE" == "--all" ]]; then
  CANDIDATE_FILES=$(git ls-files --cached --others --exclude-standard)
  TRACKED_ENV=$(echo "$CANDIDATE_FILES" | grep -E '(^|/)(\.env|\.env\..*)$' | grep -vE '\.env\.example$' || true)
  if [[ -n "$TRACKED_ENV" ]]; then
    echo "❌ ERREUR SÉCURITÉ : Fichier .env suivi ou non ignoré par Git détecté :"
    echo "$TRACKED_ENV"
    exit 1
  fi

  MATCHES=$(echo "$CANDIDATE_FILES" | grep -v '^scripts/check_secrets\.sh$' | xargs -r grep -nHE "$SECRET_REGEX" 2>/dev/null || true)
  if [[ -n "$MATCHES" ]]; then
    echo "❌ ERREUR SÉCURITÉ : Clé API ou secret potentiel détecté dans l'arbre de travail :"
    echo "$MATCHES" | sed -E 's/(AIza[0-9A-Za-z_-]{6})[0-9A-Za-z_-]+/\1***REDACTED***/g'
    exit 1
  fi
  echo "✅ Aucun secret ni fichier .env détecté dans le dépôt Git (fichiers suivis + non suivis)."
  exit 0
fi

# Mode par défaut (--staged) : exécuté avant chaque git commit
STAGED_ENV=$(git diff --cached --name-only --diff-filter=ACMR | grep -E '(^|/)(\.env|\.env\..*)$' | grep -vE '\.env\.example$' || true)
if [[ -n "$STAGED_ENV" ]]; then
  echo "❌ COMMIT BLOQUÉ : Tentative d'ajout d'un fichier d'environnement secret :"
  echo "$STAGED_ENV"
  echo "Utilisez 'git reset HEAD <fichier>' pour le retirer du commit."
  exit 1
fi

ADDED_LINES=$(git diff --cached -U0 -- . ':!scripts/check_secrets.sh' | grep -E '^\+[^+]' || true)
if echo "$ADDED_LINES" | grep -qE "$SECRET_REGEX"; then
  echo "❌ COMMIT BLOQUÉ : Une clé API ou un secret a été détecté dans les lignes ajoutées !"
  echo "$ADDED_LINES" | grep -E "$SECRET_REGEX" | sed -E 's/(AIza[0-9A-Za-z_-]{6})[0-9A-Za-z_-]+/\1***REDACTED***/g'
  exit 1
fi

exit 0
