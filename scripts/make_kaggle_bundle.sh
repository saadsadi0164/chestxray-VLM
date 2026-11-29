#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
cd "${REPO_ROOT}"

FULL_SHA="$(git rev-parse HEAD)"
SHORT_SHA="$(git rev-parse --short HEAD)"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/.tmp/kaggle_bundle}"
ZIP_PATH="${OUT_DIR}/chestxray_code_${SHORT_SHA}.zip"

if [[ -e "${ZIP_PATH}" ]]; then
  echo "ERROR: Bundle already exists: ${ZIP_PATH}" >&2
  exit 1
fi

mkdir -p "${OUT_DIR}"

TMP_DIR="$(mktemp -d)"
TMP_ZIP="${TMP_DIR}/bundle.zip"
cleanup() {
  rm -rf "${TMP_DIR}"
}
trap cleanup EXIT

git archive --format=zip --output="${TMP_ZIP}" HEAD
printf '%s\n' "${FULL_SHA}" > "${TMP_DIR}/BUNDLE_COMMIT.txt"
(cd "${TMP_DIR}" && zip -q "${TMP_ZIP}" BUNDLE_COMMIT.txt)

if [[ -e "${ZIP_PATH}" ]]; then
  echo "ERROR: Bundle already exists: ${ZIP_PATH}" >&2
  exit 1
fi

mv "${TMP_ZIP}" "${ZIP_PATH}"

if command -v sha256sum >/dev/null 2>&1; then
  ZIP_SHA="$(sha256sum "${ZIP_PATH}" | awk '{print $1}')"
elif command -v shasum >/dev/null 2>&1; then
  ZIP_SHA="$(shasum -a 256 "${ZIP_PATH}" | awk '{print $1}')"
else
  ZIP_SHA="$(python3 -c 'import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "${ZIP_PATH}")"
fi

echo "Bundle path: ${ZIP_PATH}"
echo "Bundle SHA-256: ${ZIP_SHA}"
echo "Bundle commit: ${FULL_SHA}"
