#!/bin/sh

# Base version of the current development line, read from the VERSION file.
# It lets a branch announce the next version before its tag exists: after the
# libre-1.1.0 release, main bumps VERSION to 1.1.1 and reports
# "1.1.1+<commits>~g<hash>" instead of "1.1.0+...". Builds made exactly on a
# libre-* tag always use the tag version, so releases stay authoritative.
DT_SRC_DIR=$(dirname "$0")
DT_SRC_DIR=$(cd "$DT_SRC_DIR/.." && pwd -P)
BASE_VERSION=""
if [ -f "$DT_SRC_DIR/VERSION" ]; then
  BASE_VERSION=$(tr -d '[:space:]' < "$DT_SRC_DIR/VERSION")
fi

VERSION="$(git describe --tags --dirty --match 'libre-*')"

if [ $? -eq 0 ] ;
then
  # "libre-1.1.0-3-gabc" means the tree is 3 commits after the tag: it is a
  # development build, so the VERSION base (if any) provides the numeric part.
  if [ -n "$BASE_VERSION" ] && echo "$VERSION" | grep -q -- '-[0-9]*-g' ;
  then
    echo "$VERSION" | sed "s,^libre-[^-]*,${BASE_VERSION},;s,-,+,;s,-,~,"
    exit 0
  fi
  echo "$VERSION" | sed 's,^libre-,,;s,-,+,;s,-,~,'
  exit 0
fi

# with shallow clones, there may be no tags, so the first ^
# try to get version string will fail

# in that case let's at least return the commit hash

VERSION="$(git describe --always --dirty)"
if [ $? -eq 0 ] ;
then
  echo "$VERSION"
  exit 0
fi

# failed for some reason, let's just propagate
echo "unknown-version"
exit 0 # to not fail the whole build.
