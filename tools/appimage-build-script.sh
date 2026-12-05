#!/usr/bin/env bash

# This script builds darktable and then packages it as an AppImage.
# You are expected to call it from the darktable sources root folder.

# This script contains the launch of linuxdeply, which itself is an AppImage.
# By default, FUSE, which is required for the standard technology of
# launching programs in AppImage format, does not work in Docker containers.
# So if this script is running in a Docker container, the environment
# variable APPIMAGE_EXTRACT_AND_RUN=1 must be set before calling it.

# desktop-file-validate is an optional dependency for darktable build,
# but is required by linuxdeploy.
if ! [ -x "$(command -v desktop-file-validate)" ]; then
  echo 'Error: desktop-file-validate is not installed.' >&2
  exit 1
fi

# Ensure clean builds
rm -rf {build,AppDir}
mkdir {build,AppDir}

# For AppImage we have to install app in /usr subfolder of the AppDir
export DESTDIR=../AppDir

# The CLI parameters of this script will be passed verbatim to build.sh.
# This allows you to conveniently manage the enabling/disabling of various
# features. For example, you can easily build darktable with support for
# ImageMagick instead of GraphicsMagick by running this script with the
# parameters `--disable-graphicsmagick --enable-imagemagick`
./build.sh --enable-ai --build-dir ./build/ --prefix /usr --build-type Release $@ --install -- "-DBINARY_PACKAGE_BUILD=1 -DBUILD_CURVE_TOOLS=ON -DBUILD_NOISE_TOOLS=ON -DDONT_USE_INTERNAL_LUA=Off -DCMAKE_VERBOSE_MAKEFILE:BOOL=ON"

# Sanitize path to executable in the .desktop (it will be handled by AppImage).
# In reality, most .desktop files do not include the full path to the program
# in the Exec field (relying on the OS's path lookup functionality).
# When we'll do the same, this hack can be removed.
cd build
sed -i 's/\/usr\/bin\///' ../AppDir/usr/share/applications/org.libredtlab.libredtlab.desktop

# The caller of the script should run `sudo lensfun-update-data` before making
# AppImage, for the nightly builds we did this in the GitHub Action.
# Ideally, we should include the latest lens data at the time of the build.
# So we assume that before calling this script, there was a call to
# lensfun-update-data, which downloaded the updates to /var/lib/lensfun-updates.
# It might be worth adding more complex logic here to find where the latest
# data is located on the build host, but for now we'll rely on the user of this
# script to read this comment and act accordingly.
mkdir -p ../AppDir/usr/share/lensfun
cp -a /var/lib/lensfun-updates/* ../AppDir/usr/share/lensfun 2>/dev/null || true

# Include gphoto2 driver libraries. We also have to set the CAMLIBS
# environment variable in AppRun.wrapped accordingly when starting
# AppImage so that libgphoto2 can find these drivers.
mkdir -p ../AppDir/usr/lib/libgphoto2
ARCH=$(uname -m)
cp -a /usr/lib/$ARCH-linux-gnu/libgphoto2/* ../AppDir/usr/lib/libgphoto2

# Include gphoto2 port libraries. We also have to set the IOLIBS
# environment variable in AppRun.wrapped accordingly when starting
# AppImage so that libgphoto2 can find these drivers.
mkdir -p ../AppDir/usr/lib/libgphoto2_port
cp -a /usr/lib/$ARCH-linux-gnu/libgphoto2_port/* ../AppDir/usr/lib/libgphoto2_port

# Include networking related GIO modules. We also have to set the GIO_EXTRA_MODULES
# environment variable in AppRun.wrapped accordingly when starting AppImage
# for the GLib's GIO subsystem to use these modules from our bundle.
# Although these modules should also be on the host system, it seems that there
# may be incompatibility issues with different versions of glib in the bundle and
# on the host system, see https://github.com/darktable-org/darktable/issues/19266
mkdir -p ../AppDir/usr/lib/gio
cp -a /usr/lib/$ARCH-linux-gnu/gio/* ../AppDir/usr/lib/gio

# Include ONNX Runtime library. ORT is loaded via dlopen (ORT_LAZY_LOAD) so
# linuxdeploy can't detect it automatically. Copy from the build tree.
ORT_LIB_DIR=$(cmake -LA -N ../build 2>/dev/null | grep ONNXRuntime_LIB_DIR:PATH | cut -d= -f2)
if [ -d "$ORT_LIB_DIR" ]; then
  cp -a "$ORT_LIB_DIR"/libonnxruntime*.so* ../AppDir/usr/lib/
  echo "Bundled ONNX Runtime from $ORT_LIB_DIR"
fi

# Since linuxdeploy is itself an AppImage, we don't rely on it being installed
# on the build system. Download a pinned release and verify its checksum so a
# rebuild of the same commit uses the same tools. Bump the tag and commit
# deliberately, then update the checksums.
LINUXDEPLOY_TAG="${LINUXDEPLOY_TAG:-1-alpha-20251107-1}"
LINUXDEPLOY_GTK_COMMIT="${LINUXDEPLOY_GTK_COMMIT:-7a3fbc31a9e5075073ff8790f26effbac5f84453}"

case "$ARCH" in
  x86_64)
    LINUXDEPLOY_SHA256="c20cd71e3a4e3b80c3483cef793cda3f4e990aca14014d23c544ca3ce1270b4d"
    ;;
  aarch64)
    LINUXDEPLOY_SHA256="620095110d693282b8ebeb244a95b5e911cf8f65f76c88b4b47d16ae6346fcff"
    ;;
  *)
    echo "Error: unsupported architecture: $ARCH" >&2
    exit 1
    ;;
esac
LINUXDEPLOY_GTK_SHA256="b0f4cbc684a0103a9651f0955b635eaea0096b3a66c0f5a2c2aa337960375171"

if ! [ -x "$(command -v wget)" ]; then
  echo 'Error: wget is not installed.' >&2
  exit 1
fi

wget -c --no-verbose "https://github.com/linuxdeploy/linuxdeploy/releases/download/${LINUXDEPLOY_TAG}/linuxdeploy-${ARCH}.AppImage"
wget -c --no-verbose "https://raw.githubusercontent.com/linuxdeploy/linuxdeploy-plugin-gtk/${LINUXDEPLOY_GTK_COMMIT}/linuxdeploy-plugin-gtk.sh"

if ! echo "${LINUXDEPLOY_SHA256}  linuxdeploy-${ARCH}.AppImage" | sha256sum -c -; then
  echo "Error: linuxdeploy checksum mismatch" >&2
  exit 1
fi
if ! echo "${LINUXDEPLOY_GTK_SHA256}  linuxdeploy-plugin-gtk.sh" | sha256sum -c -; then
  echo "Error: linuxdeploy GTK plugin checksum mismatch" >&2
  exit 1
fi

chmod +x linuxdeploy-$ARCH.AppImage linuxdeploy-plugin-gtk.sh

export DEPLOY_GTK_VERSION=3
export LINUXDEPLOY_OUTPUT_VERSION=$(sh ../tools/get_git_version_string.sh)
export DISABLE_COPYRIGHT_FILES_DEPLOYMENT=1

# Instruct LDAI (LinuxDeploy AppImage plugin) to embed AppImage update information
if [ "$DARKTABLE_APPIMAGE_UPDATE" == "release" ]; then
  export LDAI_UPDATE_INFORMATION="gh-releases-zsync|Christian-Bouhon|libre-dt-lab|latest|Libre-dt-lab-*-$ARCH.AppImage.zsync"
elif [ "$DARKTABLE_APPIMAGE_UPDATE" != "no" ]; then
  export LDAI_UPDATE_INFORMATION="gh-releases-zsync|Christian-Bouhon|libre-dt-lab|nightly|Libre-dt-lab-*-$ARCH.AppImage.zsync"
fi

# Disable appstreamcli network validation to protect against a failed build
# if network or server problems prevent fetching validated resources
export AS_VALIDATE_NONET=1

# '--deploy-deps-only' are needed to tell linuxdeploy where to collect deps of
# modules that are loaded via dlopen (therefore cannot be found automatically)
./linuxdeploy-$ARCH.AppImage \
  --appdir ../AppDir \
  --plugin gtk \
  --deploy-deps-only ../AppDir/usr/lib/$ARCH-linux-gnu/libre-dt-lab/plugins \
  --deploy-deps-only ../AppDir/usr/lib/$ARCH-linux-gnu/libre-dt-lab/plugins/imageio/format \
  --deploy-deps-only ../AppDir/usr/lib/$ARCH-linux-gnu/libre-dt-lab/plugins/imageio/storage \
  --deploy-deps-only ../AppDir/usr/lib/$ARCH-linux-gnu/libre-dt-lab/plugins/lighttable \
  --deploy-deps-only ../AppDir/usr/lib/$ARCH-linux-gnu/libre-dt-lab/views \
  --custom-apprun ../packaging/AppImage/AppRun \
  --output appimage
