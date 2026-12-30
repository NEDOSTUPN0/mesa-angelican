# Mesa for the PowerVR GE8320 (Xiaomi Redmi 9C NFC, `angelican`)

A Mesa 27.0.0-devel tree that drives the PowerVR Rogue GE8320 (BVNC 22.87.104.18, MediaTek
Helio G35) on Linux: Vulkan 1.3 through Mesa's `imagination` driver, and OpenGL ES 3.1 through
Zink on top of it.

> [!WARNING]
> **This project is heavily vibe-coded.** The changes for this phone are mostly written by an AI
> (Claude) and tested on exactly one device. The driver is not conformant. No warranty.
>
> Do not send anything from here to Mesa. Upstream does not accept AI written changes to
> `src/imagination`; this is a separate fork and stays one. Please do not report its bugs there either.

## Related repositories

| Repository | What it is |
|---|---|
| [angelican-mainline](https://github.com/NEDOSTUPN0/angelican-mainline) | **start here**: status of the port, boot image tooling, installation |
| [linux-mt6765-angelican](https://github.com/NEDOSTUPN0/linux-mt6765-angelican) | mainline based kernel for the phone |
| mesa-angelican | this repository |

## Kernel drivers

One build contains both back ends and picks the one that fits the kernel:

- **`drm/imagination`**, the open driver, as used by linux-mt6765-angelican. Needs the public firmware
  `rogue_22.87.104.18_v1.fw`, see angelican-mainline.
- **`pvrsrvkm`**, the vendor driver with the DDK 1.13 interface (1.13@5776728), as found in the phone's
  4.19 kernels.

## What works

Hyprland, Quickshell, GTK 4 and Firefox run accelerated. glmark2 in Wayland fullscreen (720x1600) scores 167 on the
open kernel driver at 680 MHz. Slow: `terrain` and `refract` (10 to 14 fps). Not done: geometry shaders
and tessellation.

## Building

The driver's built-in shaders need helper tools from the same tree, so there are two stages. Stage 1 runs
on the build machine and needs LLVM with clang, libclc and the SPIR-V LLVM translator (23 used here):

```sh
meson setup build-host -Dbuildtype=release -Dplatforms= -Dgallium-drivers= \
    -Dvulkan-drivers=imagination -Dimagination-srv=true -Dglx=disabled -Degl=disabled \
    -Dgbm=disabled -Dopengl=false -Dgles1=disabled -Dgles2=disabled -Dllvm=enabled \
    -Dmesa-clc=enabled -Dprecomp-compiler=enabled -Dinstall-mesa-clc=true \
    -Dinstall-precomp-compiler=true -Dvulkan-layers= -Dtools=
ninja -C build-host
```

Stage 2 is for the phone. `cross-aarch64.ini` is your own Meson cross file (here: clang for
`aarch64-alpine-linux-musl` with a postmarketOS sysroot):

```sh
H=$PWD/build-host/src
export PATH=$H/compiler/clc:$H/compiler/spirv:$H/imagination/pco/uscgen:$H/imagination/pdsc:$PATH
meson setup build-arm64 --cross-file cross-aarch64.ini -Dprefix=/usr -Dlibdir=lib \
    -Dbuildtype=debugoptimized -Db_ndebug=true -Dplatforms=x11,wayland \
    -Dgallium-drivers=zink,softpipe -Dvulkan-drivers=imagination -Dimagination-srv=true \
    -Dmesa-clc=system -Dprecomp-compiler=system -Dllvm=disabled -Dglx=dri -Degl=enabled \
    -Dgbm=enabled -Dopengl=true -Dgles1=disabled -Dgles2=enabled -Dglvnd=disabled -Dzstd=enabled
ninja -C build-arm64
```

If the first `ninja` run fails on a missing generated header, run it again. The driver only starts with
`PVR_I_WANT_A_BROKEN_VULKAN_DRIVER=1` in the environment.

## Where the code comes from

1. [Mesa](https://gitlab.freedesktop.org/mesa/mesa) at `26385aaa`, imported as one commit (tag
   `upstream-26385aaa`); history and authorship are there
2. [JimVulkan/img-pvr](https://github.com/JimVulkan/img-pvr): GE8320 support for the DDK 1.11 kernel
   interface on Android. Its README is kept as [README.img-pvr.md](README.img-pvr.md), and `build.sh`
   and `android/` belong to it
3. the port to the DDK 1.13 interface and to Linux, plus compiler, Zink and Wayland EGL work for this phone

## License

MIT for the changes (`LICENSE`). Files from Mesa keep the license in their headers, see
`THIRD_PARTY_NOTICES.md` and `LICENSES/`. Not affiliated with or endorsed by Imagination Technologies,
MediaTek, Xiaomi or the Mesa project. PowerVR is a trademark of Imagination Technologies Limited.
