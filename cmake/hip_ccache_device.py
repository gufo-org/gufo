"""Run a Linux HIP compile through ccache with the device pass in its key.

One HIP compile preprocesses the source once for the host and once for each
GPU target. ccache sees only the host pass: its preprocessor run and the
depfile list the host's headers. A header that only the device pass includes
(__HIP_DEVICE_COMPILE__) could change and ccache would return the old object.
ccache 4.13.6 recorded no headers at all for a HIP compile.

This launcher preprocesses the host pass and the device pass of every
--offload-arch itself and gives ccache the results as extra files to hash
(CCACHE_EXTRAFILES), so any change to what a compiler pass reads changes the
key, whatever ccache records. If a pass cannot be preprocessed, the object
compiles without ccache.

ccache refuses any compile that mixes -Xarch_host and -Xarch_device ("too
hard") and drops -Xarch_<target> options it has no -arch for. ccache gets
each -Xarch_<name> <value> pair as two options of its own, which it hashes
and passes on untouched; CCC_OVERRIDE_OPTIONS has the clang driver turn them
back into the original pair in place, so clang runs the same command.

Usage: python hip_ccache_device.py <ccache> <clang++> <args>
with the object given as -o <path>.
"""
import os
import subprocess
import sys

ARCH = "--offload-arch="
# Options of the real compile that a preprocessing run must not repeat; the
# value says whether the option's argument is a separate word.
DROPPED = {"-c": False, "-MD": False, "-MMD": False, "-MP": False,
           "-o": True, "-MF": True, "-MT": True, "-MQ": True}


# The clang driver edits its own command line by these regular expressions
# ("#": silently): "--gufo-xarch=<name>" becomes "-Xarch_<name>" and
# "--gufo-xarch-value=<value>" becomes "<value>".
XARCH = "-Xarch_"
XARCH_NAME = "--gufo-xarch="
XARCH_VALUE = "--gufo-xarch-value="
XARCH_RESTORE = f"# s/^{XARCH_NAME}/{XARCH}/ s/^{XARCH_VALUE}//"


def hide_xarch(args):
    """`args` with every -Xarch_<name> <value> pair in the form ccache
    accepts, or None when there is none to hide."""
    hidden = []
    changed = False
    i = 0
    while i < len(args):
        arg = args[i]
        if arg.startswith(XARCH) and len(arg) > len(XARCH) and i + 1 < len(args):
            hidden += [XARCH_NAME + arg[len(XARCH):], XARCH_VALUE + args[i + 1]]
            changed = True
            i += 2
        else:
            hidden.append(arg)
            i += 1
    return hidden if changed else None


def pass_command(compiler, args, arch, output):
    """The command that preprocesses one pass into `output`: the device pass
    of the GPU target `arch`, or the host pass when `arch` is None."""
    command = [compiler]
    skip = False
    for arg in args:
        if skip:
            skip = False
        elif arg in DROPPED:
            skip = DROPPED[arg]
        elif arch is None or not arg.startswith(ARCH):
            command.append(arg)
    if arch is None:
        return command + ["--offload-host-only", "-E", "-o", output]
    return command + [ARCH + arch, "--offload-device-only", "-E", "-o", output]


def architectures(args):
    """Every GPU target of the compile, in order, without repeats."""
    found = []
    for arg in args:
        if arg.startswith(ARCH):
            for arch in arg[len(ARCH):].split(","):
                if arch and arch not in found:
                    found.append(arch)
    return found


def main(argv):
    if len(argv) < 4:
        sys.exit(__doc__)
    ccache, compiler, args = argv[1], argv[2], argv[3:]
    try:
        obj = args[args.index("-o") + 1]
    except (ValueError, IndexError):
        sys.exit("hip_ccache_device.py: the compile has no -o <object>")
    archs = architectures(args)
    # Beside the object: unique per compile, and the same path on every build.
    passes = [f"{obj}.host.i"] + [f"{obj}.{arch}.device.i" for arch in archs]
    try:
        cacheable = bool(archs)
        for arch, output in zip([None] + archs, passes):
            if not cacheable:
                break
            if subprocess.run(pass_command(compiler, args, arch, output),
                              stderr=subprocess.DEVNULL).returncode != 0:
                cacheable = False
                break
        if not cacheable:
            # The real compile reports whatever the preprocessor rejected.
            return subprocess.run([compiler] + args).returncode
        env = dict(os.environ)
        extra = [env["CCACHE_EXTRAFILES"]] if env.get("CCACHE_EXTRAFILES") else []
        env["CCACHE_EXTRAFILES"] = os.pathsep.join(extra + passes)
        # An edit list of the caller's own is left alone, with the options.
        hidden = None if "CCC_OVERRIDE_OPTIONS" in env else hide_xarch(args)
        if hidden is not None:
            env["CCC_OVERRIDE_OPTIONS"] = XARCH_RESTORE
            args = hidden
        # An empty base_dir keeps the compile's paths as given, so the object
        # is the one a build without ccache produces: device code embeds
        # __FILE__, and a rewritten path changes the code object.
        return subprocess.run([ccache, "base_dir=", compiler] + args, env=env).returncode
    finally:
        for output in passes:
            try:
                os.remove(output)
            except OSError:
                pass


if __name__ == "__main__":
    sys.exit(main(sys.argv))
