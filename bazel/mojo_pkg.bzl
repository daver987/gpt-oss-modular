"""Rules for packaging Mojo sources via `mojo package`."""


def _mojo_package_impl(ctx):
    if not ctx.files.srcs:
        fail("mojo_package requires srcs")

    package_dir = ctx.attr.package_dir
    if not package_dir:
        package_dir = ctx.label.package
    if not package_dir:
        fail("package_dir could not be inferred; set the attribute explicitly")

    out_name = ctx.attr.out or ctx.label.name + ".mojopkg"
    output = ctx.actions.declare_file(out_name)

    command = """
set -euo pipefail
PIXICMD="${{PIXICMD:-}}"
if [ -z "$PIXICMD" ] && command -v pixi >/dev/null 2>&1; then
  # Use pixi to ensure MAX/Mojo env vars (MODULAR_HOME, MOJO_PACKAGE_LIBRARY_PATH) are populated.
  PIXICMD="pixi run --"
fi
if [ -n "$PIXICMD" ]; then
  CMD="$PIXICMD mojo package '{src_dir}' -o '{out}'"
else
  MOJO_BIN="${{MOJO_BIN:-mojo}}"
  if ! command -v "$MOJO_BIN" >/dev/null 2>&1; then
    echo >&2 "mojo binary '$MOJO_BIN' not found. Set MOJO_BIN=/path/to/mojo or PIXICMD='pixi run --'."
    exit 1
  fi
  if [ -z "${{MOJO_PACKAGE_LIBRARY_PATH:-}}" ]; then
    CANDIDATE="$(cd \"$(dirname \"$MOJO_BIN\")/../lib/mojo\" 2>/dev/null && pwd || true)"
    if [ -d "$CANDIDATE" ]; then
      export MOJO_PACKAGE_LIBRARY_PATH="$CANDIDATE"
    fi
  fi
  CMD="$MOJO_BIN package '{src_dir}' -o '{out}'"
fi
mkdir -p "$(dirname '{out}')"
eval "$CMD"
""".format(out = output.path, src_dir = package_dir)

    ctx.actions.run_shell(
        inputs = ctx.files.srcs,
        outputs = [output],
        command = command,
        progress_message = "Packaging Mojo sources in {}".format(package_dir),
        use_default_shell_env = True,
        env = {"MODULAR_HOME": ctx.bin_dir.path},
        execution_requirements = {"no-sandbox": "1"},
    )

    return DefaultInfo(files = depset([output]))


mojo_package = rule(
    implementation = _mojo_package_impl,
    attrs = {
        "srcs": attr.label_list(allow_files = [".mojo"], mandatory = True),
        "package_dir": attr.string(default = ""),
        "out": attr.string(default = ""),
    },
)
