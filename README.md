# wesl-cpp

A C++23 implementation of the [WESL](https://wesl-lang.dev) toolchain (WGSL
Enhanced Shading Language): parser, transpiler passes, CLI and test harness.
Ported from [`wesl-rs`](../wesl-rs) with no Rust code.

WESL extends WGSL with imports across modules, `@if` conditional translation,
visibility (`public`/`private`), pipeline-overridable constants and (experimental)
generics. `wesl-cpp` compiles a WESL module graph down to a single WGSL
translation unit and aims to produce output byte-identical to `wesl-cli`.

## Layout

- `include/wesl/` — header-only core library (default consumption mode)
  - `lexer.hpp`, `parser.hpp`, `syntax.hpp` — WGSL/WESL front end
  - `pass_condcomp.hpp`, `pass_usage.hpp`, `pass_link.hpp` — transpiler passes
  - `frontend.hpp` — the compilation pipeline (`Compiler`, `CompileOptions`)
  - `resolver.hpp` — file / virtual / router module resolution
  - `display.hpp`, `mangler.hpp`, `options.hpp`, `error.hpp` — printing,
    name mangling and shared types
  - `json.hpp` — minimal JSON reader used by the test harness
  - `value.hpp`, `builtins.hpp`, `eval_context.hpp` — the value/const-eval
    layer ported from `wgsl-types` (compiled, not wired into the CLI)
- `src/wesl.cpp` — optional single-translation-unit build
  (`-DWESL_HEADER_ONLY=OFF`)
- `src/main.cpp` — `wesl-cli`, a drop-in replacement for the Rust `wesl-cli`
- `tests/` — `wesl-test`, runs the shared spec-test corpus from `wesl-rs`
- `parity/` — `wesl-parity`, diffs this CLI against the Rust CLI

## Requirements

- A C++23 compiler. Tested with Clang 23 and GCC 16 (both `-Wall -Wextra
  -Wpedantic -Wconversion -Wsign-conversion -Wshadow -Wold-style-cast ...`
  clean).
- CMake 3.30+ and Ninja (any CMake generator works).

The CLI and the parity harness use POSIX APIs (`unistd.h`, `sys/wait.h`); the
library itself and `wesl-test` are portable.

## Build

```sh
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=clang++
cmake --build build
```

Options (all default `ON` except `WESL_ENABLE_TIDY`):

| Option | Effect |
| --- | --- |
| `WESL_HEADER_ONLY` | Header-only consumption; `OFF` builds the `wesl-compiled` static library from `src/wesl.cpp` |
| `WESL_BUILD_CLI` | Build `wesl-cli` |
| `WESL_BUILD_TESTS` | Build `wesl-test` and register it with CTest |
| `WESL_BUILD_PARITY` | Build the `wesl-parity` harness |
| `WESL_ENABLE_TIDY` | Run `clang-tidy` on all targets |
| `WESL_SPEC_TESTS_DIR` | Corpus directory for `wesl-test` (defaults to the sibling `wesl-rs` checkout) |

## Using it from another project

```cmake
add_subdirectory(wesl-cpp)
target_link_libraries(my_target PRIVATE wesl::wesl)
```

```cpp
#include <wesl/frontend.hpp>

auto result = wesl::compile_file("shader.wesl");
if (!result) {
    std::cerr << result.error().render();
    return 1;
}
std::cout << wesl::to_string(result->syntax);
```

## Tests

The spec-test corpus lives in the `wesl-rs` checkout and is not vendored:

```sh
ctest --test-dir build --output-on-failure   # runs wesl-test on the corpus
./build/wesl-test [corpus-dir]               # same thing, explicit directory
```

Current result: 76 passed, 0 failed, 31 skipped (the skipped cases need the
const-expression evaluator, which this project does not provide).

Parity against the Rust CLI, given a `wesl` binary built from `wesl-rs`:

```sh
./build/wesl-parity ./build/wesl-cli ../wesl-rs/target/release/wesl \
    ../wesl-rs/crates ../wesl-rs/samples ../wesl-rs/examples
```

Current result over the 330 corpus files: 224 identical, 0 with divergent
output, 79 rejected by both, and 27 that use extensions this project does not
support.

## Scope

Implemented: lexer, recursive-descent parser, `@if` conditional translation,
usage analysis, import retargeting, name mangling (escape/hash/unicode/none),
module linking with dead-code stripping, WESL/WGSL validation, and the `check`
and `compile` CLI subcommands.

Out of scope: extensions beyond core WGSL, and the tooling `wesl-rs` provides
for its Rust consumers (the const-expression interpreter behind `eval`/`exec`,
`package` code generation, source maps, and the `imports` / `generics`
toggles). Input that depends on them is rejected with a diagnostic rather than
miscompiled.

15 builtins in `builtins.hpp` are still `error_todo` stubs (`determinant`,
`fma`, `smoothstep`, `quantizeToF16`, bit-manipulation helpers, ...).

## Known limitations

These are inherited from `wesl-rs` unless noted, and are documented rather than
fixed so that output keeps matching the reference implementation:

- **Deeply nested input is rejected at ~500 levels.** The parser is recursive
  descent; `wesl-cpp` fails with `expression nesting too deep` instead of
  overflowing the stack. `wesl-rs` uses an LALR parser and accepts much deeper
  input, so a shader nested beyond that limit would differ.
- **Nested template lists are re-parsed per level.** `a<b<c<...>>>` costs
  roughly 2^depth in the template-list trial parse (56 bytes of input takes
  ~3 s at depth 18), rather than using the linear discovery algorithm from
  the WGSL spec.
- **Cyclic imports hang.** A self- or mutually-recursive import/re-export chain
  makes the usage-analysis fixpoint spin; `wesl-rs` behaves the same way.
- **Validation is quadratic-to-cubic in declaration count.** `validate_wesl`
  re-walks all declarations per item; 1600 chained aliases take ~6.5 s (also
  true of `wesl-rs`).
- **Numeric literal parsing uses `strtod`**, so it is locale-dependent, and
  `i`/`u` literals out of range are narrowed instead of rejected. Both are
  latent bugs relative to `wgsl-rs`; neither is reachable from the corpus.

## Intentional differences from `wesl-rs`

- `a && b` folds as a conjunction; `wgsl-types` implements `op_and` by calling
  `op_or`, so the reference evaluates `a && b` as `a || b`.
- `var<function>` inside a function body is accepted (the reference accepts it
  too; an earlier port revision did not).
- The `0x.8p0` hex-float form parses, matching `wesl-rs`.
- Float literals are re-emitted with their exponent (`1e10f`, not `1f`).

## License

Dual-licensed under either of

- Apache License, Version 2.0 ([`LICENSE-APACHE`](LICENSE-APACHE))
- MIT license ([`LICENSE-MIT`](LICENSE-MIT))

at your option. This matches the license of `wesl-rs`, from which this project
is derived: `Copyright (c) 2026 ReziTools`, with portions derived from
`wesl-rs`, `Copyright (c) The webgpu-tools Contributors`.

Unless you explicitly state otherwise, any contribution intentionally submitted
for inclusion in this project by you, as defined in the Apache-2.0 license,
shall be dual-licensed as above, without any additional terms or conditions.
