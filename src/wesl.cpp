// Single translation unit for the optional compiled mode
// (WESL_HEADER_ONLY=OFF). Everything in wesl is inline/header-only, so
// this file only includes the public umbrella headers to give the
// `wesl-compiled` static library a translation unit to compile and link.
#include "wesl/builtins.hpp"
#include "wesl/display.hpp"
#include "wesl/error.hpp"
#include "wesl/eval_context.hpp"
#include "wesl/frontend.hpp"
#include "wesl/json.hpp"
#include "wesl/lexer.hpp"
#include "wesl/mangler.hpp"
#include "wesl/options.hpp"
#include "wesl/parser.hpp"
#include "wesl/pass_condcomp.hpp"
#include "wesl/pass_link.hpp"
#include "wesl/pass_usage.hpp"
#include "wesl/resolver.hpp"
#include "wesl/syntax.hpp"
#include "wesl/value.hpp"
