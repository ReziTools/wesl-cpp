// Parity harness: compare the wesl-cpp CLI against the wesl-rs CLI on a
// corpus of .wesl/.wgsl files.
//
// Usage:
//   wesl-parity <wesl-cpp-binary> <wesl-rs-binary> <corpus-dir...> [extra wesl
//   args...]
//
// For every .wesl/.wgsl file found recursively under each corpus dir, both
// binaries are run as `compile <file> <extra args>` (plus one extra run with
// `-D <FEATURE>=enable` for each feature mentioned in an `@if(...)` when the
// file uses conditional compilation). `--no-naga` is always passed to the
// wesl-rs binary (it bundles naga validation) and stripped from the args
// given to the wesl-cpp binary (which has no such flag).
//
// Each run captures stdout, stderr and the exit code via std::system with
// output redirected to temp files. Stdout and the exit code are compared
// byte-for-byte; stderr is only used to detect that a side reported an
// error (both CLIs exit 0 even on compile errors and print `error:` lines
// to stderr, so "errored" == nonzero exit OR stderr mentioning "error").
//
// Per-file classification:
//   IDENTICAL        every run matched on both sides
//   DIFF             at least one run differed while both sides succeeded
//   ERROR-BOTH       no successful run on either side (both errored)
//   ERROR-ONE-SIDE   exactly one side errored on at least one run
//   KNOWN-GAP        an ERROR-ONE-SIDE case accepted by the conservative
//                    out-of-scope classifier (see is_known_gap below)
//
// Summary line: "N identical, M diff, K both-error, J one-side-error of T
// total". Exit code 0 iff there are no one-side errors (after known-gap
// reclassification) and every DIFF file is listed in kKnownGapDiffs,
// otherwise 1.
#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <regex>
#include <sstream>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include <sys/wait.h>
#include <unistd.h>

namespace fs = std::filesystem;

namespace {

// ---------------------------------------------------------------------------
// Documented known-gap list for DIFFs. A file may only be listed here after
// manual inspection shows the divergence is an accepted, understood gap
// between wesl-cpp and wesl-rs. Matched against the file name. Currently
// empty: no accepted DIFF gaps.
// ---------------------------------------------------------------------------
std::vector<std::string> const kKnownGapDiffs = {
    // "example.wgsl",
};

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

std::string shell_quote(std::string const &s) {
	std::string out = "'";
	for (char c : s) {
		if (c == '\'') {
			out += "'\\''";
		} else {
			out += c;
		}
	}
	out += "'";
	return out;
}

std::string join_args(std::vector<std::string> const &args) {
	std::string s;
	for (auto const &a : args) {
		s += " " + shell_quote(a);
	}
	return s;
}

std::string read_file(fs::path const &p) {
	std::ifstream in(p, std::ios::binary);
	std::ostringstream ss;
	ss << in.rdbuf();
	return ss.str();
}

bool contains_word(std::string const &haystack, std::string const &needle) {
	std::size_t pos = 0;
	while ((pos = haystack.find(needle, pos)) != std::string::npos) {
		auto const alnum = [](char c) {
			return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '_';
		};
		bool const left_ok = pos == 0 || !alnum(haystack[pos - 1]);
		std::size_t const end = pos + needle.size();
		bool const right_ok = end >= haystack.size() || !alnum(haystack[end]);
		if (left_ok && right_ok) {
			return true;
		}
		pos = end;
	}
	return false;
}

// ---------------------------------------------------------------------------
// Conservative known-gap classifier. Returns true only when the wesl-cpp
// stderr shows an error mentioning one of the constructs this project does not
// support but wesl-rs accepts: i64/u64/f64 suffix literals (li/lu/lf),
// barycentric/multiview builtins, binding_array and ray query types.
// ---------------------------------------------------------------------------
bool is_known_gap(std::string const &cpp_stderr) {
	if (cpp_stderr.find("error") == std::string::npos) {
		return false;
	}
	// Suffix literals are matched in their backtick-quoted token form
	// (e.g. "unexpected token `li`") to avoid false positives on words
	// that merely contain "li".
	for (char const *tok : {"`li`", "`lu`", "`lf`"}) {
		if (cpp_stderr.find(tok) != std::string::npos) {
			return true;
		}
	}
	for (char const *word :
	     {"binding_array", "ray_query", "acceleration_structure", "RayDesc",
	      "ray_payload", "barycentric", "multiview", "view_index", "i64", "u64",
	      "f64"}) {
		if (contains_word(cpp_stderr, word)) {
			return true;
		}
	}
	return false;
}

// ---------------------------------------------------------------------------
// Run capture
// ---------------------------------------------------------------------------

struct RunResult {
	int exit_code = 0;
	std::string out;
	std::string err;
	[[nodiscard]] bool errored() const {
		return exit_code != 0 || err.find("error") != std::string::npos;
	}
};

struct TempFiles {
	fs::path out;
	fs::path err;
	static TempFiles make(std::size_t id) {
		fs::path const dir = fs::temp_directory_path();
		std::string const base = "wesl-parity-" +
		                         std::to_string(static_cast<long>(::getpid())) +
		                         "-" + std::to_string(id);
		return TempFiles{dir / (base + ".out"), dir / (base + ".err")};
	}
	void cleanup() const {
		std::error_code ec;
		fs::remove(out, ec);
		fs::remove(err, ec);
	}
};

RunResult run_command(std::string const &cmd, TempFiles const &tf) {
	std::string const full = cmd + " > " + shell_quote(tf.out.string()) + " 2> " +
	                         shell_quote(tf.err.string());
	int const status = std::system(full.c_str());
	RunResult r;
	if (status == -1 || !WIFEXITED(status)) {
		r.exit_code = (status == -1) ? 127 : 128;
	} else {
		r.exit_code = WEXITSTATUS(status);
	}
	r.out = read_file(tf.out);
	r.err = read_file(tf.err);
	return r;
}

// ---------------------------------------------------------------------------
// Corpus discovery and feature extraction
// ---------------------------------------------------------------------------

std::vector<fs::path> collect_files(std::vector<fs::path> const &dirs) {
	std::vector<fs::path> files;
	std::unordered_set<std::string> seen;
	for (auto const &dir : dirs) {
		if (!fs::is_directory(dir)) {
			std::cerr << "warning: not a directory, skipped: " << dir << '\n';
			continue;
		}
		std::error_code ec;
		for (auto const &entry : fs::recursive_directory_iterator(
		         dir, fs::directory_options::skip_permission_denied, ec)) {
			if (!entry.is_regular_file()) {
				continue;
			}
			std::string const ext = entry.path().extension().string();
			if (ext != ".wesl" && ext != ".wgsl") {
				continue;
			}
			if (seen.insert(fs::absolute(entry.path()).string()).second) {
				files.push_back(entry.path());
			}
		}
	}
	std::sort(files.begin(), files.end());
	return files;
}

// Extract the feature names mentioned in `@if(...)` attributes, both bare
// identifiers (`@if(DEBUG)`) and quoted names (`@if(feature = "desktop")`).
std::vector<std::string> extract_features(std::string const &content) {
	std::vector<std::string> features;
	std::unordered_set<std::string> seen;
	std::regex const attr_re(R"(@if\s*\(([^)]*)\))");
	std::regex const quoted_re(R"re("([^"]+)")re");
	std::regex const bare_re(R"(\b([A-Za-z_][A-Za-z0-9_]*)\b)");
	for (std::sregex_iterator it(content.begin(), content.end(), attr_re), end;
	     it != end; ++it) {
		std::string const body = (*it)[1].str();
		for (std::sregex_iterator q(body.begin(), body.end(), quoted_re), qend;
		     q != qend; ++q) {
			if (seen.insert((*q)[1].str()).second) {
				features.push_back((*q)[1].str());
			}
		}
		for (std::sregex_iterator b(body.begin(), body.end(), bare_re), bend;
		     b != bend; ++b) {
			std::string const word = (*b)[1].str();
			// Skip the syntactic keywords of the attribute itself.
			if (word == "feature" || word == "platform" || word == "target" ||
			    word == "not" || word == "and" || word == "or") {
				continue;
			}
			if (seen.insert(word).second) {
				features.push_back(word);
			}
		}
	}
	// Cap the number of feature flags to keep the command line sane.
	if (features.size() > 8) {
		features.resize(8);
	}
	return features;
}

// ---------------------------------------------------------------------------
// Per-file comparison
// ---------------------------------------------------------------------------

enum class Class { Identical, Diff, ErrorBoth, ErrorOneSide, KnownGap };

char const *class_name(Class c) {
	switch (c) {
		case Class::Identical:
			return "IDENTICAL";
		case Class::Diff:
			return "DIFF";
		case Class::ErrorBoth:
			return "ERROR-BOTH";
		case Class::ErrorOneSide:
			return "ERROR-ONE-SIDE";
		case Class::KnownGap:
			return "KNOWN-GAP";
	}
	return "?";
}

struct Invocation {
	std::string cpp_args;  // appended after the binary path
	std::string rs_args;
	std::string label;
};

std::vector<Invocation> build_invocations(
    fs::path const &file,
    std::vector<std::string> const &extra_cpp,
    std::vector<std::string> const &extra_rs,
    std::string const &content) {
	std::vector<Invocation> out;
	{
		Invocation inv;
		inv.label = "default";
		inv.cpp_args = join_args({"compile", file.string()}) + join_args(extra_cpp);
		// extra_rs is guaranteed to already contain --no-naga (see main).
		inv.rs_args = join_args({"compile", file.string()}) + join_args(extra_rs);
		out.push_back(std::move(inv));
	}
	if (content.find("@if") != std::string::npos) {
		std::vector<std::string> feat_args;
		for (auto const &f : extract_features(content)) {
			feat_args.push_back("-D");
			feat_args.push_back(f + "=enable");
		}
		if (!feat_args.empty()) {
			Invocation inv;
			inv.label = "features";
			inv.cpp_args = join_args({"compile", file.string()}) +
			               join_args(extra_cpp) + join_args(feat_args);
			inv.rs_args = join_args({"compile", file.string()}) +
			              join_args(extra_rs) + join_args(feat_args);
			out.push_back(std::move(inv));
		}
	}
	return out;
}

}  // namespace

int main(int argc, char **argv) {
	if (argc < 4) {
		std::cerr << "usage: " << argv[0]
		          << " <wesl-cpp-binary> <wesl-rs-binary> <corpus-dir...> [extra "
		             "wesl args...]\n";
		return 2;
	}
	std::string const cpp_bin = argv[1];
	std::string const rs_bin = argv[2];
	std::vector<fs::path> corpus_dirs;
	std::vector<std::string> extra;  // passed to both binaries
	for (int i = 3; i < argc; ++i) {
		std::string const arg = argv[i];
		// Corpus dirs come first; everything starting with '-' after at
		// least one corpus dir is an extra wesl argument.
		if (!arg.empty() && arg[0] == '-') {
			if (corpus_dirs.empty()) {
				std::cerr << "error: corpus dirs must come before extra args\n";
				return 2;
			}
			extra.push_back(arg);
		} else {
			corpus_dirs.push_back(arg);
		}
	}
	if (corpus_dirs.empty()) {
		std::cerr << "error: at least one corpus dir is required\n";
		return 2;
	}

	// The wesl-cpp CLI has no --no-naga flag: strip it from the args given to
	// the C++ binary; the Rust binary always gets it.
	std::vector<std::string> extra_cpp;
	for (auto const &a : extra) {
		if (a != "--no-naga") {
			extra_cpp.push_back(a);
		}
	}
	std::vector<std::string> extra_rs = extra;
	if (std::find(extra_rs.begin(), extra_rs.end(), "--no-naga") ==
	    extra_rs.end()) {
		extra_rs.push_back("--no-naga");
	}

	auto const files = collect_files(corpus_dirs);
	std::size_t n_identical = 0, n_diff = 0, n_both = 0, n_one_side = 0,
	            n_gap = 0;
	std::vector<std::string> diff_not_known;
	std::size_t temp_id = 0;

	for (auto const &file : files) {
		std::string const content = read_file(file);
		auto const invocations =
		    build_invocations(file, extra_cpp, extra_rs, content);
		bool all_identical = true;
		bool any_one_side = false;
		bool any_diff = false;
		bool known_gap = false;
		for (auto const &inv : invocations) {
			TempFiles const tf = TempFiles::make(temp_id++);
			RunResult const cpp =
			    run_command(shell_quote(cpp_bin) + " " + inv.cpp_args, tf);
			RunResult const rs =
			    run_command(shell_quote(rs_bin) + " " + inv.rs_args, tf);
			tf.cleanup();
			bool const cpp_err = cpp.errored();
			bool const rs_err = rs.errored();
			if (cpp_err && rs_err) {
				// Both sides errored; stderr formats differ by design, so
				// this run cannot be IDENTICAL.
				all_identical = false;
				continue;
			}
			if (cpp_err != rs_err) {
				all_identical = false;
				any_one_side = true;
				if (cpp_err && is_known_gap(cpp.err)) {
					known_gap = true;
				}
				continue;
			}
			bool const same = cpp.exit_code == rs.exit_code && cpp.out == rs.out;
			if (!same) {
				all_identical = false;
				any_diff = true;
			}
		}
		Class cls;
		if (all_identical) {
			cls = Class::Identical;
		} else if (any_one_side) {
			cls = known_gap ? Class::KnownGap : Class::ErrorOneSide;
		} else if (any_diff) {
			cls = Class::Diff;
		} else {
			cls = Class::ErrorBoth;
		}
		switch (cls) {
			case Class::Identical:
				++n_identical;
				break;
			case Class::Diff:
				++n_diff;
				break;
			case Class::ErrorBoth:
				++n_both;
				break;
			case Class::ErrorOneSide:
				++n_one_side;
				break;
			case Class::KnownGap:
				++n_gap;
				break;
		}
		std::cout << class_name(cls) << "  " << file.string() << '\n';
		if (cls == Class::Diff) {
			std::string const name = file.filename().string();
			bool const known = std::find(kKnownGapDiffs.begin(), kKnownGapDiffs.end(),
			                             name) != kKnownGapDiffs.end();
			if (!known) {
				diff_not_known.push_back(file.string());
			}
		}
	}

	std::size_t const total = files.size();
	std::cout << n_identical << " identical, " << n_diff << " diff, " << n_both
	          << " both-error, " << n_one_side << " one-side-error of " << total
	          << " total\n";
	if (n_gap > 0) {
		std::cout << n_gap
		          << " known-gap (extensions this project does not "
		             "support)\n";
	}
	bool const ok = n_one_side == 0 && diff_not_known.empty();
	if (!ok) {
		std::cout << "parity check FAILED\n";
		for (auto const &f : diff_not_known) {
			std::cout << "  unexplained diff: " << f << '\n';
		}
		return 1;
	}
	std::cout << "parity check OK\n";
	return 0;
}
