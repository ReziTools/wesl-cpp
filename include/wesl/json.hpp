#ifndef WESL_JSON_HPP
#define WESL_JSON_HPP

// Minimal, correct JSON parser (RFC 8259) for wesl-cpp.
// Header-only, C++23, no external dependencies.

#include <cctype>
#include <cstdlib>
#include <expected>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace wesl::json {

/// A parsed JSON value: null, boolean, number (double), string, array, object.
class Value {
 public:
	using Array = std::vector<Value>;
	using Object = std::map<std::string, Value>;
	using Data =
	    std::variant<std::nullptr_t, bool, double, std::string, Array, Object>;

	Value() : data_(nullptr) { }
	Value(std::nullptr_t) : data_(nullptr) { }
	Value(bool b) : data_(b) { }
	Value(int i) : data_(static_cast<double>(i)) { }
	Value(double d) : data_(d) { }
	Value(char const *s) : data_(std::string(s)) { }
	Value(std::string s) : data_(std::move(s)) { }
	Value(Array a) : data_(std::move(a)) { }
	Value(Object o) : data_(std::move(o)) { }

	// ---- type predicates ----
	bool is_null() const { return std::holds_alternative<std::nullptr_t>(data_); }
	bool is_bool() const { return std::holds_alternative<bool>(data_); }
	bool is_number() const { return std::holds_alternative<double>(data_); }
	bool is_string() const { return std::holds_alternative<std::string>(data_); }
	bool is_array() const { return std::holds_alternative<Array>(data_); }
	bool is_object() const { return std::holds_alternative<Object>(data_); }

	// ---- accessors (throw std::bad_variant_access on type mismatch) ----
	bool as_bool() const { return std::get<bool>(data_); }
	double as_number() const { return std::get<double>(data_); }
	std::string const &as_string() const { return std::get<std::string>(data_); }
	Array const &as_array() const { return std::get<Array>(data_); }
	Object const &as_object() const { return std::get<Object>(data_); }

	/// True if this is an object containing `key`.
	bool contains(std::string_view key) const {
		return is_object() && as_object().contains(std::string(key));
	}

	/// Object element access; throws std::out_of_range if absent or not an
	/// object.
	Value const &operator[](std::string_view key) const {
		return as_object().at(std::string(key));
	}

 private:
	Data data_;
};

/// Parse error: human-readable message plus byte offset into the input.
struct Error {
	std::string message;
	std::size_t offset = 0;
};

namespace detail {

class Parser {
 public:
	explicit Parser(std::string_view text) : text_(text) { }

	std::expected<Value, Error> run() {
		skip_ws();
		auto v = parse_value();
		if (!v)
			return std::unexpected(v.error());
		skip_ws();
		if (pos_ != text_.size())
			return std::unexpected(err("trailing characters"));
		return v;
	}

 private:
	std::string_view text_;
	std::size_t pos_ = 0;

	Error err(std::string msg) const { return Error{std::move(msg), pos_}; }

	char peek() const { return pos_ < text_.size() ? text_[pos_] : '\0'; }

	static bool is_digit(char c) {
		return std::isdigit(static_cast<unsigned char>(c)) != 0;
	}

	void skip_ws() {
		while (pos_ < text_.size()) {
			char c = text_[pos_];
			if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
				++pos_;
			} else {
				break;
			}
		}
	}

	std::expected<Value, Error> parse_value() {
		skip_ws();
		if (pos_ >= text_.size())
			return std::unexpected(err("unexpected end of input"));
		switch (peek()) {
			case '{':
				return parse_object();
			case '[':
				return parse_array();
			case '"': {
				auto s = parse_string();
				if (!s)
					return std::unexpected(s.error());
				return Value{std::move(*s)};
			}
			case 't':
				return parse_literal("true", Value{true});
			case 'f':
				return parse_literal("false", Value{false});
			case 'n':
				return parse_literal("null", Value{nullptr});
			default:
				if (peek() == '-' || is_digit(peek()))
					return parse_number();
				return std::unexpected(err("unexpected character"));
		}
	}

	std::expected<Value, Error> parse_literal(std::string_view lit, Value v) {
		if (text_.substr(pos_, lit.size()) != lit)
			return std::unexpected(err("invalid literal"));
		pos_ += lit.size();
		return v;
	}

	std::expected<Value, Error> parse_number() {
		std::size_t start = pos_;
		if (peek() == '-')
			++pos_;
		if (peek() == '0') {
			++pos_;
		} else if (is_digit(peek())) {
			while (pos_ < text_.size() && is_digit(text_[pos_]))
				++pos_;
		} else {
			return std::unexpected(err("invalid number"));
		}
		if (peek() == '.') {
			++pos_;
			if (!is_digit(peek()))
				return std::unexpected(err("invalid number: digit expected after '.'"));
			while (pos_ < text_.size() && is_digit(text_[pos_]))
				++pos_;
		}
		if (peek() == 'e' || peek() == 'E') {
			++pos_;
			if (peek() == '+' || peek() == '-')
				++pos_;
			if (!is_digit(peek()))
				return std::unexpected(
				    err("invalid number: digit expected in exponent"));
			while (pos_ < text_.size() && is_digit(text_[pos_]))
				++pos_;
		}
		std::string tok(text_.substr(start, pos_ - start));
		char *end = nullptr;
		double d = std::strtod(tok.c_str(), &end);
		if (end != tok.c_str() + tok.size())
			return std::unexpected(err("invalid number"));
		return Value{d};
	}

	std::expected<char32_t, Error> parse_hex4() {
		if (pos_ + 4 > text_.size())
			return std::unexpected(err("truncated \\u escape"));
		char32_t cp = 0;
		for (int i = 0; i < 4; ++i) {
			char c = text_[pos_ + static_cast<std::size_t>(i)];
			char32_t d;
			if (c >= '0' && c <= '9') {
				d = static_cast<char32_t>(c - '0');
			} else if (c >= 'a' && c <= 'f') {
				d = static_cast<char32_t>(c - 'a' + 10);
			} else if (c >= 'A' && c <= 'F') {
				d = static_cast<char32_t>(c - 'A' + 10);
			} else {
				return std::unexpected(err("invalid hex digit in \\u escape"));
			}
			cp = cp * 16 + d;
		}
		pos_ += 4;
		return cp;
	}

	static void encode_utf8(std::string &out, char32_t cp) {
		if (cp < 0x80) {
			out += static_cast<char>(cp);
		} else if (cp < 0x800) {
			out += static_cast<char>(0xC0 | (cp >> 6));
			out += static_cast<char>(0x80 | (cp & 0x3F));
		} else if (cp < 0x10000) {
			out += static_cast<char>(0xE0 | (cp >> 12));
			out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
			out += static_cast<char>(0x80 | (cp & 0x3F));
		} else {
			out += static_cast<char>(0xF0 | (cp >> 18));
			out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
			out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
			out += static_cast<char>(0x80 | (cp & 0x3F));
		}
	}

	std::expected<std::string, Error> parse_string() {
		++pos_;  // opening quote
		std::string out;
		while (true) {
			if (pos_ >= text_.size())
				return std::unexpected(err("unterminated string"));
			char c = text_[pos_++];
			if (c == '"')
				return out;
			if (c == '\\') {
				if (pos_ >= text_.size())
					return std::unexpected(err("unterminated escape"));
				char e = text_[pos_++];
				switch (e) {
					case '"':
						out += '"';
						break;
					case '\\':
						out += '\\';
						break;
					case '/':
						out += '/';
						break;
					case 'b':
						out += '\b';
						break;
					case 'f':
						out += '\f';
						break;
					case 'n':
						out += '\n';
						break;
					case 'r':
						out += '\r';
						break;
					case 't':
						out += '\t';
						break;
					case 'u': {
						auto hi = parse_hex4();
						if (!hi)
							return std::unexpected(hi.error());
						char32_t cp = *hi;
						if (cp >= 0xD800 && cp <= 0xDBFF) {
							// high surrogate: a low surrogate must follow
							if (pos_ + 1 < text_.size() && text_[pos_] == '\\' &&
							    text_[pos_ + 1] == 'u') {
								pos_ += 2;
								auto lo = parse_hex4();
								if (!lo)
									return std::unexpected(lo.error());
								if (*lo < 0xDC00 || *lo > 0xDFFF)
									return std::unexpected(err("invalid low surrogate"));
								cp = 0x10000 + ((cp - 0xD800) << 10) + (*lo - 0xDC00);
							} else {
								return std::unexpected(err("unpaired high surrogate"));
							}
						} else if (cp >= 0xDC00 && cp <= 0xDFFF) {
							return std::unexpected(err("unpaired low surrogate"));
						}
						encode_utf8(out, cp);
						break;
					}
					default:
						return std::unexpected(err("invalid escape sequence"));
				}
			} else {
				if (static_cast<unsigned char>(c) < 0x20)
					return std::unexpected(err("unescaped control character in string"));
				out += c;
			}
		}
	}

	std::expected<Value, Error> parse_array() {
		++pos_;  // '['
		Value::Array arr;
		skip_ws();
		if (peek() == ']') {
			++pos_;
			return Value{std::move(arr)};
		}
		while (true) {
			auto v = parse_value();
			if (!v)
				return std::unexpected(v.error());
			arr.push_back(std::move(*v));
			skip_ws();
			if (peek() == ',') {
				++pos_;
				continue;
			}
			if (peek() == ']') {
				++pos_;
				return Value{std::move(arr)};
			}
			return std::unexpected(err("expected ',' or ']'"));
		}
	}

	std::expected<Value, Error> parse_object() {
		++pos_;  // '{'
		Value::Object obj;
		skip_ws();
		if (peek() == '}') {
			++pos_;
			return Value{std::move(obj)};
		}
		while (true) {
			skip_ws();
			if (peek() != '"')
				return std::unexpected(err("expected string key"));
			auto key = parse_string();
			if (!key)
				return std::unexpected(key.error());
			skip_ws();
			if (peek() != ':')
				return std::unexpected(err("expected ':'"));
			++pos_;
			auto v = parse_value();
			if (!v)
				return std::unexpected(v.error());
			obj[std::move(*key)] = std::move(*v);
			skip_ws();
			if (peek() == ',') {
				++pos_;
				continue;
			}
			if (peek() == '}') {
				++pos_;
				return Value{std::move(obj)};
			}
			return std::unexpected(err("expected ',' or '}'"));
		}
	}
};

}  // namespace detail

/// Parse a JSON document. Returns the value or an Error with offset.
inline std::expected<Value, Error> parse(std::string_view text) {
	return detail::Parser(text).run();
}

}  // namespace wesl::json

#endif  // WESL_JSON_HPP
