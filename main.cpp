#include <iostream>
#include <string>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <map>
#include <vector>
#include <cmath>
#include <random>
#include <chrono>

// Minimal JSON parser (no external dependency)
namespace json {

enum Type { NUL, BOOL, NUMBER, STRING, ARRAY, OBJECT };

struct Value {
    Type type = NUL;
    double num = 0;
    bool bol = false;
    std::string str;
    std::vector<Value> arr;
    std::map<std::string, Value> obj;

    Value() = default;
    static Value make_null() { Value v; v.type = NUL; return v; }
    static Value make_bool(bool b) { Value v; v.type = BOOL; v.bol = b; return v; }
    static Value make_number(double n) { Value v; v.type = NUMBER; v.num = n; return v; }
    static Value make_string(const std::string& s) { Value v; v.type = STRING; v.str = s; return v; }
    static Value make_array() { Value v; v.type = ARRAY; return v; }
    static Value make_object() { Value v; v.type = OBJECT; return v; }

    const Value& operator[](const std::string& key) const {
        static Value null_val;
        if (type != OBJECT) return null_val;
        auto it = obj.find(key);
        return it != obj.end() ? it->second : null_val;
    }

    bool has(const std::string& key) const {
        return type == OBJECT && obj.count(key);
    }

    std::string get_string(const std::string& def = "") const {
        return type == STRING ? str : def;
    }
    double get_number(double def = 0) const {
        return type == NUMBER ? num : def;
    }
};

struct Parser {
    const char* p;
    const char* end;

    Parser(const char* s, size_t len) : p(s), end(s + len) {}

    void skip_ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
    }

    char peek() { skip_ws(); return p < end ? *p : '\0'; }
    char next() { skip_ws(); return p < end ? *p++ : '\0'; }

    std::string parse_string_val() {
        if (next() != '"') throw std::runtime_error("Expected '\"'");
        std::string s;
        while (p < end && *p != '"') {
            if (*p == '\\') {
                ++p;
                switch (*p) {
                    case '"': s += '"'; break;
                    case '\\': s += '\\'; break;
                    case '/': s += '/'; break;
                    case 'n': s += '\n'; break;
                    case 't': s += '\t'; break;
                    case 'r': s += '\r'; break;
                    default: s += *p; break;
                }
            } else {
                s += *p;
            }
            ++p;
        }
        if (p < end) ++p; // skip closing '"'
        return s;
    }

    Value parse_number() {
        const char* start = p;
        if (*p == '-') ++p;
        while (p < end && *p >= '0' && *p <= '9') ++p;
        if (p < end && *p == '.') {
            ++p;
            while (p < end && *p >= '0' && *p <= '9') ++p;
        }
        if (p < end && (*p == 'e' || *p == 'E')) {
            ++p;
            if (p < end && (*p == '+' || *p == '-')) ++p;
            while (p < end && *p >= '0' && *p <= '9') ++p;
        }
        double val = std::stod(std::string(start, p));
        return Value::make_number(val);
    }

    Value parse_value() {
        char c = peek();
        if (c == '"') return Value::make_string(parse_string_val());
        if (c == '{') return parse_object();
        if (c == '[') return parse_array();
        if (c == 't') { p += 4; return Value::make_bool(true); }
        if (c == 'f') { p += 5; return Value::make_bool(false); }
        if (c == 'n') { p += 4; return Value::make_null(); }
        skip_ws();
        return parse_number();
    }

    Value parse_object() {
        next(); // '{'
        Value v = Value::make_object();
        if (peek() == '}') { next(); return v; }
        while (true) {
            std::string key = parse_string_val();
            next(); // ':'
            v.obj[key] = parse_value();
            char c = next();
            if (c == '}') break;
        }
        return v;
    }

    Value parse_array() {
        next(); // '['
        Value v = Value::make_array();
        if (peek() == ']') { next(); return v; }
        while (true) {
            v.arr.push_back(parse_value());
            char c = next();
            if (c == ']') break;
        }
        return v;
    }
};

Value parse(const std::string& s) {
    Parser p(s.c_str(), s.size());
    return p.parse_value();
}

} // namespace json


// ============================================================
// Simulated AI Inference Engine
// ============================================================

struct ModelConfig {
    std::string model_name;
    double temperature;
    int max_tokens;
};

// Simulated token vocabulary
static const std::vector<std::string> VOCAB = {
    "The", "AI", "model", "generates", "text", "based", "on", "the", "input",
    "prompt", "and", "config", "parameters", "Temperature", "controls",
    "randomness", "of", "output", "Higher", "values", "produce", "more",
    "creative", "results", "while", "lower", "ones", "are", "deterministic",
    "This", "is", "a", "simulated", "inference", "engine", "that",
    "demonstrates", "JSON", "parsing", "in", "pure", "C++", "without",
    "external", "dependencies", "Neural", "networks", "transform", "tokens",
    "into", "embeddings", "before", "processing", "them", "through", "layers",
    "attention", "mechanisms", "allow", "focusing", "relevant", "parts",
    "sequence", "each", "generation", "step", "Hello", "world", "from",
    "simulated", "language", "model", "running", "locally"
};

// Softmax with temperature scaling
std::vector<double> softmax(const std::vector<double>& logits, double temperature) {
    std::vector<double> scaled(logits.size());
    double max_val = *std::max_element(logits.begin(), logits.end());
    double sum = 0.0;
    for (size_t i = 0; i < logits.size(); ++i) {
        scaled[i] = std::exp((logits[i] - max_val) / std::max(temperature, 0.01));
        sum += scaled[i];
    }
    for (auto& v : scaled) v /= sum;
    return scaled;
}

// Simulate inference: generate tokens using temperature-weighted sampling
std::string simulate_inference(const ModelConfig& cfg) {
    std::mt19937 rng(42); // fixed seed for reproducibility
    std::uniform_real_distribution<double> dist(0.0, 1.0);

    std::ostringstream oss;
    oss << "[" << cfg.model_name << "] (temp=" << cfg.temperature
        << ", max_tokens=" << cfg.max_tokens << ")\n";
    oss << "Generated output:\n  ";

    // Generate pseudo-random logits and sample with temperature
    for (int i = 0; i < cfg.max_tokens && i < (int)VOCAB.size(); ++i) {
        // Build logits (slightly biased toward certain tokens)
        std::vector<double> logits(VOCAB.size());
        for (size_t j = 0; j < VOCAB.size(); ++j) {
            logits[j] = std::sin((i + 1) * 0.7 + j * 0.3) * 2.0
                      + std::cos(j * 0.5) * 1.5;
        }

        auto probs = softmax(logits, cfg.temperature);

        // Weighted sampling
        double r = dist(rng);
        double cumsum = 0.0;
        int chosen = 0;
        for (size_t j = 0; j < probs.size(); ++j) {
            cumsum += probs[j];
            if (r <= cumsum) { chosen = j; break; }
        }

        oss << VOCAB[chosen];
        if (i < cfg.max_tokens - 1 && i < (int)VOCAB.size() - 1) oss << " ";
    }
    oss << "\n";

    return oss.str();
}


// ============================================================
// Main
// ============================================================

void print_usage(const char* prog) {
    std::cerr << "Usage: " << prog << " '<JSON config>'\n"
              << "\n"
              << "JSON format:\n"
              << "  {\"model\": \"model-name\", \"temperature\": 0.7, \"max_tokens\": 20}\n"
              << "\n"
              << "Example:\n"
              << "  " << prog << " '{\"model\": \"gpt-4\", \"temperature\": 0.8, \"max_tokens\": 15}'\n";
}

int main(int argc, char* argv[]) {
    if (argc < 2) {
        print_usage(argv[0]);
        return 1;
    }

    std::string input = argv[1];

    // Parse JSON
    json::Value config;
    try {
        config = json::parse(input);
    } catch (const std::exception& e) {
        std::cerr << "Error: Failed to parse JSON: " << e.what() << "\n";
        return 1;
    }

    if (config.type != json::OBJECT) {
        std::cerr << "Error: Expected a JSON object\n";
        return 1;
    }

    // Extract fields with validation
    ModelConfig cfg;

    if (!config.has("model")) {
        std::cerr << "Error: Missing required field 'model'\n";
        return 1;
    }
    cfg.model_name = config["model"].get_string();

    cfg.temperature = config["temperature"].get_number(1.0);
    cfg.max_tokens = (int)config["max_tokens"].get_number(10);

    // Print parsed config
    std::cout << "=== AI Model Inference Simulator ===\n";
    std::cout << "Parsed configuration:\n";
    std::cout << "  Model:       " << cfg.model_name << "\n";
    std::cout << "  Temperature: " << cfg.temperature << "\n";
    std::cout << "  Max Tokens:  " << cfg.max_tokens << "\n";
    std::cout << "====================================\n\n";

    // Run simulated inference
    std::string result = simulate_inference(cfg);
    std::cout << result;

    return 0;
}
