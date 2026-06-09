#include <iostream>
#include <string>
#include <sstream>
#include <random>
#include <ctime>
#include <algorithm>
#include <vector>

struct ModelConfig {
    std::string model;
    double temperature = 0.7;
    int max_tokens = 256;
};

// 简易JSON解析：提取字符串值
static std::string extract_string(const std::string& json, const std::string& key) {
    std::string search = "\"" + key + "\"";
    auto pos = json.find(search);
    if (pos == std::string::npos) return "";

    pos = json.find(':', pos + search.size());
    if (pos == std::string::npos) return "";

    pos = json.find('"', pos + 1);
    if (pos == std::string::npos) return "";

    auto end = json.find('"', pos + 1);
    if (end == std::string::npos) return "";

    return json.substr(pos + 1, end - pos - 1);
}

// 简易JSON解析：提取数值
static double extract_number(const std::string& json, const std::string& key, double fallback) {
    std::string search = "\"" + key + "\"";
    auto pos = json.find(search);
    if (pos == std::string::npos) return fallback;

    pos = json.find(':', pos + search.size());
    if (pos == std::string::npos) return fallback;

    // 跳过空白
    pos++;
    while (pos < json.size() && (json[pos] == ' ' || json[pos] == '\t')) pos++;

    std::string num_str;
    while (pos < json.size() && (std::isdigit(json[pos]) || json[pos] == '.' || json[pos] == '-')) {
        num_str += json[pos++];
    }

    if (num_str.empty()) return fallback;
    return std::stod(num_str);
}

// 解析JSON配置
static ModelConfig parse_config(const std::string& json) {
    ModelConfig cfg;
    cfg.model = extract_string(json, "model");
    if (cfg.model.empty()) {
        throw std::runtime_error("JSON中缺少 \"model\" 字段");
    }
    cfg.temperature = extract_number(json, "temperature", 0.7);
    cfg.max_tokens = static_cast<int>(extract_number(json, "max_tokens", 256));

    if (cfg.temperature < 0.0 || cfg.temperature > 2.0) {
        throw std::runtime_error("temperature 应在 0.0 ~ 2.0 之间");
    }
    if (cfg.max_tokens <= 0 || cfg.max_tokens > 4096) {
        throw std::runtime_error("max_tokens 应在 1 ~ 4096 之间");
    }
    return cfg;
}

// 模拟推理函数
static std::string simulate_inference(const ModelConfig& cfg) {
    // 不同模型对应不同的模拟回复库
    std::vector<std::string> responses;

    if (cfg.model.find("gpt") != std::string::npos) {
        responses = {
            "The answer to life, the universe and everything is 42.",
            "Machine learning is a subset of artificial intelligence.",
            "Neural networks are inspired by biological neural systems.",
            "Deep learning has revolutionized natural language processing.",
        };
    } else if (cfg.model.find("claude") != std::string::npos) {
        responses = {
            "I'd be happy to help you explore that question thoughtfully.",
            "Let me break this down into key components for clarity.",
            "That's an interesting perspective worth examining further.",
            "Here's a nuanced analysis of the topic at hand.",
        };
    } else {
        responses = {
            "This is a simulated response from the AI model.",
            "The model has processed your request successfully.",
            "Inference complete. Results are ready for review.",
            "Analysis finished. Here are the generated outputs.",
        };
    }

    // temperature 影响随机性
    std::mt19937 rng(static_cast<unsigned>(std::time(nullptr)));

    if (cfg.temperature < 0.1) {
        // 低temperature：总是返回第一个（最确定性的）
        return responses[0];
    }

    // temperature 越高，越随机
    std::uniform_int_distribution<size_t> dist(0, responses.size() - 1);
    std::string result = responses[dist(rng)];

    // max_tokens 限制输出长度（模拟按词截断）
    std::istringstream iss(result);
    std::string word;
    std::string truncated;
    int token_count = 0;

    while (iss >> word && token_count < cfg.max_tokens) {
        if (!truncated.empty()) truncated += " ";
        truncated += word;
        token_count++;
    }

    return truncated;
}

int main(int argc, char* argv[]) {
    if (argc < 2) {
        std::cerr << "用法: " << argv[0] << " '<JSON配置>'\n";
        std::cerr << "示例: " << argv[0]
                  << " '{\"model\":\"claude-3\",\"temperature\":0.8,\"max_tokens\":100}'\n";
        return 1;
    }

    // 合并所有命令行参数（处理shell分词情况）
    std::string json_input;
    for (int i = 1; i < argc; i++) {
        if (i > 1) json_input += " ";
        json_input += argv[i];
    }

    try {
        ModelConfig config = parse_config(json_input);

        std::cout << "========== 模型配置 ==========\n";
        std::cout << "模型名称:    " << config.model << "\n";
        std::cout << "Temperature: " << config.temperature << "\n";
        std::cout << "Max Tokens:  " << config.max_tokens << "\n";
        std::cout << "==============================\n\n";

        std::string output = simulate_inference(config);

        std::cout << "========== 推理结果 ==========\n";
        std::cout << output << "\n";
        std::cout << "==============================\n";

    } catch (const std::exception& e) {
        std::cerr << "错误: " << e.what() << "\n";
        return 1;
    }

    return 0;
}
