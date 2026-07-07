#include <onnxruntime_c_api.h>
#include <spacemit_ort_env_c_api.h>

#include <opencv2/opencv.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cctype>
#include <cstdlib>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

constexpr int kInputSize = 640;

struct Size2f {
  float w = 0.0f;
  float h = 0.0f;
};

struct Preset {
  std::string name;
  std::vector<float> strides;
  std::vector<std::vector<Size2f>> anchors_px;
  std::vector<std::string> default_labels;
};

struct LetterboxInfo {
  float ratio = 1.0f;
  float pad_w = 0.0f;
  float pad_h = 0.0f;
};

struct Detection {
  int class_id = -1;
  std::string class_name;
  float confidence = 0.0f;
  float x1 = 0.0f;
  float y1 = 0.0f;
  float x2 = 0.0f;
  float y2 = 0.0f;
};

struct Timings {
  double preprocess_ms = 0.0;
  double inference_ms = 0.0;
  double postprocess_ms = 0.0;
};

struct InferenceOutput {
  std::string image_path;
  Preset preset;
  std::vector<Detection> detections;
  Timings timings;
  std::vector<std::vector<int64_t>> output_shapes;
  size_t raw_start = 0;
};

struct Args {
  std::string model_path;
  std::string image_path;
  std::string labels_path;
  std::string preset = "auto";
  std::string provider = "spacemit";
  std::string json_path;
  std::string draw_path;
  float conf_thres = 0.25f;
  float iou_thres = 0.45f;
  int max_det = 300;
  int warmup = 1;
  int repeat = 1;
  bool server = false;
};

using Clock = std::chrono::steady_clock;

const OrtApi* OrtApiHandle() {
  static const OrtApi* api = OrtGetApiBase()->GetApi(ORT_API_VERSION);
  return api;
}

void CheckOrt(OrtStatus* status) {
  if (status == nullptr) {
    return;
  }
  const OrtApi* api = OrtApiHandle();
  std::string message = api->GetErrorMessage(status);
  api->ReleaseStatus(status);
  throw std::runtime_error("ONNX Runtime error: " + message);
}

struct OrtEnvDeleter {
  void operator()(OrtEnv* ptr) const {
    if (ptr) {
      OrtApiHandle()->ReleaseEnv(ptr);
    }
  }
};

struct OrtSessionOptionsDeleter {
  void operator()(OrtSessionOptions* ptr) const {
    if (ptr) {
      OrtApiHandle()->ReleaseSessionOptions(ptr);
    }
  }
};

struct OrtSessionDeleter {
  void operator()(OrtSession* ptr) const {
    if (ptr) {
      OrtApiHandle()->ReleaseSession(ptr);
    }
  }
};

struct OrtMemoryInfoDeleter {
  void operator()(OrtMemoryInfo* ptr) const {
    if (ptr) {
      OrtApiHandle()->ReleaseMemoryInfo(ptr);
    }
  }
};

struct OrtValueDeleter {
  void operator()(OrtValue* ptr) const {
    if (ptr) {
      OrtApiHandle()->ReleaseValue(ptr);
    }
  }
};

struct OrtShapeInfoDeleter {
  void operator()(OrtTensorTypeAndShapeInfo* ptr) const {
    if (ptr) {
      OrtApiHandle()->ReleaseTensorTypeAndShapeInfo(ptr);
    }
  }
};

using OrtEnvPtr = std::unique_ptr<OrtEnv, OrtEnvDeleter>;
using OrtSessionOptionsPtr = std::unique_ptr<OrtSessionOptions, OrtSessionOptionsDeleter>;
using OrtSessionPtr = std::unique_ptr<OrtSession, OrtSessionDeleter>;
using OrtMemoryInfoPtr = std::unique_ptr<OrtMemoryInfo, OrtMemoryInfoDeleter>;
using OrtValuePtr = std::unique_ptr<OrtValue, OrtValueDeleter>;
using OrtShapeInfoPtr = std::unique_ptr<OrtTensorTypeAndShapeInfo, OrtShapeInfoDeleter>;

double MsSince(const Clock::time_point& start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

float Sigmoid(float x) {
  x = std::max(-80.0f, std::min(80.0f, x));
  return 1.0f / (1.0f + std::exp(-x));
}

std::string JsonEscape(const std::string& text) {
  std::ostringstream oss;
  for (char ch : text) {
    switch (ch) {
      case '\\':
        oss << "\\\\";
        break;
      case '"':
        oss << "\\\"";
        break;
      case '\n':
        oss << "\\n";
        break;
      case '\r':
        oss << "\\r";
        break;
      case '\t':
        oss << "\\t";
        break;
      default:
        oss << ch;
        break;
    }
  }
  return oss.str();
}

std::vector<std::string> ReadLabels(const std::string& path) {
  std::vector<std::string> labels;
  if (path.empty()) {
    return labels;
  }
  std::ifstream in(path);
  if (!in) {
    throw std::runtime_error("failed to open labels: " + path);
  }
  std::string line;
  while (std::getline(in, line)) {
    while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ' || line.back() == '\t')) {
      line.pop_back();
    }
    if (!line.empty()) {
      labels.push_back(line);
    }
  }
  return labels;
}

Preset TrafficPreset() {
  return {
      "traffic_crosswalk",
      {8.0f, 16.0f, 32.0f, 64.0f},
      {
          {{19.0f, 27.0f}, {44.0f, 40.0f}, {38.0f, 94.0f}},
          {{96.0f, 68.0f}, {86.0f, 152.0f}, {180.0f, 137.0f}},
          {{140.0f, 301.0f}, {303.0f, 264.0f}, {238.0f, 542.0f}},
          {{436.0f, 615.0f}, {739.0f, 380.0f}, {925.0f, 792.0f}},
      },
      {"crosswalk", "red_light", "green_light"},
  };
}

Preset ObstaclePreset() {
  return {
      "obstacle_yolo",
      {8.0f, 16.0f, 32.0f},
      {
          {{10.0f, 13.0f}, {16.0f, 30.0f}, {33.0f, 23.0f}},
          {{30.0f, 61.0f}, {62.0f, 45.0f}, {59.0f, 119.0f}},
          {{116.0f, 90.0f}, {156.0f, 198.0f}, {373.0f, 326.0f}},
      },
      {"person", "vehicle_or_bike", "path_obstacle", "tree_or_vegetation"},
  };
}

Preset GetPreset(const std::string& name) {
  if (name == "traffic_crosswalk") {
    return TrafficPreset();
  }
  if (name == "obstacle_yolo") {
    return ObstaclePreset();
  }
  throw std::runtime_error("unknown preset: " + name);
}

void PrintUsage(const char* exe) {
  std::cerr
      << "Usage: " << exe << " --model MODEL.onnx --image IMAGE.jpg [options]\n"
      << "\nOptions:\n"
      << "  --preset traffic_crosswalk|obstacle_yolo|auto  Default: auto\n"
      << "  --provider spacemit|cpu                         Default: spacemit\n"
      << "  --labels labels.txt\n"
      << "  --conf 0.25\n"
      << "  --iou 0.45\n"
      << "  --max-det 300\n"
      << "  --warmup 1\n"
      << "  --repeat 1\n"
      << "  --server                                      Read JSON lines on stdin and keep the session resident\n"
      << "  --json result.json\n"
      << "  --draw annotated.jpg\n";
}

Args ParseArgs(int argc, char** argv) {
  Args args;
  for (int i = 1; i < argc; ++i) {
    std::string key = argv[i];
    auto need_value = [&](const std::string& name) -> std::string {
      if (i + 1 >= argc) {
        throw std::runtime_error("missing value for " + name);
      }
      return argv[++i];
    };

    if (key == "--model") {
      args.model_path = need_value(key);
    } else if (key == "--image") {
      args.image_path = need_value(key);
    } else if (key == "--labels") {
      args.labels_path = need_value(key);
    } else if (key == "--preset") {
      args.preset = need_value(key);
    } else if (key == "--provider") {
      args.provider = need_value(key);
    } else if (key == "--json") {
      args.json_path = need_value(key);
    } else if (key == "--draw") {
      args.draw_path = need_value(key);
    } else if (key == "--conf" || key == "--conf-thres") {
      args.conf_thres = std::stof(need_value(key));
    } else if (key == "--iou" || key == "--iou-thres") {
      args.iou_thres = std::stof(need_value(key));
    } else if (key == "--max-det") {
      args.max_det = std::stoi(need_value(key));
    } else if (key == "--warmup") {
      args.warmup = std::stoi(need_value(key));
    } else if (key == "--repeat") {
      args.repeat = std::stoi(need_value(key));
    } else if (key == "--server") {
      args.server = true;
    } else if (key == "--help" || key == "-h") {
      PrintUsage(argv[0]);
      std::exit(0);
    } else {
      throw std::runtime_error("unknown argument: " + key);
    }
  }

  if (args.model_path.empty()) {
    throw std::runtime_error("--model is required");
  }
  if (args.image_path.empty() && !args.server) {
    throw std::runtime_error("--image is required");
  }
  if (args.provider != "spacemit" && args.provider != "cpu") {
    throw std::runtime_error("--provider must be spacemit or cpu");
  }
  if (args.preset != "auto" && args.preset != "traffic_crosswalk" && args.preset != "obstacle_yolo") {
    throw std::runtime_error("--preset must be auto, traffic_crosswalk, or obstacle_yolo");
  }
  if (args.warmup < 0) {
    throw std::runtime_error("--warmup must be >= 0");
  }
  if (args.repeat <= 0) {
    throw std::runtime_error("--repeat must be > 0");
  }
  return args;
}

std::vector<float> Preprocess(const cv::Mat& original, LetterboxInfo* info) {
  if (original.empty()) {
    throw std::runtime_error("input image is empty");
  }

  const int src_h = original.rows;
  const int src_w = original.cols;
  const float ratio = std::min(static_cast<float>(kInputSize) / static_cast<float>(src_h),
                               static_cast<float>(kInputSize) / static_cast<float>(src_w));
  const int new_w = static_cast<int>(std::round(static_cast<float>(src_w) * ratio));
  const int new_h = static_cast<int>(std::round(static_cast<float>(src_h) * ratio));
  const float dw = (static_cast<float>(kInputSize - new_w)) / 2.0f;
  const float dh = (static_cast<float>(kInputSize - new_h)) / 2.0f;

  cv::Mat resized;
  cv::resize(original, resized, cv::Size(new_w, new_h), 0, 0, cv::INTER_LINEAR);

  const int top = static_cast<int>(std::round(dh - 0.1f));
  const int bottom = static_cast<int>(std::round(dh + 0.1f));
  const int left = static_cast<int>(std::round(dw - 0.1f));
  const int right = static_cast<int>(std::round(dw + 0.1f));

  cv::Mat padded;
  cv::copyMakeBorder(resized, padded, top, bottom, left, right, cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114));
  if (padded.rows != kInputSize || padded.cols != kInputSize) {
    cv::resize(padded, padded, cv::Size(kInputSize, kInputSize));
  }

  cv::Mat rgb;
  cv::cvtColor(padded, rgb, cv::COLOR_BGR2RGB);

  std::vector<float> input(1 * 3 * kInputSize * kInputSize);
  for (int y = 0; y < kInputSize; ++y) {
    const cv::Vec3b* row = rgb.ptr<cv::Vec3b>(y);
    for (int x = 0; x < kInputSize; ++x) {
      const cv::Vec3b& px = row[x];
      const int hw = y * kInputSize + x;
      input[0 * kInputSize * kInputSize + hw] = static_cast<float>(px[0]) / 255.0f;
      input[1 * kInputSize * kInputSize + hw] = static_cast<float>(px[1]) / 255.0f;
      input[2 * kInputSize * kInputSize + hw] = static_cast<float>(px[2]) / 255.0f;
    }
  }

  info->ratio = ratio;
  info->pad_w = dw;
  info->pad_h = dh;
  return input;
}

float IoU(const Detection& a, const Detection& b) {
  const float inter_x1 = std::max(a.x1, b.x1);
  const float inter_y1 = std::max(a.y1, b.y1);
  const float inter_x2 = std::min(a.x2, b.x2);
  const float inter_y2 = std::min(a.y2, b.y2);
  const float inter_w = std::max(0.0f, inter_x2 - inter_x1);
  const float inter_h = std::max(0.0f, inter_y2 - inter_y1);
  const float inter = inter_w * inter_h;
  const float area_a = std::max(0.0f, a.x2 - a.x1) * std::max(0.0f, a.y2 - a.y1);
  const float area_b = std::max(0.0f, b.x2 - b.x1) * std::max(0.0f, b.y2 - b.y1);
  const float denom = area_a + area_b - inter;
  return denom <= 0.0f ? 0.0f : inter / denom;
}

std::vector<Detection> Nms(std::vector<Detection> detections, float iou_thres, int max_det) {
  std::sort(detections.begin(), detections.end(), [](const Detection& a, const Detection& b) {
    return a.confidence > b.confidence;
  });

  std::vector<Detection> keep;
  std::vector<char> removed(detections.size(), 0);
  for (size_t i = 0; i < detections.size(); ++i) {
    if (removed[i]) {
      continue;
    }
    keep.push_back(detections[i]);
    if (static_cast<int>(keep.size()) >= max_det) {
      break;
    }
    for (size_t j = i + 1; j < detections.size(); ++j) {
      if (removed[j] || detections[i].class_id != detections[j].class_id) {
        continue;
      }
      if (IoU(detections[i], detections[j]) > iou_thres) {
        removed[j] = 1;
      }
    }
  }
  return keep;
}

std::string ShapeString(const std::vector<int64_t>& shape) {
  std::ostringstream oss;
  oss << "[";
  for (size_t i = 0; i < shape.size(); ++i) {
    if (i) {
      oss << ",";
    }
    oss << shape[i];
  }
  oss << "]";
  return oss.str();
}

int64_t ShapeSize(const std::vector<int64_t>& shape) {
  int64_t size = 1;
  for (int64_t dim : shape) {
    if (dim <= 0) {
      throw std::runtime_error("unexpected dynamic/non-positive output shape: " + ShapeString(shape));
    }
    size *= dim;
  }
  return size;
}

Preset SelectPreset(const std::string& requested,
                    const std::vector<std::vector<int64_t>>& raw_shapes,
                    const std::vector<std::string>& labels) {
  if (requested != "auto") {
    return GetPreset(requested);
  }
  if (raw_shapes.size() == 4) {
    return TrafficPreset();
  }
  if (raw_shapes.size() == 3) {
    if (!labels.empty() && labels.size() == 3) {
      return TrafficPreset();
    }
    return ObstaclePreset();
  }
  throw std::runtime_error("cannot auto-select preset for raw output count " + std::to_string(raw_shapes.size()));
}

std::vector<int64_t> GetTensorShape(OrtValue* value, ONNXTensorElementDataType* elem_type = nullptr) {
  int is_tensor = 0;
  CheckOrt(OrtApiHandle()->IsTensor(value, &is_tensor));
  if (!is_tensor) {
    throw std::runtime_error("OrtValue is not a tensor");
  }

  OrtTensorTypeAndShapeInfo* raw_info = nullptr;
  CheckOrt(OrtApiHandle()->GetTensorTypeAndShape(value, &raw_info));
  OrtShapeInfoPtr info(raw_info);

  ONNXTensorElementDataType type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
  CheckOrt(OrtApiHandle()->GetTensorElementType(info.get(), &type));
  if (elem_type) {
    *elem_type = type;
  }

  size_t dims = 0;
  CheckOrt(OrtApiHandle()->GetDimensionsCount(info.get(), &dims));
  std::vector<int64_t> shape(dims);
  CheckOrt(OrtApiHandle()->GetDimensions(info.get(), shape.data(), shape.size()));
  return shape;
}

float* GetMutableFloatTensorData(OrtValue* value) {
  void* raw = nullptr;
  CheckOrt(OrtApiHandle()->GetTensorMutableData(value, &raw));
  return static_cast<float*>(raw);
}

std::vector<Detection> DecodeYoloHeads(const std::vector<OrtValuePtr>& outputs,
                                       size_t raw_start,
                                       const Preset& preset,
                                       const std::vector<std::string>& labels,
                                       const LetterboxInfo& letterbox,
                                       const cv::Size& original_size,
                                       float conf_thres,
                                       float iou_thres,
                                       int max_det) {
  const size_t raw_count = outputs.size() - raw_start;
  if (raw_count != preset.strides.size()) {
    throw std::runtime_error("raw head count mismatch: got " + std::to_string(raw_count) +
                             ", preset expects " + std::to_string(preset.strides.size()));
  }

  std::vector<Detection> candidates;
  for (size_t head = 0; head < raw_count; ++head) {
    OrtValue* value = outputs[raw_start + head].get();
    ONNXTensorElementDataType elem_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    const std::vector<int64_t> shape = GetTensorShape(value, &elem_type);
    if (elem_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
      throw std::runtime_error("output " + std::to_string(raw_start + head) + " is not float");
    }
    if (shape.size() != 5 || shape[0] != 1) {
      throw std::runtime_error("unexpected raw head shape at output " + std::to_string(raw_start + head) +
                               ": " + ShapeString(shape));
    }
    const int na = static_cast<int>(shape[1]);
    const int ny = static_cast<int>(shape[2]);
    const int nx = static_cast<int>(shape[3]);
    const int no = static_cast<int>(shape[4]);
    if (head >= preset.anchors_px.size() || static_cast<size_t>(na) != preset.anchors_px[head].size()) {
      throw std::runtime_error("anchor count mismatch at head " + std::to_string(head));
    }
    const int nc = no - 5;
    if (nc <= 0) {
      throw std::runtime_error("invalid channel count at head " + std::to_string(head));
    }
    if (!labels.empty() && static_cast<int>(labels.size()) != nc) {
      std::cerr << "[warn] label count " << labels.size() << " does not match model classes " << nc << "\n";
    }

    const float* data = GetMutableFloatTensorData(value);
    const float stride = preset.strides[head];
    const int64_t expected_size = ShapeSize(shape);
    (void)expected_size;

    for (int a = 0; a < na; ++a) {
      const Size2f anchor = preset.anchors_px[head][a];
      for (int gy = 0; gy < ny; ++gy) {
        for (int gx = 0; gx < nx; ++gx) {
          const int64_t base = (((static_cast<int64_t>(a) * ny + gy) * nx + gx) * no);
          const float objectness = Sigmoid(data[base + 4]);
          if (objectness <= 0.0001f) {
            continue;
          }

          int best_class = -1;
          float best_score = 0.0f;
          for (int c = 0; c < nc; ++c) {
            const float score = Sigmoid(data[base + 5 + c]);
            if (score > best_score) {
              best_score = score;
              best_class = c;
            }
          }

          const float confidence = objectness * best_score;
          if (confidence < conf_thres) {
            continue;
          }

          const float sx = Sigmoid(data[base + 0]);
          const float sy = Sigmoid(data[base + 1]);
          const float sw = Sigmoid(data[base + 2]);
          const float sh = Sigmoid(data[base + 3]);

          const float cx = (sx * 2.0f - 0.5f + static_cast<float>(gx)) * stride;
          const float cy = (sy * 2.0f - 0.5f + static_cast<float>(gy)) * stride;
          const float bw = std::pow(sw * 2.0f, 2.0f) * anchor.w;
          const float bh = std::pow(sh * 2.0f, 2.0f) * anchor.h;

          Detection det;
          det.class_id = best_class;
          det.class_name = (best_class >= 0 && best_class < static_cast<int>(labels.size()))
                               ? labels[best_class]
                               : ("class_" + std::to_string(best_class));
          det.confidence = confidence;
          det.x1 = (cx - bw * 0.5f - letterbox.pad_w) / letterbox.ratio;
          det.y1 = (cy - bh * 0.5f - letterbox.pad_h) / letterbox.ratio;
          det.x2 = (cx + bw * 0.5f - letterbox.pad_w) / letterbox.ratio;
          det.y2 = (cy + bh * 0.5f - letterbox.pad_h) / letterbox.ratio;
          det.x1 = std::clamp(det.x1, 0.0f, static_cast<float>(original_size.width));
          det.x2 = std::clamp(det.x2, 0.0f, static_cast<float>(original_size.width));
          det.y1 = std::clamp(det.y1, 0.0f, static_cast<float>(original_size.height));
          det.y2 = std::clamp(det.y2, 0.0f, static_cast<float>(original_size.height));
          if (det.x2 > det.x1 && det.y2 > det.y1) {
            candidates.push_back(std::move(det));
          }
        }
      }
    }
  }

  return Nms(std::move(candidates), iou_thres, max_det);
}

class K1YoloOrtRunner {
 public:
  explicit K1YoloOrtRunner(const Args& args) : args_(args), labels_(ReadLabels(args.labels_path)) {
    const OrtApi* api = OrtApiHandle();

    OrtEnv* raw_env = nullptr;
    CheckOrt(api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "k1_yolo_int8_worker", &raw_env));
    env_.reset(raw_env);

    OrtSessionOptions* raw_options = nullptr;
    CheckOrt(api->CreateSessionOptions(&raw_options));
    OrtSessionOptionsPtr options(raw_options);
    CheckOrt(api->SetIntraOpNumThreads(options.get(), 1));
    CheckOrt(api->SetInterOpNumThreads(options.get(), 1));
    CheckOrt(api->SetSessionGraphOptimizationLevel(options.get(), ORT_ENABLE_BASIC));

    if (args_.provider == "spacemit") {
      CheckOrt(OrtSessionOptionsSpaceMITEnvInit(options.get(), nullptr, nullptr, 0));
    }

    OrtSession* raw_session = nullptr;
    CheckOrt(api->CreateSession(env_.get(), args_.model_path.c_str(), options.get(), &raw_session));
    session_.reset(raw_session);

    OrtAllocator* allocator = nullptr;
    CheckOrt(api->GetAllocatorWithDefaultOptions(&allocator));

    char* raw_input_name = nullptr;
    CheckOrt(api->SessionGetInputName(session_.get(), 0, allocator, &raw_input_name));
    input_name_ = raw_input_name;
    CheckOrt(api->AllocatorFree(allocator, raw_input_name));

    size_t output_count = 0;
    CheckOrt(api->SessionGetOutputCount(session_.get(), &output_count));
    output_name_storage_.reserve(output_count);
    output_names_.reserve(output_count);
    for (size_t i = 0; i < output_count; ++i) {
      char* raw_output_name = nullptr;
      CheckOrt(api->SessionGetOutputName(session_.get(), i, allocator, &raw_output_name));
      output_name_storage_.emplace_back(raw_output_name);
      CheckOrt(api->AllocatorFree(allocator, raw_output_name));
    }
    for (const std::string& name : output_name_storage_) {
      output_names_.push_back(name.c_str());
    }

    OrtMemoryInfo* raw_memory_info = nullptr;
    CheckOrt(api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &raw_memory_info));
    memory_info_.reset(raw_memory_info);
  }

  InferenceOutput InferImage(const std::string& image_path) {
    cv::Mat original = cv::imread(image_path, cv::IMREAD_COLOR);
    if (original.empty()) {
      throw std::runtime_error("failed to read image: " + image_path);
    }

    InferenceOutput result;
    result.image_path = image_path;

    LetterboxInfo letterbox;
    auto t0 = Clock::now();
    std::vector<float> input = Preprocess(original, &letterbox);
    result.timings.preprocess_ms = MsSince(t0);

    const OrtApi* api = OrtApiHandle();
    std::array<int64_t, 4> input_shape = {1, 3, kInputSize, kInputSize};
    OrtValue* raw_input_tensor = nullptr;
    CheckOrt(api->CreateTensorWithDataAsOrtValue(memory_info_.get(),
                                                 input.data(),
                                                 input.size() * sizeof(float),
                                                 input_shape.data(),
                                                 input_shape.size(),
                                                 ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                                                 &raw_input_tensor));
    OrtValuePtr input_tensor(raw_input_tensor);
    const char* input_names[] = {input_name_.c_str()};
    const OrtValue* input_values[] = {input_tensor.get()};

    auto run_once = [&]() -> std::vector<OrtValuePtr> {
      std::vector<OrtValue*> raw_outputs(output_names_.size(), nullptr);
      CheckOrt(api->Run(session_.get(),
                        nullptr,
                        input_names,
                        input_values,
                        1,
                        output_names_.data(),
                        output_names_.size(),
                        raw_outputs.data()));
      std::vector<OrtValuePtr> wrapped;
      wrapped.reserve(raw_outputs.size());
      for (OrtValue* value : raw_outputs) {
        wrapped.emplace_back(value);
      }
      return wrapped;
    };

    for (int i = 0; i < args_.warmup; ++i) {
      std::vector<OrtValuePtr> warmup_outputs = run_once();
    }

    t0 = Clock::now();
    std::vector<OrtValuePtr> outputs;
    for (int i = 0; i < args_.repeat; ++i) {
      outputs = run_once();
    }
    result.timings.inference_ms = MsSince(t0) / static_cast<double>(args_.repeat);

    result.output_shapes.reserve(outputs.size());
    for (const OrtValuePtr& output : outputs) {
      result.output_shapes.push_back(GetTensorShape(output.get()));
    }

    if (outputs.size() >= 2 && result.output_shapes[0].size() == 3) {
      result.raw_start = 1;
    }

    std::vector<std::vector<int64_t>> raw_shapes;
    for (size_t i = result.raw_start; i < result.output_shapes.size(); ++i) {
      raw_shapes.push_back(result.output_shapes[i]);
    }

    result.preset = SelectPreset(args_.preset, raw_shapes, labels_);
    std::vector<std::string> labels = labels_;
    if (labels.empty()) {
      labels = result.preset.default_labels;
    }

    t0 = Clock::now();
    result.detections = DecodeYoloHeads(outputs,
                                        result.raw_start,
                                        result.preset,
                                        labels,
                                        letterbox,
                                        original.size(),
                                        args_.conf_thres,
                                        args_.iou_thres,
                                        args_.max_det);
    result.timings.postprocess_ms = MsSince(t0);
    return result;
  }

 private:
  Args args_;
  std::vector<std::string> labels_;
  OrtEnvPtr env_;
  OrtSessionPtr session_;
  OrtMemoryInfoPtr memory_info_;
  std::string input_name_;
  std::vector<std::string> output_name_storage_;
  std::vector<const char*> output_names_;
};

void DrawDetections(const cv::Mat& image, const std::vector<Detection>& detections, const std::string& path) {
  if (path.empty()) {
    return;
  }
  cv::Mat canvas = image.clone();
  const std::vector<cv::Scalar> colors = {
      {40, 190, 40},
      {40, 140, 230},
      {220, 120, 40},
      {180, 80, 200},
      {80, 200, 220},
  };
  for (const Detection& det : detections) {
    const cv::Scalar color = colors[static_cast<size_t>(std::max(0, det.class_id)) % colors.size()];
    cv::Rect box(cv::Point(static_cast<int>(std::round(det.x1)), static_cast<int>(std::round(det.y1))),
                 cv::Point(static_cast<int>(std::round(det.x2)), static_cast<int>(std::round(det.y2))));
    cv::rectangle(canvas, box, color, 2);
    std::ostringstream label;
    label << det.class_name << " " << std::fixed << std::setprecision(2) << det.confidence;
    int baseline = 0;
    cv::Size text_size = cv::getTextSize(label.str(), cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseline);
    int top = std::max(box.y, text_size.height + 4);
    cv::rectangle(canvas,
                  cv::Rect(cv::Point(box.x, top - text_size.height - 4),
                           cv::Size(std::max(1, text_size.width + 4), text_size.height + baseline + 4)),
                  color,
                  cv::FILLED);
    cv::putText(canvas, label.str(), cv::Point(box.x + 2, top - 3), cv::FONT_HERSHEY_SIMPLEX, 0.5,
                cv::Scalar(0, 0, 0), 1, cv::LINE_AA);
  }
  if (!cv::imwrite(path, canvas)) {
    throw std::runtime_error("failed to write draw image: " + path);
  }
}

std::string MakeJson(const Args& args,
                     const InferenceOutput& result,
                     const std::string& request_id = "") {
  std::ostringstream oss;
  oss << std::fixed << std::setprecision(3);
  oss << "{\n";
  oss << "  \"ok\": true,\n";
  if (!request_id.empty()) {
    oss << "  \"id\": \"" << JsonEscape(request_id) << "\",\n";
  }
  oss << "  \"preset\": \"" << JsonEscape(result.preset.name) << "\",\n";
  oss << "  \"provider\": \"" << JsonEscape(args.provider) << "\",\n";
  oss << "  \"model\": \"" << JsonEscape(args.model_path) << "\",\n";
  oss << "  \"image\": \"" << JsonEscape(result.image_path) << "\",\n";
  oss << "  \"conf_thres\": " << args.conf_thres << ",\n";
  oss << "  \"iou_thres\": " << args.iou_thres << ",\n";
  oss << "  \"warmup\": " << args.warmup << ",\n";
  oss << "  \"repeat\": " << args.repeat << ",\n";
  oss << "  \"raw_start_output\": " << result.raw_start << ",\n";
  oss << "  \"timing_ms\": {\n";
  oss << "    \"preprocess\": " << result.timings.preprocess_ms << ",\n";
  oss << "    \"inference\": " << result.timings.inference_ms << ",\n";
  oss << "    \"postprocess\": " << result.timings.postprocess_ms << "\n";
  oss << "  },\n";
  oss << "  \"output_shapes\": [";
  for (size_t i = 0; i < result.output_shapes.size(); ++i) {
    if (i) {
      oss << ", ";
    }
    oss << "\"";
    oss << ShapeString(result.output_shapes[i]);
    oss << "\"";
  }
  oss << "],\n";
  oss << "  \"detections\": [\n";
  for (size_t i = 0; i < result.detections.size(); ++i) {
    const Detection& det = result.detections[i];
    oss << "    {\"class_id\": " << det.class_id << ", \"class_name\": \"" << JsonEscape(det.class_name)
        << "\", \"confidence\": " << std::setprecision(6) << det.confidence << std::setprecision(3)
        << ", \"bbox\": [" << det.x1 << ", " << det.y1 << ", " << det.x2 << ", " << det.y2 << "]}";
    if (i + 1 != result.detections.size()) {
      oss << ",";
    }
    oss << "\n";
  }
  oss << "  ]\n";
  oss << "}\n";
  return oss.str();
}

std::string JsonOneLine(const std::string& text) {
  std::string out;
  out.reserve(text.size());
  bool in_string = false;
  bool escaped = false;
  for (char ch : text) {
    if (in_string) {
      out.push_back(ch);
      if (escaped) {
        escaped = false;
      } else if (ch == '\\') {
        escaped = true;
      } else if (ch == '"') {
        in_string = false;
      }
      continue;
    }
    if (ch == '"') {
      in_string = true;
      out.push_back(ch);
    } else if (ch != '\n' && ch != '\r') {
      out.push_back(ch);
    }
  }
  return out;
}

std::string MakeErrorJson(const std::string& request_id, const std::string& error) {
  std::ostringstream oss;
  oss << "{\"ok\": false";
  if (!request_id.empty()) {
    oss << ", \"id\": \"" << JsonEscape(request_id) << "\"";
  }
  oss << ", \"error\": \"" << JsonEscape(error) << "\"}";
  return oss.str();
}

std::string ExtractJsonString(const std::string& json, const std::string& key, const std::string& default_value = "") {
  const std::string quoted_key = "\"" + key + "\"";
  size_t pos = json.find(quoted_key);
  if (pos == std::string::npos) {
    return default_value;
  }
  pos = json.find(':', pos + quoted_key.size());
  if (pos == std::string::npos) {
    return default_value;
  }
  ++pos;
  while (pos < json.size() && std::isspace(static_cast<unsigned char>(json[pos]))) {
    ++pos;
  }
  if (pos >= json.size() || json[pos] != '"') {
    return default_value;
  }
  ++pos;
  std::string value;
  bool escaped = false;
  for (; pos < json.size(); ++pos) {
    char ch = json[pos];
    if (escaped) {
      switch (ch) {
        case 'n':
          value.push_back('\n');
          break;
        case 'r':
          value.push_back('\r');
          break;
        case 't':
          value.push_back('\t');
          break;
        default:
          value.push_back(ch);
          break;
      }
      escaped = false;
      continue;
    }
    if (ch == '\\') {
      escaped = true;
      continue;
    }
    if (ch == '"') {
      return value;
    }
    value.push_back(ch);
  }
  return default_value;
}

void WriteTextFile(const std::string& path, const std::string& content) {
  if (path.empty()) {
    return;
  }
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("failed to open output file: " + path);
  }
  out << content;
}

void DrawResultImage(const InferenceOutput& result, const std::string& path) {
  if (path.empty()) {
    return;
  }
  cv::Mat original = cv::imread(result.image_path, cv::IMREAD_COLOR);
  if (original.empty()) {
    throw std::runtime_error("failed to read image for drawing: " + result.image_path);
  }
  DrawDetections(original, result.detections, path);
}

int RunServer(const Args& args) {
  K1YoloOrtRunner runner(args);
  std::string line;
  while (std::getline(std::cin, line)) {
    if (line.empty()) {
      continue;
    }
    const std::string request_id = ExtractJsonString(line, "id");
    const std::string cmd = ExtractJsonString(line, "cmd");
    if (cmd == "shutdown") {
      std::cout << "{\"ok\": true, \"id\": \"" << JsonEscape(request_id) << "\", \"shutdown\": true}" << std::endl;
      break;
    }
    try {
      const std::string image_path = ExtractJsonString(line, "image_path");
      const std::string draw_path = ExtractJsonString(line, "draw_path");
      if (image_path.empty()) {
        throw std::runtime_error("request missing image_path");
      }
      InferenceOutput result = runner.InferImage(image_path);
      DrawResultImage(result, draw_path);
      std::cout << JsonOneLine(MakeJson(args, result, request_id)) << std::endl;
    } catch (const std::exception& ex) {
      std::cout << MakeErrorJson(request_id, ex.what()) << std::endl;
    }
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Args args = ParseArgs(argc, argv);
    if (args.server) {
      return RunServer(args);
    }
    if (args.image_path.empty()) {
      throw std::runtime_error("--image is required unless --server is set");
    }
    K1YoloOrtRunner runner(args);
    InferenceOutput result = runner.InferImage(args.image_path);
    DrawResultImage(result, args.draw_path);
    const std::string json = MakeJson(args, result);
    WriteTextFile(args.json_path, json);
    std::cout << json;
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "error: " << ex.what() << "\n";
    return 1;
  }
}
