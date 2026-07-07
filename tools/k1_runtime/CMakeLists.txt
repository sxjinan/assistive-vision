cmake_minimum_required(VERSION 3.16)

project(k1_yolo_int8_worker LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenCV REQUIRED)

add_executable(k1_yolo_int8_worker k1_yolo_int8_worker.cpp)

target_include_directories(k1_yolo_int8_worker PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(k1_yolo_int8_worker PRIVATE ${OpenCV_LIBS} spacemit_ep onnxruntime)
