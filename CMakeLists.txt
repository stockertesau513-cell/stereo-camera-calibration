cmake_minimum_required(VERSION 3.10)

project(stereo_calib)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED)

add_executable(stereo_detect main.cpp)

target_include_directories(
    stereo_detect PRIVATE ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(
    stereo_detect PRIVATE ${OpenCV_LIBS}
)
add_executable(
    calibrate_intrinsics
    calibrate_intrinsics.cpp
)

target_include_directories(
    calibrate_intrinsics PRIVATE ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(
    calibrate_intrinsics PRIVATE ${OpenCV_LIBS}
)
add_executable(
    calibrate_stereo
    calibrate_stereo.cpp
)

target_include_directories(
    calibrate_stereo PRIVATE ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(
    calibrate_stereo PRIVATE ${OpenCV_LIBS}
)
add_executable(
    verify_epipolar
    verify_epipolar.cpp
)

target_include_directories(
    verify_epipolar PRIVATE ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(
    verify_epipolar PRIVATE ${OpenCV_LIBS}
)
add_executable(
    rectify_stereo
    rectify_stereo.cpp
)

target_include_directories(
    rectify_stereo PRIVATE ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(
    rectify_stereo PRIVATE ${OpenCV_LIBS}
)
add_executable(
    evaluate_rectification
    evaluate_rectification.cpp
)

target_include_directories(
    evaluate_rectification PRIVATE ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(
    evaluate_rectification PRIVATE ${OpenCV_LIBS}
)
find_package(Eigen3 REQUIRED)
find_package(Ceres REQUIRED)

add_executable(
    ceres_test
    ceres_test.cpp
)

target_link_libraries(
    ceres_test PRIVATE
    Eigen3::Eigen
    Ceres::ceres
)
add_executable(
    optimize_stereo
    optimize_stereo.cpp
)

target_include_directories(
    optimize_stereo PRIVATE ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(
    optimize_stereo PRIVATE
    ${OpenCV_LIBS}
    Eigen3::Eigen
    Ceres::ceres
)
add_executable(
    robust_stereo
    robust_stereo.cpp
)

target_include_directories(
    robust_stereo PRIVATE ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(
    robust_stereo PRIVATE
    ${OpenCV_LIBS}
    Eigen3::Eigen
    Ceres::ceres
)
