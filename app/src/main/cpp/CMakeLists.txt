# For more information about using CMake with Android Studio, read the
# documentation: https://d.android.com/studio/projects/add-native-code.html.
# For more examples on how to use CMake, see https://github.com/android/ndk-samples.

# Sets the minimum CMake version required for this project.
cmake_minimum_required(VERSION 3.22.1)

# Declares the project name.
project("traffic_sign_detection")

# --- OpenCV Configuration ---
# If OpenCV_DIR is set in build.gradle or environment, this will find it.
# Otherwise, you might need to set it manually here.
# set(OpenCV_DIR "path/to/opencv-android-sdk/sdk/native/jni")
find_package(OpenCV REQUIRED)

message(STATUS "OpenCV library status:")
message(STATUS "    version: ${OpenCV_VERSION}")
message(STATUS "    libraries: ${OpenCV_LIBS}")
message(STATUS "    include path: ${OpenCV_INCLUDE_DIRS}")

# Creates and names a library, sets it as either STATIC
# or SHARED, and provides the relative paths to its source code.
add_library(${CMAKE_PROJECT_NAME} SHARED
        native-lib.cpp
        src/tensor.cpp
        src/logger.cpp
        # src/tensor_gpu.cu # Uncomment if CUDA is available
)

# Include directories for your project
target_include_directories(${CMAKE_PROJECT_NAME} PRIVATE
        include
        ${OpenCV_INCLUDE_DIRS}
)

# Specifies libraries CMake should link to your target library.
target_link_libraries(${CMAKE_PROJECT_NAME}
        # List libraries link to the target library
        android
        log
        ${OpenCV_LIBS}
)
