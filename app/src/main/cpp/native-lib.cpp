#include <jni.h>
#include <string>
#include <opencv2/opencv.hpp>
#include "tensor.hpp"
#include "logger.hpp"

extern "C" JNIEXPORT jstring JNICALL
Java_com_example_tsrapp_ui_main_MainActivity_stringFromJNI(
        JNIEnv* env,
        jobject /* this */) {
    std::string hello = "Hello from C++";
    return env->NewStringUTF(hello.c_str());
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_example_tsrapp_ui_main_MainActivity_processImage(
        JNIEnv* env,
        jobject /* this */,
        jstring imagePath) {
    
    const char *path = env->GetStringUTFChars(imagePath, 0);
    std::string pathStr(path);
    env->ReleaseStringUTFChars(imagePath, path);

    LOG_INFO("Processing image: " + pathStr);

    // Load image using OpenCV
    cv::Mat img = cv::imread(pathStr);
    if (img.empty()) {
        LOG_ERROR("Failed to load image from path: " + pathStr);
        return env->NewStringUTF("Error: Could not load image");
    }

    // Convert to Tensor
    // This handles resizing, normalization, and layout change
    // For this example, we might want to resize to model input size first if needed
    // cv::resize(img, img, cv::Size(512, 512)); 
    
    Tensor t = Tensor::fromMat(img);
    
    // Perform a dummy operation to verify tensor works
    t.multiplyScalar(2.0f);
    
    std::string result = "Success: Loaded image to Tensor [1, " + 
                         std::to_string(img.channels()) + ", " + 
                         std::to_string(img.rows) + ", " + 
                         std::to_string(img.cols) + "]";
                         
    return env->NewStringUTF(result.c_str());
}
