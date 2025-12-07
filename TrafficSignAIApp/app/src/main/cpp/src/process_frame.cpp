#include <jni.h>
#include <android/log.h>

#define LOG_TAG "NativeFrame"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)

extern "C"
JNIEXPORT void JNICALL
Java_com_example_trafficsignaiapp_NativeBridge_processFrame(
        JNIEnv* env,
        jobject /* this */,
        jbyteArray yArray,
        jbyteArray uArray,
        jbyteArray vArray,
        jint width,
        jint height,
        jint yStride,
        jint uStride,
        jint vStride
) {
    LOGI("Received frame %dx%d", width, height);

    // Access data
    jbyte* y = env->GetByteArrayElements(yArray, nullptr);
    jbyte* u = env->GetByteArrayElements(uArray, nullptr);
    jbyte* v = env->GetByteArrayElements(vArray, nullptr);

    // Example: print first byte of Y for sanity check
    LOGI("Y[0] = %d", y[0]);

    // TODO: pass to your AI engine or forward to your teammate

    // Release buffers
    env->ReleaseByteArrayElements(yArray, y, JNI_ABORT);
    env->ReleaseByteArrayElements(uArray, u, JNI_ABORT);
    env->ReleaseByteArrayElements(vArray, v, JNI_ABORT);
}
