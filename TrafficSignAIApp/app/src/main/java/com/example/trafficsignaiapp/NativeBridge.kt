package com.example.trafficsignaiapp

import java.nio.ByteBuffer
import androidx.camera.core.ImageProxy
import kotlin.math.roundToInt

object NativeBridge {
    init {
        System.loadLibrary("traffic_sign_detection")
    }

    // YUV
    external fun processFrame(
        y: ByteArray,
        u: ByteArray,
        v: ByteArray,
        width: Int,
        height: Int,
        yStride: Int,
        uStride: Int,
        vStride: Int
    )

}

fun ByteBuffer.toByteArray(): ByteArray {
    val buf = duplicate()
    buf.clear()
    val bytes = ByteArray(buf.remaining())
    buf.get(bytes)
    return bytes
}
