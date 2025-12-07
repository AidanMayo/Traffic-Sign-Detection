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


    external fun processRgbFrame(
        rgb: ByteArray,
        width: Int,
        height: Int
    )
}

fun ByteBuffer.toByteArray(): ByteArray {
    val buf = duplicate()
    buf.clear()
    val bytes = ByteArray(buf.remaining())
    buf.get(bytes)
    return bytes
}


fun imageProxyToRgb(image: ImageProxy): Triple<ByteArray, Int, Int> {
    val yPlane = image.planes[0]
    val uPlane = image.planes[1]
    val vPlane = image.planes[2]

    val yBuf = yPlane.buffer
    val uBuf = uPlane.buffer
    val vBuf = vPlane.buffer

    val width = image.width
    val height = image.height

    val yRowStride = yPlane.rowStride
    val yPixelStride = yPlane.pixelStride

    val uRowStride = uPlane.rowStride
    val uPixelStride = uPlane.pixelStride

    val vRowStride = vPlane.rowStride
    val vPixelStride = vPlane.pixelStride

    val rgb = ByteArray(width * height * 3)

    for (j in 0 until height) {
        for (i in 0 until width) {
            val yIndex = j * yRowStride + i * yPixelStride
            val y = (yBuf.get(yIndex).toInt() and 0xFF)

            val uvJ = j / 2
            val uvI = i / 2

            val uIndex = uvJ * uRowStride + uvI * uPixelStride
            val vIndex = uvJ * vRowStride + uvI * vPixelStride

            val u = (uBuf.get(uIndex).toInt() and 0xFF) - 128
            val v = (vBuf.get(vIndex).toInt() and 0xFF) - 128

            // YUV -> RGB (BT.601-ish)
            val rF = y + 1.370705f * v
            val gF = y - 0.337633f * u - 0.698001f * v
            val bF = y + 1.732446f * u

            val r = rF.roundToInt().coerceIn(0, 255)
            val g = gF.roundToInt().coerceIn(0, 255)
            val b = bF.roundToInt().coerceIn(0, 255)

            val outIdx = (j * width + i) * 3
            rgb[outIdx]     = r.toByte()
            rgb[outIdx + 1] = g.toByte()
            rgb[outIdx + 2] = b.toByte()
        }
    }

    // reset positions for safety if buffers are reused
    yBuf.rewind()
    uBuf.rewind()
    vBuf.rewind()

    return Triple(rgb, width, height)
}