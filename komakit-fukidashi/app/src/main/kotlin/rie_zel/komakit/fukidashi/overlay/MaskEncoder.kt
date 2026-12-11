package rie_zel.komakit.fukidashi.overlay

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import java.io.ByteArrayOutputStream

/** Turns the server's text-pixel mask into what the host draws. */
fun interface MaskEncoder {
    /** [greyPng]: 8-bit grayscale PNG, 255 = text. Returns null when it cannot be decoded. */
    fun toAlphaPng(greyPng: ByteArray): ByteArray?
}

/**
 * The host paints the mask in the box's background colour and only looks at its alpha, so the
 * result is a white bitmap whose alpha is the grey value.
 */
class AndroidMaskEncoder : MaskEncoder {
    override fun toAlphaPng(greyPng: ByteArray): ByteArray? {
        val grey = BitmapFactory.decodeByteArray(greyPng, 0, greyPng.size) ?: return null
        var alpha: Bitmap? = null
        try {
            val w = grey.width
            val h = grey.height
            val pixels = IntArray(w * h)
            grey.getPixels(pixels, 0, w, 0, 0, w, h)
            for (i in pixels.indices) {
                pixels[i] = ((pixels[i] and 0xFF) shl 24) or 0x00FFFFFF
            }
            alpha = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
            alpha.setPixels(pixels, 0, w, 0, 0, w, h)
            val out = ByteArrayOutputStream()
            return if (alpha.compress(Bitmap.CompressFormat.PNG, 100, out)) out.toByteArray() else null
        } finally {
            grey.recycle()
            alpha?.recycle()
        }
    }
}
