package rie_zel.komakit.fukidashi.overlay

import rie_zel.komakit.plugin.api.PluginImageFormat
import rie_zel.komakit.plugin.api.PluginImages
import rie_zel.komakit.plugin.api.ProvisionalPluginApi

/** Turns the server's text-pixel mask into what the host draws. */
fun interface MaskEncoder {
    /** [greyPng]: 8-bit grayscale PNG, 255 = text. Returns null when it cannot be decoded. */
    fun toAlphaPng(greyPng: ByteArray): ByteArray?
}

/**
 * The host paints the mask in the box's background colour and only looks at its alpha, so the
 * result is a white bitmap whose alpha is the grey value.
 */
@OptIn(ProvisionalPluginApi::class)
class PluginMaskEncoder(private val images: PluginImages) : MaskEncoder {
    override fun toAlphaPng(greyPng: ByteArray): ByteArray? = images.decode(greyPng)?.use { grey ->
        val w = grey.width
        val h = grey.height
        val pixels = grey.pixels()
        for (i in pixels.indices) {
            pixels[i] = ((pixels[i] and 0xFF) shl 24) or 0x00FFFFFF
        }
        images.fromPixels(w, h, pixels).use { alpha ->
            alpha.encode(PluginImageFormat.PNG, 100)
        }
    }
}
