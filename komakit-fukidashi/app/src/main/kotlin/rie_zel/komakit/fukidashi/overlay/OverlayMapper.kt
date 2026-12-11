package rie_zel.komakit.fukidashi.overlay

import rie_zel.komakit.fukidashi.FukidashiConfig
import rie_zel.komakit.fukidashi.Look
import rie_zel.komakit.fukidashi.api.FukidashiException
import rie_zel.komakit.fukidashi.api.ImageCrop
import rie_zel.komakit.fukidashi.api.ImageTranslateResult
import rie_zel.komakit.fukidashi.api.PageResult
import rie_zel.komakit.fukidashi.api.Region
import rie_zel.komakit.plugin.api.model.BlobRef
import rie_zel.komakit.plugin.api.model.BoxTextStyle
import rie_zel.komakit.plugin.api.model.NormalizedRect
import rie_zel.komakit.plugin.api.model.OverlayBox
import rie_zel.komakit.plugin.api.model.OverlayResult
import java.io.ByteArrayOutputStream
import java.util.Base64

/** Maps a server answer to the host's overlay boxes; pure JVM apart from the injected [MaskEncoder]. */
object OverlayMapper {

    fun map(pageKey: String, result: ImageTranslateResult, cfg: FukidashiConfig, masks: MaskEncoder): OverlayResult {
        result.error?.let { throw FukidashiException(it) }
        if (result.w <= 0 || result.h <= 0) return OverlayResult()

        val rendered = result.rendered.associateBy { it.id }
        val patches = result.patches.associateBy { it.id }
        val payload = ByteArrayOutputStream()

        fun blob(bytes: ByteArray): BlobRef {
            val ref = BlobRef(offset = payload.size().toLong(), length = bytes.size)
            payload.write(bytes)
            return ref
        }

        val boxes = result.regions.mapNotNull { region ->
            if (region.box.size < 4) return@mapNotNull null
            val translated = region.translated?.takeIf { it.isNotBlank() }
            if (region.text.isBlank() && translated == null) return@mapNotNull null

            val rect = rectOf(region.box, result.w, result.h)
            var patch: BlobRef? = null
            var patchRect: NormalizedRect? = null
            var mask: BlobRef? = null
            var style = BoxTextStyle(vertical = region.vertical)

            val typeset = if (cfg.look == Look.SERVER) rendered[region.id]?.decodedPng() else null
            if (typeset != null) {
                patch = blob(typeset.second)
                patchRect = rectOf(typeset.first, result.w, result.h)
                style = BoxTextStyle(vertical = region.vertical, drawText = false)
            } else {
                val clean = if (cfg.cleanPatches) patches[region.id]?.decodedPng() else null
                if (clean != null) {
                    patch = blob(clean.second)
                    patchRect = rectOf(clean.first, result.w, result.h)
                } else if (cfg.eraseText) {
                    encodeMask(region, masks)?.let { mask = blob(it) }
                }
            }

            OverlayBox(
                id = "$pageKey:fk:${region.id}",
                rect = rect,
                originalText = region.text,
                translatedText = translated,
                mask = mask,
                patch = patch,
                patchRect = patchRect,
                style = style,
            )
        }

        val bytes = payload.toByteArray()
        return OverlayResult(boxes = boxes, payload = bytes.takeIf { it.isNotEmpty() })
    }

    /** OCR-only answer: boxes with the original text and no translation. */
    fun map(pageKey: String, result: PageResult, cfg: FukidashiConfig, masks: MaskEncoder): OverlayResult {
        result.error?.let { throw FukidashiException(it) }
        return map(pageKey, fromOcr(result), cfg, masks)
    }

    /** The region texts in reading order, one per line: what the next page gets as context. */
    fun sourceText(result: ImageTranslateResult): String = result.regions.sortedBy { it.id }.map { it.text.trim() }.filter { it.isNotEmpty() }.joinToString("\n")

    /** An OCR-only page in the shape of a translation answer, so one cache format serves both. */
    fun fromOcr(result: PageResult): ImageTranslateResult = ImageTranslateResult(w = result.w, h = result.h, regions = result.regions.map { it.copy(translated = null) })

    private fun rectOf(box: List<Int>, w: Int, h: Int): NormalizedRect = NormalizedRect.of(box[0].toFloat() / w, box[1].toFloat() / h, box[2].toFloat() / w, box[3].toFloat() / h)

    /** The crop's box and PNG bytes, or null when the entry is unusable. */
    private fun ImageCrop.decodedPng(): Pair<List<Int>, ByteArray>? {
        if (box.size < 4 || png.isEmpty()) return null
        val bytes = runCatching { Base64.getDecoder().decode(png) }.getOrNull() ?: return null
        return if (bytes.isEmpty()) null else box to bytes
    }

    private fun encodeMask(region: Region, masks: MaskEncoder): ByteArray? {
        val png = region.mask?.png?.takeIf { it.isNotEmpty() } ?: return null
        val grey = runCatching { Base64.getDecoder().decode(png) }.getOrNull() ?: return null
        return masks.toAlphaPng(grey)
    }
}
