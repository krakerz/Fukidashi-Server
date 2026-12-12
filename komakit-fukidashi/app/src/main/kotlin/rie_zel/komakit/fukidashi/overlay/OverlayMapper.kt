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
            // A translation gets more room than the narrow column of vertical Japanese: the bubble, else a widened box.
            val textArea = if (translated == null) null else translationArea(region, result.w, result.h)?.let { rectOf(it, result.w, result.h) }
            var patch: BlobRef? = null
            var patchRect: NormalizedRect? = null
            var mask: BlobRef? = null
            // Vertical only for the original CJK text (OCR-only); the host would stack a translation letter by letter.
            val vertical = region.vertical && translated == null
            var style = BoxTextStyle(vertical = vertical)
            var boxRect = textArea ?: rect

            val typeset = if (cfg.look == Look.SERVER) rendered[region.id]?.decodedPng() else null
            if (typeset != null) {
                patch = blob(typeset.second)
                patchRect = rectOf(typeset.first, result.w, result.h)
                boxRect = patchRect
                style = BoxTextStyle(vertical = vertical, drawText = false)
            } else {
                val clean = if (cfg.cleanPatches) patches[region.id]?.decodedPng() else null
                if (clean != null) {
                    patch = blob(clean.second)
                    patchRect = rectOf(clean.first, result.w, result.h)
                } else if (cfg.eraseText) {
                    encodeMask(region, masks)?.let { alphaPng ->
                        if (textArea != null) {
                            // The box is the bubble now, but the mask fits the text: send it as a patch at the text box.
                            patch = blob(alphaPng)
                            patchRect = rect
                        } else {
                            mask = blob(alphaPng)
                        }
                    }
                }
            }

            OverlayBox(
                id = "$pageKey:fk:${region.id}",
                rect = boxRect,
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

    /**
     * The pixel box a translation is laid out in: the detected bubble inset ~15% per side
     * (ellipse-inscribed, never smaller than the text box) when it holds the text box, else the
     * text box widened around its centre to at least [MIN_ASPECT] of its height (inside the page).
     * Null when the text box is already wide enough.
     */
    internal fun translationArea(region: Region, w: Int, h: Int): List<Int>? {
        val (l, t, r, b) = region.box
        region.bubble?.takeIf { it.size >= 4 && it[2] > it[0] && it[3] > it[1] }?.let { bubble ->
            val bw = bubble[2] - bubble[0]
            val bh = bubble[3] - bubble[1]
            if (bw >= r - l && bh >= b - t) {
                val dx = (bw * BUBBLE_INSET).toInt()
                val dy = (bh * BUBBLE_INSET).toInt()
                return listOf(
                    (bubble[0] + dx).coerceAtMost(l),
                    (bubble[1] + dy).coerceAtMost(t),
                    (bubble[2] - dx).coerceAtLeast(r),
                    (bubble[3] - dy).coerceAtLeast(b),
                )
            }
        }
        val minWidth = ((b - t) * MIN_ASPECT).toInt().coerceAtMost(w)
        if (r - l >= minWidth) return null
        val left = ((l + r) / 2 - minWidth / 2).coerceIn(0, w - minWidth)
        return listOf(left, t, left + minWidth, b)
    }

    /** Per-side inset into a bubble's bounding box so text stays inside the inscribed oval. */
    private const val BUBBLE_INSET = 0.15f

    /** A translation box is widened to at least this width : height. */
    private const val MIN_ASPECT = 0.75f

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
