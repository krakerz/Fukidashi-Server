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
        if (result.w <= 0 || result.h <= 0) return OverlayResult(partial = result.partial)

        val rendered = result.rendered.associateBy { it.id }
        val patches = result.patches.associateBy { it.id }
        val payload = ByteArrayOutputStream()

        fun blob(bytes: ByteArray): BlobRef {
            val ref = BlobRef(offset = payload.size().toLong(), length = bytes.size)
            payload.write(bytes)
            return ref
        }

        val boxes = result.regions.flatMap { region ->
            if (region.box.size < 4) return@flatMap emptyList()
            val translated = region.translated?.takeIf { it.isNotBlank() }
            if (region.text.isBlank() && translated == null) return@flatMap emptyList()

            val rect = rectOf(region.box, result.w, result.h)
            val typeset = if (cfg.look == Look.SERVER) rendered[region.id]?.decodedPng() else null
            val validParts = if (translated != null && typeset == null) {
                region.parts?.filter { it.box.size >= 4 && it.box[2] > it.box[0] && it.box[3] > it.box[1] }.orEmpty()
            } else {
                emptyList()
            }

            if (validParts.size >= 2) {
                var firstPatch: BlobRef? = null
                var firstPatchRect: NormalizedRect? = null
                val clean = if (cfg.cleanPatches) patches[region.id]?.decodedPng() else null
                if (clean != null) {
                    firstPatch = blob(clean.second)
                    firstPatchRect = rectOf(clean.first, result.w, result.h)
                } else if (cfg.eraseText) {
                    encodeMask(region, masks)?.let { alphaPng ->
                        firstPatch = blob(alphaPng)
                        firstPatchRect = rect
                    }
                }
                return@flatMap validParts.mapIndexed { idx, part ->
                    val partArea = widenWithOutline(part.box, part.outline, region.vertical, result.w)
                    OverlayBox(
                        id = "$pageKey:fk:${region.id}:$idx",
                        rect = rectOf(partArea, result.w, result.h),
                        originalText = if (idx == 0) region.text else "",
                        translatedText = part.text,
                        patch = if (idx == 0) firstPatch else null,
                        patchRect = if (idx == 0) firstPatchRect else null,
                        style = BoxTextStyle(
                            vertical = false,
                            backgroundColor = if (idx > 0 && firstPatch != null) 0 else null,
                        ),
                    )
                }
            }

            // A translation gets more room than the narrow column of vertical Japanese: the bubble, else a widened box.
            val textArea = if (translated == null) null else translationArea(region, result.w, result.h)?.let { rectOf(it, result.w, result.h) }
            var patch: BlobRef? = null
            var patchRect: NormalizedRect? = null
            var mask: BlobRef? = null
            // Vertical only for the original CJK text (OCR-only); the host would stack a translation letter by letter.
            val vertical = region.vertical && translated == null
            var style = BoxTextStyle(vertical = vertical)
            var boxRect = textArea ?: rect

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

            listOf(
                OverlayBox(
                    id = "$pageKey:fk:${region.id}",
                    rect = boxRect,
                    originalText = region.text,
                    translatedText = translated,
                    mask = mask,
                    patch = patch,
                    patchRect = patchRect,
                    style = style,
                ),
            )
        }

        val bytes = payload.toByteArray()
        return OverlayResult(boxes = boxes, payload = bytes.takeIf { it.isNotEmpty() }, partial = result.partial)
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
     * The pixel box a translation is laid out in: the server's inscribed `bubble` (united with
     * [Region.box] and widened inside `outline` when vertical), else `room` (united with `box`),
     * else the text box widened around its centre up to [ART_MAX_FACTOR]× toward [MIN_ASPECT].
     * Null when the text box is already wide enough.
     */
    internal fun translationArea(region: Region, w: Int, h: Int): List<Int>? {
        val (l, t, r, b) = region.box
        validRect(region.bubble)?.let { bubble ->
            val united = listOf(minOf(bubble[0], l), minOf(bubble[1], t), maxOf(bubble[2], r), maxOf(bubble[3], b))
            return widenWithOutline(united, region.outline, region.vertical, w)
        }
        validRect(region.room)?.let { room ->
            return listOf(minOf(room[0], l), minOf(room[1], t), maxOf(room[2], r), maxOf(room[3], b))
        }
        val boxW = r - l
        val targetW = ((b - t) * MIN_ASPECT).toInt()
        if (boxW >= targetW) return null
        val widenedW = minOf(targetW, (boxW * ART_MAX_FACTOR).toInt()).coerceAtMost(w)
        if (widenedW <= boxW) return null
        val left = ((l + r) / 2 - widenedW / 2).coerceIn(0, (w - widenedW).coerceAtLeast(0))
        return listOf(left, t, left + widenedW, b)
    }

    /** Widens a narrow vertical [bubble] horizontally toward [MIN_ASPECT], clamped inside inset [outline]. */
    internal fun widenWithOutline(bubble: List<Int>, outline: List<Int>?, vertical: Boolean, w: Int): List<Int> {
        val (initL, initT, initR, initB) = bubble
        val initW = initR - initL
        val targetW = ((initB - initT) * MIN_ASPECT).toInt()
        if (!vertical || initW >= targetW) return bubble
        val out = validRect(outline) ?: return bubble
        val dx = ((out[2] - out[0]) * OUTLINE_INSET).toInt()
        val maxL = (out[0] + dx).coerceAtMost(initL).coerceAtLeast(0)
        val maxR = (out[2] - dx).coerceAtLeast(initR).coerceAtMost(w)
        val avail = (maxR - maxL).coerceAtLeast(0)
        val newW = targetW.coerceAtMost(avail).coerceAtLeast(initW.coerceAtMost(avail))
        if (newW <= initW) return bubble
        val center = (initL + initR) / 2
        val newL = (center - newW / 2).coerceIn(maxL, maxR - newW)
        return listOf(newL, initT, newL + newW, initB)
    }

    private fun validRect(rect: List<Int>?): List<Int>? = rect?.takeIf { it.size >= 4 && it[2] > it[0] && it[3] > it[1] }

    /** Per-side inset into a bubble's outer contour so widened text stays inside the bubble. */
    private const val OUTLINE_INSET = 0.06f

    /** Maximum widening multiplier over art when there is neither a bubble nor room. */
    private const val ART_MAX_FACTOR = 1.6f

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
