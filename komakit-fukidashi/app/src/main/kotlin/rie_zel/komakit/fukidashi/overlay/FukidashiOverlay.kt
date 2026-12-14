package rie_zel.komakit.fukidashi.overlay

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import rie_zel.komakit.fukidashi.ChapterSessionTracker
import rie_zel.komakit.fukidashi.FukidashiConfig
import rie_zel.komakit.fukidashi.Look
import rie_zel.komakit.fukidashi.api.FukidashiApi
import rie_zel.komakit.fukidashi.api.FukidashiException
import rie_zel.komakit.fukidashi.api.Health
import rie_zel.komakit.fukidashi.api.ImageTranslateResult
import rie_zel.komakit.plugin.api.capability.ReaderOverlayPlugin
import rie_zel.komakit.plugin.api.model.OverlayResult
import rie_zel.komakit.plugin.api.model.PageContext
import rie_zel.komakit.plugin.api.model.PageImage
import java.io.ByteArrayOutputStream
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference

/** Sends each page to the server and returns the boxes; results are cached by image bytes and settings. */
class FukidashiOverlay(
    private val configRef: AtomicReference<FukidashiConfig>,
    private val paused: AtomicBoolean,
    private val client: FukidashiApi,
    private val cache: ResultCache,
    private val sourceTexts: SourceTextMemory,
    private val masks: MaskEncoder,
    private val sessionTracker: ChapterSessionTracker? = null,
    private val clock: () -> Long = System::currentTimeMillis,
) : ReaderOverlayPlugin {

    private data class CachedHealth(val health: Health, val fetchedAtMs: Long)

    private val healthCache = ConcurrentHashMap<String, CachedHealth>()
    private val lastVersions = ConcurrentHashMap<String, String>()

    /** Forces the next page check to fetch fresh server health/versions. */
    fun invalidateHealth() {
        healthCache.clear()
    }

    override suspend fun processPage(page: PageContext, image: PageImage): OverlayResult {
        if (paused.get()) return OverlayResult()
        val tracker = sessionTracker
        return if (tracker != null) {
            tracker.withChapter(page.chapterId) { processPageInner(page, image) }
        } else {
            processPageInner(page, image)
        }
    }

    private suspend fun processPageInner(page: PageContext, image: PageImage): OverlayResult {
        val cfg = configRef.get()
        if (cfg.serverUrl.isBlank()) {
            throw FukidashiException("Set the Fukidashi Server address in the plugin settings")
        }

        var bytes = image.open().use { it.readBytes() }
        var mime = image.mimeType
        if (bytes.size > MAX_UPLOAD_BYTES) {
            bytes = shrink(bytes)
            mime = "image/jpeg"
        }

        val cachedHealth = healthCache[cfg.serverUrl]?.takeIf { clock() - it.fetchedAtMs < HEALTH_TTL_MS }
        var health: Health? = cachedHealth?.health
        var healthError: FukidashiException? = null
        if (health == null) {
            try {
                health = client.health(cfg.serverUrl).also {
                    healthCache[cfg.serverUrl] = CachedHealth(it, clock())
                    lastVersions[cfg.serverUrl] = it.versionKey()
                }
            } catch (e: FukidashiException) {
                healthError = e
            }
        }

        val versionSegment = health?.versionKey() ?: lastVersions[cfg.serverUrl]
        // CACHE_FORMAT changes whenever ImageTranslateResult gains fields, so older entries are not reused.
        val base = "$CACHE_FORMAT|${ResultCache.sha256Hex(bytes)}|${cfg.cacheKey()}"
        val keyBase = if (versionSegment != null) "$base|$versionSegment" else base
        val rebuild = { result: ImageTranslateResult -> pageOf(page, result, cfg) }
        if (page.forceRefresh) {
            cache.evict("$keyBase|$MODE_TRANSLATE")
            cache.evict("$keyBase|$MODE_OCR")
        } else {
            cache.get("$keyBase|$MODE_TRANSLATE", rebuild)?.let { return remember(page, it) }
        }

        if (health == null) {
            if (!page.forceRefresh) {
                cache.get("$keyBase|$MODE_OCR", rebuild)?.let { return remember(page, it) }
            }
            throw healthError!!
        }

        val translate = health.imageTranslate
        if (!translate && !page.forceRefresh) {
            cache.get("$keyBase|$MODE_OCR", rebuild)?.let { return remember(page, it) }
        }

        var cacheable = true
        val result = if (translate) {
            val wantRendered = cfg.look == Look.SERVER
            try {
                translate(page, cfg, bytes, mime, wantRendered)
            } catch (e: FukidashiException) {
                // The server has no inpainting, so no typeset crops: show host text, but do not cache that.
                if (!wantRendered || e.code != "render_unavailable") throw e
                cacheable = false
                translate(page, cfg, bytes, mime, false)
            }
        } else {
            val ocr = client.ocrImage(cfg.serverUrl, bytes, mime)
            ocr.error?.let { throw FukidashiException(it) }
            OverlayMapper.fromOcr(ocr)
        }

        val mapped = pageOf(page, result, cfg)
        if (cacheable && !result.partial) {
            cache.put("$keyBase|${if (translate) MODE_TRANSLATE else MODE_OCR}", result, mapped)
        }
        return remember(page, mapped)
    }

    private suspend fun translate(
        page: PageContext,
        cfg: FukidashiConfig,
        bytes: ByteArray,
        mime: String?,
        rendered: Boolean,
    ): ImageTranslateResult {
        val context = if (page.pageIndex > 0) sourceTexts.get("${page.chapterId}:${page.pageIndex - 1}") else null
        return client.translateImage(
            baseUrl = cfg.serverUrl,
            bytes = bytes,
            mime = mime,
            profile = cfg.renderProfileJson(),
            clean = cfg.cleanPatches,
            rendered = rendered,
            context = context,
            deadline = clock() + DEADLINE_MS,
            force = page.forceRefresh,
        )
    }

    private fun pageOf(page: PageContext, result: ImageTranslateResult, cfg: FukidashiConfig) = CachedPage(OverlayMapper.map(page.pageKey, result, cfg, masks), OverlayMapper.sourceText(result))

    /** Every success, cache hits included, feeds the context of the next page. */
    private fun remember(page: PageContext, cached: CachedPage): OverlayResult {
        sourceTexts.put(page.pageKey, cached.sourceText)
        return cached.overlay
    }

    /** Re-encodes as JPEG q90, halving the size until it fits the server's upload limit. */
    private fun shrink(bytes: ByteArray): ByteArray {
        var sample = 2
        while (sample <= MAX_SAMPLE) {
            val options = BitmapFactory.Options().apply { inSampleSize = sample }
            val bitmap = BitmapFactory.decodeByteArray(bytes, 0, bytes.size, options)
                ?: throw FukidashiException("The page image cannot be decoded")
            try {
                val out = ByteArrayOutputStream()
                bitmap.compress(Bitmap.CompressFormat.JPEG, JPEG_QUALITY, out)
                if (out.size() <= MAX_UPLOAD_BYTES) return out.toByteArray()
            } finally {
                bitmap.recycle()
            }
            sample *= 2
        }
        throw FukidashiException("The page image is too large to send")
    }

    private fun Health.versionKey(): String = "$ocrVersion.$inpaintVersion.$renderVersion.$typesetterVersion.$translateVersion"

    private companion object {
        const val MAX_UPLOAD_BYTES = 24 * 1024 * 1024
        const val MAX_SAMPLE = 32
        const val JPEG_QUALITY = 90
        const val DEADLINE_MS = 55_000L
        const val HEALTH_TTL_MS = 5 * 60 * 1000L
        const val MODE_TRANSLATE = "t"

        /** v3: regions carry `outline`, `room`, `parts`; key includes server versions. */
        const val CACHE_FORMAT = "v3"
        const val MODE_OCR = "o"
    }
}
