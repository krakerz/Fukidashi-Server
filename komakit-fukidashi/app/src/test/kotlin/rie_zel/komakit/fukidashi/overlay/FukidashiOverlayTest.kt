package rie_zel.komakit.fukidashi.overlay

import io.kotest.assertions.throwables.shouldThrow
import io.kotest.matchers.shouldBe
import kotlinx.coroutines.test.runTest
import kotlinx.serialization.json.JsonObject
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.io.TempDir
import rie_zel.komakit.fukidashi.FukidashiConfig
import rie_zel.komakit.fukidashi.Look
import rie_zel.komakit.fukidashi.api.FukidashiApi
import rie_zel.komakit.fukidashi.api.FukidashiException
import rie_zel.komakit.fukidashi.api.Health
import rie_zel.komakit.fukidashi.api.ImageTranslateResult
import rie_zel.komakit.fukidashi.api.PageResult
import rie_zel.komakit.fukidashi.api.Region
import rie_zel.komakit.plugin.api.ProvisionalPluginApi
import rie_zel.komakit.plugin.api.model.ContentType
import rie_zel.komakit.plugin.api.model.OverlayResult
import rie_zel.komakit.plugin.api.model.PageContext
import rie_zel.komakit.plugin.api.model.PageImage
import java.io.ByteArrayInputStream
import java.io.File
import java.io.InputStream
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference

class FukidashiOverlayTest {

    @TempDir
    lateinit var dir: File

    private class FakeApi : FukidashiApi {
        var health = Health(imageTranslate = true)
        var healthCalls = 0
        var healthError: FukidashiException? = null
        var translateCalls = 0
        var ocrCalls = 0
        val contexts = mutableListOf<String?>()
        val renderedFlags = mutableListOf<Boolean>()
        val forceFlags = mutableListOf<Boolean>()
        var failRenderedWith: FukidashiException? = null

        override suspend fun health(baseUrl: String): Health {
            healthCalls++
            healthError?.let { throw it }
            return health
        }

        override suspend fun ocrImage(baseUrl: String, bytes: ByteArray, mime: String?): PageResult {
            ocrCalls++
            return PageResult(w = 100, h = 100, regions = listOf(Region(1, listOf(0, 0, 10, 10), text = "ocr ${bytes[0]}")))
        }

        override suspend fun translateImage(
            baseUrl: String,
            bytes: ByteArray,
            mime: String?,
            profile: JsonObject?,
            clean: Boolean,
            rendered: Boolean,
            context: String?,
            deadline: Long,
            force: Boolean,
        ): ImageTranslateResult {
            translateCalls++
            contexts += context
            renderedFlags += rendered
            forceFlags += force
            if (rendered) failRenderedWith?.let { throw it }
            return ImageTranslateResult(
                w = 100,
                h = 100,
                regions = listOf(Region(1, listOf(0, 0, 10, 10), text = "src ${bytes[0]}", translated = "tr ${bytes[0]}")),
            )
        }
    }

    private class Bytes(private val data: ByteArray) : PageImage {
        override val mimeType = "image/png"

        override fun open(): InputStream = ByteArrayInputStream(data)
    }

    private val api = FakeApi()
    private val paused = AtomicBoolean(false)
    private val config = AtomicReference(FukidashiConfig(serverUrl = "http://server"))
    private val memory = SourceTextMemory(64)
    private var now = 1_000_000L

    @OptIn(ProvisionalPluginApi::class)
    private fun overlay() = FukidashiOverlay(config, paused, api, ResultCache(dir), memory, MaskEncoder { null }) { now }

    private fun ctx(index: Int, chapter: Long = 5) = PageContext(ContentType.MANGA, 1, chapter, 3, index)

    private suspend fun FukidashiOverlay.run(index: Int, marker: Byte = index.toByte(), chapter: Long = 5) = processPage(ctx(index, chapter), Bytes(byteArrayOf(marker)))

    @Test
    fun `a page sends the previous page's source text as context`() = runTest {
        val overlay = overlay()
        overlay.run(2)
        overlay.run(3)
        api.contexts shouldBe listOf(null, "src 2")
    }

    @Test
    fun `the first page and an unknown previous page send no context`() = runTest {
        val overlay = overlay()
        overlay.run(0)
        overlay.run(7)
        overlay.run(3, chapter = 9)
        api.contexts shouldBe listOf(null, null, null)
    }

    @Test
    fun `context also fills from cache hits`() = runTest {
        val overlay = overlay()
        overlay.run(1, marker = 11)
        overlay.run(2, marker = 12)
        // Same bytes as page 1 again, now at index 5: a cache hit, which still records its text.
        overlay.run(5, marker = 11)
        overlay.run(6, marker = 13)
        api.translateCalls shouldBe 3
        api.contexts.last() shouldBe "src 11"
    }

    @Test
    fun `paused returns an empty result without calling the server`() = runTest {
        paused.set(true)
        overlay().run(1) shouldBe OverlayResult()
        api.translateCalls shouldBe 0
        api.ocrCalls shouldBe 0
    }

    @Test
    fun `a blank server address is an error`() = runTest {
        config.set(FukidashiConfig())
        shouldThrow<FukidashiException> { overlay().run(1) }
    }

    @Test
    fun `the same bytes and settings are served from the cache`() = runTest {
        val overlay = overlay()
        val first = overlay.run(1, marker = 4)
        val second = overlay.run(1, marker = 4)
        second shouldBe first
        api.translateCalls shouldBe 1
        config.set(config.get().copy(targetLang = "de"))
        overlay.run(1, marker = 4)
        api.translateCalls shouldBe 2
    }

    @Test
    fun `a server without image translation gives OCR-only boxes`() = runTest {
        api.health = Health(imageTranslate = false)
        val out = overlay().run(1, marker = 8)
        api.ocrCalls shouldBe 1
        api.translateCalls shouldBe 0
        out.boxes.single().translatedText shouldBe null
        out.boxes.single().originalText shouldBe "ocr 8"
    }

    @Test
    fun `without server inpainting the host text is shown and not cached`() = runTest {
        config.set(config.get().copy(look = Look.SERVER))
        api.failRenderedWith = FukidashiException("no inpainting", "render_unavailable")
        val overlay = overlay()
        overlay.run(1, marker = 2).boxes.single().style.drawText shouldBe true
        api.renderedFlags shouldBe listOf(true, false)
        overlay.run(1, marker = 2)
        api.translateCalls shouldBe 4
    }

    @Test
    fun `within health TTL health is not called redundantly on every page`() = runTest {
        val overlay = overlay()
        overlay.run(1, marker = 1)
        overlay.run(2, marker = 2)
        overlay.run(1, marker = 1)
        api.healthCalls shouldBe 1

        now += 6 * 60 * 1000L
        overlay.run(3, marker = 3)
        api.healthCalls shouldBe 2
    }

    @Test
    fun `changing any server version in health after TTL or invalidateHealth misses the old cache`() = runTest {
        val overlay = overlay()
        overlay.run(1, marker = 5)
        api.translateCalls shouldBe 1

        api.health = api.health.copy(translateVersion = 2)
        overlay.invalidateHealth()
        overlay.run(1, marker = 5)
        api.translateCalls shouldBe 2

        now += 6 * 60 * 1000L
        api.health = api.health.copy(ocrVersion = 9)
        overlay.run(1, marker = 5)
        api.translateCalls shouldBe 3
    }

    @Test
    fun `falls back to last known version key when health fails`() = runTest {
        val overlay = overlay()
        val first = overlay.run(1, marker = 7)
        api.translateCalls shouldBe 1

        now += 6 * 60 * 1000L
        api.healthError = FukidashiException("offline")
        overlay.run(1, marker = 7) shouldBe first
        api.translateCalls shouldBe 1

        shouldThrow<FukidashiException> { overlay.run(2, marker = 8) }
    }

    @Test
    fun `forceRefresh bypasses local cache and passes force to the server`() = runTest {
        val overlay = overlay()
        overlay.run(1, marker = 4)
        api.translateCalls shouldBe 1
        api.forceFlags shouldBe listOf(false)

        overlay.processPage(ctx(1).copy(forceRefresh = true), Bytes(byteArrayOf(4)))
        api.translateCalls shouldBe 2
        api.forceFlags shouldBe listOf(false, true)

        overlay.run(1, marker = 4)
        api.translateCalls shouldBe 2
    }
}
