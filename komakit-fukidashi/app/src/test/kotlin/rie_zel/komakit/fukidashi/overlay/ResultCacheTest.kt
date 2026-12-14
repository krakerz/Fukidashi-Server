package rie_zel.komakit.fukidashi.overlay

import io.kotest.matchers.shouldBe
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.io.TempDir
import rie_zel.komakit.fukidashi.api.ImageTranslateResult
import rie_zel.komakit.fukidashi.api.Region
import rie_zel.komakit.plugin.api.model.OverlayResult
import java.io.File

class ResultCacheTest {

    @TempDir
    lateinit var dir: File

    private fun response(text: String) = ImageTranslateResult(w = 10, h = 20, regions = listOf(Region(1, listOf(0, 0, 5, 5), text = text, translated = "t")))

    private val rebuild = { r: ImageTranslateResult -> CachedPage(OverlayResult(), r.regions.single().text) }

    @Test
    fun `round trips through a fresh cache over the same folder`() {
        ResultCache(dir).put("k", response("hello"), CachedPage(OverlayResult(), "hello"))
        ResultCache(dir).get("k", rebuild)?.sourceText shouldBe "hello"
    }

    @Test
    fun `a miss returns null and a corrupt file is dropped`() {
        val cache = ResultCache(dir)
        cache.get("none", rebuild) shouldBe null
        cache.put("k", response("a"), CachedPage(OverlayResult(), "a"))
        dir.listFiles { f -> f.name.endsWith(".json") }!!.single().writeText("{not json")
        ResultCache(dir).get("k", rebuild) shouldBe null
        dir.listFiles { f -> f.name.endsWith(".json") }!!.size shouldBe 0
    }

    @Test
    fun `memory keeps only the newest entries`() {
        val cache = ResultCache(dir, memEntries = 2)
        for (k in listOf("a", "b", "c")) cache.put(k, response(k), CachedPage(OverlayResult(), k))
        // Remove every file: only memory can answer now.
        dir.listFiles()!!.forEach { it.delete() }
        cache.get("a", rebuild) shouldBe null
        cache.get("b", rebuild)?.sourceText shouldBe "b"
        cache.get("c", rebuild)?.sourceText shouldBe "c"
    }

    @Test
    fun `the disk trims files over the cap`() {
        ResultCache(dir).put("probe", response("x"), CachedPage(OverlayResult(), "x"))
        val size = dir.listFiles { f -> f.name.endsWith(".json") }!!.single().length()
        dir.listFiles()!!.forEach { it.delete() }

        val cap = size * 2 + size / 2
        val cache = ResultCache(dir, maxBytes = cap)
        for (k in listOf("a", "b", "c", "d")) cache.put(k, response("x"), CachedPage(OverlayResult(), k))

        val files = dir.listFiles { f -> f.name.endsWith(".json") }!!
        (files.size in 1..2) shouldBe true
        (files.sumOf { it.length() } <= cap) shouldBe true
    }

    @Test
    fun `clear empties both memory and disk files`() {
        val cache = ResultCache(dir)
        cache.put("a", response("a"), CachedPage(OverlayResult(), "a"))
        cache.put("b", response("b"), CachedPage(OverlayResult(), "b"))
        dir.listFiles { f -> f.name.endsWith(".json") }!!.size shouldBe 2

        cache.clear()
        dir.listFiles { f -> f.name.endsWith(".json") }!!.size shouldBe 0
        cache.get("a", rebuild) shouldBe null
        cache.get("b", rebuild) shouldBe null

        ResultCache(File(dir, "missing")).clear()
    }

    @Test
    fun `evict drops one key from memory and disk without touching others`() {
        val cache = ResultCache(dir)
        cache.put("a", response("a"), CachedPage(OverlayResult(), "a"))
        cache.put("b", response("b"), CachedPage(OverlayResult(), "b"))

        cache.evict("a")
        cache.get("a", rebuild) shouldBe null
        ResultCache(dir).get("a", rebuild) shouldBe null
        cache.get("b", rebuild)?.sourceText shouldBe "b"
    }
}
