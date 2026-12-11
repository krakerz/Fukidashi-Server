package rie_zel.komakit.fukidashi.overlay

import io.kotest.assertions.throwables.shouldThrow
import io.kotest.matchers.floats.plusOrMinus
import io.kotest.matchers.shouldBe
import org.junit.jupiter.api.Test
import rie_zel.komakit.fukidashi.FukidashiConfig
import rie_zel.komakit.fukidashi.Look
import rie_zel.komakit.fukidashi.api.FukidashiException
import rie_zel.komakit.fukidashi.api.ImageCrop
import rie_zel.komakit.fukidashi.api.ImageTranslateResult
import rie_zel.komakit.fukidashi.api.PageResult
import rie_zel.komakit.fukidashi.api.Region
import rie_zel.komakit.fukidashi.api.RegionMask
import java.util.Base64

class OverlayMapperTest {

    private val masks = MaskEncoder { byteArrayOf(9, 9) }
    private val png = Base64.getEncoder().encodeToString(byteArrayOf(1, 2, 3))
    private val maskPng = Base64.getEncoder().encodeToString(byteArrayOf(7))

    private fun region(id: Int, box: List<Int> = listOf(100, 200, 300, 400), text: String = "原文", translated: String? = "Text", mask: Boolean = false) = Region(id, box, text = text, translated = translated, mask = if (mask) RegionMask(1, 1, maskPng) else null)

    private fun result(vararg regions: Region, patches: List<ImageCrop> = emptyList(), rendered: List<ImageCrop> = emptyList()) = ImageTranslateResult(w = 1000, h = 2000, regions = regions.toList(), patches = patches, rendered = rendered)

    private fun map(result: ImageTranslateResult, cfg: FukidashiConfig = FukidashiConfig()) = OverlayMapper.map("7:3", result, cfg, masks)

    @Test
    fun `normalises the box against the response size and sets the ids and texts`() {
        val out = map(result(region(2)))
        val box = out.boxes.single()
        box.id shouldBe "7:3:fk:2"
        box.rect.left shouldBe (0.1f plusOrMinus 1e-6f)
        box.rect.top shouldBe (0.1f plusOrMinus 1e-6f)
        box.rect.right shouldBe (0.3f plusOrMinus 1e-6f)
        box.rect.bottom shouldBe (0.2f plusOrMinus 1e-6f)
        box.originalText shouldBe "原文"
        box.translatedText shouldBe "Text"
    }

    @Test
    fun `a vertical region keeps its direction`() {
        val box = map(result(region(1).copy(vertical = true))).boxes.single()
        box.style.vertical shouldBe true
    }

    @Test
    fun `clamps a box that leaves the page`() {
        val box = map(result(region(1, box = listOf(-50, -10, 2000, 5000)))).boxes.single()
        box.rect.left shouldBe 0f
        box.rect.top shouldBe 0f
        box.rect.right shouldBe 1f
        box.rect.bottom shouldBe 1f
    }

    @Test
    fun `skips short boxes and regions without text`() {
        val out = map(
            result(
                region(1, box = listOf(1, 2, 3)),
                region(2, text = " ", translated = null),
                region(3, text = "", translated = "  "),
                region(4),
            ),
        )
        out.boxes.map { it.id } shouldBe listOf("7:3:fk:4")
    }

    @Test
    fun `server look with a crop shows the crop and no host text`() {
        val crop = ImageCrop(1, listOf(90, 190, 310, 410), png)
        val out = map(result(region(1, mask = true), rendered = listOf(crop)), FukidashiConfig(look = Look.SERVER))
        val box = out.boxes.single()
        box.style.drawText shouldBe false
        box.mask shouldBe null
        box.patch?.length shouldBe 3
        box.patchRect?.left shouldBe (0.09f plusOrMinus 1e-6f)
        box.translatedText shouldBe "Text"
        out.payload?.toList() shouldBe listOf<Byte>(1, 2, 3)
    }

    @Test
    fun `server look without a crop falls back to host text`() {
        val out = map(result(region(1, mask = true)), FukidashiConfig(look = Look.SERVER))
        val box = out.boxes.single()
        box.style.drawText shouldBe true
        box.mask?.length shouldBe 2
        box.patch shouldBe null
    }

    @Test
    fun `a crop is ignored in the host look`() {
        val crop = ImageCrop(1, listOf(90, 190, 310, 410), png)
        val box = map(result(region(1), rendered = listOf(crop))).boxes.single()
        box.patch shouldBe null
        box.style.drawText shouldBe true
    }

    @Test
    fun `a clean patch beats the mask`() {
        val patch = ImageCrop(1, listOf(100, 200, 300, 400), png)
        val box = map(result(region(1, mask = true), patches = listOf(patch))).boxes.single()
        box.patch?.length shouldBe 3
        box.mask shouldBe null
        box.style.drawText shouldBe true
    }

    @Test
    fun `the flags turn patches and masks off`() {
        val patch = ImageCrop(1, listOf(100, 200, 300, 400), png)
        val withPatch = result(region(1, mask = true), patches = listOf(patch))

        val noPatch = map(withPatch, FukidashiConfig(cleanPatches = false)).boxes.single()
        noPatch.patch shouldBe null
        noPatch.mask?.length shouldBe 2

        val none = map(withPatch, FukidashiConfig(cleanPatches = false, eraseText = false))
        none.boxes.single().mask shouldBe null
        none.payload shouldBe null
    }

    @Test
    fun `payload offsets are contiguous`() {
        val patch = ImageCrop(1, listOf(0, 0, 10, 10), png)
        val out = map(result(region(1), region(2, mask = true), region(3, mask = true), patches = listOf(patch)))
        val refs = out.boxes.mapNotNull { it.patch ?: it.mask }
        refs.map { it.offset } shouldBe listOf(0L, 3L, 5L)
        out.payload?.size shouldBe 7
    }

    @Test
    fun `an OCR-only page has no translation`() {
        val ocr = PageResult(w = 1000, h = 2000, regions = listOf(Region(1, listOf(0, 0, 100, 100), text = "abc")))
        val box = OverlayMapper.map("7:3", ocr, FukidashiConfig(), masks).boxes.single()
        box.originalText shouldBe "abc"
        box.translatedText shouldBe null
    }

    @Test
    fun `a page error throws`() {
        shouldThrow<FukidashiException> {
            OverlayMapper.map("7:3", PageResult(error = "unsupported_image"), FukidashiConfig(), masks)
        }
        shouldThrow<FukidashiException> {
            map(ImageTranslateResult(error = "boom"))
        }
    }

    @Test
    fun `an empty result has a null payload`() {
        val out = map(result())
        out.boxes shouldBe emptyList()
        out.payload shouldBe null
    }

    @Test
    fun `source text is in id order without blanks`() {
        OverlayMapper.sourceText(result(region(3, text = "c"), region(1, text = "a"), region(2, text = " "))) shouldBe "a\nc"
    }
}
