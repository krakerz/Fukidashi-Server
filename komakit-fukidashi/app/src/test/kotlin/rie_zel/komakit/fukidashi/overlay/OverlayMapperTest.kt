package rie_zel.komakit.fukidashi.overlay

import io.kotest.assertions.throwables.shouldThrow
import io.kotest.matchers.floats.plusOrMinus
import io.kotest.matchers.shouldBe
import io.kotest.matchers.shouldNotBe
import org.junit.jupiter.api.Test
import rie_zel.komakit.fukidashi.FukidashiConfig
import rie_zel.komakit.fukidashi.Look
import rie_zel.komakit.fukidashi.api.FukidashiException
import rie_zel.komakit.fukidashi.api.ImageCrop
import rie_zel.komakit.fukidashi.api.ImageTranslateResult
import rie_zel.komakit.fukidashi.api.PageResult
import rie_zel.komakit.fukidashi.api.Part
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
    fun `a vertical region keeps its direction only while it shows the original text`() {
        map(result(region(1, translated = null).copy(vertical = true))).boxes.single().style.vertical shouldBe true
        map(result(region(1).copy(vertical = true))).boxes.single().style.vertical shouldBe false
    }

    @Test
    fun `a translation uses the bubble without inset and moves the mask to a patch at the text box`() {
        val bubbled = region(1, box = listOf(200, 250, 300, 450), mask = true).copy(bubble = listOf(50, 100, 500, 600))
        val box = map(result(bubbled)).boxes.single()
        // Bubble [50, 100, 500, 600] used directly without 15% inset.
        box.rect.left shouldBe (0.05f plusOrMinus 1e-6f)
        box.rect.top shouldBe (0.05f plusOrMinus 1e-6f)
        box.rect.right shouldBe (0.5f plusOrMinus 1e-6f)
        box.rect.bottom shouldBe (0.3f plusOrMinus 1e-6f)
        box.mask shouldBe null
        box.patch shouldNotBe null
        box.patchRect!!.left shouldBe (0.2f plusOrMinus 1e-6f)
        box.patchRect!!.bottom shouldBe (0.225f plusOrMinus 1e-6f)
    }

    @Test
    fun `bubble united with text box never shrinks below the text box`() {
        val tight = region(1, box = listOf(100, 200, 300, 400)).copy(bubble = listOf(110, 210, 290, 390))
        OverlayMapper.translationArea(tight, 1000, 2000) shouldBe listOf(100, 200, 300, 400)
    }

    @Test
    fun `a narrow translation box without a bubble is widened around its centre up to 1_6x`() {
        // 40 x 400 column: 0.75 * 400 = 300, capped at 40 * 1.6 = 64, centred on x = 120 and x = 420.
        OverlayMapper.translationArea(region(1, box = listOf(100, 200, 140, 600)), 1000, 2000) shouldBe listOf(88, 200, 152, 600)
        OverlayMapper.translationArea(region(1, box = listOf(400, 200, 440, 600)), 1000, 2000) shouldBe listOf(388, 200, 452, 600)
        OverlayMapper.translationArea(region(1), 1000, 2000) shouldBe null
    }

    @Test
    fun `vertical bubble widens inside inset outline and caps at it`() {
        // Bubble 60 x 400 (target width 300), outline 200 wide -> 6% inset per side = 12 -> [212, 388] (width 176).
        val r = region(1, box = listOf(270, 200, 330, 600)).copy(
            vertical = true,
            bubble = listOf(270, 200, 330, 600),
            outline = listOf(200, 180, 400, 620),
        )
        OverlayMapper.translationArea(r, 1000, 2000) shouldBe listOf(212, 200, 388, 600)

        // Without outline, does not widen beyond bubble.
        OverlayMapper.translationArea(r.copy(outline = null), 1000, 2000) shouldBe listOf(270, 200, 330, 600)
    }

    @Test
    fun `room is returned when there is no bubble`() {
        val r = region(1, box = listOf(200, 200, 250, 500)).copy(room = listOf(150, 200, 350, 500))
        OverlayMapper.translationArea(r, 1000, 2000) shouldBe listOf(150, 200, 350, 500)
    }

    @Test
    fun `region with two parts emits two overlay boxes and attaches patch only to the first`() {
        val patch = ImageCrop(1, listOf(100, 200, 300, 600), png)
        val joined = region(1, box = listOf(100, 200, 300, 600), text = "原文", translated = "First Second").copy(
            vertical = true,
            parts = listOf(
                Part(box = listOf(100, 200, 160, 600), outline = listOf(50, 180, 250, 620), text = "First"),
                Part(box = listOf(220, 200, 300, 600), text = "Second"),
            ),
        )
        val out = map(result(joined, patches = listOf(patch)))
        out.boxes.size shouldBe 2
        out.boxes[0].id shouldBe "7:3:fk:1:0"
        out.boxes[0].translatedText shouldBe "First"
        out.boxes[0].patch?.length shouldBe 3
        out.boxes[0].patchRect shouldNotBe null
        out.boxes[0].style.backgroundColor shouldBe null
        out.boxes[1].id shouldBe "7:3:fk:1:1"
        out.boxes[1].translatedText shouldBe "Second"
        out.boxes[1].patch shouldBe null
        out.boxes[1].patchRect shouldBe null
        out.boxes[1].style.backgroundColor shouldBe 0
    }

    @Test
    fun `server look still emits one rendered box even when parts are present`() {
        val crop = ImageCrop(1, listOf(90, 190, 310, 410), png)
        val joined = region(1, box = listOf(100, 200, 300, 400)).copy(
            parts = listOf(
                Part(box = listOf(100, 200, 180, 400), text = "A"),
                Part(box = listOf(200, 200, 300, 400), text = "B"),
            ),
        )
        val out = map(result(joined, rendered = listOf(crop)), FukidashiConfig(look = Look.SERVER))
        val box = out.boxes.single()
        box.id shouldBe "7:3:fk:1"
        box.style.drawText shouldBe false
        box.patch?.length shouldBe 3
    }

    @Test
    fun `original text keeps its own box even with a bubble`() {
        val box = map(result(region(1, translated = null, mask = true).copy(bubble = listOf(50, 100, 500, 600)))).boxes.single()
        box.rect.left shouldBe (0.1f plusOrMinus 1e-6f)
        box.mask shouldNotBe null
        box.patch shouldBe null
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
        box.rect shouldBe box.patchRect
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
        val box = map(result(region(1), rendered = listOf(crop)), FukidashiConfig(look = Look.HOST)).boxes.single()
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
    fun `propagates partial translation status to overlay result`() {
        map(result(region(1))).partial shouldBe false
        map(result(region(1)).copy(partial = true)).partial shouldBe true
        map(ImageTranslateResult(w = 0, h = 0, partial = true)).partial shouldBe true
    }

    @Test
    fun `source text is in id order without blanks`() {
        OverlayMapper.sourceText(result(region(3, text = "c"), region(1, text = "a"), region(2, text = " "))) shouldBe "a\nc"
    }
}
