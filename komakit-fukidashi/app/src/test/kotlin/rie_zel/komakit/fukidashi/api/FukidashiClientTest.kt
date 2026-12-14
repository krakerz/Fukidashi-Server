package rie_zel.komakit.fukidashi.api

import io.kotest.assertions.throwables.shouldThrow
import io.kotest.matchers.shouldBe
import io.kotest.matchers.string.shouldContain
import io.kotest.matchers.string.shouldNotContain
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import mockwebserver3.MockResponse
import mockwebserver3.MockWebServer
import okhttp3.OkHttpClient
import org.junit.jupiter.api.AfterEach
import org.junit.jupiter.api.BeforeEach
import org.junit.jupiter.api.Test

class FukidashiClientTest {

    private val server = MockWebServer()
    private lateinit var base: String
    private var now = 1_000_000L
    private val cropCalls = mutableListOf<Pair<String, List<Pair<Int, List<Int>>>>>()
    private val cropper = RenderedCropper { page, boxes, _, _ ->
        cropCalls += page.decodeToString() to boxes
        boxes.map { ImageCrop(it.first, it.second, "AQID") }
    }
    private val client = FukidashiClient(OkHttpClient(), cropper) { now }

    @BeforeEach
    fun setUp() {
        server.start()
        base = server.url("/").toString().trimEnd('/')
    }

    @AfterEach
    fun tearDown() {
        server.close()
    }

    private fun reply(code: Int, body: String, etag: String? = null) {
        server.enqueue(
            MockResponse.Builder().code(code).body(body).apply { if (etag != null) addHeader("ETag", etag) }.build(),
        )
    }

    private fun page(id: String = "img1", rendered: String = "") = """{"image_id":"$id","w":1000,"h":2000,"regions":[{"id":1,"box":[1,2,30,40],"text":"a","translated":"b"}],
            |"patches":[],"rendered":[$rendered]}
    """.trimMargin()

    private suspend fun translate(
        c: FukidashiClient = client,
        context: String? = null,
        rendered: Boolean = false,
        deadline: Long = now + 60_000,
    ) = c.translateImage(base, byteArrayOf(1, 2, 3), "image/png", null, clean = true, rendered = rendered, context = context, deadline = deadline)

    @Test
    fun `plain 200 returns the result and sends the options`() = runBlocking<Unit> {
        reply(200, page(rendered = """{"id":1,"box":[0,0,50,50],"png":"AQID"}"""))
        val profile = buildJsonObject { put("target_lang", "de") }
        val result = client.translateImage(base, byteArrayOf(1), "image/png", profile, clean = true, rendered = true, context = null, deadline = now + 60_000)
        result.imageId shouldBe "img1"
        result.regions.single().translated shouldBe "b"
        val request = server.takeRequest()
        request.method shouldBe "POST"
        request.url.encodedPath shouldBe "/v1/images/translate"
        request.url.queryParameter("wait") shouldBe "25"
        request.url.queryParameter("clean") shouldBe "1"
        request.url.queryParameter("rendered") shouldBe "1"
        request.url.queryParameter("force") shouldBe null
        val body = request.body!!.utf8()
        body shouldContain "name=\"image\""
        body shouldContain "name=\"render\""
        body shouldContain "\"target_lang\":\"de\""
        body shouldNotContain "name=\"clean\""
        body shouldNotContain "name=\"rendered\""
        body shouldNotContain "name=\"context\""
    }

    @Test
    fun `force true sends force=1 on upload`() = runBlocking<Unit> {
        reply(200, page())
        client.translateImage(base, byteArrayOf(1), "image/png", null, clean = true, rendered = false, context = null, deadline = now + 60_000, force = true)
        val request = server.takeRequest()
        request.url.queryParameter("force") shouldBe "1"
    }

    @Test
    fun `202 then polling by id until 200`() = runBlocking<Unit> {
        reply(202, """{"status":"pending","image_id":"abc","position":2}""")
        reply(200, page("abc", rendered = """{"id":1,"box":[0,0,5,5],"png":"AQID"}"""))
        translate(rendered = true).imageId shouldBe "abc"
        server.takeRequest()
        val poll = server.takeRequest()
        poll.method shouldBe "GET"
        poll.url.encodedPath shouldBe "/v1/images/abc/translated"
        poll.url.queryParameter("clean") shouldBe "1"
        poll.url.queryParameter("rendered") shouldBe "1"
    }

    @Test
    fun `gives up at the deadline with the queue position`() = runBlocking<Unit> {
        repeat(20) { reply(202, """{"status":"pending","image_id":"abc","position":3}""") }
        val ticking = FukidashiClient(OkHttpClient(), cropper) { now.also { now += 400 } }
        val e = shouldThrow<FukidashiException> { translate(ticking, deadline = now + 1_000) }
        e.message shouldBe "Server still working (queue position 3)"
    }

    @Test
    fun `uploads again once when the id is unknown`() = runBlocking<Unit> {
        reply(202, """{"status":"pending","image_id":"abc","position":1}""")
        reply(404, """{"error":"image_not_found","message":"gone"}""")
        reply(200, page("abc"))
        translate().imageId shouldBe "abc"
        server.takeRequest().method shouldBe "POST"
        server.takeRequest().method shouldBe "GET"
        server.takeRequest().method shouldBe "POST"
    }

    @Test
    fun `a second unknown id is an error`() = runBlocking<Unit> {
        reply(202, """{"status":"pending","image_id":"abc","position":1}""")
        reply(404, """{"error":"image_not_found","message":"gone"}""")
        reply(202, """{"status":"pending","image_id":"abc","position":1}""")
        reply(404, """{"error":"image_not_found","message":"gone again"}""")
        shouldThrow<FukidashiException> { translate() }.message shouldBe "gone again"
    }

    @Test
    fun `context is sent only when given`() = runBlocking<Unit> {
        reply(200, page())
        reply(200, page())
        translate(context = "previous page text")
        translate(context = "  ")
        val first = server.takeRequest().body!!.utf8()
        first shouldContain "name=\"context\""
        first shouldContain "previous page text"
        server.takeRequest().body!!.utf8() shouldNotContain "name=\"context\""
    }

    @Test
    fun `per-region crops are used as they are`() = runBlocking<Unit> {
        reply(200, page(rendered = """{"id":1,"box":[0,0,50,50],"png":"AQID"}"""))
        val result = translate(rendered = true)
        result.rendered.single().box shouldBe listOf(0, 0, 50, 50)
        cropCalls.size shouldBe 0
        server.requestCount shouldBe 1
    }

    @Test
    fun `without crops the full page is fetched, cut, and revalidated by ETag`() = runBlocking<Unit> {
        reply(200, page())
        reply(200, "PNGDATA", etag = "\"e1\"")
        val first = translate(rendered = true)
        first.rendered.single().id shouldBe 1
        cropCalls.single().first shouldBe "PNGDATA"
        cropCalls.single().second shouldBe listOf(1 to listOf(1, 2, 30, 40))
        server.takeRequest()
        val full = server.takeRequest()
        full.url.encodedPath shouldBe "/v1/images/img1/rendered"
        full.url.queryParameter("format") shouldBe "png"
        full.headers["If-None-Match"] shouldBe null

        reply(200, page())
        server.enqueue(MockResponse.Builder().code(304).build())
        val second = translate(rendered = true)
        second.rendered shouldBe first.rendered
        cropCalls.size shouldBe 1
        server.takeRequest()
        server.takeRequest().headers["If-None-Match"] shouldBe "\"e1\""
    }

    @Test
    fun `a missing full page leaves the crops empty`() = runBlocking<Unit> {
        reply(200, page())
        reply(404, """{"error":"render_unavailable","message":"no inpainting"}""")
        translate(rendered = true).rendered shouldBe emptyList()
    }

    @Test
    fun `an error body becomes the message and code`() = runBlocking<Unit> {
        repeat(3) { reply(502, """{"error":"translate_failed","message":"Translator down"}""") }
        val e = shouldThrow<FukidashiException> { translate() }
        e.message shouldBe "Translator down"
        e.code shouldBe "translate_failed"
    }

    @Test
    fun `a body without JSON gives the status`() = runBlocking<Unit> {
        reply(500, "oops")
        shouldThrow<FukidashiException> { translate() }.message shouldBe "Server answered HTTP 500"
    }

    @Test
    fun `an unreachable server names the host`() = runBlocking<Unit> {
        val dead = server.url("/").toString().trimEnd('/')
        server.close()
        val e = shouldThrow<FukidashiException> { client.health(dead) }
        e.message shouldContain "Cannot reach"
    }

    @Test
    fun `health is cached for a minute per address`() = runBlocking<Unit> {
        reply(200, """{"name":"fukidashi-server","version":"0.7.0","ocr_version":3,"image_translate":true,"extra":1}""")
        reply(200, """{"name":"fukidashi-server","version":"0.7.0","ocr_version":3,"image_translate":false}""")
        val c = client
        c.health(base).imageTranslate shouldBe true
        c.health(base).imageTranslate shouldBe true
        server.requestCount shouldBe 1
        now += 61_000
        c.health(base).imageTranslate shouldBe false
        server.requestCount shouldBe 2
    }

    @Test
    fun `ocr image posts the image`() = runBlocking<Unit> {
        reply(200, """{"w":10,"h":20,"regions":[{"id":1,"box":[0,0,5,5],"text":"x"}]}""")
        val result = client.ocrImage(base, byteArrayOf(1), "image/jpeg")
        result.regions.single().text shouldBe "x"
        server.takeRequest().url.encodedPath shouldBe "/v1/ocr/image"
    }

    @Test
    fun `an address without a scheme gets http`() = runBlocking<Unit> {
        reply(200, """{"name":"x"}""")
        client.health(base.removePrefix("http://")).name shouldBe "x"
    }

    @Test
    fun `parses region outline, room, and parts with backwards-compatible defaults`() {
        val legacy = ApiJson.decodeFromString<Region>("""{"id":1,"box":[1,2,3,4],"text":"a"}""")
        legacy.outline shouldBe null
        legacy.room shouldBe null
        legacy.parts shouldBe null

        val modern = ApiJson.decodeFromString<Region>(
            """{"id":2,"box":[10,20,30,40],"text":"ab","translated":"AB","outline":[5,10,50,60],"room":[0,0,60,60],"parts":[{"box":[10,20,20,40],"outline":[5,10,25,60],"text":"A"},{"box":[20,20,30,40],"text":"B"}]}""",
        )
        modern.outline shouldBe listOf(5, 10, 50, 60)
        modern.room shouldBe listOf(0, 0, 60, 60)
        modern.parts?.size shouldBe 2
        modern.parts?.get(0) shouldBe Part(listOf(10, 20, 20, 40), listOf(5, 10, 25, 60), "A")
        modern.parts?.get(1) shouldBe Part(listOf(20, 20, 30, 40), null, "B")
    }

    @Test
    fun `parses health with and without server version fields`() {
        val legacy = ApiJson.decodeFromString<Health>("""{"name":"fk","ocr_version":2}""")
        legacy.ocrVersion shouldBe 2
        legacy.inpaintVersion shouldBe 0
        legacy.renderVersion shouldBe 0
        legacy.typesetterVersion shouldBe 0
        legacy.translateVersion shouldBe 0

        val modern = ApiJson.decodeFromString<Health>(
            """{"name":"fk","ocr_version":3,"inpaint_version":4,"render_version":5,"typesetter_version":6,"translate_version":7,"image_translate":true}""",
        )
        modern.ocrVersion shouldBe 3
        modern.inpaintVersion shouldBe 4
        modern.renderVersion shouldBe 5
        modern.typesetterVersion shouldBe 6
        modern.translateVersion shouldBe 7
        modern.imageTranslate shouldBe true
    }

    @Test
    fun `retries transient 502 on translate upload and succeeds`() = runBlocking<Unit> {
        reply(502, """{"error":"translate_failed","message":"upstream 502"}""")
        reply(503, """{"error":"paused","message":"busy"}""")
        reply(200, page("abc"))
        translate().imageId shouldBe "abc"
        server.takeRequest().method shouldBe "POST"
        server.takeRequest().method shouldBe "POST"
        server.takeRequest().method shouldBe "POST"
    }

    @Test
    fun `retries transient 502 on poll without re-uploading`() = runBlocking<Unit> {
        reply(202, """{"status":"pending","image_id":"abc","position":1}""")
        reply(502, """{"error":"translate_failed","message":"upstream 502"}""")
        reply(200, page("abc"))
        translate().imageId shouldBe "abc"
        server.takeRequest().method shouldBe "POST"
        server.takeRequest().method shouldBe "GET"
        server.takeRequest().method shouldBe "GET"
    }

    @Test
    fun `throws after exhausting transient 502 retries`() = runBlocking<Unit> {
        repeat(3) { reply(502, """{"error":"translate_failed","message":"still failing"}""") }
        val e = shouldThrow<FukidashiException> { translate() }
        e.code shouldBe "translate_failed"
        e.message shouldBe "still failing"
    }
}
