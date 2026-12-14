package rie_zel.komakit.fukidashi

import io.kotest.matchers.shouldBe
import io.kotest.matchers.shouldNotBe
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import org.junit.jupiter.api.Test
import rie_zel.komakit.plugin.api.model.SettingValue

class FukidashiConfigTest {

    @Test
    fun `the cache key leaves out the API key and the address`() {
        val base = FukidashiConfig(translator = "openai", openaiBaseUrl = "http://x", openaiModel = "m")
        base.cacheKey() shouldBe base.copy(openaiApiKey = "secret", serverUrl = "http://other").cacheKey()
    }

    @Test
    fun `the cache key follows look, languages and the translator`() {
        val base = FukidashiConfig()
        base.cacheKey() shouldNotBe base.copy(look = Look.HOST).cacheKey()
        base.cacheKey() shouldNotBe base.copy(targetLang = "de").cacheKey()
        base.cacheKey() shouldNotBe base.copy(sourceLang = "ja").cacheKey()
        base.cacheKey() shouldNotBe base.copy(translator = "google_web").cacheKey()
        base.cacheKey() shouldNotBe base.copy(cleanPatches = false).cacheKey()
        base.cacheKey() shouldNotBe base.copy(eraseText = false).cacheKey()
        val openai = base.copy(translator = "openai")
        openai.cacheKey() shouldNotBe openai.copy(openaiModel = "other").cacheKey()
    }

    @Test
    fun `the default profile only carries the target language`() {
        FukidashiConfig().renderProfileJson() shouldBe JsonObject(mapOf("target_lang" to kotlinx.serialization.json.JsonPrimitive("en")))
    }

    @Test
    fun `the openai profile has the translator block`() {
        val json = FukidashiConfig(
            targetLang = "de",
            sourceLang = "ja",
            translator = "openai",
            openaiBaseUrl = "http://192.168.1.10:1234",
            openaiModel = "plamo",
            openaiApiKey = "sk-1",
        ).renderProfileJson()
        json["source_lang"]?.jsonPrimitive?.content shouldBe "ja"
        json["target_lang"]?.jsonPrimitive?.content shouldBe "de"
        val translator = json["translator"]!!.jsonObject
        translator["kind"]?.jsonPrimitive?.content shouldBe "openai"
        translator["base_url"]?.jsonPrimitive?.content shouldBe "http://192.168.1.10:1234"
        translator["model"]?.jsonPrimitive?.content shouldBe "plamo"
        translator["api_key"]?.jsonPrimitive?.content shouldBe "sk-1"
    }

    @Test
    fun `a web translator sends only its kind and blank openai fields are left out`() {
        val web = FukidashiConfig(translator = "google_web", openaiModel = "ignored").renderProfileJson()
        web["translator"]!!.jsonObject.keys shouldBe setOf("kind")
        val openai = FukidashiConfig(translator = "openai").renderProfileJson()
        openai["translator"]!!.jsonObject.keys shouldBe setOf("kind")
    }

    @Test
    fun `settings map to a config with defaults for bad values`() {
        val config = FukidashiConfig.fromValues(
            mapOf(
                "server_url" to SettingValue.Str("  http://192.168.1.10:8790/  "),
                "target_lang" to SettingValue.Str("xx"),
                "source_lang" to SettingValue.Str("ja"),
                "translator" to SettingValue.Str("nope"),
                "look" to SettingValue.Str("server"),
                "clean_patches" to SettingValue.Bool(false),
                "erase_text" to SettingValue.Str("not a bool"),
                "prefetch_chapter" to SettingValue.Bool(true),
            ),
        )
        config.serverUrl shouldBe "http://192.168.1.10:8790"
        config.targetLang shouldBe "en"
        config.sourceLang shouldBe "ja"
        config.translator shouldBe "server"
        config.prefetchChapter shouldBe true
        config.cacheKey() shouldBe config.copy(prefetchChapter = false).cacheKey()
        config.look shouldBe Look.SERVER
        config.cleanPatches shouldBe false
        config.eraseText shouldBe true
        FukidashiConfig.fromValues(emptyMap()) shouldBe FukidashiConfig()
    }
}
