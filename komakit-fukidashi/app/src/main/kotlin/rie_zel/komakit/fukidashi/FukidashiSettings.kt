package rie_zel.komakit.fukidashi

import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import rie_zel.komakit.plugin.api.capability.PluginSettingsProvider
import rie_zel.komakit.plugin.api.model.SettingItem
import rie_zel.komakit.plugin.api.model.SettingOption
import rie_zel.komakit.plugin.api.model.SettingValue
import rie_zel.komakit.plugin.api.model.SettingsSchema
import java.util.concurrent.atomic.AtomicReference

/** Who draws the translated text: KomaKit itself, or the server's typeset page crops. */
enum class Look(val wireName: String) {
    HOST("host"),
    SERVER("server"),
    ;

    companion object {
        fun fromWire(name: String?): Look = entries.firstOrNull { it.wireName == name } ?: SERVER
    }
}

/** Everything the user sets in the plugin's settings page. */
data class FukidashiConfig(
    val serverUrl: String = "",
    val targetLang: String = DEFAULT_TARGET_LANG,
    val sourceLang: String = SOURCE_AUTO,
    val translator: String = TRANSLATOR_SERVER,
    val openaiBaseUrl: String = "",
    val openaiModel: String = "",
    val openaiApiKey: String = "",
    val look: Look = Look.SERVER,
    val cleanPatches: Boolean = true,
    val eraseText: Boolean = true,
    val prefetchChapter: Boolean = false,
) {
    /**
     * The part of the cache key that depends on settings. Not the server address (the same page
     * gives the same result on another address) and never the API key.
     */
    fun cacheKey(): String = listOf(
        look.wireName,
        targetLang,
        sourceLang,
        translatorKey(),
        cleanPatches,
        eraseText,
    ).joinToString("|")

    private fun translatorKey(): String = if (translator == TRANSLATOR_OPENAI) "$translator,$openaiBaseUrl,$openaiModel" else translator

    /**
     * The `render` object of `POST /v1/images/translate`. The target and source language are always
     * sent (so they beat the server's defaults); the translator only when the user picked one.
     */
    fun renderProfileJson(): JsonObject = buildJsonObject {
        if (sourceLang != SOURCE_AUTO) put("source_lang", sourceLang)
        put("target_lang", targetLang)
        if (translator != TRANSLATOR_SERVER) {
            put(
                "translator",
                buildJsonObject {
                    put("kind", translator)
                    if (translator == TRANSLATOR_OPENAI) {
                        if (openaiBaseUrl.isNotBlank()) put("base_url", openaiBaseUrl)
                        if (openaiModel.isNotBlank()) put("model", openaiModel)
                        if (openaiApiKey.isNotBlank()) put("api_key", openaiApiKey)
                    }
                },
            )
        }
    }

    companion object {
        const val DEFAULT_TARGET_LANG = "en"
        const val SOURCE_AUTO = "auto"
        const val TRANSLATOR_SERVER = "server"
        const val TRANSLATOR_OPENAI = "openai"

        val TARGET_LANGS = listOf("en", "de", "fr", "es", "id", "pt", "ru", "zh", "ko")
        val SOURCE_LANGS = listOf(SOURCE_AUTO, "ja", "zh", "ko")
        val TRANSLATORS = listOf(TRANSLATOR_SERVER, "google_web", "bing_web", "deepl_web", TRANSLATOR_OPENAI)

        /** Missing or unknown values fall back to the defaults; the URL is trimmed without a trailing slash. */
        fun fromValues(values: Map<String, SettingValue>): FukidashiConfig {
            fun str(key: String): String? = (values[key] as? SettingValue.Str)?.value
            fun bool(key: String, default: Boolean): Boolean = (values[key] as? SettingValue.Bool)?.value ?: default
            fun pick(key: String, allowed: List<String>, default: String): String = str(key)?.takeIf { it in allowed } ?: default

            return FukidashiConfig(
                serverUrl = str(FukidashiSettings.KEY_SERVER_URL).orEmpty().trim().trimEnd('/'),
                targetLang = pick(FukidashiSettings.KEY_TARGET_LANG, TARGET_LANGS, DEFAULT_TARGET_LANG),
                sourceLang = pick(FukidashiSettings.KEY_SOURCE_LANG, SOURCE_LANGS, SOURCE_AUTO),
                translator = pick(FukidashiSettings.KEY_TRANSLATOR, TRANSLATORS, TRANSLATOR_SERVER),
                openaiBaseUrl = str(FukidashiSettings.KEY_OPENAI_BASE_URL).orEmpty().trim().trimEnd('/'),
                openaiModel = str(FukidashiSettings.KEY_OPENAI_MODEL).orEmpty().trim(),
                openaiApiKey = str(FukidashiSettings.KEY_OPENAI_API_KEY).orEmpty().trim(),
                look = Look.fromWire(str(FukidashiSettings.KEY_LOOK)),
                cleanPatches = bool(FukidashiSettings.KEY_CLEAN_PATCHES, true),
                eraseText = bool(FukidashiSettings.KEY_ERASE_TEXT, true),
                prefetchChapter = bool(FukidashiSettings.KEY_PREFETCH_CHAPTER, false),
            )
        }
    }
}

/** The settings page; the host stores the values and pushes all of them after every connect. */
class FukidashiSettings(
    private val configRef: AtomicReference<FukidashiConfig>,
    private val onChanged: () -> Unit = {},
) : PluginSettingsProvider {

    override suspend fun settingsSchema() = SettingsSchema(
        items = listOf(
            SettingItem.Header(title = "Server"),
            SettingItem.Text(
                key = KEY_SERVER_URL,
                title = "Server address",
                summary = "Where your Fukidashi Server runs, for example http://192.168.1.10:8790",
            ),
            SettingItem.Header(title = "Translation"),
            SettingItem.Choice(
                key = KEY_TARGET_LANG,
                title = "Translate into",
                options = listOf(
                    SettingOption("en", "English"),
                    SettingOption("de", "German"),
                    SettingOption("fr", "French"),
                    SettingOption("es", "Spanish"),
                    SettingOption("id", "Indonesian"),
                    SettingOption("pt", "Portuguese"),
                    SettingOption("ru", "Russian"),
                    SettingOption("zh", "Chinese"),
                    SettingOption("ko", "Korean"),
                ),
                default = FukidashiConfig.DEFAULT_TARGET_LANG,
            ),
            SettingItem.Choice(
                key = KEY_SOURCE_LANG,
                title = "Original language",
                options = listOf(
                    SettingOption(FukidashiConfig.SOURCE_AUTO, "Detect automatically"),
                    SettingOption("ja", "Japanese"),
                    SettingOption("zh", "Chinese"),
                    SettingOption("ko", "Korean"),
                ),
                default = FukidashiConfig.SOURCE_AUTO,
            ),
            SettingItem.Choice(
                key = KEY_TRANSLATOR,
                title = "Translator",
                summary = "The server's own choice, or one of its engines",
                options = listOf(
                    SettingOption(FukidashiConfig.TRANSLATOR_SERVER, "Server default"),
                    SettingOption("google_web", "Google (web)"),
                    SettingOption("bing_web", "Bing (web)"),
                    SettingOption("deepl_web", "DeepL (web)"),
                    SettingOption(FukidashiConfig.TRANSLATOR_OPENAI, "OpenAI-compatible server"),
                ),
                default = FukidashiConfig.TRANSLATOR_SERVER,
            ),
            SettingItem.Text(
                key = KEY_OPENAI_BASE_URL,
                title = "OpenAI-compatible address",
                summary = "Only for the OpenAI-compatible translator, as seen from the server",
            ),
            SettingItem.Text(
                key = KEY_OPENAI_MODEL,
                title = "OpenAI-compatible model",
            ),
            SettingItem.Text(
                key = KEY_OPENAI_API_KEY,
                title = "OpenAI-compatible API key",
                summary = "Sent to your server with every page; leave empty to use the server's own key",
                secret = true,
            ),
            SettingItem.Header(title = "Display"),
            SettingItem.Choice(
                key = KEY_LOOK,
                title = "Look",
                summary = "KomaKit text is drawn by the reader; Server typeset shows the server's finished text images",
                options = listOf(
                    SettingOption(Look.HOST.wireName, "KomaKit text"),
                    SettingOption(Look.SERVER.wireName, "Server typeset"),
                ),
                default = Look.SERVER.wireName,
            ),
            SettingItem.Toggle(
                key = KEY_CLEAN_PATCHES,
                title = "Use cleaned backgrounds",
                summary = "Cover the original text with the server's inpainted background",
                default = true,
            ),
            SettingItem.Toggle(
                key = KEY_ERASE_TEXT,
                title = "Erase original text",
                summary = "Cover the original text with a flat colour when there is no cleaned background",
                default = true,
            ),
            SettingItem.Toggle(
                key = KEY_PREFETCH_CHAPTER,
                title = "Prefetch whole chapter",
                summary = "Pre-translate all pages of the current chapter; cancels when switching chapters",
                default = false,
            ),
        ),
    )

    override suspend fun onSettingsChanged(values: Map<String, SettingValue>) {
        configRef.set(FukidashiConfig.fromValues(values))
        onChanged()
    }

    // Stored by the host under these keys: never rename them after a release.
    companion object {
        const val KEY_SERVER_URL = "server_url"
        const val KEY_TARGET_LANG = "target_lang"
        const val KEY_SOURCE_LANG = "source_lang"
        const val KEY_TRANSLATOR = "translator"
        const val KEY_OPENAI_BASE_URL = "openai_base_url"
        const val KEY_OPENAI_MODEL = "openai_model"
        const val KEY_OPENAI_API_KEY = "openai_api_key"
        const val KEY_LOOK = "look"
        const val KEY_CLEAN_PATCHES = "clean_patches"
        const val KEY_ERASE_TEXT = "erase_text"
        const val KEY_PREFETCH_CHAPTER = "prefetch_chapter"
    }
}
