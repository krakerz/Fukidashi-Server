package rie_zel.komakit.fukidashi

import android.content.Context
import okhttp3.OkHttpClient
import rie_zel.komakit.fukidashi.api.AndroidRenderedCropper
import rie_zel.komakit.fukidashi.api.FukidashiClient
import rie_zel.komakit.fukidashi.overlay.AndroidMaskEncoder
import rie_zel.komakit.fukidashi.overlay.FukidashiOverlay
import rie_zel.komakit.fukidashi.overlay.ResultCache
import rie_zel.komakit.fukidashi.overlay.SourceTextMemory
import rie_zel.komakit.plugin.api.KomaKitPlugin
import rie_zel.komakit.plugin.api.PluginCapabilities
import rie_zel.komakit.plugin.api.PluginDescriptor
import rie_zel.komakit.plugin.api.ProvisionalPluginApi
import java.io.File
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference

/** Live translation: sends each page to a Fukidashi Server and returns its boxes as a reader overlay. */
class FukidashiPlugin(context: Context) : KomaKitPlugin {

    override val descriptor = PluginDescriptor(
        id = PLUGIN_ID,
        name = "Fukidashi",
        version = BuildConfig.VERSION_NAME,
        description = "Live translation of manga pages through your Fukidashi Server.",
    )

    // Settings only arrive through onSettingsChanged, which the host calls after every connect.
    private val config = AtomicReference(FukidashiConfig())
    private val paused = AtomicBoolean(false)

    private val http = OkHttpClient.Builder()
        .connectTimeout(10, TimeUnit.SECONDS)
        .readTimeout(35, TimeUnit.SECONDS)
        .build()
    private val client = FukidashiClient(http, AndroidRenderedCropper())
    private val cache = ResultCache(File(context.cacheDir, "fukidashi"))
    private val sourceTexts = SourceTextMemory(SOURCE_TEXT_ENTRIES)
    private val sessionTracker = ChapterSessionTracker()

    private val overlay = FukidashiOverlay(
        config,
        paused,
        client,
        cache,
        sourceTexts,
        AndroidMaskEncoder(),
        sessionTracker,
    )

    @OptIn(ProvisionalPluginApi::class)
    override val capabilities = PluginCapabilities(
        readerOverlay = overlay,
        readerAction = TranslateAction(paused),
        readingSession = sessionTracker,
        settings = FukidashiSettings(config, overlay::invalidateHealth),
    )

    override suspend fun clearCache() {
        cache.clear()
        sourceTexts.clear()
    }

    companion object {
        const val PLUGIN_ID = "rie_zel.komakit.fukidashi"
        private const val SOURCE_TEXT_ENTRIES = 64
    }
}
