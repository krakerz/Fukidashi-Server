package rie_zel.komakit.fukidashi

import rie_zel.komakit.plugin.api.KomaKitPlugin
import rie_zel.komakit.plugin.api.PluginContext
import rie_zel.komakit.plugin.api.ProvisionalPluginApi
import rie_zel.komakit.plugin.api.ipc.KomaKitPluginService

/** The service KomaKit binds to; IPC, threading and the caller check live in [KomaKitPluginService]. */
class FukidashiPluginService : KomaKitPluginService() {
    @OptIn(ProvisionalPluginApi::class)
    override fun createPlugin(context: PluginContext): KomaKitPlugin = FukidashiPlugin(context)
}
