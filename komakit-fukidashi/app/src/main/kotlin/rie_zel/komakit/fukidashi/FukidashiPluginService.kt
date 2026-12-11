package rie_zel.komakit.fukidashi

import rie_zel.komakit.plugin.api.KomaKitPlugin
import rie_zel.komakit.plugin.api.ipc.KomaKitPluginService

/** The service KomaKit binds to; IPC, threading and the caller check live in [KomaKitPluginService]. */
class FukidashiPluginService : KomaKitPluginService() {
    override fun createPlugin(): KomaKitPlugin = FukidashiPlugin(applicationContext)
}
