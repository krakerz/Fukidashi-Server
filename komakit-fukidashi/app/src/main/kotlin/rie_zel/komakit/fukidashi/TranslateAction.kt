package rie_zel.komakit.fukidashi

import rie_zel.komakit.plugin.api.capability.ReaderActionPlugin
import rie_zel.komakit.plugin.api.model.ContentType
import rie_zel.komakit.plugin.api.model.ReaderAction
import rie_zel.komakit.plugin.api.model.ReaderActionKind
import rie_zel.komakit.plugin.api.model.SessionContext
import java.util.concurrent.atomic.AtomicBoolean

/** The reader toolbar's "Translate" toggle: while it is off, pages are not sent to the server. */
class TranslateAction(private val paused: AtomicBoolean) : ReaderActionPlugin {

    override suspend fun actions(contentType: ContentType): List<ReaderAction> = listOf(
        ReaderAction(
            id = ACTION_TRANSLATE,
            title = "Translate",
            icon = "languages",
            kind = ReaderActionKind.TOGGLE,
            initialState = !paused.get(),
        ),
    )

    override suspend fun onAction(actionId: String, state: Boolean?, session: SessionContext) {
        if (actionId == ACTION_TRANSLATE) paused.set(state == false)
    }

    companion object {
        const val ACTION_TRANSLATE = "fukidashi.translate"
    }
}
