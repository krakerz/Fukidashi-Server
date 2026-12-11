package rie_zel.komakit.fukidashi

import io.kotest.matchers.shouldBe
import kotlinx.coroutines.test.runTest
import org.junit.jupiter.api.Test
import rie_zel.komakit.plugin.api.model.ContentType
import rie_zel.komakit.plugin.api.model.ReaderActionKind
import rie_zel.komakit.plugin.api.model.SessionContext
import java.util.concurrent.atomic.AtomicBoolean

class TranslateActionTest {

    private val session = SessionContext(ContentType.MANGA, 1, 2, 3, "Manga", "Chapter")

    @Test
    fun `the toggle starts on and follows the paused flag`() = runTest {
        val paused = AtomicBoolean(false)
        val action = TranslateAction(paused)
        val first = action.actions(ContentType.MANGA).single()
        first.id shouldBe "fukidashi.translate"
        first.kind shouldBe ReaderActionKind.TOGGLE
        first.initialState shouldBe true

        paused.set(true)
        action.actions(ContentType.MANGA).single().initialState shouldBe false
    }

    @Test
    fun `switching the toggle pauses and resumes`() = runTest {
        val paused = AtomicBoolean(false)
        val action = TranslateAction(paused)
        action.onAction("fukidashi.translate", false, session)
        paused.get() shouldBe true
        action.onAction("fukidashi.translate", true, session)
        paused.get() shouldBe false
    }

    @Test
    fun `other actions are ignored`() = runTest {
        val paused = AtomicBoolean(false)
        TranslateAction(paused).onAction("other", false, session)
        paused.get() shouldBe false
    }
}
