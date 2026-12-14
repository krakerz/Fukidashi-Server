package rie_zel.komakit.fukidashi

import io.kotest.assertions.throwables.shouldThrow
import io.kotest.matchers.shouldBe
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitCancellation
import kotlinx.coroutines.runBlocking
import org.junit.jupiter.api.Test
import rie_zel.komakit.plugin.api.model.ContentType
import rie_zel.komakit.plugin.api.model.ReadingSessionEvent
import rie_zel.komakit.plugin.api.model.SessionContext

class ChapterSessionTrackerTest {

    private fun session(chapterId: Long) = SessionContext(
        contentType = ContentType.MANGA,
        mangaId = 1L,
        chapterId = chapterId,
        sourceId = 1L,
        mangaTitle = "Test",
        chapterName = "Ch $chapterId",
    )

    @Test
    fun `switching chapters cancels in-flight work for the previous chapter`() = runBlocking {
        val tracker = ChapterSessionTracker()
        tracker.onSessionEvent(ReadingSessionEvent.ChapterOpened(session(10L)))

        val started = CompletableDeferred<Unit>()
        val job = async {
            tracker.withChapter(10L) {
                started.complete(Unit)
                awaitCancellation()
            }
        }
        started.await()

        tracker.onSessionEvent(ReadingSessionEvent.ChapterOpened(session(11L)))
        shouldThrow<CancellationException> { job.await() }
    }

    @Test
    fun `stale chapter requests are rejected immediately`() = runBlocking {
        val tracker = ChapterSessionTracker()
        tracker.onSessionEvent(ReadingSessionEvent.ChapterOpened(session(11L)))

        shouldThrow<CancellationException> {
            tracker.withChapter(10L) { "should not run" }
        }
        tracker.withChapter(11L) { "ok" } shouldBe "ok"
    }

    @Test
    fun `closing the chapter cancels its in-flight work`() = runBlocking {
        val tracker = ChapterSessionTracker()
        tracker.onSessionEvent(ReadingSessionEvent.ChapterOpened(session(10L)))

        val started = CompletableDeferred<Unit>()
        val job = async {
            tracker.withChapter(10L) {
                started.complete(Unit)
                awaitCancellation()
            }
        }
        started.await()

        tracker.onSessionEvent(ReadingSessionEvent.ChapterClosed(session(10L)))
        shouldThrow<CancellationException> { job.await() }
    }
}
