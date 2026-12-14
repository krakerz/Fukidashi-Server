package rie_zel.komakit.fukidashi

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Job
import kotlinx.coroutines.currentCoroutineContext
import rie_zel.komakit.plugin.api.capability.ReadingSessionHook
import rie_zel.komakit.plugin.api.model.ReadingSessionEvent
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicLong

/**
 * Tracks the currently open reader chapter and cancels any in-flight page translations for
 * previous chapters when the user switches chapters or closes the reader.
 */
class ChapterSessionTracker : ReadingSessionHook {
    private val activeChapterId = AtomicLong(NO_CHAPTER)
    private val inFlight = ConcurrentHashMap<Long, MutableSet<Job>>()

    override suspend fun onSessionEvent(event: ReadingSessionEvent) {
        when (event) {
            is ReadingSessionEvent.ChapterOpened -> switchTo(event.session.chapterId)
            is ReadingSessionEvent.PageChanged -> switchTo(event.session.chapterId)
            is ReadingSessionEvent.ChapterClosed -> close(event.session.chapterId)
        }
    }

    /** Runs [block] tied to [chapterId], aborting immediately if the active chapter changes. */
    suspend fun <T> withChapter(chapterId: Long, block: suspend () -> T): T {
        val current = activeChapterId.get()
        if (current != NO_CHAPTER && current != chapterId) {
            throw CancellationException("Chapter changed (active=$current, page=$chapterId)")
        }
        val job = currentCoroutineContext()[Job]
        val jobs = inFlight.computeIfAbsent(chapterId) { ConcurrentHashMap.newKeySet() }
        if (job != null) {
            jobs.add(job)
        }
        try {
            val recheck = activeChapterId.get()
            if (recheck != NO_CHAPTER && recheck != chapterId) {
                throw CancellationException("Chapter changed (active=$recheck, page=$chapterId)")
            }
            return block()
        } finally {
            if (job != null) {
                jobs.remove(job)
                if (jobs.isEmpty()) {
                    inFlight.remove(chapterId, jobs)
                }
            }
        }
    }

    private fun switchTo(chapterId: Long) {
        val prev = activeChapterId.getAndSet(chapterId)
        if (prev != NO_CHAPTER && prev != chapterId) {
            cancelChapter(prev, "Switched to chapter $chapterId")
        }
        for (otherId in inFlight.keys) {
            if (otherId != chapterId) {
                cancelChapter(otherId, "Switched to chapter $chapterId")
            }
        }
    }

    private fun close(chapterId: Long) {
        activeChapterId.compareAndSet(chapterId, NO_CHAPTER)
        cancelChapter(chapterId, "Chapter $chapterId closed")
    }

    private fun cancelChapter(chapterId: Long, reason: String) {
        val jobs = inFlight.remove(chapterId) ?: return
        val err = CancellationException(reason)
        for (job in jobs) {
            job.cancel(err)
        }
    }

    private companion object {
        const val NO_CHAPTER = Long.MIN_VALUE
    }
}
