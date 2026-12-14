package rie_zel.komakit.fukidashi.overlay

import kotlinx.serialization.SerializationException
import rie_zel.komakit.fukidashi.api.ApiJson
import rie_zel.komakit.fukidashi.api.ImageTranslateResult
import rie_zel.komakit.plugin.api.model.OverlayResult
import java.io.File
import java.io.IOException
import java.security.MessageDigest
import java.util.logging.Level
import java.util.logging.Logger

/** A page ready to hand to the host, plus the text the next page gets as context. */
data class CachedPage(val overlay: OverlayResult, val sourceText: String)

/**
 * Two levels: the last [memEntries] mapped pages in memory, and the server answers as JSON files in
 * [dir], trimmed to [maxBytes] (oldest first). Any I/O or format problem counts as a miss.
 */
class ResultCache(
    private val dir: File,
    private val maxBytes: Long = DEFAULT_MAX_BYTES,
    private val memEntries: Int = DEFAULT_MEM_ENTRIES,
) {
    private val memory = object : LinkedHashMap<String, CachedPage>(16, 0.75f, true) {
        override fun removeEldestEntry(eldest: MutableMap.MutableEntry<String, CachedPage>) = size > memEntries
    }
    private val trimLock = Any()

    /** Memory first, then disk; [rebuild] maps a disk answer back to a page. */
    fun get(key: String, rebuild: (ImageTranslateResult) -> CachedPage): CachedPage? {
        synchronized(memory) { memory[key] }?.let { return it }
        val file = fileFor(key)
        return try {
            if (!file.isFile) return null
            val response = ApiJson.decodeFromString<ImageTranslateResult>(file.readText())
            val page = rebuild(response)
            file.setLastModified(System.currentTimeMillis())
            synchronized(memory) { memory[key] = page }
            page
        } catch (e: IOException) {
            miss(file, e)
        } catch (e: SerializationException) {
            miss(file, e)
        }
    }

    fun put(key: String, response: ImageTranslateResult, page: CachedPage) {
        synchronized(memory) { memory[key] = page }
        try {
            dir.mkdirs()
            val file = fileFor(key)
            val temp = File(dir, "${file.name}.tmp")
            temp.writeText(ApiJson.encodeToString(ImageTranslateResult.serializer(), response))
            if (!temp.renameTo(file)) {
                temp.delete()
                throw IOException("Cannot move ${temp.name} into place")
            }
            trim()
        } catch (e: IOException) {
            LOG.log(Level.WARNING, "Cannot write the result cache", e)
        }
    }

    fun evict(key: String) {
        synchronized(memory) { memory.remove(key) }
        synchronized(trimLock) {
            val file = fileFor(key)
            if (file.isFile) file.delete()
        }
    }

    fun clear() {
        synchronized(memory) { memory.clear() }
        synchronized(trimLock) {
            if (!dir.isDirectory) return
            dir.listFiles()?.forEach { file ->
                if (file.isFile) file.delete()
            }
        }
    }

    private fun trim() = synchronized(trimLock) {
        val files = dir.listFiles { f -> f.isFile && f.name.endsWith(".json") }.orEmpty().sortedBy { it.lastModified() }
        var total = files.sumOf { it.length() }
        for (file in files) {
            if (total <= maxBytes) break
            val size = file.length()
            if (file.delete()) total -= size
        }
    }

    private fun miss(file: File, e: Exception): CachedPage? {
        LOG.log(Level.WARNING, "Dropping unreadable cache entry ${file.name}", e)
        file.delete()
        return null
    }

    private fun fileFor(key: String) = File(dir, "${sha256Hex(key.toByteArray())}.json")

    companion object {
        const val DEFAULT_MAX_BYTES = 64L * 1024 * 1024
        const val DEFAULT_MEM_ENTRIES = 24
        private val LOG = Logger.getLogger("FukidashiResultCache")

        fun sha256Hex(bytes: ByteArray): String = MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) }
    }
}
