package rie_zel.komakit.fukidashi.overlay

/** The source text of recently translated pages (`pageKey` to text), so the next page can send it as context. */
class SourceTextMemory(private val max: Int) {
    private val entries = object : LinkedHashMap<String, String>(16, 0.75f, true) {
        override fun removeEldestEntry(eldest: MutableMap.MutableEntry<String, String>) = size > max
    }

    fun put(pageKey: String, text: String) {
        synchronized(entries) { entries[pageKey] = text }
    }

    fun get(pageKey: String): String? = synchronized(entries) { entries[pageKey] }

    fun clear() {
        synchronized(entries) { entries.clear() }
    }
}
