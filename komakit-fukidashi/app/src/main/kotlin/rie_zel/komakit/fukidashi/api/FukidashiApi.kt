package rie_zel.komakit.fukidashi.api

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import kotlinx.coroutines.delay
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.serialization.SerializationException
import kotlinx.serialization.json.JsonObject
import okhttp3.Call
import okhttp3.Callback
import okhttp3.HttpUrl
import okhttp3.HttpUrl.Companion.toHttpUrlOrNull
import okhttp3.MediaType.Companion.toMediaTypeOrNull
import okhttp3.MultipartBody
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import okhttp3.Response
import java.io.ByteArrayOutputStream
import java.io.IOException
import java.util.Base64
import java.util.concurrent.ConcurrentHashMap
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException

/** Something the user can act on: a bad address, an unreachable or busy server, an error the server reported. */
class FukidashiException(message: String, val code: String? = null) : Exception(message)

/** Cuts the typeset crops out of a full rendered page. */
fun interface RenderedCropper {
    /** [boxes] are `id to [l, t, r, b]` in pixels of the `w` x `h` page the server analysed. */
    fun crop(page: ByteArray, boxes: List<Pair<Int, List<Int>>>, w: Int, h: Int): List<ImageCrop>
}

/** Decodes the page once and cuts a PNG per box, scaling the boxes if the decoded size differs from `w` x `h`. */
class AndroidRenderedCropper : RenderedCropper {
    override fun crop(page: ByteArray, boxes: List<Pair<Int, List<Int>>>, w: Int, h: Int): List<ImageCrop> {
        val source = BitmapFactory.decodeByteArray(page, 0, page.size) ?: return emptyList()
        try {
            val sx = if (w > 0) source.width.toDouble() / w else 1.0
            val sy = if (h > 0) source.height.toDouble() / h else 1.0
            return boxes.mapNotNull { (id, box) ->
                if (box.size < 4) return@mapNotNull null
                val l = (box[0] * sx).toInt().coerceIn(0, source.width)
                val t = (box[1] * sy).toInt().coerceIn(0, source.height)
                val r = (box[2] * sx).toInt().coerceIn(0, source.width)
                val b = (box[3] * sy).toInt().coerceIn(0, source.height)
                if (r <= l || b <= t) return@mapNotNull null
                val piece = Bitmap.createBitmap(source, l, t, r - l, b - t)
                try {
                    val out = ByteArrayOutputStream()
                    if (!piece.compress(Bitmap.CompressFormat.PNG, 100, out)) return@mapNotNull null
                    ImageCrop(id, box, Base64.getEncoder().encodeToString(out.toByteArray()))
                } finally {
                    piece.recycle()
                }
            }
        } finally {
            source.recycle()
        }
    }
}

/** What the overlay needs from a server; [FukidashiClient] is the real one. */
interface FukidashiApi {
    suspend fun health(baseUrl: String): Health

    suspend fun ocrImage(baseUrl: String, bytes: ByteArray, mime: String?): PageResult

    @Suppress("LongParameterList")
    suspend fun translateImage(
        baseUrl: String,
        bytes: ByteArray,
        mime: String?,
        profile: JsonObject?,
        clean: Boolean,
        rendered: Boolean,
        context: String?,
        deadline: Long,
        force: Boolean = false,
    ): ImageTranslateResult
}

/**
 * Talks to a Fukidashi Server. [translateImage] is the only place that knows the single-image
 * endpoints; if the server's answer changes, adapt it (and `ApiModels.kt`) here.
 */
class FukidashiClient(
    private val http: OkHttpClient,
    private val cropper: RenderedCropper,
    private val clock: () -> Long = System::currentTimeMillis,
) : FukidashiApi {
    private data class Reply(val code: Int, val body: ByteArray, val etag: String?)

    private class EtagEntry(val etag: String, val crops: List<ImageCrop>)

    private val healthCache = ConcurrentHashMap<String, Pair<Long, Health>>()
    private val etags = object : LinkedHashMap<String, EtagEntry>(16, 0.75f, true) {
        override fun removeEldestEntry(eldest: MutableMap.MutableEntry<String, EtagEntry>) = size > ETAG_ENTRIES
    }

    /** `GET /v1/health`, cached for a minute per address. */
    override suspend fun health(baseUrl: String): Health {
        val now = clock()
        healthCache[baseUrl]?.let { (at, health) -> if (now - at < HEALTH_TTL_MS) return health }
        val reply = send(Request.Builder().url(url(baseUrl, "v1/health").build()).build())
        if (reply.code != 200) throw apiError(reply)
        val health = decode<Health>(reply.body)
        healthCache[baseUrl] = clock() to health
        return health
    }

    /** `POST /v1/ocr/image`: the page's text boxes without a translation. */
    override suspend fun ocrImage(baseUrl: String, bytes: ByteArray, mime: String?): PageResult {
        val body = MultipartBody.Builder()
            .setType(MultipartBody.FORM)
            .addFormDataPart("image", IMAGE_FILE_NAME, bytes.toRequestBody(mime?.toMediaTypeOrNull()))
            .build()
        val reply = send(Request.Builder().url(url(baseUrl, "v1/ocr/image").build()).post(body).build())
        if (reply.code != 200) throw apiError(reply)
        return decode<PageResult>(reply.body)
    }

    /**
     * Translates one image: upload, then poll by id while the server answers 202, until [deadline]
     * (epoch millis on this client's clock). With [rendered], regions the server typeset come back as
     * per-region crops; if it sent none, the full rendered page is fetched and cut here.
     */
    override suspend fun translateImage(
        baseUrl: String,
        bytes: ByteArray,
        mime: String?,
        profile: JsonObject?,
        clean: Boolean,
        rendered: Boolean,
        context: String?,
        deadline: Long,
        force: Boolean,
    ): ImageTranslateResult {
        var reply = postTranslate(baseUrl, bytes, mime, profile, clean, rendered, context, deadline, force)
        var imageId: String? = null
        var position: Int? = null
        var reposted = false
        while (reply.code != 200) {
            when {
                reply.code == 202 -> {
                    val pending = decode<Pending>(reply.body)
                    imageId = pending.imageId ?: imageId ?: throw FukidashiException("Server answered 202 without an image id")
                    position = pending.position
                    val waitSeconds = waitSeconds(deadline)
                    if (waitSeconds < 0) {
                        throw FukidashiException("Server still working (queue position ${position ?: "unknown"})")
                    }
                    if (waitSeconds == 0) delay(minOf(POLL_PAUSE_MS, (deadline - clock()).coerceAtLeast(1)))
                    reply = getTranslated(baseUrl, imageId, deadline, clean, rendered)
                }

                reply.code == 404 && imageId != null && !reposted && errorCode(reply) == "image_not_found" -> {
                    // Evicted or the server restarted: upload once more.
                    reposted = true
                    reply = postTranslate(baseUrl, bytes, mime, profile, clean, rendered, context, deadline, force)
                }

                else -> throw apiError(reply)
            }
        }
        var result = decode<ImageTranslateResult>(reply.body)
        result.error?.let { throw FukidashiException(it) }
        if (rendered && result.regions.isNotEmpty() && result.rendered.isEmpty() && result.imageId != null) {
            result = result.copy(rendered = fullPageCrops(baseUrl, result, deadline))
        }
        return result
    }

    private suspend fun postTranslate(
        baseUrl: String,
        bytes: ByteArray,
        mime: String?,
        profile: JsonObject?,
        clean: Boolean,
        rendered: Boolean,
        context: String?,
        deadline: Long,
        force: Boolean,
    ): Reply {
        val base = url(baseUrl, "v1/images/translate")
        val body = MultipartBody.Builder()
            .setType(MultipartBody.FORM)
            .addFormDataPart("image", IMAGE_FILE_NAME, bytes.toRequestBody(mime?.toMediaTypeOrNull()))
            .apply {
                if (profile != null) addFormDataPart("render", profile.toString())
                if (!context.isNullOrBlank()) addFormDataPart("context", context)
            }
            .build()
        return sendWithRetry(deadline) {
            val url = base.build().newBuilder()
                .addQueryParameter("wait", maxOf(waitSeconds(deadline), 0).toString())
                .addQueryParameter("clean", if (clean) "1" else "0")
                .apply {
                    if (rendered) addQueryParameter("rendered", "1")
                    if (force) addQueryParameter("force", "1")
                }
                .build()
            Request.Builder().url(url).post(body).build()
        }
    }

    private suspend fun getTranslated(
        baseUrl: String,
        imageId: String,
        deadline: Long,
        clean: Boolean,
        rendered: Boolean,
    ): Reply {
        val base = url(baseUrl, "v1/images/$imageId/translated")
        return sendWithRetry(deadline) {
            val url = base.build().newBuilder()
                .addQueryParameter("wait", maxOf(waitSeconds(deadline), 0).toString())
                .addQueryParameter("clean", if (clean) "1" else "0")
                .apply { if (rendered) addQueryParameter("rendered", "1") }
                .build()
            Request.Builder().url(url).build()
        }
    }

    /** The server sent no per-region crops: fetch its full rendered page and cut the crops here. */
    private suspend fun fullPageCrops(baseUrl: String, result: ImageTranslateResult, deadline: Long): List<ImageCrop> {
        val imageId = checkNotNull(result.imageId)
        while (true) {
            val waitSeconds = waitSeconds(deadline)
            if (waitSeconds < 0) return emptyList()
            val memo = synchronized(etags) { etags[imageId] }
            val request = Request.Builder()
                .url(
                    url(baseUrl, "v1/images/$imageId/rendered")
                        .addQueryParameter("format", "png")
                        .addQueryParameter("wait", waitSeconds.toString())
                        .build(),
                )
                .apply { if (memo != null) header("If-None-Match", memo.etag) }
                .build()
            val reply = send(request)
            when (reply.code) {
                200 -> {
                    val boxes = result.regions
                        .filter { it.box.size >= 4 && !it.translated.isNullOrBlank() }
                        .map { it.id to it.box }
                    val crops = cropper.crop(reply.body, boxes, result.w, result.h)
                    reply.etag?.let { etag -> synchronized(etags) { etags[imageId] = EtagEntry(etag, crops) } }
                    return crops
                }

                304 -> return memo?.crops.orEmpty()

                202 -> if (waitSeconds == 0) delay(minOf(POLL_PAUSE_MS, (deadline - clock()).coerceAtLeast(1)))

                404 -> return emptyList()

                else -> throw apiError(reply)
            }
        }
    }

    /** Seconds the server may hold a request: at most 25, or -1 once [deadline] has passed. */
    private fun waitSeconds(deadline: Long): Int {
        val remaining = deadline - clock()
        return if (remaining <= 0) -1 else minOf(MAX_WAIT_SECONDS.toLong(), remaining / 1000).toInt()
    }

    private fun url(baseUrl: String, path: String): HttpUrl.Builder {
        val withScheme = if ("://" in baseUrl) baseUrl else "http://$baseUrl"
        val base = withScheme.toHttpUrlOrNull() ?: throw FukidashiException("Invalid server address: $baseUrl")
        return base.newBuilder().addPathSegments(path)
    }

    private suspend fun sendWithRetry(deadline: Long, build: () -> Request): Reply {
        var attempt = 0
        while (true) {
            val request = build()
            try {
                val reply = http.newCall(request).await()
                if (reply.code !in TRANSIENT_HTTP_CODES || attempt >= MAX_TRANSIENT_RETRIES || clock() >= deadline) {
                    return reply
                }
            } catch (e: IOException) {
                if (attempt >= MAX_TRANSIENT_RETRIES || clock() >= deadline) {
                    throw FukidashiException("Cannot reach ${request.url.host}: ${e.message ?: e.javaClass.simpleName}")
                }
            }
            attempt++
            delay(minOf(RETRY_BACKOFF_MS * attempt, (deadline - clock()).coerceAtLeast(1)))
        }
    }

    private suspend fun send(request: Request): Reply {
        val call = http.newCall(request)
        try {
            return call.await()
        } catch (e: IOException) {
            throw FukidashiException("Cannot reach ${request.url.host}: ${e.message ?: e.javaClass.simpleName}")
        }
    }

    private suspend fun Call.await(): Reply = suspendCancellableCoroutine { cont ->
        cont.invokeOnCancellation { cancel() }
        enqueue(
            object : Callback {
                override fun onFailure(call: Call, e: IOException) {
                    cont.resumeWithException(e)
                }

                override fun onResponse(call: Call, response: Response) {
                    try {
                        response.use { cont.resume(Reply(it.code, it.body.bytes(), it.header("ETag"))) }
                    } catch (e: IOException) {
                        cont.resumeWithException(e)
                    }
                }
            },
        )
    }

    private fun errorCode(reply: Reply): String? = runCatching { decode<ApiErrorBody>(reply.body).error }.getOrNull()

    private fun apiError(reply: Reply): FukidashiException {
        val parsed = runCatching { decode<ApiErrorBody>(reply.body) }.getOrNull()
        val message = parsed?.message?.takeIf { it.isNotBlank() } ?: parsed?.error?.takeIf { it.isNotBlank() }
        return FukidashiException(message ?: "Server answered HTTP ${reply.code}", parsed?.error?.takeIf { it.isNotBlank() })
    }

    private inline fun <reified T> decode(body: ByteArray): T = try {
        ApiJson.decodeFromString<T>(body.decodeToString())
    } catch (e: SerializationException) {
        throw FukidashiException("Unexpected answer from the server: ${e.message}")
    }

    private companion object {
        const val IMAGE_FILE_NAME = "page"
        const val HEALTH_TTL_MS = 60_000L
        const val MAX_WAIT_SECONDS = 25
        const val POLL_PAUSE_MS = 500L
        const val MAX_TRANSIENT_RETRIES = 2
        const val RETRY_BACKOFF_MS = 500L
        val TRANSIENT_HTTP_CODES = setOf(502, 503, 504)
        const val ETAG_ENTRIES = 16
    }
}
