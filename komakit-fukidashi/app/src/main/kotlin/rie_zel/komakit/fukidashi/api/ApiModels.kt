package rie_zel.komakit.fukidashi.api

import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json

/** Lenient on purpose: a newer server may add fields. */
internal val ApiJson = Json {
    ignoreUnknownKeys = true
    explicitNulls = false
}

@Serializable
data class Health(
    val name: String = "",
    val version: String = "",
    @SerialName("ocr_version") val ocrVersion: Int = 0,
    @SerialName("inpaint_version") val inpaintVersion: Int = 0,
    @SerialName("render_version") val renderVersion: Int = 0,
    @SerialName("typesetter_version") val typesetterVersion: Int = 0,
    @SerialName("translate_version") val translateVersion: Int = 0,
    val inpaint: Boolean = false,
    val render: Boolean = false,
    @SerialName("image_translate") val imageTranslate: Boolean = false,
)

/** The region's text pixels: a grayscale PNG (255 = text) covering the box, at its own reduced size. */
@Serializable
data class RegionMask(val w: Int = 0, val h: Int = 0, val png: String = "")

/** One text-line part inside a joined-bubble region. */
@Serializable
data class Part(
    val box: List<Int>,
    val outline: List<Int>? = null,
    val text: String,
)

@Serializable
data class Region(
    val id: Int,
    /** `[left, top, right, bottom]` in pixels of the decoded page. */
    val box: List<Int> = emptyList(),
    val vertical: Boolean = false,
    val text: String = "",
    val mask: RegionMask? = null,
    val translated: String? = null,
    /** The speech bubble around [box], `[left, top, right, bottom]`, when the detector found one. */
    val bubble: List<Int>? = null,
    /** The outer contour of the bubble around [box], `[left, top, right, bottom]`, when available. */
    val outline: List<Int>? = null,
    /** Available room around [box], `[left, top, right, bottom]`, when there is no bubble. */
    val room: List<Int>? = null,
    /** Sub-regions when multiple bubbles/lines were joined into one region. */
    val parts: List<Part>? = null,
)

/** `POST /v1/ocr/image`. */
@Serializable
data class PageResult(
    val w: Int = 0,
    val h: Int = 0,
    val regions: List<Region> = emptyList(),
    val error: String? = null,
)

/** A PNG (base64) of exactly [box]; used for clean patches and for typeset page crops. */
@Serializable
data class ImageCrop(
    val id: Int,
    val box: List<Int> = emptyList(),
    val png: String = "",
)

/** `POST /v1/images/translate` and `GET /v1/images/{id}/translated`. */
@Serializable
data class ImageTranslateResult(
    @SerialName("image_id") val imageId: String? = null,
    val w: Int = 0,
    val h: Int = 0,
    val regions: List<Region> = emptyList(),
    val patches: List<ImageCrop> = emptyList(),
    val rendered: List<ImageCrop> = emptyList(),
    val lang: String? = null,
    val partial: Boolean = false,
    val error: String? = null,
)

/** The `202` answer while the server still works. */
@Serializable
data class Pending(
    val status: String = "pending",
    @SerialName("image_id") val imageId: String? = null,
    val position: Int? = null,
)

@Serializable
data class ApiErrorBody(val error: String = "", val message: String = "")
