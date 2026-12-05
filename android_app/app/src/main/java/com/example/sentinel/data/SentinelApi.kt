package com.example.sentinel.data

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import org.json.JSONArray
import org.json.JSONObject
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL
import java.time.Instant
import java.time.LocalDateTime
import java.time.OffsetDateTime
import java.time.ZoneId

/* ───────────────────────────── Data models ───────────────────────────── */

/** One box from GET /api/detections. */
data class Detection(
    val category: String,      // "wildlife", "pest", "person" …
    val className: String,     // "Whitefly", "wild_boar" …
    val confidence: Double?,
    val trackingId: String?
)

/** Whole response of GET /api/detections. */
data class LiveDetections(
    val timestamp: String?,
    val cameraFps: Double?,
    val aiFps: Double?,
    val detections: List<Detection>
)

enum class EventKind { PEST, WILDLIFE }

/** A confirmed event from /api/pest/events or /api/events. */
data class FieldEvent(
    val kind: EventKind,
    val id: String,
    val hasServerId: Boolean,  // true when the server sent an event_id (needed for snapshots)
    val className: String,
    val confidence: Double?,
    val timestamp: String?,
    val epochMillis: Long?,
    val zone: String?,
    val centerX: Double?,      // 0..1 position in camera frame (pest events)
    val centerY: Double?,
    val deterrentTriggered: Boolean?
) {
    val key: String get() = "${kind.name}-$id"
}

/* ───────────────────────────── API client ───────────────────────────── */

/**
 * Talks to the Flask server on the Jetson Nano (default http://192.168.55.1:8080).
 * Uses only Android built-ins (HttpURLConnection + org.json), so no extra libraries.
 * All calls are blocking: call them from Dispatchers.IO.
 */
class SentinelApi(baseUrl: String) {

    val base: String = baseUrl.trim().trimEnd('/')

    val streamUrl: String get() = "$base/stream.mjpg"
    fun snapshotUrl(eventId: String): String = "$base/api/events/$eventId/snapshot.jpg"

    private fun get(path: String, timeoutMs: Int = 4000): String {
        val conn = URL(base + path).openConnection() as HttpURLConnection
        conn.connectTimeout = timeoutMs
        conn.readTimeout = timeoutMs
        conn.setRequestProperty("Accept", "application/json")
        conn.setRequestProperty("User-Agent", "SentinelApp/1.0")
        try {
            val code = conn.responseCode
            if (code !in 200..299) throw IOException("HTTP $code from $path")
            return conn.inputStream.bufferedReader().use { it.readText() }
        } finally {
            conn.disconnect()
        }
    }

    private fun post(path: String, json: JSONObject): String {
        val conn = URL(base + path).openConnection() as HttpURLConnection
        conn.requestMethod = "POST"
        conn.connectTimeout = 4000
        conn.readTimeout = 4000
        conn.doOutput = true
        conn.setRequestProperty("Content-Type", "application/json")
        conn.setRequestProperty("Accept", "application/json")
        try {
            conn.outputStream.use { it.write(json.toString().toByteArray(Charsets.UTF_8)) }
            val code = conn.responseCode
            val stream = if (code in 200..299) conn.inputStream else conn.errorStream
            val body = stream?.bufferedReader()?.use { it.readText() } ?: ""
            if (code !in 200..299) throw IOException("HTTP $code: $body")
            return body
        } finally { conn.disconnect() }
    }

    fun setDeterrentEnabled(enabled: Boolean): Map<String, String> =
        flatten(JSONObject(post("/api/deterrent/enable", JSONObject().put("enabled", enabled))))
    fun audioStatus(): Map<String, String> = flatten(JSONObject(get("/api/audio/status")))
    fun setAudioEnabled(enabled: Boolean): Map<String, String> =
        flatten(JSONObject(post("/api/audio/enable", JSONObject().put("enabled", enabled))))
    fun playAudio(animal: String): Map<String, String> =
        flatten(JSONObject(post("/api/audio/play", JSONObject().put("animal", animal))))
    fun stopAudio(): Map<String, String> =
        flatten(JSONObject(post("/api/audio/stop", JSONObject())))

    /** GET /api/app/health → (ok, all fields flattened for display). */
    fun health(): Pair<Boolean, Map<String, String>> {
        val o = JSONObject(get("/api/app/health"))
        return o.optBoolean("ok", false) to flatten(o)
    }

    /** GET /api/status → all fields flattened (model, classes, thresholds, …). */
    fun status(): Map<String, String> = flatten(JSONObject(get("/api/status")))

    /** GET /api/deterrent/status → all fields flattened. */
    fun deterrentStatus(): Map<String, String> = flatten(JSONObject(get("/api/deterrent/status")))

    /** GET /api/detections → current boxes in the camera frame. */
    fun detections(): LiveDetections {
        val o = JSONObject(get("/api/detections"))
        val arr = o.optJSONArray("detections") ?: JSONArray()
        val list = (0 until arr.length()).mapNotNull { i ->
            val d = arr.optJSONObject(i) ?: return@mapNotNull null
            Detection(
                category = str(d, "category") ?: "object",
                className = str(d, "class_name", "label", "animal") ?: "unknown",
                confidence = dbl(d, "confidence", "score"),
                trackingId = str(d, "tracking_id", "track_id")
            )
        }
        return LiveDetections(
            timestamp = str(o, "timestamp"),
            cameraFps = dbl(o, "camera_fps"),
            aiFps = dbl(o, "ai_fps"),
            detections = list
        )
    }

    /** GET /api/pest/events?limit=N */
    fun pestEvents(limit: Int = 50): List<FieldEvent> =
        parseEvents(get("/api/pest/events?limit=$limit"), EventKind.PEST)

    /** GET /api/events (confirmed wildlife events) */
    fun wildlifeEvents(): List<FieldEvent> =
        parseEvents(get("/api/events"), EventKind.WILDLIFE)

    /* ───────────── parsing helpers (tolerant of small format differences) ───────────── */

    private fun parseEvents(body: String, kind: EventKind): List<FieldEvent> {
        val t = body.trim()
        val arr: JSONArray = if (t.startsWith("[")) JSONArray(t) else {
            val o = JSONObject(t)
            listOf("events", "items", "data", "results")
                .firstNotNullOfOrNull { o.optJSONArray(it) } ?: JSONArray()
        }
        return (0 until arr.length()).mapNotNull { i ->
            arr.optJSONObject(i)?.let { parseEvent(it, kind) }
        }
    }

    private fun parseEvent(o: JSONObject, kind: EventKind): FieldEvent {
        val serverId = str(o, "event_id", "id")
        val className = str(o, "class_name", "animal", "label", "species", "class") ?: "unknown"
        val ts = str(o, "timestamp", "time", "created_at")
        val fallbackId = "${ts ?: ""}|$className|${str(o, "tracking_id") ?: ""}|${o.toString().hashCode()}"
        return FieldEvent(
            kind = kind,
            id = serverId ?: fallbackId,
            hasServerId = serverId != null,
            className = className,
            confidence = dbl(o, "confidence", "score"),
            timestamp = ts,
            epochMillis = parseEpochMillis(ts),
            zone = str(o, "zone", "zone_id"),
            centerX = dbl(o, "center_x_norm"),
            centerY = dbl(o, "center_y_norm"),
            deterrentTriggered = if (o.has("deterrent_triggered") && !o.isNull("deterrent_triggered"))
                o.optBoolean("deterrent_triggered") else null
        )
    }

    companion object {
        const val DEFAULT_URL = "http://192.168.55.1:8080"

        /** Downloads an image (snapshot). Returns null on any failure. Call from IO. */
        fun loadBitmap(url: String, timeoutMs: Int = 6000): Bitmap? = try {
            val conn = URL(url).openConnection() as HttpURLConnection
            conn.connectTimeout = timeoutMs
            conn.readTimeout = timeoutMs
            try {
                if (conn.responseCode in 200..299) conn.inputStream.use { BitmapFactory.decodeStream(it) } else null
            } finally {
                conn.disconnect()
            }
        } catch (_: Exception) {
            null
        }

        fun str(o: JSONObject, vararg keys: String): String? {
            for (k in keys) if (o.has(k) && !o.isNull(k)) {
                val v = o.get(k).toString()
                if (v.isNotBlank()) return v
            }
            return null
        }

        fun dbl(o: JSONObject, vararg keys: String): Double? {
            for (k in keys) if (o.has(k) && !o.isNull(k)) {
                val v = o.optDouble(k)
                if (!v.isNaN()) return v
            }
            return null
        }

        /** Accepts ISO-8601 with or without offset, or epoch seconds/millis. */
        fun parseEpochMillis(ts: String?): Long? {
            if (ts.isNullOrBlank()) return null
            ts.toDoubleOrNull()?.let { n -> return if (n > 1e12) n.toLong() else (n * 1000).toLong() }
            return try {
                OffsetDateTime.parse(ts).toInstant().toEpochMilli()
            } catch (_: Exception) {
                try {
                    LocalDateTime.parse(ts.replace(' ', 'T'))
                        .atZone(ZoneId.systemDefault()).toInstant().toEpochMilli()
                } catch (_: Exception) {
                    try { Instant.parse(ts).toEpochMilli() } catch (_: Exception) { null }
                }
            }
        }

        /** Turns nested JSON into "key" → "value" rows for display. */
        fun flatten(o: JSONObject, prefix: String = "", depth: Int = 0, out: MutableMap<String, String> = linkedMapOf()): Map<String, String> {
            val keys = o.keys()
            while (keys.hasNext()) {
                val k = keys.next()
                val name = if (prefix.isEmpty()) k else "$prefix.$k"
                when (val v = o.opt(k)) {
                    null, JSONObject.NULL -> out[name] = "—"
                    is JSONObject -> if (depth < 2) flatten(v, name, depth + 1, out) else out[name] = "{…}"
                    is JSONArray -> {
                        val scalars = (0 until v.length()).all { v.opt(it) !is JSONObject && v.opt(it) !is JSONArray }
                        out[name] = if (scalars && v.length() <= 12)
                            (0 until v.length()).joinToString(", ") { v.opt(it).toString() }
                        else "[${v.length()} items]"
                    }
                    else -> out[name] = v.toString()
                }
            }
            return out
        }
    }
}
