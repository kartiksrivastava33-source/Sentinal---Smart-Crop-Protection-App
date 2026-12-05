package com.example.sentinel

import android.Manifest
import android.annotation.SuppressLint
import android.app.Application
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Build
import androidx.core.app.NotificationCompat
import androidx.core.app.NotificationManagerCompat
import androidx.core.content.ContextCompat
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.example.sentinel.data.EventKind
import com.example.sentinel.data.FieldEvent
import com.example.sentinel.data.LiveDetections
import com.example.sentinel.data.SentinelApi
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/** Everything the screens need, refreshed from the Jetson every few seconds. */
data class SentinelUiState(
    val baseUrl: String,
    val online: Boolean = false,
    val connecting: Boolean = true,
    val lastError: String? = null,
    val lastUpdated: Long? = null,
    val health: Map<String, String> = emptyMap(),
    val status: Map<String, String> = emptyMap(),
    val deterrent: Map<String, String> = emptyMap(),
    val audio: Map<String, String> = emptyMap(),
    val live: LiveDetections? = null,
    val events: List<FieldEvent> = emptyList(),   // pest + wildlife, newest first
    val unreadKeys: Set<String> = emptySet()
)

class SentinelViewModel(app: Application) : AndroidViewModel(app) {

    private val prefs = app.getSharedPreferences("sentinel", Context.MODE_PRIVATE)
    private val notifier = AlertNotifier(app)

    private val _state = MutableStateFlow(
        SentinelUiState(baseUrl = prefs.getString(KEY_URL, null) ?: SentinelApi.DEFAULT_URL)
    )
    val state: StateFlow<SentinelUiState> = _state.asStateFlow()

    /** All events seen in this app session. The Jetson keeps pest events only in RAM,
     *  so the app remembers them too in case the server list is trimmed. */
    private val knownEvents = LinkedHashMap<String, FieldEvent>()
    private var firstLoad = true
    private var pollJob: Job? = null
    @Volatile private var generation = 0

    init { startPolling() }

    fun setBaseUrl(raw: String) {
        var url = raw.trim().trimEnd('/')
        if (url.isEmpty()) return
        if (!url.startsWith("http://") && !url.startsWith("https://")) url = "http://$url"
        if (!Regex(":\\d+$").containsMatchIn(url.substringAfter("://"))) url = "$url:8080"
        prefs.edit().putString(KEY_URL, url).apply()
        generation++
        synchronized(knownEvents) { knownEvents.clear() }
        firstLoad = true
        _state.value = SentinelUiState(baseUrl = url)
        startPolling()
    }

    fun refreshNow() = startPolling()

    fun markRead(key: String) = _state.update { it.copy(unreadKeys = it.unreadKeys - key) }

    fun markAllRead() = _state.update { it.copy(unreadKeys = emptySet()) }

    fun setDeterrentEnabled(enabled: Boolean) {
        viewModelScope.launch(Dispatchers.IO) {
            try {
                val result = SentinelApi(_state.value.baseUrl).setDeterrentEnabled(enabled)
                _state.update { it.copy(deterrent = result) }
            } catch (e: Exception) {
                _state.update { it.copy(lastError = e.message ?: "Relay control failed") }
            }
        }
    }

    fun setAudioEnabled(enabled: Boolean) = control { it.setAudioEnabled(enabled) }
    fun playAudio(animal: String) = control { it.playAudio(animal) }
    fun stopAudio() = control { it.stopAudio() }

    private fun control(action: (SentinelApi) -> Map<String, String>) {
        viewModelScope.launch(Dispatchers.IO) {
            try {
                val api = SentinelApi(_state.value.baseUrl)
                val result = action(api)
                _state.update { it.copy(audio = result) }
            } catch (e: Exception) {
                _state.update { it.copy(lastError = e.message ?: "Control request failed") }
            }
        }
    }


    private fun startPolling() {
        pollJob?.cancel()
        val myGen = ++generation
        pollJob = viewModelScope.launch {
            var tick = 0
            while (isActive) {
                pollOnce(includeSlow = tick % 5 == 0, myGen)   // status/deterrent every ~10 s
                tick++
                delay(POLL_MS)
            }
        }
    }

    private suspend fun pollOnce(includeSlow: Boolean, myGen: Int) = withContext(Dispatchers.IO) {
        val api = SentinelApi(_state.value.baseUrl)
        try {
            val (ok, health) = api.health()
            val live = runCatching { api.detections() }.getOrNull()
            val pest = runCatching { api.pestEvents(100) }.getOrNull()
            val wild = runCatching { api.wildlifeEvents() }.getOrNull()
            val status = if (includeSlow) runCatching { api.status() }.getOrNull() else null
            val deterrent = if (includeSlow) runCatching { api.deterrentStatus() }.getOrNull() else null
            val audio = if (includeSlow) runCatching { api.audioStatus() }.getOrNull() else null

            // A newer poll (or a new URL) has started: drop this stale result.
            if (myGen != generation) return@withContext

            val newOnes = mutableListOf<FieldEvent>()
            val snapshot: List<FieldEvent> = synchronized(knownEvents) {
                for (e in (pest.orEmpty() + wild.orEmpty())) {
                    if (!knownEvents.containsKey(e.key)) newOnes += e
                    knownEvents[e.key] = e
                }
                while (knownEvents.size > MAX_EVENTS) knownEvents.remove(knownEvents.keys.first())
                knownEvents.values.toList()
            }

            val sorted = snapshot.sortedWith(
                compareByDescending<FieldEvent> { it.epochMillis ?: Long.MIN_VALUE }
                    .thenByDescending { it.id.toLongOrNull() ?: Long.MIN_VALUE }
            )

            val announce = if (firstLoad) emptyList() else newOnes
            firstLoad = false
            announce.take(3).forEach { notifier.notify(it) }

            _state.update { s ->
                s.copy(
                    online = ok,
                    connecting = false,
                    lastError = if (ok) null else "Jetson replied but reports ok=false",
                    lastUpdated = System.currentTimeMillis(),
                    health = health,
                    status = status ?: s.status,
                    deterrent = deterrent ?: s.deterrent,
                    audio = audio ?: s.audio,
                    live = live ?: s.live,
                    events = sorted,
                    unreadKeys = s.unreadKeys + announce.map { it.key }
                )
            }
        } catch (e: Exception) {
            if (myGen != generation) return@withContext
            _state.update {
                it.copy(
                    online = false,
                    connecting = false,
                    lastError = e.message ?: e.javaClass.simpleName
                )
            }
        }
    }

    companion object {
        private const val KEY_URL = "base_url"
        private const val POLL_MS = 2000L
        private const val MAX_EVENTS = 500
    }
}

/** Shows a phone notification for each newly confirmed event (while the app is running). */
class AlertNotifier(private val ctx: Context) {

    init {
        val channel = NotificationChannel(CHANNEL, "Field alerts", NotificationManager.IMPORTANCE_HIGH)
        channel.description = "New pest and wildlife events from the Sentinel field unit"
        ctx.getSystemService(NotificationManager::class.java).createNotificationChannel(channel)
    }

    @SuppressLint("MissingPermission")
    fun notify(e: FieldEvent) {
        if (Build.VERSION.SDK_INT >= 33 &&
            ContextCompat.checkSelfPermission(ctx, Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED
        ) return

        val open = PendingIntent.getActivity(
            ctx, 0,
            Intent(ctx, MainActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        )
        val kind = if (e.kind == EventKind.PEST) "Pest" else "Wildlife"
        val details = listOfNotNull(e.zone?.let { "zone $it" }, e.confidence?.let { "${pct(it)} confidence" })
            .joinToString(" · ")
        val n = NotificationCompat.Builder(ctx, CHANNEL)
            .setSmallIcon(android.R.drawable.ic_dialog_alert)
            .setContentTitle("$kind detected: ${prettyClass(e.className)}")
            .setContentText(details.ifEmpty { "Open Sentinel for details" })
            .setPriority(NotificationCompat.PRIORITY_HIGH)
            .setContentIntent(open)
            .setAutoCancel(true)
            .build()
        try {
            NotificationManagerCompat.from(ctx).notify(e.key.hashCode(), n)
        } catch (_: SecurityException) { }
    }

    companion object { const val CHANNEL = "sentinel_alerts" }
}
