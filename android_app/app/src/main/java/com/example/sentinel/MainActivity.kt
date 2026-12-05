package com.example.sentinel

import android.Manifest
import android.annotation.SuppressLint
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.os.Build
import android.os.Bundle
import android.webkit.WebView
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import com.example.sentinel.data.EventKind
import com.example.sentinel.data.FieldEvent
import com.example.sentinel.data.SentinelApi
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

val DarkBg      = Color(0xFF0A0F0D)
val CardBg      = Color(0xFF121A15)
val GreenAccent = Color(0xFF00FF7F)
val GreenDim    = Color(0xFF1A4D2E)
val OrangeAlert = Color(0xFFFF6B35)
val RedAlert    = Color(0xFFFF2D55)
val TextPrimary = Color(0xFFE8F5E9)
val TextSecond  = Color(0xFF6B8F71)
val BorderColor = Color(0xFF1F3325)

class MainActivity : ComponentActivity() {

    private val vm: SentinelViewModel by viewModels()

    private val askNotifications =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { /* nothing to do */ }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()

        if (Build.VERSION.SDK_INT >= 33 &&
            ContextCompat.checkSelfPermission(this, Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED
        ) askNotifications.launch(Manifest.permission.POST_NOTIFICATIONS)

        setContent {
            SentinelTheme { SentinelApp(vm) }
        }
    }
}

@Composable
fun SentinelTheme(content: @Composable () -> Unit) {
    MaterialTheme(
        colorScheme = darkColorScheme(
            background = DarkBg, surface = CardBg, primary = GreenAccent,
            onBackground = TextPrimary, onSurface = TextPrimary
        ),
        content = content
    )
}

sealed class Screen(val route: String, val icon: ImageVector, val label: String) {
    object Dashboard : Screen("dashboard", Icons.Default.Home, "Home")
    object LiveFeed  : Screen("live_feed", Icons.Default.Videocam, "Live")
    object Map       : Screen("map", Icons.Default.Map, "Map")
    object Alerts    : Screen("alerts", Icons.Default.Notifications, "Alerts")
    object System    : Screen("system", Icons.Default.Settings, "System")
}

@Composable
fun SentinelApp(vm: SentinelViewModel) {
    val state by vm.state.collectAsState()
    var currentScreen by remember { mutableStateOf<Screen>(Screen.Dashboard) }
    val screens = listOf(Screen.Dashboard, Screen.LiveFeed, Screen.Map, Screen.Alerts, Screen.System)

    Scaffold(
        containerColor = DarkBg,
        bottomBar = {
            NavigationBar(
                containerColor = CardBg,
                tonalElevation = 0.dp,
                modifier = Modifier.border(1.dp, BorderColor, RoundedCornerShape(topStart = 16.dp, topEnd = 16.dp))
            ) {
                screens.forEach { screen ->
                    NavigationBarItem(
                        selected = currentScreen == screen,
                        onClick = { currentScreen = screen },
                        icon = {
                            BadgedBox(badge = {
                                if (screen == Screen.Alerts && state.unreadKeys.isNotEmpty())
                                    Badge(containerColor = RedAlert) { Text("${state.unreadKeys.size}") }
                            }) {
                                Icon(screen.icon, null, tint = if (currentScreen == screen) GreenAccent else TextSecond)
                            }
                        },
                        label = { Text(screen.label, fontSize = 10.sp, color = if (currentScreen == screen) GreenAccent else TextSecond) },
                        colors = NavigationBarItemDefaults.colors(indicatorColor = GreenDim)
                    )
                }
            }
        }
    ) { padding ->
        Box(Modifier.padding(padding)) {
            when (currentScreen) {
                Screen.Dashboard -> DashboardScreen(state, onRefresh = vm::refreshNow, onOpenLive = { currentScreen = Screen.LiveFeed })
                Screen.LiveFeed  -> LiveFeedScreen(state)
                Screen.Map       -> FarmMapScreen(state)
                Screen.Alerts    -> AlertsScreen(state, onRead = vm::markRead, onReadAll = vm::markAllRead)
                Screen.System    -> SystemHealthScreen(
                    state, onSaveUrl = vm::setBaseUrl, onRefresh = vm::refreshNow,
                    onRelayEnable = { vm.setDeterrentEnabled(true) },
                    onRelayDisable = { vm.setDeterrentEnabled(false) },
                    onAudioEnable = { vm.setAudioEnabled(true) },
                    onAudioDisable = { vm.setAudioEnabled(false) },
                    onPlayNilgai = { vm.playAudio("nilgai") },
                    onPlayBoar = { vm.playAudio("wild_boar") },
                    onStopAudio = vm::stopAudio
                )
            }
        }
    }
}

private fun eventColor(e: FieldEvent) = if (e.kind == EventKind.WILDLIFE) RedAlert else OrangeAlert

private fun eventSubtitle(e: FieldEvent): String = listOfNotNull(
    if (e.kind == EventKind.WILDLIFE) "Wildlife" else "Pest",
    e.zone?.let { "Zone $it" },
    e.confidence?.let { pct(it) },
    if (e.deterrentTriggered == true) "Deterrent fired" else null
).joinToString(" · ")

// ── Connection banner (shown on every screen when offline) ───────────────────
@Composable
fun OfflineBanner(state: SentinelUiState) {
    if (state.online) return
    Box(
        Modifier.fillMaxWidth().clip(RoundedCornerShape(12.dp)).background(Color(0xFF3D1A1A))
            .border(1.dp, RedAlert.copy(0.4f), RoundedCornerShape(12.dp)).padding(12.dp)
    ) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Icon(Icons.Default.WifiOff, null, tint = RedAlert, modifier = Modifier.size(18.dp))
            Spacer(Modifier.width(8.dp))
            Column {
                Text(if (state.connecting) "Connecting to ${state.baseUrl}…" else "Jetson not reachable",
                    color = TextPrimary, fontSize = 13.sp, fontWeight = FontWeight.SemiBold)
                if (!state.connecting) Text("${state.baseUrl} · ${state.lastError ?: "no response"}",
                    color = TextSecond, fontSize = 11.sp, maxLines = 2, overflow = TextOverflow.Ellipsis)
            }
        }
    }
}

// ── Dashboard ────────────────────────────────────────────────────────────────
@Composable
fun DashboardScreen(state: SentinelUiState, onRefresh: () -> Unit, onOpenLive: () -> Unit) {
    val today = state.events.filter { isToday(it.epochMillis) }
    val latest = state.events.firstOrNull()
    val inView = state.live?.detections?.size ?: 0

    LazyColumn(
        Modifier.fillMaxSize().background(DarkBg).padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        item {
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween, verticalAlignment = Alignment.CenterVertically) {
                Column {
                    Text("SENTINEL", fontSize = 26.sp, fontWeight = FontWeight.Black, color = GreenAccent, letterSpacing = 4.sp)
                    Text("Field Monitor · ${if (state.online) "Online" else "Offline"}", fontSize = 12.sp, color = TextSecond)
                }
                Box(Modifier.size(48.dp).clip(CircleShape).background(if (state.online) GreenDim else Color(0xFF3D1A1A)), contentAlignment = Alignment.Center) {
                    Icon(Icons.Default.Shield, null, tint = if (state.online) GreenAccent else RedAlert, modifier = Modifier.size(24.dp))
                }
            }
            Spacer(Modifier.height(8.dp))
        }
        item {
            if (state.online) {
                Box(
                    Modifier.fillMaxWidth().clip(RoundedCornerShape(16.dp))
                        .background(Brush.horizontalGradient(listOf(GreenDim, Color(0xFF0D2B1A))))
                        .border(1.dp, GreenAccent.copy(alpha = 0.3f), RoundedCornerShape(16.dp)).padding(20.dp)
                ) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Box(Modifier.size(10.dp).clip(CircleShape).background(GreenAccent))
                        Spacer(Modifier.width(12.dp))
                        Column {
                            Text("Jetson Online & Monitoring", fontWeight = FontWeight.Bold, color = TextPrimary, fontSize = 15.sp)
                            Text(
                                if (latest != null) "Last event: ${prettyClass(latest.className)} · ${timeAgo(latest.epochMillis)}"
                                else "No confirmed events yet",
                                fontSize = 12.sp, color = TextSecond
                            )
                        }
                    }
                }
            } else OfflineBanner(state)
        }
        item {
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                StatCard("Events Today", "${today.size}", Icons.Default.Warning, OrangeAlert, Modifier.weight(1f))
                StatCard("Pests Today", "${today.count { it.kind == EventKind.PEST }}", Icons.Default.BugReport, OrangeAlert, Modifier.weight(1f))
                StatCard("Wildlife Today", "${today.count { it.kind == EventKind.WILDLIFE }}", Icons.Default.Pets, RedAlert, Modifier.weight(1f))
            }
        }
        item {
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                StatCard("In View Now", "$inView", Icons.Default.Visibility, GreenAccent, Modifier.weight(1f))
                StatCard("AI FPS", state.live?.aiFps?.let { "%.1f".format(it) } ?: "—", Icons.Default.Speed, Color(0xFF64B5F6), Modifier.weight(1f))
                StatCard("Camera FPS", state.live?.cameraFps?.let { "%.0f".format(it) } ?: "—", Icons.Default.Videocam, Color(0xFF64B5F6), Modifier.weight(1f))
            }
        }
        item {
            SectionTitle("Quick Actions")
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                ActionButton("Refresh", Icons.Default.Refresh, GreenAccent, Modifier.weight(1f)) { onRefresh() }
                ActionButton("Live View", Icons.Default.Videocam, OrangeAlert, Modifier.weight(1f)) { onOpenLive() }
            }
        }
        item { SectionTitle("Recent Activity") }
        if (state.events.isEmpty()) {
            item { Text("Nothing recorded yet. Confirmed pest and wildlife events will appear here.", color = TextSecond, fontSize = 12.sp) }
        } else {
            items(state.events.take(8), key = { it.key }) { e ->
                ActivityRow("${prettyClass(e.className)} detected${e.zone?.let { " - Zone $it" } ?: ""}", timeAgo(e.epochMillis), eventColor(e))
            }
        }
    }
}

// ── Live Feed ────────────────────────────────────────────────────────────────
@SuppressLint("SetJavaScriptEnabled")
@Composable
fun LiveFeedScreen(state: SentinelUiState) {
    var videoOn by remember { mutableStateOf(true) }
    var reloadKey by remember { mutableStateOf(0) }
    val api = remember(state.baseUrl) { SentinelApi(state.baseUrl) }
    val live = state.live

    LazyColumn(Modifier.fillMaxSize().background(DarkBg).padding(16.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
        item { ScreenHeader("Live Preview", Icons.Default.Videocam) }
        item { OfflineBanner(state) }
        item {
            Box(
                Modifier.fillMaxWidth().height(240.dp).clip(RoundedCornerShape(16.dp))
                    .background(Color(0xFF050D08))
                    .border(1.dp, if (videoOn && state.online) GreenAccent.copy(0.4f) else BorderColor, RoundedCornerShape(16.dp)),
                contentAlignment = Alignment.Center
            ) {
                if (videoOn && state.online) {
                    key(reloadKey, api.streamUrl) {
                        MjpegView(api.base, api.streamUrl, Modifier.fillMaxSize())
                    }
                    Box(Modifier.align(Alignment.TopStart).padding(12.dp)) {
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Box(Modifier.size(8.dp).clip(CircleShape).background(RedAlert))
                            Spacer(Modifier.width(4.dp))
                            Text("LIVE", color = RedAlert, fontSize = 11.sp, fontWeight = FontWeight.Bold)
                        }
                    }
                } else {
                    Column(horizontalAlignment = Alignment.CenterHorizontally) {
                        Icon(Icons.Default.VideocamOff, null, tint = TextSecond, modifier = Modifier.size(48.dp))
                        Text(if (!state.online) "Jetson offline" else "Video hidden", color = TextSecond, fontSize = 14.sp)
                    }
                }
            }
        }
        item {
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                ActionButton(if (videoOn) "Hide Video" else "Show Video", if (videoOn) Icons.Default.VideocamOff else Icons.Default.Videocam,
                    if (videoOn) RedAlert else GreenAccent, Modifier.weight(1f)) { videoOn = !videoOn }
                ActionButton("Reload Stream", Icons.Default.Refresh, OrangeAlert, Modifier.weight(1f)) { reloadKey++ }
            }
            Spacer(Modifier.height(4.dp))
            Text("Hiding the video only stops streaming to this phone. Detection keeps running on the Jetson.",
                color = TextSecond, fontSize = 11.sp)
        }
        item {
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                HealthMetricText("Camera FPS", live?.cameraFps?.let { "%.0f".format(it) } ?: "—", Modifier.weight(1f))
                HealthMetricText("AI FPS", live?.aiFps?.let { "%.1f".format(it) } ?: "—", Modifier.weight(1f))
                HealthMetricText("In View", "${live?.detections?.size ?: 0}", Modifier.weight(1f))
            }
        }
        item { SectionTitle("Detected In Frame Right Now") }
        val dets = live?.detections.orEmpty()
        if (dets.isEmpty()) {
            item { Text("Nothing detected in the current frame.", color = TextSecond, fontSize = 12.sp) }
        } else {
            items(dets) { d ->
                val color = when (d.category.lowercase()) {
                    "pest" -> OrangeAlert
                    "person" -> Color(0xFF64B5F6)
                    else -> RedAlert
                }
                SentinelCard {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Box(Modifier.size(8.dp).clip(CircleShape).background(color))
                        Spacer(Modifier.width(12.dp))
                        Column(Modifier.weight(1f)) {
                            Text(prettyClass(d.className), color = TextPrimary, fontWeight = FontWeight.SemiBold, fontSize = 14.sp)
                            Text(prettyClass(d.category) + (d.trackingId?.let { " · Track #$it" } ?: ""), color = TextSecond, fontSize = 12.sp)
                        }
                        Text(d.confidence?.let { pct(it) } ?: "—", color = color, fontWeight = FontWeight.Bold)
                    }
                }
            }
        }
    }
}

/** Shows the Jetson's MJPEG stream (/stream.mjpg) inside a WebView <img>. */
@SuppressLint("SetJavaScriptEnabled")
@Composable
fun MjpegView(baseUrl: String, streamUrl: String, modifier: Modifier) {
    val html = """
        <html><head><meta name="viewport" content="width=device-width,initial-scale=1">
        <style>html,body{margin:0;height:100%;background:#050D08;display:flex;align-items:center;justify-content:center}
        img{max-width:100%;max-height:100%;object-fit:contain}
        p{display:none;color:#6B8F71;font-family:sans-serif;font-size:14px}</style></head>
        <body><img src="$streamUrl" onerror="this.style.display='none';document.getElementById('m').style.display='block'">
        <p id="m">Stream unavailable</p></body></html>
    """.trimIndent()
    AndroidView(
        factory = { ctx ->
            WebView(ctx).apply {
                setBackgroundColor(0xFF050D08.toInt())
                settings.javaScriptEnabled = true
                loadDataWithBaseURL("$baseUrl/", html, "text/html", "UTF-8", null)
            }
        },
        onRelease = { it.stopLoading(); it.destroy() },
        modifier = modifier
    )
}

// ── Farm Map ─────────────────────────────────────────────────────────────────
@Composable
fun FarmMapScreen(state: SentinelUiState) {
    val grid = 5
    val positioned = state.events.filter { it.centerX != null && it.centerY != null }
    val counts = Array(grid) { IntArray(grid) }
    positioned.forEach { e ->
        val c = (e.centerX!! * grid).toInt().coerceIn(0, grid - 1)
        val r = (e.centerY!! * grid).toInt().coerceIn(0, grid - 1)
        counts[r][c]++
    }
    val maxCount = counts.maxOf { row -> row.maxOrNull() ?: 0 }
    val byZone = state.events.groupingBy { it.zone ?: "Unzoned" }.eachCount()
        .entries.sortedByDescending { it.value }.take(6)
    val maxZone = byZone.maxOfOrNull { it.value } ?: 1

    LazyColumn(Modifier.fillMaxSize().background(DarkBg).padding(16.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
        item { ScreenHeader("Farm Health Map", Icons.Default.Map) }
        item { OfflineBanner(state) }
        item {
            Box(
                Modifier.fillMaxWidth().height(280.dp).clip(RoundedCornerShape(16.dp))
                    .background(Color(0xFF050D08)).border(1.dp, BorderColor, RoundedCornerShape(16.dp)).padding(16.dp)
            ) {
                if (positioned.isEmpty()) {
                    Text("No positioned events yet.\nThe heatmap fills in as pest events arrive.",
                        color = TextSecond, fontSize = 12.sp, textAlign = TextAlign.Center, modifier = Modifier.align(Alignment.Center))
                } else {
                    Column(Modifier.fillMaxSize(), verticalArrangement = Arrangement.SpaceEvenly) {
                        for (r in 0 until grid) {
                            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceEvenly) {
                                for (c in 0 until grid) {
                                    val n = counts[r][c]
                                    val heat = if (maxCount == 0) 0f else n.toFloat() / maxCount
                                    Box(
                                        Modifier.size(44.dp).clip(RoundedCornerShape(8.dp))
                                            .background(if (n == 0) BorderColor else heatColor(heat).copy(alpha = 0.85f)),
                                        contentAlignment = Alignment.Center
                                    ) {
                                        if (n > 0) Text("$n", color = TextPrimary, fontSize = 11.sp, fontWeight = FontWeight.Bold)
                                    }
                                }
                            }
                        }
                    }
                }
                Text("EVENT HEATMAP · CAMERA VIEW", color = TextSecond, fontSize = 9.sp, letterSpacing = 2.sp, modifier = Modifier.align(Alignment.BottomCenter))
            }
        }
        item {
            SentinelCard {
                Text("Heat Legend", color = TextSecond, fontSize = 12.sp)
                Spacer(Modifier.height(8.dp))
                Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceEvenly) {
                    listOf("Low" to Color(0xFF1B5E20), "Medium" to OrangeAlert, "High" to RedAlert).forEach { (label, color) ->
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Box(Modifier.size(14.dp).clip(RoundedCornerShape(3.dp)).background(color))
                            Spacer(Modifier.width(6.dp))
                            Text(label, color = TextPrimary, fontSize = 12.sp)
                        }
                    }
                }
                Spacer(Modifier.height(6.dp))
                Text("Cells split the camera frame into a 5×5 grid. Top of the grid = top of the camera image.",
                    color = TextSecond, fontSize = 11.sp)
            }
        }
        item { SectionTitle("Events By Zone") }
        if (byZone.isEmpty()) {
            item { Text("No events yet.", color = TextSecond, fontSize = 12.sp) }
        } else {
            items(byZone, key = { it.key }) { (zone, count) ->
                val ratio = count.toFloat() / maxZone
                SentinelCard {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Column(Modifier.weight(1f)) {
                            Text(zone, color = TextPrimary, fontWeight = FontWeight.SemiBold, fontSize = 14.sp)
                            Text("$count event${if (count == 1) "" else "s"}", color = TextSecond, fontSize = 12.sp)
                        }
                        LinearProgressIndicator(
                            progress = { ratio },
                            modifier = Modifier.width(80.dp).height(6.dp).clip(RoundedCornerShape(3.dp)),
                            color = heatColor(ratio), trackColor = BorderColor
                        )
                    }
                }
            }
        }
    }
}

fun heatColor(heat: Float): Color = when {
    heat > 0.7f -> Color(0xFFFF2D55)
    heat > 0.4f -> Color(0xFFFF6B35)
    else        -> Color(0xFF1B5E20)
}

// ── Alerts ───────────────────────────────────────────────────────────────────
@Composable
fun AlertsScreen(state: SentinelUiState, onRead: (String) -> Unit, onReadAll: () -> Unit) {
    var openEvent by remember { mutableStateOf<FieldEvent?>(null) }

    Column(Modifier.fillMaxSize().background(DarkBg).padding(16.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
        ScreenHeader("Notifications", Icons.Default.Notifications)
        OfflineBanner(state)
        Row(verticalAlignment = Alignment.CenterVertically) {
            Box(Modifier.clip(RoundedCornerShape(20.dp)).background(GreenDim).padding(horizontal = 12.dp, vertical = 4.dp)) {
                Text("${state.unreadKeys.size} Unread", color = GreenAccent, fontSize = 12.sp, fontWeight = FontWeight.Bold)
            }
            Spacer(Modifier.width(8.dp))
            Text("· ${state.events.size} Total", color = TextSecond, fontSize = 12.sp, modifier = Modifier.weight(1f))
            if (state.unreadKeys.isNotEmpty())
                Text("Mark all read", color = GreenAccent, fontSize = 12.sp, modifier = Modifier.clickable { onReadAll() })
        }
        if (state.events.isEmpty()) {
            Text("No alerts yet. New pest and wildlife events will show up here and as phone notifications.",
                color = TextSecond, fontSize = 12.sp)
        }
        LazyColumn(verticalArrangement = Arrangement.spacedBy(8.dp)) {
            items(state.events, key = { it.key }) { e ->
                val unread = e.key in state.unreadKeys
                val color = eventColor(e)
                Box(
                    Modifier.fillMaxWidth().clip(RoundedCornerShape(12.dp))
                        .background(CardBg)
                        .border(1.dp, if (unread) color.copy(0.4f) else BorderColor, RoundedCornerShape(12.dp))
                        .clickable { onRead(e.key); openEvent = e }
                        .padding(14.dp)
                ) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Box(Modifier.size(40.dp).clip(CircleShape).background(color.copy(0.15f)), contentAlignment = Alignment.Center) {
                            Icon(if (e.kind == EventKind.PEST) Icons.Default.BugReport else Icons.Default.Pets, null, tint = color, modifier = Modifier.size(20.dp))
                        }
                        Spacer(Modifier.width(12.dp))
                        Column(Modifier.weight(1f)) {
                            Text("${prettyClass(e.className)} Detected", color = TextPrimary, fontWeight = FontWeight.SemiBold, fontSize = 14.sp)
                            Text(eventSubtitle(e), color = TextSecond, fontSize = 12.sp)
                        }
                        Column(horizontalAlignment = Alignment.End) {
                            Text(timeAgo(e.epochMillis), color = TextSecond, fontSize = 11.sp)
                            if (unread) { Spacer(Modifier.height(4.dp)); Box(Modifier.size(8.dp).clip(CircleShape).background(color)) }
                        }
                    }
                }
            }
        }
    }

    openEvent?.let { e -> EventDialog(e, state.baseUrl) { openEvent = null } }
}

@Composable
fun EventDialog(e: FieldEvent, baseUrl: String, onClose: () -> Unit) {
    AlertDialog(
        onDismissRequest = onClose,
        containerColor = CardBg,
        confirmButton = { TextButton(onClick = onClose) { Text("Close", color = GreenAccent) } },
        title = { Text("${prettyClass(e.className)} Detected", color = TextPrimary) },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                if (e.kind == EventKind.WILDLIFE && e.hasServerId) {
                    RemoteImage(SentinelApi(baseUrl).snapshotUrl(e.id), Modifier.fillMaxWidth().height(180.dp).clip(RoundedCornerShape(8.dp)))
                }
                KeyValue("Type", if (e.kind == EventKind.PEST) "Insect pest" else "Wildlife")
                KeyValue("Confidence", e.confidence?.let { pct(it) } ?: "—")
                KeyValue("Zone", e.zone ?: "—")
                KeyValue("Time", e.timestamp ?: "—")
                KeyValue("Event ID", if (e.hasServerId) e.id else "—")
                e.deterrentTriggered?.let { KeyValue("Deterrent", if (it) "Triggered" else "Not triggered") }
            }
        }
    )
}

@Composable
fun RemoteImage(url: String, modifier: Modifier) {
    var bmp by remember(url) { mutableStateOf<Bitmap?>(null) }
    var failed by remember(url) { mutableStateOf(false) }
    LaunchedEffect(url) {
        val b = withContext(Dispatchers.IO) { SentinelApi.loadBitmap(url) }
        if (b == null) failed = true else bmp = b
    }
    Box(modifier.background(Color(0xFF050D08)), contentAlignment = Alignment.Center) {
        val image = bmp
        when {
            image != null -> Image(image.asImageBitmap(), "Event snapshot", Modifier.fillMaxSize(), contentScale = ContentScale.Fit)
            failed -> Text("Snapshot not available", color = TextSecond, fontSize = 12.sp)
            else -> CircularProgressIndicator(color = GreenAccent, modifier = Modifier.size(28.dp))
        }
    }
}

// ── System Health ─────────────────────────────────────────────────────────────
@Composable
fun SystemHealthScreen(
    state: SentinelUiState, onSaveUrl: (String) -> Unit, onRefresh: () -> Unit,
    onRelayEnable: () -> Unit, onRelayDisable: () -> Unit,
    onAudioEnable: () -> Unit, onAudioDisable: () -> Unit,
    onPlayNilgai: () -> Unit, onPlayBoar: () -> Unit, onStopAudio: () -> Unit
) {
    var urlText by remember(state.baseUrl) { mutableStateOf(state.baseUrl) }

    LazyColumn(Modifier.fillMaxSize().background(DarkBg).padding(16.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
        item { ScreenHeader("System Health", Icons.Default.Settings) }
        item { SectionTitle("Jetson Connection") }
        item {
            SentinelCard {
                OutlinedTextField(
                    value = urlText,
                    onValueChange = { urlText = it },
                    label = { Text("Jetson address") },
                    placeholder = { Text("http://192.168.55.1:8080") },
                    singleLine = true,
                    keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Uri),
                    colors = OutlinedTextFieldDefaults.colors(
                        focusedBorderColor = GreenAccent, unfocusedBorderColor = BorderColor,
                        focusedTextColor = TextPrimary, unfocusedTextColor = TextPrimary,
                        focusedLabelColor = GreenAccent, unfocusedLabelColor = TextSecond, cursorColor = GreenAccent
                    ),
                    modifier = Modifier.fillMaxWidth()
                )
                Spacer(Modifier.height(10.dp))
                Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                    ActionButton("Save & Connect", Icons.Default.Link, GreenAccent, Modifier.weight(1f)) { onSaveUrl(urlText) }
                    ActionButton("Retry", Icons.Default.Refresh, OrangeAlert, Modifier.weight(1f)) { onRefresh() }
                }
                Spacer(Modifier.height(10.dp))
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Box(Modifier.size(8.dp).clip(CircleShape).background(if (state.online) GreenAccent else RedAlert))
                    Spacer(Modifier.width(8.dp))
                    Text(
                        when {
                            state.online -> "Online · updated ${timeAgo(state.lastUpdated)}"
                            state.connecting -> "Connecting…"
                            else -> "Offline · ${state.lastError ?: "no response"}"
                        },
                        color = TextSecond, fontSize = 12.sp
                    )
                }
                Spacer(Modifier.height(6.dp))
                Text("USB cable: http://192.168.55.1:8080 · Wi-Fi: use the IP from 'hostname -I' on the Jetson. Phone and Jetson must be on the same network.",
                    color = TextSecond, fontSize = 11.sp)
            }
        }
        item { SectionTitle("Health (/api/app/health)") }
        item { KeyValueCard(state.health, "No health data yet") }
        item { SectionTitle("Device Status (/api/status)") }
        item { KeyValueCard(state.status, "No status data yet") }
        item { SectionTitle("Speaker Audio Controls") }
        item {
            SentinelCard {
                KeyValueCard(state.audio, "Audio status not available")
                Spacer(Modifier.height(8.dp))
                Text("Audio is OFF by default. Enable it before manual playback. Each clip is capped at 15 seconds.",
                    color = TextSecond, fontSize = 11.sp)
                Spacer(Modifier.height(8.dp))
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    ActionButton("Audio ON", Icons.Default.VolumeUp, GreenAccent, Modifier.weight(1f), onAudioEnable)
                    ActionButton("Audio OFF", Icons.Default.VolumeOff, RedAlert, Modifier.weight(1f), onAudioDisable)
                }
                Spacer(Modifier.height(8.dp))
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    ActionButton("Play Nilgai", Icons.Default.PlayArrow, GreenAccent, Modifier.weight(1f), onPlayNilgai)
                    ActionButton("Play Wild Boar", Icons.Default.PlayArrow, OrangeAlert, Modifier.weight(1f), onPlayBoar)
                }
                Spacer(Modifier.height(8.dp))
                ActionButton("STOP AUDIO", Icons.Default.Stop, RedAlert, Modifier.fillMaxWidth(), onStopAudio)
            }
        }
        item { SectionTitle("Relay Deterrent Controls (separate from speaker)") }
        item {
            SentinelCard {
                KeyValueCard(state.deterrent, "No relay status data yet")
                Spacer(Modifier.height(8.dp))
                Text("Only enable the relay after verifying the connected circuit and load. OFF always deactivates it.",
                    color = TextSecond, fontSize = 11.sp)
                Spacer(Modifier.height(8.dp))
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    ActionButton("Relay ON", Icons.Default.Power, OrangeAlert, Modifier.weight(1f), onRelayEnable)
                    ActionButton("Relay OFF", Icons.Default.PowerOff, GreenAccent, Modifier.weight(1f), onRelayDisable)
                }
            }
        }
    }
}

@Composable
fun KeyValueCard(data: Map<String, String>, emptyText: String) {
    SentinelCard {
        if (data.isEmpty()) Text(emptyText, color = TextSecond, fontSize = 12.sp)
        else Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
            data.entries.take(40).forEach { (k, v) -> KeyValue(k, v) }
        }
    }
}

@Composable
fun KeyValue(key: String, value: String) {
    Row(Modifier.fillMaxWidth()) {
        Text(key, color = TextSecond, fontSize = 12.sp, modifier = Modifier.weight(0.45f))
        Text(value, color = TextPrimary, fontSize = 12.sp, modifier = Modifier.weight(0.55f), textAlign = TextAlign.End)
    }
}

// ── Reusable Components ───────────────────────────────────────────────────────
@Composable
fun ScreenHeader(title: String, icon: ImageVector) {
    Row(verticalAlignment = Alignment.CenterVertically) {
        Icon(icon, null, tint = GreenAccent, modifier = Modifier.size(22.dp))
        Spacer(Modifier.width(8.dp))
        Text(title, fontSize = 20.sp, fontWeight = FontWeight.Bold, color = TextPrimary)
    }
}

@Composable
fun SectionTitle(title: String) {
    Text(title, color = TextSecond, fontSize = 12.sp, fontWeight = FontWeight.SemiBold,
        letterSpacing = 1.sp, modifier = Modifier.padding(vertical = 2.dp))
}

@Composable
fun SentinelCard(content: @Composable ColumnScope.() -> Unit) {
    Box(Modifier.fillMaxWidth().clip(RoundedCornerShape(12.dp)).background(CardBg)
        .border(1.dp, BorderColor, RoundedCornerShape(12.dp)).padding(14.dp)) {
        Column(content = content)
    }
}

@Composable
fun StatCard(label: String, value: String, icon: ImageVector, color: Color, modifier: Modifier) {
    Box(modifier.clip(RoundedCornerShape(12.dp)).background(CardBg)
        .border(1.dp, BorderColor, RoundedCornerShape(12.dp)).padding(12.dp), contentAlignment = Alignment.Center) {
        Column(horizontalAlignment = Alignment.CenterHorizontally) {
            Icon(icon, null, tint = color, modifier = Modifier.size(20.dp))
            Spacer(Modifier.height(4.dp))
            Text(value, color = color, fontWeight = FontWeight.Black, fontSize = 20.sp)
            Text(label, color = TextSecond, fontSize = 10.sp, textAlign = TextAlign.Center)
        }
    }
}

@Composable
fun ActionButton(label: String, icon: ImageVector, color: Color, modifier: Modifier, onClick: () -> Unit) {
    Box(modifier.clip(RoundedCornerShape(12.dp)).background(color.copy(alpha = 0.12f))
        .border(1.dp, color.copy(alpha = 0.4f), RoundedCornerShape(12.dp))
        .clickable { onClick() }.padding(14.dp), contentAlignment = Alignment.Center) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Icon(icon, null, tint = color, modifier = Modifier.size(18.dp))
            Spacer(Modifier.width(8.dp))
            Text(label, color = color, fontWeight = FontWeight.SemiBold, fontSize = 13.sp)
        }
    }
}

@Composable
fun ActivityRow(text: String, time: String, color: Color) {
    Row(Modifier.fillMaxWidth().padding(vertical = 6.dp), verticalAlignment = Alignment.CenterVertically) {
        Box(Modifier.size(8.dp).clip(CircleShape).background(color))
        Spacer(Modifier.width(12.dp))
        Text(text, color = TextPrimary, fontSize = 13.sp, modifier = Modifier.weight(1f))
        Text(time, color = TextSecond, fontSize = 11.sp)
    }
}

@Composable
fun HealthMetricText(label: String, value: String, modifier: Modifier) {
    Box(modifier.clip(RoundedCornerShape(12.dp)).background(CardBg)
        .border(1.dp, BorderColor, RoundedCornerShape(12.dp)).padding(12.dp), contentAlignment = Alignment.Center) {
        Column(horizontalAlignment = Alignment.CenterHorizontally) {
            Text(label, color = TextSecond, fontSize = 11.sp)
            Spacer(Modifier.height(4.dp))
            Text(value, color = GreenAccent, fontWeight = FontWeight.Bold, fontSize = 16.sp)
        }
    }
}
