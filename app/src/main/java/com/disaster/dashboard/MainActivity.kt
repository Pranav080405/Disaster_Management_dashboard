package com.disaster.dashboard

import android.content.Context
import android.os.Bundle
import android.util.Base64
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.gestures.detectTransformGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.text.input.VisualTransformation
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import coil.compose.AsyncImage
import coil.request.ImageRequest
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.withContext
import okhttp3.OkHttpClient
import okhttp3.Request
import org.json.JSONObject
import java.util.concurrent.TimeUnit

private val BgPrimary = Color(0xFF0D1117)
private val BgHeader = Color(0xFF161B22)
private val BgBadge = Color(0xFF21262D)
private val BorderColor = Color(0xFF30363D)
private val TextPrimary = Color(0xFFE6EDF3)
private val TextMuted = Color(0xFF8B949E)
private val AccentGreen = Color(0xFF2EA043)
private val AccentRed = Color(0xFFF85149)
private val AccentBlue = Color(0xFF58A6FF)

data class GpsMetadata(
    val available: Boolean = false,
    val latitude: Double? = null,
    val longitude: Double? = null,
    val altitudeM: Double? = null,
    val headingDeg: Double? = null,
    val source: String = "unavailable"
)

data class FrameEntry(
    val frameNum: Int,
    val frame: String,
    val detections: Int,
    val maxConf: Double,
    val imageUrl: String,
    val imageB64: String,
    val timestamp: String,
    val gps: GpsMetadata = GpsMetadata(),
    val metadata: Map<String, String> = emptyMap()
)

data class LiveState(
    val runName: String = "",
    val status: String = "waiting",
    val totalDetections: Int = 0,
    val processed: Int = 0,
    val totalInput: Int = 0,
    val latestFrame: Int = 0,
    val frames: List<FrameEntry> = emptyList(),
    val error: String? = null
)

private data class PointerResponse(
    val tunnelUrl: String = "",
    val status: String = "offline",
    val error: String? = null
)

private data class StreamPollResponse(
    val runName: String = "",
    val status: String = "running",
    val latestFrame: Int = 0,
    val processed: Int = 0,
    val totalDetections: Int = 0,
    val totalInput: Int = 0,
    val newFrames: List<FrameEntry> = emptyList(),
    val httpCode: Int = 200,
    val connectionFailed: Boolean = false,
    val error: String? = null
)

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent {
            MaterialTheme(
                colorScheme = darkColorScheme(
                    background = BgPrimary,
                    surface = BgHeader,
                    onBackground = TextPrimary,
                    onSurface = TextPrimary
                )
            ) {
                Surface(
                    modifier = Modifier.fillMaxSize(),
                    color = BgPrimary
                ) {
                    DashboardScreen()
                }
            }
        }
    }
}

@Composable
fun DashboardScreen() {
    val context = LocalContext.current
    val prefs = remember { context.getSharedPreferences("disaster_prefs", Context.MODE_PRIVATE) }
    var workerPointerUrl by remember {
        mutableStateOf(prefs.getString("worker_pointer_url", "") ?: "")
    }
    var apiSecret by remember {
        mutableStateOf(prefs.getString("api_secret", "") ?: "")
    }
    var showConfigDialog by remember {
        mutableStateOf(workerPointerUrl.isBlank() || apiSecret.isBlank())
    }

    var liveState by remember { mutableStateOf(LiveState()) }
    var autoFollowLive by remember { mutableStateOf(true) }
    var selectedIndex by remember { mutableIntStateOf(0) }
    var showMetadataPanel by remember { mutableStateOf(true) }
    var selectedInspectorTab by remember { mutableIntStateOf(0) }

    val httpClient = remember {
        OkHttpClient.Builder()
            .connectTimeout(8, TimeUnit.SECONDS)
            .readTimeout(10, TimeUnit.SECONDS)
            .build()
    }

    LaunchedEffect(workerPointerUrl, apiSecret) {
        val pointerUrl = workerPointerUrl.trim().trimEnd('/')
        val secret = apiSecret.trim()
        if (pointerUrl.isEmpty() || secret.isEmpty()) {
            liveState = LiveState(error = "Tap 'Config' to enter your Worker Pointer URL and API Secret")
            return@LaunchedEffect
        }

        var activeTunnelUrl = ""
        var currentState = LiveState(status = "discovering")
        liveState = currentState

        while (true) {
            if (activeTunnelUrl.isEmpty()) {
                val pointer = withContext(Dispatchers.IO) {
                    fetchTunnelPointer(httpClient, pointerUrl)
                }
                if (pointer.error != null) {
                    currentState = currentState.copy(
                        status = "offline",
                        error = pointer.error
                    )
                    liveState = currentState
                    delay(2500)
                    continue
                }
                if (pointer.tunnelUrl.isBlank()) {
                    currentState = currentState.copy(
                        status = pointer.status.ifBlank { "offline" },
                        error = "Stream is ${pointer.status.ifBlank { "offline" }} — waiting for Colab tunnel..."
                    )
                    liveState = currentState
                    delay(2500)
                    continue
                }
                activeTunnelUrl = pointer.tunnelUrl.trim().trimEnd('/')
            }

            val sinceFrame = currentState.frames.lastOrNull()?.frameNum ?: 0
            val poll = withContext(Dispatchers.IO) {
                fetchLatestFrames(httpClient, activeTunnelUrl, secret, sinceFrame)
            }

            if (poll.httpCode == 401 || poll.httpCode == 403) {
                currentState = currentState.copy(
                    status = "unauthorized",
                    error = poll.error ?: "Unauthorized — check API Secret in Config"
                )
                liveState = currentState
                delay(2000)
                continue
            }

            if (poll.connectionFailed || poll.error != null) {
                // Active tunnel failed or expired: clear it so the next loop re-queries WORKER_POINTER_URL
                activeTunnelUrl = ""
                currentState = currentState.copy(
                    status = if (currentState.status == "completed") "completed" else "reconnecting",
                    error = poll.error
                )
                liveState = currentState
                delay(1500)
                continue
            }

            if (poll.runName.isNotEmpty() &&
                currentState.runName.isNotEmpty() &&
                poll.runName != currentState.runName
            ) {
                // New run started on Colab: reset local frame buffer and fetch immediately from since=0
                currentState = LiveState(runName = poll.runName, status = poll.status)
                liveState = currentState
                continue
            }

            val existingNums = currentState.frames.mapTo(HashSet()) { it.frameNum }
            val appended = poll.newFrames
                .filter { it.frameNum > sinceFrame && !existingNums.contains(it.frameNum) }
                .sortedBy { it.frameNum }

            val mergedFrames = if (appended.isEmpty()) {
                currentState.frames
            } else {
                currentState.frames + appended
            }

            currentState = LiveState(
                runName = poll.runName.ifEmpty { currentState.runName },
                status = poll.status,
                totalDetections = poll.totalDetections,
                processed = poll.processed,
                totalInput = poll.totalInput,
                latestFrame = poll.latestFrame,
                frames = mergedFrames,
                error = null
            )
            liveState = currentState
            delay(1500)
        }
    }

    val visibleFrames = liveState.frames
    val latestFrameCount by rememberUpdatedState(visibleFrames.size)

    LaunchedEffect(visibleFrames.size) {
        if (visibleFrames.isEmpty()) {
            selectedIndex = 0
        } else if (selectedIndex > visibleFrames.lastIndex) {
            selectedIndex = visibleFrames.lastIndex
        }
    }

    LaunchedEffect(autoFollowLive) {
        if (!autoFollowLive) return@LaunchedEffect
        while (true) {
            delay(3000)
            if (latestFrameCount > 0 && selectedIndex < latestFrameCount - 1) {
                selectedIndex += 1
            }
        }
    }

    val currentFrame = visibleFrames.getOrNull(selectedIndex)

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(BgPrimary)
            .safeDrawingPadding()
    ) {
        // Header
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .background(BgHeader)
                .border(1.dp, BorderColor)
                .padding(horizontal = 14.dp, vertical = 10.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween
        ) {
            Column(modifier = Modifier.weight(1f)) {
                Text(
                    text = "Disaster Management",
                    color = TextPrimary,
                    fontSize = 18.sp,
                    fontWeight = FontWeight.SemiBold,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
                val sub = buildString {
                    if (liveState.runName.isNotEmpty()) append(liveState.runName) else append("No active run")
                    if (liveState.status.isNotEmpty()) append(" • ${liveState.status}")
                }
                Text(
                    text = sub,
                    color = TextMuted,
                    fontSize = 12.sp,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
            }

            Spacer(modifier = Modifier.width(8.dp))

            val detCount = currentFrame?.detections ?: 0
            BadgePill(
                text = "det: $detCount",
                bg = if (detCount > 0) Color(0xFF3B1D1E) else BgBadge,
                border = if (detCount > 0) AccentRed else BorderColor,
                textColor = if (detCount > 0) Color(0xFFFFB4AE) else TextPrimary
            )

            Spacer(modifier = Modifier.width(8.dp))

            OutlinedButton(
                onClick = { showConfigDialog = true },
                shape = RoundedCornerShape(6.dp),
                contentPadding = androidx.compose.foundation.layout.PaddingValues(horizontal = 10.dp, vertical = 4.dp),
                modifier = Modifier.height(32.dp)
            ) {
                Text("Config", fontSize = 12.sp, color = TextPrimary)
            }
        }

        // Main Image Viewer
        Box(
            modifier = Modifier
                .weight(1f)
                .fillMaxWidth()
                .padding(12.dp)
                .clip(RoundedCornerShape(10.dp))
                .background(Color(0xFF010409))
                .border(1.dp, BorderColor, RoundedCornerShape(10.dp)),
            contentAlignment = Alignment.Center
        ) {
            if (currentFrame != null && (currentFrame.imageB64.isNotEmpty() || currentFrame.imageUrl.isNotEmpty())) {
                ZoomableFrameImage(
                    imageUrl = currentFrame.imageUrl,
                    imageB64 = currentFrame.imageB64,
                    contentDescription = currentFrame.frame
                )
            } else {
                Text(
                    text = liveState.error ?: "Waiting for frames from Colab...",
                    color = TextMuted,
                    fontSize = 14.sp,
                    modifier = Modifier.padding(24.dp)
                )
            }
        }

        // Smaller Metadata & Leaflet Flightpath Demonstrator Tab
        MetadataInspectorPanel(
            currentFrame = currentFrame,
            allFrames = visibleFrames,
            selectedIndex = selectedIndex,
            isExpanded = showMetadataPanel,
            selectedTab = selectedInspectorTab,
            onToggleExpand = { showMetadataPanel = !showMetadataPanel },
            onSelectTab = { selectedInspectorTab = it }
        )

        // Caption & Controls
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .background(BgHeader)
                .border(1.dp, BorderColor)
                .padding(horizontal = 14.dp, vertical = 10.dp)
        ) {
            val caption = if (currentFrame != null) {
                "${currentFrame.frame}  |  ${selectedIndex + 1} / ${visibleFrames.size}  |  max_conf: ${"%.2f".format(currentFrame.maxConf)}"
            } else {
                "Processed: ${liveState.processed}  |  Total detections: ${liveState.totalDetections}"
            }
            Text(
                text = caption,
                color = TextPrimary,
                fontSize = 13.sp,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )

            Spacer(modifier = Modifier.height(8.dp))

            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween
            ) {
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    OutlinedButton(
                        onClick = {
                            if (visibleFrames.isNotEmpty() && selectedIndex > 0) {
                                autoFollowLive = false
                                selectedIndex -= 1
                            }
                        },
                        enabled = visibleFrames.isNotEmpty() && selectedIndex > 0
                    ) {
                        Text("Prev", fontSize = 12.sp)
                    }

                    OutlinedButton(
                        onClick = {
                            if (visibleFrames.isNotEmpty() && selectedIndex < visibleFrames.lastIndex) {
                                selectedIndex += 1
                                if (selectedIndex == visibleFrames.lastIndex) {
                                    autoFollowLive = true
                                }
                            }
                        },
                        enabled = visibleFrames.isNotEmpty() && selectedIndex < visibleFrames.lastIndex
                    ) {
                        Text("Next", fontSize = 12.sp)
                    }
                }

                Button(
                    onClick = {
                        autoFollowLive = !autoFollowLive
                    },
                    colors = ButtonDefaults.buttonColors(
                        containerColor = if (autoFollowLive) AccentGreen else BgBadge
                    )
                ) {
                    Text(
                        text = if (autoFollowLive) "LIVE" else "PAUSED",
                        fontSize = 12.sp,
                        color = TextPrimary,
                        fontWeight = FontWeight.Bold
                    )
                }
            }
        }
    }

    if (showConfigDialog) {
        StreamConfigDialog(
            initialPointerUrl = workerPointerUrl,
            initialApiSecret = apiSecret,
            onDismiss = { showConfigDialog = false },
            onSave = { newPointerUrl, newSecret ->
                val cleanedUrl = newPointerUrl.trim().trimEnd('/')
                val cleanedSecret = newSecret.trim()
                workerPointerUrl = cleanedUrl
                apiSecret = cleanedSecret
                prefs.edit()
                    .putString("worker_pointer_url", cleanedUrl)
                    .putString("api_secret", cleanedSecret)
                    .apply()
                showConfigDialog = false
            }
        )
    }
}

@Composable
fun ZoomableFrameImage(imageUrl: String, imageB64: String, contentDescription: String) {
    val frameKey = if (imageB64.isNotEmpty()) imageB64.hashCode() else imageUrl
    var scale by remember(frameKey) { mutableFloatStateOf(1f) }
    var offsetX by remember(frameKey) { mutableFloatStateOf(0f) }
    var offsetY by remember(frameKey) { mutableFloatStateOf(0f) }

    val imageData: Any = remember(frameKey) {
        if (imageB64.isNotEmpty()) {
            Base64.decode(imageB64, Base64.DEFAULT)
        } else {
            imageUrl
        }
    }

    val context = LocalContext.current
    AsyncImage(
        model = ImageRequest.Builder(context)
            .data(imageData)
            .crossfade(false)
            .build(),
        contentDescription = contentDescription,
        contentScale = ContentScale.Fit,
        modifier = Modifier
            .fillMaxSize()
            .pointerInput(frameKey) {
                detectTapGestures(
                    onDoubleTap = {
                        scale = 1f
                        offsetX = 0f
                        offsetY = 0f
                    }
                )
            }
            .pointerInput(frameKey) {
                detectTransformGestures { _, pan, zoom, _ ->
                    val nextScale = (scale * zoom).coerceIn(1f, 5f)
                    scale = nextScale
                    if (nextScale > 1f) {
                        offsetX += pan.x
                        offsetY += pan.y
                    } else {
                        offsetX = 0f
                        offsetY = 0f
                    }
                }
            }
            .graphicsLayer(
                scaleX = scale,
                scaleY = scale,
                translationX = offsetX,
                translationY = offsetY
            )
    )
}

@Composable
fun BadgePill(text: String, bg: Color, border: Color, textColor: Color) {
    Box(
        modifier = Modifier
            .clip(RoundedCornerShape(6.dp))
            .background(bg)
            .border(1.dp, border, RoundedCornerShape(6.dp))
            .padding(horizontal = 10.dp, vertical = 5.dp)
    ) {
        Text(
            text = text,
            color = textColor,
            fontSize = 13.sp,
            fontWeight = FontWeight.Medium
        )
    }
}

@Composable
fun MetadataInspectorPanel(
    currentFrame: FrameEntry?,
    allFrames: List<FrameEntry>,
    selectedIndex: Int,
    isExpanded: Boolean,
    selectedTab: Int,
    onToggleExpand: () -> Unit,
    onSelectTab: (Int) -> Unit
) {
    val hasGps = currentFrame?.gps?.available == true
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 12.dp)
            .padding(bottom = 8.dp)
            .clip(RoundedCornerShape(8.dp))
            .background(BgHeader)
            .border(1.dp, BorderColor, RoundedCornerShape(8.dp))
    ) {
        // Compact tab strip
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .background(Color(0xFF12171E))
                .padding(horizontal = 8.dp, vertical = 6.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween
        ) {
            Row(
                horizontalArrangement = Arrangement.spacedBy(6.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                InspectorTabButton(
                    label = "Metadata",
                    selected = selectedTab == 0,
                    onClick = {
                        onSelectTab(0)
                        if (!isExpanded) onToggleExpand()
                    }
                )
                InspectorTabButton(
                    label = "Map (Leaflet)",
                    selected = selectedTab == 1,
                    onClick = {
                        onSelectTab(1)
                        if (!isExpanded) onToggleExpand()
                    }
                )
            }

            Row(
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    text = if (hasGps) "GPS: Ready" else "GPS: None",
                    color = if (hasGps) AccentGreen else TextMuted,
                    fontSize = 11.sp,
                    fontWeight = FontWeight.Medium
                )
                Text(
                    text = if (isExpanded) "Hide ▼" else "Show ▲",
                    color = AccentBlue,
                    fontSize = 11.sp,
                    fontWeight = FontWeight.SemiBold,
                    modifier = Modifier
                        .clip(RoundedCornerShape(4.dp))
                        .clickable(onClick = onToggleExpand)
                        .padding(horizontal = 6.dp, vertical = 2.dp)
                )
            }
        }

        if (isExpanded) {
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(156.dp)
                    .background(Color(0xFF0B0F14))
                    .padding(horizontal = 10.dp, vertical = 8.dp)
            ) {
                if (selectedTab == 0) {
                    MetadataKeyValueList(currentFrame = currentFrame)
                } else {
                    LeafletDemonstratorTab(
                        currentFrame = currentFrame,
                        allFrames = allFrames,
                        selectedIndex = selectedIndex
                    )
                }
            }
        }
    }
}

@Composable
private fun InspectorTabButton(
    label: String,
    selected: Boolean,
    onClick: () -> Unit
) {
    Box(
        modifier = Modifier
            .clip(RoundedCornerShape(5.dp))
            .background(if (selected) Color(0xFF1F2D3D) else BgBadge)
            .border(
                width = 1.dp,
                color = if (selected) AccentBlue else BorderColor,
                shape = RoundedCornerShape(5.dp)
            )
            .clickable(onClick = onClick)
            .padding(horizontal = 9.dp, vertical = 4.dp)
    ) {
        Text(
            text = label,
            color = if (selected) TextPrimary else TextMuted,
            fontSize = 11.sp,
            fontWeight = if (selected) FontWeight.SemiBold else FontWeight.Normal
        )
    }
}

@Composable
private fun MetadataKeyValueList(currentFrame: FrameEntry?) {
    if (currentFrame == null) {
        Box(modifier = Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
            Text(
                text = "Waiting for frame metadata...",
                color = TextMuted,
                fontSize = 12.sp
            )
        }
        return
    }

    val rows = remember(currentFrame) {
        buildList {
            add("frame" to currentFrame.frame)
            if (currentFrame.timestamp.isNotEmpty()) add("timestamp" to currentFrame.timestamp)
            add("detections" to "${currentFrame.detections} (max_conf=${"%.2f".format(currentFrame.maxConf)})")

            currentFrame.metadata.forEach { (k, v) ->
                if (k == "jpeg_bytes") {
                    val bytes = v.toLongOrNull()
                    val formatted = if (bytes != null) "${"%.1f".format(bytes / 1024.0)} KB ($bytes B)" else v
                    add("jpeg_size" to formatted)
                } else {
                    add(k to v)
                }
            }

            val gps = currentFrame.gps
            if (gps.available && gps.latitude != null && gps.longitude != null) {
                val altStr = gps.altitudeM?.let { " | alt=${"%.1f".format(it)}m" } ?: ""
                val hdgStr = gps.headingDeg?.let { " | hdg=${"%.0f".format(it)}°" } ?: ""
                add("gps" to "${"%.6f".format(gps.latitude)}, ${"%.6f".format(gps.longitude)}$altStr$hdgStr")
            } else {
                add("gps" to "Unavailable (${gps.source})")
            }
        }
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState()),
        verticalArrangement = Arrangement.spacedBy(4.dp)
    ) {
        rows.forEach { (key, value) ->
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    text = key,
                    color = TextMuted,
                    fontSize = 11.sp,
                    modifier = Modifier.weight(0.38f),
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
                Text(
                    text = value,
                    color = TextPrimary,
                    fontSize = 11.sp,
                    fontFamily = FontFamily.Monospace,
                    modifier = Modifier.weight(0.62f),
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
            }
        }
    }
}

@Composable
private fun LeafletDemonstratorTab(
    currentFrame: FrameEntry?,
    allFrames: List<FrameEntry>,
    selectedIndex: Int
) {
    val gpsTrack = remember(allFrames) {
        allFrames.mapIndexedNotNull { idx, entry ->
            val lat = entry.gps.latitude
            val lon = entry.gps.longitude
            if (entry.gps.available && lat != null && lon != null) {
                Triple(idx, lat, lon)
            } else {
                null
            }
        }
    }

    Column(
        modifier = Modifier.fillMaxSize(),
        verticalArrangement = Arrangement.SpaceBetween
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Text(
                text = if (gpsTrack.isNotEmpty()) {
                    "Flightpath: ${gpsTrack.size} GPS point(s)"
                } else {
                    "Leaflet Map Demonstrator (Awaiting GPS)"
                },
                color = TextPrimary,
                fontSize = 11.sp,
                fontWeight = FontWeight.SemiBold,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )
            val currentGps = currentFrame?.gps
            val coordSummary = if (currentGps?.available == true && currentGps.latitude != null && currentGps.longitude != null) {
                "${"%.5f".format(currentGps.latitude)}, ${"%.5f".format(currentGps.longitude)}"
            } else {
                "lat/lon: —"
            }
            Text(
                text = coordSummary,
                color = if (currentGps?.available == true) AccentBlue else TextMuted,
                fontSize = 11.sp,
                fontFamily = FontFamily.Monospace
            )
        }

        Box(
            modifier = Modifier
                .fillMaxWidth()
                .weight(1f)
                .padding(vertical = 6.dp)
                .clip(RoundedCornerShape(6.dp))
                .background(Color(0xFF070A0E))
                .border(1.dp, BorderColor, RoundedCornerShape(6.dp)),
            contentAlignment = Alignment.Center
        ) {
            Canvas(modifier = Modifier.fillMaxSize()) {
                val cols = 6
                val rows = 3
                for (c in 1 until cols) {
                    val x = size.width * c / cols
                    drawLine(
                        color = Color(0xFF1C2128),
                        start = Offset(x, 0f),
                        end = Offset(x, size.height),
                        strokeWidth = 1f
                    )
                }
                for (r in 1 until rows) {
                    val y = size.height * r / rows
                    drawLine(
                        color = Color(0xFF1C2128),
                        start = Offset(0f, y),
                        end = Offset(size.width, y),
                        strokeWidth = 1f
                    )
                }

                if (gpsTrack.isNotEmpty()) {
                    val minLat = gpsTrack.minOf { it.second }
                    val maxLat = gpsTrack.maxOf { it.second }
                    val minLon = gpsTrack.minOf { it.third }
                    val maxLon = gpsTrack.maxOf { it.third }
                    val pad = 16.dp.toPx()
                    val usableW = (size.width - 2f * pad).coerceAtLeast(1f)
                    val usableH = (size.height - 2f * pad).coerceAtLeast(1f)

                    fun toOffset(lat: Double, lon: Double): Offset {
                        val nx = if (maxLon > minLon) ((lon - minLon) / (maxLon - minLon)).toFloat() else 0.5f
                        val ny = if (maxLat > minLat) (1.0 - (lat - minLat) / (maxLat - minLat)).toFloat() else 0.5f
                        return Offset(pad + nx * usableW, pad + ny * usableH)
                    }

                    val path = Path()
                    gpsTrack.forEachIndexed { i, (_, lat, lon) ->
                        val pt = toOffset(lat, lon)
                        if (i == 0) path.moveTo(pt.x, pt.y) else path.lineTo(pt.x, pt.y)
                    }
                    drawPath(path = path, color = AccentBlue, style = Stroke(width = 3f))

                    val activePoint = gpsTrack.firstOrNull { it.first == selectedIndex } ?: gpsTrack.last()
                    val dronePt = toOffset(activePoint.second, activePoint.third)
                    val markerColor = if ((currentFrame?.detections ?: 0) > 0) AccentRed else AccentGreen
                    drawCircle(color = markerColor.copy(alpha = 0.3f), radius = 12f, center = dronePt)
                    drawCircle(color = markerColor, radius = 6f, center = dronePt)
                }
            }

            if (gpsTrack.isEmpty()) {
                Text(
                    text = "Leaflet plugin slot — reads frame.metadata.gps\nto plot live drone position & flightpath",
                    color = TextMuted,
                    fontSize = 11.sp,
                    modifier = Modifier.padding(horizontal = 12.dp)
                )
            }
        }

        Text(
            text = "Source: ${currentFrame?.gps?.source ?: "waiting"}  •  Ready for WebView + Leaflet.js tile layer",
            color = TextMuted,
            fontSize = 10.sp,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis
        )
    }
}

@Composable
fun StreamConfigDialog(
    initialPointerUrl: String,
    initialApiSecret: String,
    onDismiss: () -> Unit,
    onSave: (String, String) -> Unit
) {
    var pointerInput by remember { mutableStateOf(initialPointerUrl) }
    var secretInput by remember { mutableStateOf(initialApiSecret) }
    var showSecret by remember { mutableStateOf(false) }

    AlertDialog(
        onDismissRequest = onDismiss,
        containerColor = BgHeader,
        title = {
            Text("Stream Configuration", color = TextPrimary, fontSize = 17.sp)
        },
        text = {
            Column {
                Text(
                    text = "Enter your Cloudflare Worker pointer URL (*.workers.dev) and the Bearer API Secret set in Colab.",
                    color = TextMuted,
                    fontSize = 13.sp
                )
                Spacer(modifier = Modifier.height(10.dp))
                OutlinedTextField(
                    value = pointerInput,
                    onValueChange = { pointerInput = it },
                    label = { Text("WORKER_POINTER_URL", fontSize = 11.sp) },
                    placeholder = { Text("https://disaster-pointer.your-name.workers.dev", fontSize = 12.sp) },
                    singleLine = true,
                    colors = OutlinedTextFieldDefaults.colors(
                        focusedBorderColor = AccentBlue,
                        unfocusedBorderColor = BorderColor,
                        focusedTextColor = TextPrimary,
                        unfocusedTextColor = TextPrimary
                    ),
                    modifier = Modifier.fillMaxWidth()
                )
                Spacer(modifier = Modifier.height(10.dp))
                OutlinedTextField(
                    value = secretInput,
                    onValueChange = { secretInput = it },
                    label = { Text("API_SECRET", fontSize = 11.sp) },
                    placeholder = { Text("Bearer token matching Colab", fontSize = 12.sp) },
                    singleLine = true,
                    visualTransformation = if (showSecret) VisualTransformation.None else PasswordVisualTransformation(),
                    trailingIcon = {
                        TextButton(onClick = { showSecret = !showSecret }) {
                            Text(if (showSecret) "Hide" else "Show", fontSize = 11.sp, color = AccentBlue)
                        }
                    },
                    colors = OutlinedTextFieldDefaults.colors(
                        focusedBorderColor = AccentBlue,
                        unfocusedBorderColor = BorderColor,
                        focusedTextColor = TextPrimary,
                        unfocusedTextColor = TextPrimary
                    ),
                    modifier = Modifier.fillMaxWidth()
                )
            }
        },
        confirmButton = {
            Button(
                onClick = { onSave(pointerInput, secretInput) },
                colors = ButtonDefaults.buttonColors(containerColor = AccentBlue)
            ) {
                Text("Save", color = Color.Black, fontWeight = FontWeight.SemiBold)
            }
        },
        dismissButton = {
            TextButton(onClick = onDismiss) {
                Text("Cancel", color = TextMuted)
            }
        }
    )
}

private fun fetchTunnelPointer(client: OkHttpClient, pointerUrl: String): PointerResponse {
    return try {
        val req = Request.Builder()
            .url(pointerUrl)
            .get()
            .build()

        client.newCall(req).execute().use { resp ->
            if (!resp.isSuccessful) {
                return PointerResponse(error = "Worker pointer HTTP ${resp.code} — check WORKER_POINTER_URL")
            }
            val body = resp.body?.string().orEmpty()
            if (body.isBlank()) {
                return PointerResponse(error = "Worker returned an empty response")
            }
            val root = JSONObject(body)
            PointerResponse(
                tunnelUrl = root.optString("tunnel_url", "").trim(),
                status = root.optString("status", "offline").trim(),
                error = null
            )
        }
    } catch (e: Exception) {
        PointerResponse(error = "Worker pointer network error: ${e.message ?: e.javaClass.simpleName}")
    }
}

private fun fetchLatestFrames(
    client: OkHttpClient,
    tunnelUrl: String,
    apiSecret: String,
    since: Int
): StreamPollResponse {
    return try {
        val req = Request.Builder()
            .url("$tunnelUrl/api/latest?since=$since")
            .header("Authorization", "Bearer $apiSecret")
            .get()
            .build()

        client.newCall(req).execute().use { resp ->
            if (resp.code == 401 || resp.code == 403) {
                return StreamPollResponse(
                    httpCode = resp.code,
                    error = "Unauthorized (HTTP ${resp.code}) — check API_SECRET in Config"
                )
            }
            if (!resp.isSuccessful) {
                return StreamPollResponse(
                    httpCode = resp.code,
                    connectionFailed = true,
                    error = "Tunnel HTTP ${resp.code} — re-discovering active tunnel..."
                )
            }
            val body = resp.body?.string().orEmpty()
            if (body.isBlank()) {
                return StreamPollResponse(
                    connectionFailed = true,
                    error = "Empty response from edge tunnel"
                )
            }

            val root = JSONObject(body)
            val runName = root.optString("run_name", "")
            val status = root.optString("status", "running")
            val latestFrame = root.optInt("latest_frame", 0)
            val processed = root.optInt("processed", 0)
            val totalDet = root.optInt("total_detections", 0)
            val totalInput = root.optInt("total_input", 0)

            val parsedFrames = mutableListOf<FrameEntry>()
            val framesArray = root.optJSONArray("frames")
            if (framesArray != null) {
                for (i in 0 until framesArray.length()) {
                    val item = framesArray.optJSONObject(i) ?: continue
                    val frameNum = item.optInt("frame", 0)
                    if (frameNum <= 0) continue
                    val frameName = item.optString("frame_name", "frame_%04d.jpg".format(frameNum))
                    val metaObj = item.optJSONObject("metadata")
                    val gpsObj = metaObj?.optJSONObject("gps")
                    val gpsMetadata = if (gpsObj != null) {
                        GpsMetadata(
                            available = gpsObj.optBoolean("available", false),
                            latitude = if (!gpsObj.isNull("latitude")) gpsObj.optDouble("latitude") else null,
                            longitude = if (!gpsObj.isNull("longitude")) gpsObj.optDouble("longitude") else null,
                            altitudeM = if (!gpsObj.isNull("altitude_m")) gpsObj.optDouble("altitude_m") else null,
                            headingDeg = if (!gpsObj.isNull("heading_deg")) gpsObj.optDouble("heading_deg") else null,
                            source = gpsObj.optString("source", "unavailable")
                        )
                    } else {
                        GpsMetadata()
                    }

                    val metaMap = linkedMapOf<String, String>()
                    if (metaObj != null) {
                        val keys = metaObj.keys()
                        while (keys.hasNext()) {
                            val k = keys.next()
                            if (k == "gps" || metaObj.isNull(k)) continue
                            val v = metaObj.opt(k) ?: continue
                            metaMap[k] = v.toString()
                        }
                    }

                    parsedFrames.add(
                        FrameEntry(
                            frameNum = frameNum,
                            frame = frameName,
                            detections = item.optInt("detections", 0),
                            maxConf = item.optDouble("max_conf", 0.0),
                            imageUrl = item.optString("image_url", ""),
                            imageB64 = item.optString("image_b64", ""),
                            timestamp = item.optString("timestamp", ""),
                            gps = gpsMetadata,
                            metadata = metaMap
                        )
                    )
                }
            }

            StreamPollResponse(
                runName = runName,
                status = status,
                latestFrame = latestFrame,
                processed = processed,
                totalDetections = totalDet,
                totalInput = totalInput,
                newFrames = parsedFrames,
                httpCode = 200
            )
        }
    } catch (e: Exception) {
        StreamPollResponse(
            connectionFailed = true,
            error = "Tunnel connection lost (${e.message ?: e.javaClass.simpleName}) — re-checking pointer..."
        )
    }
}
