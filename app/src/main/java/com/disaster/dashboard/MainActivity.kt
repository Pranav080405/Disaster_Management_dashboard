package com.disaster.dashboard

import android.app.Application
import android.content.Context
import android.content.res.Configuration
import android.os.Bundle
import android.util.Base64
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.gestures.detectTransformGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.layout.size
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
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.viewModelScope
import coil.compose.AsyncImage
import coil.request.ImageRequest
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import okhttp3.Dns
import okhttp3.OkHttpClient
import okhttp3.Request
import org.json.JSONObject
import java.net.InetAddress
import java.net.UnknownHostException
import java.util.Locale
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

data class FrameEntry(
    val frameNum: Int,
    val frameName: String,
    val detections: Int,
    val maxConf: Double,
    val lat: Double? = null,
    val lon: Double? = null,
    val alt: Double? = null,
    val imageB64: String,
    val timestamp: String
)

data class LiveState(
    val runName: String = "",
    val status: String = "waiting",
    val totalDetections: Int = 0,
    val processed: Int = 0,
    val frames: List<FrameEntry> = emptyList(),
    val error: String? = null
)

private data class TunnelPointer(
    val tunnelUrl: String = "",
    val status: String = "offline",
    val error: String? = null
)

private sealed class EdgeFetchResult {
    data class Success(
        val runName: String,
        val status: String,
        val totalDetections: Int,
        val processed: Int,
        val newFrames: List<FrameEntry>
    ) : EdgeFetchResult()

    data class AuthError(val message: String) : EdgeFetchResult()
    data class TunnelError(val message: String) : EdgeFetchResult()
}

class DashboardViewModel(application: Application) : AndroidViewModel(application) {
    private val prefs = application.getSharedPreferences("disaster_prefs", Context.MODE_PRIVATE)

    var workerPointerUrl by mutableStateOf(prefs.getString("worker_pointer_url", "") ?: "")
        private set
    var apiSecret by mutableStateOf(prefs.getString("api_secret", "") ?: "")
        private set
    var showConfigDialog by mutableStateOf(workerPointerUrl.isBlank() || apiSecret.isBlank())

    var liveState by mutableStateOf(LiveState())
        private set
    var autoFollowLive by mutableStateOf(true)
        private set
    var selectedIndex by mutableIntStateOf(0)
        private set
    var isFullscreenViewer by mutableStateOf(false)
        private set

    private val httpClient = OkHttpClient.Builder()
        .dns(ResilientDns())
        .connectTimeout(8, TimeUnit.SECONDS)
        .readTimeout(10, TimeUnit.SECONDS)
        .build()

    private var pollJob: Job? = null
    private var playbackJob: Job? = null

    init {
        startPolling()
        startPlaybackLoop()
    }

    fun saveConfig(newUrl: String, newSecret: String) {
        val cleanedUrl = newUrl.trim().trimEnd('/')
        val cleanedSecret = newSecret.trim()
        val changed = cleanedUrl != workerPointerUrl || cleanedSecret != apiSecret
        workerPointerUrl = cleanedUrl
        apiSecret = cleanedSecret
        prefs.edit()
            .putString("worker_pointer_url", cleanedUrl)
            .putString("api_secret", cleanedSecret)
            .apply()
        showConfigDialog = false
        if (changed) {
            startPolling()
        }
    }

    fun prevFrame() {
        if (!autoFollowLive && selectedIndex > 0) {
            selectedIndex -= 1
        }
    }

    fun nextFrame() {
        val lastIdx = liveState.frames.lastIndex
        if (!autoFollowLive && lastIdx >= 0 && selectedIndex < lastIdx) {
            selectedIndex += 1
        }
    }

    fun toggleAutoFollow() {
        autoFollowLive = !autoFollowLive
    }

    fun toggleFullscreenViewer() {
        isFullscreenViewer = !isFullscreenViewer
    }

    private fun startPlaybackLoop() {
        playbackJob?.cancel()
        playbackJob = viewModelScope.launch {
            while (true) {
                delay(3000)
                if (autoFollowLive) {
                    val count = liveState.frames.size
                    if (count > 0 && selectedIndex < count - 1) {
                        selectedIndex += 1
                    }
                }
            }
        }
    }

    private fun startPolling() {
        pollJob?.cancel()
        pollJob = viewModelScope.launch {
            val pointerUrl = workerPointerUrl.trim().trimEnd('/')
            val secret = apiSecret.trim()
            if (pointerUrl.isEmpty() || secret.isEmpty()) {
                liveState = LiveState(error = "Tap 'Config' to enter Worker URL and API Secret")
                return@launch
            }

            var activeTunnelUrl = ""
            var currentRunName = ""
            var lastFrameNum = 0
            val cachedFrames = mutableListOf<FrameEntry>()

            while (true) {
                if (activeTunnelUrl.isEmpty()) {
                    val pointer = withContext(Dispatchers.IO) {
                        fetchTunnelPointer(httpClient, pointerUrl)
                    }
                    if (pointer.error != null) {
                        liveState = liveState.copy(error = pointer.error)
                        delay(2000)
                        continue
                    }
                    if (pointer.tunnelUrl.isEmpty()) {
                        liveState = liveState.copy(
                            status = pointer.status,
                            error = "Edge server is ${pointer.status}. Waiting for Colab tunnel..."
                        )
                        delay(2500)
                        continue
                    }
                    activeTunnelUrl = pointer.tunnelUrl
                }

                val result = withContext(Dispatchers.IO) {
                    fetchLatestFrames(httpClient, activeTunnelUrl, lastFrameNum, secret)
                }

                when (result) {
                    is EdgeFetchResult.Success -> {
                        if (result.runName.isNotEmpty() && result.runName != currentRunName) {
                            val hadPrevious = currentRunName.isNotEmpty()
                            currentRunName = result.runName
                            cachedFrames.clear()
                            selectedIndex = 0
                            if (hadPrevious && lastFrameNum > 0) {
                                lastFrameNum = 0
                                val fullReset = withContext(Dispatchers.IO) {
                                    fetchLatestFrames(httpClient, activeTunnelUrl, 0, secret)
                                }
                                if (fullReset is EdgeFetchResult.Success) {
                                    cachedFrames.addAll(fullReset.newFrames)
                                    lastFrameNum = cachedFrames.maxOfOrNull { it.frameNum } ?: 0
                                    liveState = LiveState(
                                        runName = fullReset.runName,
                                        status = fullReset.status,
                                        totalDetections = fullReset.totalDetections,
                                        processed = fullReset.processed,
                                        frames = cachedFrames.toList(),
                                        error = null
                                    )
                                    delay(1500)
                                    continue
                                }
                            }
                        }

                        if (result.newFrames.isNotEmpty()) {
                            cachedFrames.addAll(result.newFrames)
                            lastFrameNum = cachedFrames.maxOfOrNull { it.frameNum } ?: lastFrameNum
                        }

                        if (cachedFrames.isEmpty()) {
                            selectedIndex = 0
                        } else if (selectedIndex > cachedFrames.lastIndex) {
                            selectedIndex = cachedFrames.lastIndex
                        }

                        liveState = LiveState(
                            runName = result.runName,
                            status = result.status,
                            totalDetections = result.totalDetections,
                            processed = result.processed,
                            frames = cachedFrames.toList(),
                            error = null
                        )
                    }

                    is EdgeFetchResult.AuthError -> {
                        liveState = liveState.copy(error = result.message)
                        delay(3000)
                        continue
                    }

                    is EdgeFetchResult.TunnelError -> {
                        activeTunnelUrl = ""
                        liveState = liveState.copy(error = result.message)
                        delay(2000)
                        continue
                    }
                }

                delay(1500)
            }
        }
    }
}

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        val viewModel = ViewModelProvider(this)[DashboardViewModel::class.java]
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
                    DashboardScreen(viewModel)
                }
            }
        }
    }
}

@Composable
fun DashboardScreen(viewModel: DashboardViewModel) {
    val liveState = viewModel.liveState
    val autoFollowLive = viewModel.autoFollowLive
    val isFullscreen = viewModel.isFullscreenViewer
    val visibleFrames = liveState.frames
    val selectedIndex = if (visibleFrames.isEmpty()) {
        0
    } else {
        viewModel.selectedIndex.coerceIn(0, visibleFrames.lastIndex)
    }
    val currentFrame = visibleFrames.getOrNull(selectedIndex)
    val isLandscape = LocalConfiguration.current.orientation == Configuration.ORIENTATION_LANDSCAPE

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(BgPrimary)
            .safeDrawingPadding()
    ) {
        if (isLandscape) {
            Row(
                modifier = Modifier
                    .weight(1f)
                    .fillMaxWidth()
            ) {
                ViewerPanel(
                    currentFrame = currentFrame,
                    errorText = liveState.error,
                    isFullscreen = isFullscreen,
                    onToggleFullscreen = viewModel::toggleFullscreenViewer,
                    modifier = Modifier
                        .weight(1f)
                        .fillMaxHeight()
                        .padding(if (isFullscreen) 2.dp else 4.dp)
                )

                if (!isFullscreen) {
                    Column(
                        modifier = Modifier
                            .width(210.dp)
                            .fillMaxHeight()
                            .background(BgHeader)
                            .border(1.dp, BorderColor)
                            .verticalScroll(rememberScrollState())
                    ) {
                        DashboardHeader(
                            runName = liveState.runName,
                            status = liveState.status,
                            compact = true,
                            onOpenConfig = { viewModel.showConfigDialog = true }
                        )

                        ControlsPanel(
                            currentFrame = currentFrame,
                            selectedIndex = selectedIndex,
                            totalFrames = visibleFrames.size,
                            processed = liveState.processed,
                            totalDetections = liveState.totalDetections,
                            autoFollowLive = autoFollowLive,
                            onPrev = viewModel::prevFrame,
                            onNext = viewModel::nextFrame,
                            onToggleAutoFollow = viewModel::toggleAutoFollow,
                            compactSidebar = true,
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(horizontal = 10.dp, vertical = 8.dp)
                        )
                    }
                }
            }
        } else {
            if (!isFullscreen) {
                DashboardHeader(
                    runName = liveState.runName,
                    status = liveState.status,
                    compact = false,
                    onOpenConfig = { viewModel.showConfigDialog = true }
                )
            }

            ViewerPanel(
                currentFrame = currentFrame,
                errorText = liveState.error,
                isFullscreen = isFullscreen,
                onToggleFullscreen = viewModel::toggleFullscreenViewer,
                modifier = Modifier
                    .weight(1f)
                    .fillMaxWidth()
                    .padding(if (isFullscreen) 4.dp else 6.dp)
            )

            if (!isFullscreen) {
                ControlsPanel(
                    currentFrame = currentFrame,
                    selectedIndex = selectedIndex,
                    totalFrames = visibleFrames.size,
                    processed = liveState.processed,
                    totalDetections = liveState.totalDetections,
                    autoFollowLive = autoFollowLive,
                    onPrev = viewModel::prevFrame,
                    onNext = viewModel::nextFrame,
                    onToggleAutoFollow = viewModel::toggleAutoFollow,
                    compactSidebar = false,
                    modifier = Modifier
                        .fillMaxWidth()
                        .background(BgHeader)
                        .border(1.dp, BorderColor)
                        .padding(horizontal = 12.dp, vertical = 8.dp)
                )
            }
        }
    }

    if (viewModel.showConfigDialog) {
        TunnelConfigDialog(
            initialWorkerUrl = viewModel.workerPointerUrl,
            initialSecret = viewModel.apiSecret,
            onDismiss = { viewModel.showConfigDialog = false },
            onSave = viewModel::saveConfig
        )
    }
}

@Composable
private fun DashboardHeader(
    runName: String,
    status: String,
    compact: Boolean,
    onOpenConfig: () -> Unit
) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .background(BgHeader)
            .border(1.dp, BorderColor)
            .padding(
                horizontal = if (compact) 10.dp else 12.dp,
                vertical = if (compact) 6.dp else 8.dp
            )
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween
        ) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                modifier = Modifier.weight(1f)
            ) {
                Image(
                    painter = painterResource(id = R.drawable.evade_logo),
                    contentDescription = "REACH Logo",
                    contentScale = ContentScale.Crop,
                    modifier = Modifier
                        .size(if (compact) 28.dp else 38.dp)
                        .clip(RoundedCornerShape(if (compact) 6.dp else 8.dp))
                )
                Spacer(modifier = Modifier.width(if (compact) 8.dp else 10.dp))
                Column(modifier = Modifier.weight(1f)) {
                    Text(
                        text = buildAnnotatedString {
                            withStyle(
                                SpanStyle(
                                    color = TextPrimary,
                                    fontSize = if (compact) 15.sp else 17.sp,
                                    fontWeight = FontWeight.Bold
                                )
                            ) {
                                append("REACH")
                            }
                            if (!compact) {
                                withStyle(
                                    SpanStyle(
                                        color = Color(0xFFBAE6FD),
                                        fontSize = 11.sp,
                                        fontWeight = FontWeight.Medium
                                    )
                                ) {
                                    append(" — Real-time Edge Analytics for Crisis Help")
                                }
                            }
                        },
                        lineHeight = if (compact) 16.sp else 18.sp,
                        maxLines = if (compact) 1 else 2,
                        overflow = TextOverflow.Ellipsis
                    )
                    if (!compact) {
                        Text(
                            text = "Live UAV Video Intelligence for Disaster Response",
                            color = Color(0xFF7DD3FC),
                            fontSize = 10.sp,
                            fontWeight = FontWeight.Medium,
                            lineHeight = 12.sp,
                            maxLines = 2,
                            overflow = TextOverflow.Ellipsis
                        )
                    }
                }
            }

            Spacer(modifier = Modifier.width(6.dp))

            OutlinedButton(
                onClick = onOpenConfig,
                shape = RoundedCornerShape(6.dp),
                contentPadding = PaddingValues(
                    horizontal = if (compact) 8.dp else 10.dp,
                    vertical = 2.dp
                ),
                modifier = Modifier.height(if (compact) 28.dp else 32.dp)
            ) {
                Text("Config", fontSize = if (compact) 11.sp else 12.sp, color = TextPrimary)
            }
        }

        if (compact) {
            Spacer(modifier = Modifier.height(3.dp))
            Text(
                text = "Real-time Edge Analytics for Crisis Help",
                color = Color(0xFFBAE6FD),
                fontSize = 9.sp,
                fontWeight = FontWeight.Medium,
                lineHeight = 11.sp,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )
            Text(
                text = "Live UAV Video Intelligence for Disaster Response",
                color = Color(0xFF7DD3FC),
                fontSize = 9.sp,
                fontWeight = FontWeight.Medium,
                lineHeight = 11.sp,
                maxLines = 2,
                overflow = TextOverflow.Ellipsis
            )
        }

        Spacer(modifier = Modifier.height(if (compact) 3.dp else 4.dp))

        val sub = buildString {
            if (runName.isNotEmpty()) append(runName) else append("No active run")
            if (status.isNotEmpty()) append(" • $status")
        }
        Text(
            text = sub,
            color = TextMuted,
            fontSize = if (compact) 10.sp else 11.sp,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis
        )
    }
}

@Composable
private fun ViewerPanel(
    currentFrame: FrameEntry?,
    errorText: String?,
    isFullscreen: Boolean,
    onToggleFullscreen: () -> Unit,
    modifier: Modifier = Modifier
) {
    Box(
        modifier = modifier
            .clip(RoundedCornerShape(10.dp))
            .background(Color(0xFF010409))
            .border(1.dp, BorderColor, RoundedCornerShape(10.dp)),
        contentAlignment = Alignment.Center
    ) {
        if (currentFrame != null && currentFrame.imageB64.isNotEmpty()) {
            ZoomableFrameImage(
                imageB64 = currentFrame.imageB64,
                contentDescription = currentFrame.frameName
            )
        } else {
            Text(
                text = errorText ?: "Waiting for frames from Colab...",
                color = TextMuted,
                fontSize = 14.sp,
                modifier = Modifier.padding(24.dp)
            )
        }

        OutlinedButton(
            onClick = onToggleFullscreen,
            shape = RoundedCornerShape(6.dp),
            contentPadding = PaddingValues(horizontal = 8.dp, vertical = 2.dp),
            colors = ButtonDefaults.outlinedButtonColors(
                containerColor = BgHeader.copy(alpha = 0.85f),
                contentColor = TextPrimary
            ),
            modifier = Modifier
                .align(Alignment.TopEnd)
                .padding(8.dp)
                .height(28.dp)
        ) {
            Text(
                text = if (isFullscreen) "Show Panel" else "Expand",
                fontSize = 11.sp
            )
        }
    }
}

@Composable
private fun ControlsPanel(
    currentFrame: FrameEntry?,
    selectedIndex: Int,
    totalFrames: Int,
    processed: Int,
    totalDetections: Int,
    autoFollowLive: Boolean,
    onPrev: () -> Unit,
    onNext: () -> Unit,
    onToggleAutoFollow: () -> Unit,
    compactSidebar: Boolean,
    modifier: Modifier = Modifier
) {
    Column(modifier = modifier) {
        val caption = if (currentFrame != null) {
            "frame ${selectedIndex + 1}/$totalFrames  |  max_conf: ${"%.2f".format(currentFrame.maxConf)}"
        } else {
            "Processed: $processed  |  Total detections: $totalDetections"
        }
        Text(
            text = caption,
            color = TextPrimary,
            fontSize = if (compactSidebar) 12.sp else 13.sp,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis
        )

        Spacer(modifier = Modifier.height(8.dp))

        if (compactSidebar) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(6.dp)
            ) {
                OutlinedButton(
                    onClick = onPrev,
                    enabled = !autoFollowLive && totalFrames > 0 && selectedIndex > 0,
                    contentPadding = PaddingValues(horizontal = 8.dp, vertical = 4.dp),
                    modifier = Modifier
                        .weight(1f)
                        .height(34.dp)
                ) {
                    Text("Prev", fontSize = 12.sp)
                }

                OutlinedButton(
                    onClick = onNext,
                    enabled = !autoFollowLive && totalFrames > 0 && selectedIndex < totalFrames - 1,
                    contentPadding = PaddingValues(horizontal = 8.dp, vertical = 4.dp),
                    modifier = Modifier
                        .weight(1f)
                        .height(34.dp)
                ) {
                    Text("Next", fontSize = 12.sp)
                }
            }

            Spacer(modifier = Modifier.height(6.dp))

            Button(
                onClick = onToggleAutoFollow,
                contentPadding = PaddingValues(horizontal = 12.dp, vertical = 4.dp),
                colors = ButtonDefaults.buttonColors(
                    containerColor = if (autoFollowLive) Color(0xFF0EA5E9) else Color(0xFF10B981)
                ),
                modifier = Modifier
                    .fillMaxWidth()
                    .height(36.dp)
            ) {
                Text(
                    text = if (autoFollowLive) "Pause" else "Resume",
                    fontSize = 12.sp,
                    color = Color.White,
                    fontWeight = FontWeight.Bold
                )
            }
        } else {
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween
            ) {
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    OutlinedButton(
                        onClick = onPrev,
                        enabled = !autoFollowLive && totalFrames > 0 && selectedIndex > 0,
                        contentPadding = PaddingValues(horizontal = 12.dp, vertical = 6.dp)
                    ) {
                        Text("Prev", fontSize = 12.sp)
                    }

                    OutlinedButton(
                        onClick = onNext,
                        enabled = !autoFollowLive && totalFrames > 0 && selectedIndex < totalFrames - 1,
                        contentPadding = PaddingValues(horizontal = 12.dp, vertical = 6.dp)
                    ) {
                        Text("Next", fontSize = 12.sp)
                    }
                }

                Button(
                    onClick = onToggleAutoFollow,
                    contentPadding = PaddingValues(horizontal = 14.dp, vertical = 6.dp),
                    colors = ButtonDefaults.buttonColors(
                        containerColor = if (autoFollowLive) Color(0xFF0EA5E9) else Color(0xFF10B981)
                    )
                ) {
                    Text(
                        text = if (autoFollowLive) "Pause" else "Resume",
                        fontSize = 12.sp,
                        color = Color.White,
                        fontWeight = FontWeight.Bold
                    )
                }
            }
        }

        Spacer(modifier = Modifier.height(8.dp))

        // Drone Telemetry Bar (Latitude, Longitude, Altitude — shown only when available)
        val latText = currentFrame?.lat?.let { String.format(Locale.US, "%.6f", it) }.orEmpty()
        val lonText = currentFrame?.lon?.let { String.format(Locale.US, "%.6f", it) }.orEmpty()
        val altText = currentFrame?.alt?.let { String.format(Locale.US, "%.1fm", it) }.orEmpty()

        if (compactSidebar) {
            Column(
                modifier = Modifier.fillMaxWidth(),
                verticalArrangement = Arrangement.spacedBy(5.dp)
            ) {
                TelemetryPlaceholderBox(label = "Lat", value = latText, modifier = Modifier.fillMaxWidth())
                TelemetryPlaceholderBox(label = "Lon", value = lonText, modifier = Modifier.fillMaxWidth())
                TelemetryPlaceholderBox(label = "Alt", value = altText, modifier = Modifier.fillMaxWidth())
            }
        } else {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                TelemetryPlaceholderBox(label = "Lat", value = latText, modifier = Modifier.weight(1f))
                TelemetryPlaceholderBox(label = "Lon", value = lonText, modifier = Modifier.weight(1f))
                TelemetryPlaceholderBox(label = "Alt", value = altText, modifier = Modifier.weight(1f))
            }
        }
    }
}

@Composable
fun ZoomableFrameImage(imageB64: String, contentDescription: String) {
    val frameKey = imageB64.hashCode()
    var scale by remember(frameKey) { mutableFloatStateOf(1f) }
    var offsetX by remember(frameKey) { mutableFloatStateOf(0f) }
    var offsetY by remember(frameKey) { mutableFloatStateOf(0f) }

    val imageBytes = remember(frameKey) {
        runCatching { Base64.decode(imageB64, Base64.DEFAULT) }.getOrNull()
    }

    val context = LocalContext.current
    AsyncImage(
        model = ImageRequest.Builder(context)
            .data(imageBytes)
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
fun TelemetryPlaceholderBox(
    label: String,
    value: String = "",
    modifier: Modifier = Modifier
) {
    Row(
        modifier = modifier
            .clip(RoundedCornerShape(6.dp))
            .background(BgBadge)
            .border(1.dp, BorderColor, RoundedCornerShape(6.dp))
            .padding(horizontal = 10.dp, vertical = 6.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        Text(
            text = if (value.isNotEmpty()) "$label: $value" else "$label:",
            color = if (value.isNotEmpty()) TextPrimary else TextMuted,
            fontSize = 12.sp,
            fontWeight = FontWeight.Medium,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis
        )
    }
}

@Composable
fun TunnelConfigDialog(
    initialWorkerUrl: String,
    initialSecret: String,
    onDismiss: () -> Unit,
    onSave: (String, String) -> Unit
) {
    var urlInput by remember { mutableStateOf(initialWorkerUrl) }
    var secretInput by remember { mutableStateOf(initialSecret) }

    AlertDialog(
        onDismissRequest = onDismiss,
        containerColor = BgHeader,
        title = {
            Text("Edge Stream Configuration", color = TextPrimary, fontSize = 17.sp)
        },
        text = {
            Column {
                Text(
                    text = "Enter your Cloudflare Worker pointer URL and the API Secret set in Colab.",
                    color = TextMuted,
                    fontSize = 13.sp
                )
                Spacer(modifier = Modifier.height(10.dp))
                OutlinedTextField(
                    value = urlInput,
                    onValueChange = { urlInput = it },
                    label = { Text("Worker Pointer URL", fontSize = 12.sp) },
                    placeholder = { Text("https://disaster-pointer.your-subdomain.workers.dev", fontSize = 12.sp) },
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
                    label = { Text("API Secret", fontSize = 12.sp) },
                    placeholder = { Text("Bearer token secret", fontSize = 12.sp) },
                    singleLine = true,
                    visualTransformation = PasswordVisualTransformation(),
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
                onClick = { onSave(urlInput, secretInput) },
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

private class ResilientDns : Dns {
    private val dohClient = OkHttpClient.Builder()
        .connectTimeout(5, TimeUnit.SECONDS)
        .readTimeout(5, TimeUnit.SECONDS)
        .build()

    override fun lookup(hostname: String): List<InetAddress> {
        try {
            return Dns.SYSTEM.lookup(hostname)
        } catch (sysErr: UnknownHostException) {
            val resolved = resolveViaDoh("https://1.1.1.1/dns-query?name=$hostname&type=A")
                .ifEmpty { resolveViaDoh("https://8.8.8.8/resolve?name=$hostname&type=A") }
            if (resolved.isNotEmpty()) {
                return resolved
            }
            throw sysErr
        }
    }

    private fun resolveViaDoh(url: String): List<InetAddress> {
        return try {
            val req = Request.Builder()
                .url(url)
                .header("Accept", "application/dns-json")
                .get()
                .build()
            dohClient.newCall(req).execute().use { resp ->
                if (!resp.isSuccessful) return emptyList()
                val body = resp.body?.string().orEmpty()
                if (body.isBlank()) return emptyList()
                val answers = JSONObject(body).optJSONArray("Answer") ?: return emptyList()
                val addrs = mutableListOf<InetAddress>()
                for (i in 0 until answers.length()) {
                    val ans = answers.optJSONObject(i) ?: continue
                    if (ans.optInt("type", 0) == 1) {
                        val ip = ans.optString("data", "").trim()
                        if (ip.isNotEmpty()) {
                            addrs.add(InetAddress.getByName(ip))
                        }
                    }
                }
                addrs
            }
        } catch (_: Exception) {
            emptyList()
        }
    }
}

private fun fetchTunnelPointer(client: OkHttpClient, workerUrl: String): TunnelPointer {
    return try {
        val req = Request.Builder()
            .url(workerUrl)
            .get()
            .build()

        client.newCall(req).execute().use { resp ->
            if (!resp.isSuccessful) {
                return TunnelPointer(error = "Worker HTTP ${resp.code} — check Worker URL")
            }
            val body = resp.body?.string().orEmpty()
            if (body.isBlank()) {
                return TunnelPointer(error = "Worker returned empty response")
            }
            val json = JSONObject(body)
            TunnelPointer(
                tunnelUrl = json.optString("tunnel_url", "").trim().trimEnd('/'),
                status = json.optString("status", "offline")
            )
        }
    } catch (e: Exception) {
        TunnelPointer(error = "Worker error: ${e.message ?: e.javaClass.simpleName}")
    }
}

private fun fetchLatestFrames(
    client: OkHttpClient,
    tunnelUrl: String,
    since: Int,
    apiSecret: String
): EdgeFetchResult {
    return try {
        val req = Request.Builder()
            .url("$tunnelUrl/api/latest?since=$since")
            .header("Authorization", "Bearer $apiSecret")
            .header("ngrok-skip-browser-warning", "true")
            .get()
            .build()

        client.newCall(req).execute().use { resp ->
            if (resp.code == 401 || resp.code == 403) {
                return EdgeFetchResult.AuthError("Unauthorized (HTTP ${resp.code}) — check API Secret in Config")
            }
            if (!resp.isSuccessful) {
                return EdgeFetchResult.TunnelError("Tunnel HTTP ${resp.code} — refreshing pointer...")
            }
            val body = resp.body?.string().orEmpty()
            if (body.isBlank()) {
                return EdgeFetchResult.TunnelError("Empty response from edge tunnel")
            }

            val root = JSONObject(body)
            val runName = root.optString("run_name", "")
            val status = root.optString("status", "running")
            val totalDet = root.optInt("total_detections", 0)
            val processed = root.optInt("processed", 0)

            val newFrames = mutableListOf<FrameEntry>()
            val framesArr = root.optJSONArray("frames")
            if (framesArr != null) {
                for (i in 0 until framesArr.length()) {
                    val item = framesArr.optJSONObject(i) ?: continue
                    val frameNum = item.optInt("frame", 0)
                    val b64 = item.optString("image_b64", "")
                    if (frameNum > 0 && b64.isNotEmpty()) {
                        newFrames.add(
                            FrameEntry(
                                frameNum = frameNum,
                                frameName = item.optString("frame_name", "frame_${frameNum.toString().padStart(4, '0')}.jpg"),
                                detections = item.optInt("detections", 0),
                                maxConf = item.optDouble("max_conf", 0.0),
                                lat = item.optNullableDouble("lat"),
                                lon = item.optNullableDouble("lon"),
                                alt = item.optNullableDouble("alt"),
                                imageB64 = b64,
                                timestamp = item.optString("timestamp", "")
                            )
                        )
                    }
                }
            }

            EdgeFetchResult.Success(
                runName = runName,
                status = status,
                totalDetections = totalDet,
                processed = processed,
                newFrames = newFrames
            )
        }
    } catch (e: Exception) {
        EdgeFetchResult.TunnelError("Tunnel unreachable (${e.message ?: e.javaClass.simpleName}) — refreshing pointer...")
    }
}

private fun JSONObject.optNullableDouble(key: String): Double? {
    if (!has(key) || isNull(key)) return null
    val value = optDouble(key, Double.NaN)
    return if (value.isNaN()) null else value
}
