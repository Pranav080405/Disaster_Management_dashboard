package com.disaster.dashboard

import android.content.Context
import android.os.Bundle
import android.util.Base64
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.background
import androidx.compose.foundation.border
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
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.FilterChip
import androidx.compose.material3.FilterChipDefaults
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
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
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

data class FrameEntry(
    val key: String,
    val frame: String,
    val detections: Int,
    val maxConf: Double,
    val imageUrl: String,
    val imageB64: String,
    val timestamp: String
)

data class LiveState(
    val runName: String = "",
    val status: String = "waiting",
    val totalDetections: Int = 0,
    val processed: Int = 0,
    val totalInput: Int = 0,
    val frames: List<FrameEntry> = emptyList(),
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
    var firebaseDbUrl by remember {
        mutableStateOf(prefs.getString("firebase_db_url", "") ?: "")
    }
    var showConfigDialog by remember { mutableStateOf(firebaseDbUrl.isBlank()) }

    var liveState by remember { mutableStateOf(LiveState()) }
    var autoFollowLive by remember { mutableStateOf(true) }
    var onlyDetections by remember { mutableStateOf(false) }
    var selectedIndex by remember { mutableIntStateOf(0) }

    val httpClient = remember {
        OkHttpClient.Builder()
            .connectTimeout(8, TimeUnit.SECONDS)
            .readTimeout(10, TimeUnit.SECONDS)
            .build()
    }

    LaunchedEffect(firebaseDbUrl) {
        val baseUrl = firebaseDbUrl.trim().trimEnd('/')
        if (baseUrl.isEmpty()) {
            liveState = LiveState(error = "Tap 'Config' to enter your Firebase Realtime Database URL")
            return@LaunchedEffect
        }
        while (true) {
            val fetched = withContext(Dispatchers.IO) {
                fetchLiveState(httpClient, baseUrl)
            }
            liveState = fetched
            delay(1500)
        }
    }

    val visibleFrames = remember(liveState.frames, onlyDetections) {
        if (onlyDetections) liveState.frames.filter { it.detections > 0 } else liveState.frames
    }

    LaunchedEffect(visibleFrames.size, autoFollowLive) {
        if (visibleFrames.isNotEmpty()) {
            if (autoFollowLive) {
                selectedIndex = visibleFrames.lastIndex
            } else if (selectedIndex > visibleFrames.lastIndex) {
                selectedIndex = visibleFrames.lastIndex
            }
        } else {
            selectedIndex = 0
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

                Row(
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    FilterChip(
                        selected = onlyDetections,
                        onClick = { onlyDetections = !onlyDetections },
                        label = { Text("Detections only", fontSize = 12.sp) },
                        colors = FilterChipDefaults.filterChipColors(
                            selectedContainerColor = Color(0xFF1F3A2E),
                            selectedLabelColor = TextPrimary
                        )
                    )

                    Button(
                        onClick = {
                            autoFollowLive = !autoFollowLive
                            if (autoFollowLive && visibleFrames.isNotEmpty()) {
                                selectedIndex = visibleFrames.lastIndex
                            }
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
    }

    if (showConfigDialog) {
        FirebaseConfigDialog(
            initialUrl = firebaseDbUrl,
            onDismiss = { showConfigDialog = false },
            onSave = { newUrl ->
                val cleaned = newUrl.trim().trimEnd('/')
                firebaseDbUrl = cleaned
                prefs.edit().putString("firebase_db_url", cleaned).apply()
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
fun FirebaseConfigDialog(
    initialUrl: String,
    onDismiss: () -> Unit,
    onSave: (String) -> Unit
) {
    var urlInput by remember { mutableStateOf(initialUrl) }

    AlertDialog(
        onDismissRequest = onDismiss,
        containerColor = BgHeader,
        title = {
            Text("Firebase Database URL", color = TextPrimary, fontSize = 17.sp)
        },
        text = {
            Column {
                Text(
                    text = "Paste your Firebase Realtime Database URL (from Firebase Console → Realtime Database).",
                    color = TextMuted,
                    fontSize = 13.sp
                )
                Spacer(modifier = Modifier.height(10.dp))
                OutlinedTextField(
                    value = urlInput,
                    onValueChange = { urlInput = it },
                    placeholder = { Text("https://your-project-default-rtdb.firebaseio.com", fontSize = 12.sp) },
                    singleLine = true,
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
                onClick = { onSave(urlInput) },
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

private fun fetchLiveState(client: OkHttpClient, baseUrl: String): LiveState {
    return try {
        val req = Request.Builder()
            .url("$baseUrl/disaster_live.json")
            .get()
            .build()

        client.newCall(req).execute().use { resp ->
            if (!resp.isSuccessful) {
                return LiveState(error = "Firebase HTTP ${resp.code} — check Database rules/URL")
            }
            val body = resp.body?.string().orEmpty()
            if (body.isBlank() || body == "null") {
                return LiveState(error = "Connected! Waiting for Colab to push first frame...")
            }

            val root = JSONObject(body)
            val runName = root.optString("run_name", "")
            val status = root.optString("status", "running")
            val totalDet = root.optInt("total_detections", 0)
            val processed = root.optInt("processed", 0)
            val totalInput = root.optInt("total_input", 0)

            val framesList = mutableListOf<FrameEntry>()
            val framesObj = root.optJSONObject("frames")
            if (framesObj != null) {
                val keys = framesObj.keys().asSequence().toList().sorted()
                for (k in keys) {
                    val item = framesObj.optJSONObject(k) ?: continue
                    framesList.add(
                        FrameEntry(
                            key = k,
                            frame = item.optString("frame", k),
                            detections = item.optInt("detections", 0),
                            maxConf = item.optDouble("max_conf", 0.0),
                            imageUrl = item.optString("image_url", ""),
                            imageB64 = item.optString("image_b64", ""),
                            timestamp = item.optString("timestamp", "")
                        )
                    )
                }
            } else {
                val singleUrl = root.optString("image_url", "")
                val singleB64 = root.optString("image_b64", "")
                if (singleUrl.isNotEmpty() || singleB64.isNotEmpty()) {
                    framesList.add(
                        FrameEntry(
                            key = "latest",
                            frame = root.optString("latest_frame", "latest.jpg"),
                            detections = root.optInt("latest_detections", 0),
                            maxConf = root.optDouble("latest_max_conf", 0.0),
                            imageUrl = singleUrl,
                            imageB64 = singleB64,
                            timestamp = ""
                        )
                    )
                }
            }

            LiveState(
                runName = runName,
                status = status,
                totalDetections = totalDet,
                processed = processed,
                totalInput = totalInput,
                frames = framesList,
                error = null
            )
        }
    } catch (e: Exception) {
        LiveState(error = "Network error: ${e.message ?: e.javaClass.simpleName}")
    }
}
