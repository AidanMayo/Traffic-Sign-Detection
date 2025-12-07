package com.example.trafficsignaiapp

import android.os.Bundle
import android.view.ViewGroup
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.annotation.OptIn
import androidx.camera.core.CameraSelector
import androidx.camera.core.ExperimentalGetImage
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.LifecycleCameraController
import androidx.camera.view.PreviewView
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.asPaddingValues
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBars
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.IconButtonDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.LocalLifecycleOwner
import com.example.trafficsignaiapp.ui.theme.TrafficSignAIAppTheme
import kotlinx.coroutines.delay


enum class AppScreen { Settings, PreRecording, Recording }
data class CameraOption(
    val lensFacing: Int,           // CameraSelector.LENS_FACING_*
    val selector: CameraSelector,  // CameraX selector to bind
    val label: String              // For UI/debug (e.g., "Back • #1")
)


@Composable
fun rememberCameraOptions(): List<CameraOption> {
    val context = LocalContext.current
    var options by remember { mutableStateOf(emptyList<CameraOption>()) }

    LaunchedEffect(Unit) {
        val future = ProcessCameraProvider.getInstance(context)
        future.addListener({
            val provider = future.get()
            val infos = provider.availableCameraInfos.withIndex()

            // Build selectors once
            val backSel = CameraSelector.Builder().requireLensFacing(CameraSelector.LENS_FACING_BACK).build()
            val frontSel = CameraSelector.Builder().requireLensFacing(CameraSelector.LENS_FACING_FRONT).build()

            options = infos.map { (idx, info) ->
                val isBack  = backSel.filter(listOf(info)).isNotEmpty()
                val isFront = frontSel.filter(listOf(info)).isNotEmpty()

                val facing = when {
                    isBack  -> CameraSelector.LENS_FACING_BACK
                    isFront -> CameraSelector.LENS_FACING_FRONT
                    else    -> -1 // external/unknown
                }
                val label = (when (facing) {
                    CameraSelector.LENS_FACING_BACK  -> "Back"
                    CameraSelector.LENS_FACING_FRONT -> "Front"
                    else                             -> "External/Unknown"
                }) + " • #${idx + 1}"

                CameraOption(
                    lensFacing = facing,
                    selector = info.cameraSelector,
                    label = label
                )
            }
        }, ContextCompat.getMainExecutor(context))
    }

    return options
}


class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent {
            var screen by remember { mutableStateOf(AppScreen.PreRecording) }
            var settings by remember { mutableStateOf(AppSettings()) }

            val cameraOptions = rememberCameraOptions()

            TrafficSignAIAppTheme (darkTheme = settings.darkTheme, dynamicColor = false){
                when (screen) {
                    AppScreen.Settings -> SettingsScreen(
                        settings = settings,
                        cameraOptions = cameraOptions,
                        onSettingsChange = { settings = it },
                        onBack = { screen = AppScreen.PreRecording }
                    )
                    AppScreen.PreRecording -> PreRecordingScreen(
                        onStartRecording = { screen = AppScreen.Recording },
                        onOpenSettings = { screen = AppScreen.Settings },
                        settings = settings,
                        cameraOptions = cameraOptions
                    )
                    AppScreen.Recording -> RecordingScreen(
                        onStop = { screen = AppScreen.PreRecording },
                        onOpenSettings = { screen = AppScreen.Settings },
                        settings = settings,
                        cameraOptions = cameraOptions
                    )
                }
            }
        }
    }
}

@OptIn(ExperimentalGetImage::class)
@Composable
fun PreRecordingScreen(
    onStartRecording: () -> Unit,
    onOpenSettings: () -> Unit,
    settings: AppSettings,
    cameraOptions: List<CameraOption>
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current

    // Ask for camera permission
    var hasCameraPermission by remember { mutableStateOf(false) }
    val permissionLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted -> hasCameraPermission = granted }
    LaunchedEffect(Unit) {
        permissionLauncher.launch(android.Manifest.permission.CAMERA)
    }


    // CameraX controller
    val cameraController = remember { LifecycleCameraController(context) }
    LaunchedEffect(cameraController, lifecycleOwner, hasCameraPermission) {
        if (hasCameraPermission) {
            cameraController.bindToLifecycle(lifecycleOwner)
        }
    }
    cameraController.setImageAnalysisAnalyzer(
        ContextCompat.getMainExecutor(context)
    ) { imageProxy ->

        try {
            val planes = imageProxy.planes

            val y = planes[0].buffer.toByteArray()
            val u = planes[1].buffer.toByteArray()
            val v = planes[2].buffer.toByteArray()

            NativeBridge.processFrame(
                y,
                u,
                v,
                imageProxy.width,
                imageProxy.height,
                planes[0].rowStride,
                planes[1].rowStride,
                planes[2].rowStride
            )
        } finally {
            imageProxy.close()
        }
    }




    LaunchedEffect(settings.selectedCameraIndex, cameraOptions, hasCameraPermission) {
        if (cameraOptions.isNotEmpty()) {
            val chosen = cameraOptions.getOrNull(settings.selectedCameraIndex ?: -1)
                ?: run {
                    val desiredFacing = when (settings.device) {
                        CameraDevice.Front -> CameraSelector.LENS_FACING_FRONT
                        CameraDevice.Back  -> CameraSelector.LENS_FACING_BACK
                    }
                    cameraOptions.firstOrNull { it.lensFacing == desiredFacing }
                        ?: cameraOptions.first()
                }

            cameraController.cameraSelector = chosen.selector
            if (hasCameraPermission) cameraController.bindToLifecycle(lifecycleOwner)
        }
    }






    // --- UI ---
    Box(modifier = Modifier.fillMaxSize()) {
        // Camera preview (or an empty Box if permission denied)
        if (hasCameraPermission) {
            CameraPreview(cameraController = cameraController)
        } else {
            // Simple denied state; your "No Camera Permission" screen can replace this
            Box(Modifier.fillMaxSize())
        }

        // Bottom control bar overlay (Pre-recording frame)
        Surface(
            tonalElevation = 6.dp,
            modifier = Modifier
                .align(Alignment.BottomCenter)
                .fillMaxWidth()
                .background(MaterialTheme.colorScheme.background)
        ) {
            // Height similar to your mock’s bottom band
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(200.dp)
                    .background(MaterialTheme.colorScheme.background)
                    .padding(bottom = 16.dp) // fallback for nav bar spacing
            ) {
                // Center Play button (using your drawable)
                val offsetY =
                    -(with(LocalDensity.current) {
                        WindowInsets.navigationBars
                            .asPaddingValues()
                            .calculateBottomPadding()
                            .roundToPx()
                    }) / 2

                IconButton(
                    onClick = onStartRecording,
                    modifier = Modifier
                        .size(96.dp) // touch target
                        .align(Alignment.Center)
                        .offset { IntOffset(x = 0, y = offsetY) },
                    colors = IconButtonDefaults.iconButtonColors(
                        contentColor = MaterialTheme.colorScheme.primary // tint if drawable is monochrome
                    )
                ) {
                    Icon(
                        painter = painterResource(R.drawable.play_circle_40px),
                        contentDescription = "Start recording",
                        modifier = Modifier.size(96.dp),
                    )
                }

                // Settings gear at top-right
                IconButton(
                    onClick = onOpenSettings,
                    modifier = Modifier.align(Alignment.TopEnd).size(50.dp)
                ) {
                    Icon(
                        painter = painterResource(R.drawable.settings_40px),
                        contentDescription = "Go to Settings",
                        modifier = Modifier.size(40.dp),
                    )
                }
            }
        }
    }
}






















@Composable
fun RecordingScreen(
    onStop: () -> Unit,
    onOpenSettings: () -> Unit,
    settings: AppSettings,
    cameraOptions: List<CameraOption>
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current

    // Permission
    var hasCameraPermission by remember { mutableStateOf(false) }
    val permissionLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted -> hasCameraPermission = granted }
    LaunchedEffect(Unit) { permissionLauncher.launch(android.Manifest.permission.CAMERA) }

    // Camera controller
    val cameraController = remember { LifecycleCameraController(context) }

    // Bind
    LaunchedEffect(cameraController, lifecycleOwner, hasCameraPermission) {
        if (hasCameraPermission) cameraController.bindToLifecycle(lifecycleOwner)
    }

    // Apply selected camera
    LaunchedEffect(settings.selectedCameraIndex, cameraOptions, hasCameraPermission) {
        if (cameraOptions.isNotEmpty()) {
            val chosen = cameraOptions.getOrNull(settings.selectedCameraIndex ?: -1)
                ?: run {
                    val desiredFacing = when (settings.device) {
                        CameraDevice.Front -> CameraSelector.LENS_FACING_FRONT
                        CameraDevice.Back  -> CameraSelector.LENS_FACING_BACK
                    }
                    cameraOptions.firstOrNull { it.lensFacing == desiredFacing } ?: cameraOptions.first()
                }
            cameraController.cameraSelector = chosen.selector
            if (hasCameraPermission) cameraController.bindToLifecycle(lifecycleOwner)
        }
    }

    // ----- Timer (runs while this screen is shown) -----
    var elapsedSeconds by remember { mutableStateOf(0) }
    LaunchedEffect(Unit) {
        while (true) {
            delay(1000)
            elapsedSeconds += 1
        }
    }
    val elapsedText = remember(elapsedSeconds) {
        val h = elapsedSeconds / 3600
        val m = (elapsedSeconds % 3600) / 60
        val s = elapsedSeconds % 60
        if (h > 0) String.format("%d:%02d:%02d", h, m, s)
        else String.format("%02d:%02d", m, s)
    }

    // --- UI ---
    Box(Modifier.fillMaxSize()) {
        if (hasCameraPermission) {
            AndroidView(
                modifier = Modifier.fillMaxSize(),
                factory = { ctx ->
                    PreviewView(ctx).apply {
                        layoutParams = ViewGroup.LayoutParams(
                            ViewGroup.LayoutParams.MATCH_PARENT,
                            ViewGroup.LayoutParams.MATCH_PARENT
                        )
                        implementationMode = PreviewView.ImplementationMode.COMPATIBLE
                        scaleType = PreviewView.ScaleType.FILL_CENTER
                        controller = cameraController
                        keepScreenOn = true
                    }
                }
            )
        } else {
            Box(Modifier.fillMaxSize())
        }

        // Bottom overlay: Pause(Stop) • Timer + Caption • Settings
        Surface(
            tonalElevation = 6.dp,
            modifier = Modifier
                .align(Alignment.BottomCenter)
                .fillMaxWidth()
        ) {
            val bottomInset = WindowInsets.navigationBars.asPaddingValues().calculateBottomPadding()

            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(200.dp)
                    .background(MaterialTheme.colorScheme.surface)
                    .padding(bottom = bottomInset.coerceAtLeast(16.dp))
            ) {
                // Pause button (acts like Stop)
                IconButton(
                    onClick = onStop,
                    modifier = Modifier
                        .align(Alignment.TopStart)
                        .padding(start = 16.dp)
                        .size(56.dp)
                ) {
                    Icon(
                        painter = painterResource(R.drawable.pause_40px),
                        contentDescription = "Pause (Stop)",
                        tint = MaterialTheme.colorScheme.onSurface
                    )
                }

                // Center: Time (new) + Caption (two lines)
                Column(
                    horizontalAlignment = Alignment.CenterHorizontally,
                    modifier = Modifier.align(Alignment.TopCenter)
                ) {
                    Text(
                        text = elapsedText,                       // ← time above caption
                        style = MaterialTheme.typography.titleMedium,
                        color = MaterialTheme.colorScheme.onSurface
                    )
                    Spacer(Modifier.height(6.dp))
                    Text(
                        text = "Construction Ahead",
                        style = MaterialTheme.typography.titleLarge,
                        color = MaterialTheme.colorScheme.onSurface
                    )
                    Text(
                        text = "Speed Limit: 30km/hr",
                        style = MaterialTheme.typography.titleMedium,
                        color = MaterialTheme.colorScheme.onSurface.copy(alpha = 0.9f)
                    )
                }

                // Settings gear
                IconButton(
                    onClick = onOpenSettings,
                    modifier = Modifier
                        .align(Alignment.TopEnd)
                        .padding(end = 16.dp)
                        .size(56.dp)
                ) {
                    Icon(
                        painter = painterResource(R.drawable.settings_40px),
                        contentDescription = "Settings",
                        tint = MaterialTheme.colorScheme.onSurface
                    )
                }
            }
        }
    }
}























@Composable
private fun CameraPreview(
    cameraController: LifecycleCameraController,
    modifier: Modifier = Modifier
) {
    AndroidView(
        modifier = modifier.fillMaxSize(),
        factory = { ctx ->
            PreviewView(ctx).apply {
                layoutParams = ViewGroup.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.MATCH_PARENT
                )
                implementationMode = PreviewView.ImplementationMode.COMPATIBLE
                controller = cameraController
            }
        }
    )
}
