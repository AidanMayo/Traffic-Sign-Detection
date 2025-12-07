package com.example.trafficsignaiapp

import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.material3.*
import androidx.compose.material3.ExposedDropdownMenuAnchorType
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp

enum class Region { US, German}
enum class CameraDevice {Back, Front}

data class AppSettings(
    val region: Region = Region.US,
    val darkTheme: Boolean = true,
    val showSignBoxes: Boolean = false,
    val soundAlerts: Boolean = false,
    val device: CameraDevice = CameraDevice.Back,
    val selectedCameraIndex: Int? = null
)

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun SettingsScreen(
    settings: AppSettings,
    cameraOptions: List<CameraOption>,
    onSettingsChange: (AppSettings) -> Unit,
    onBack: () -> Unit
) {
    var regionExpanded by remember { mutableStateOf(false) }
    var deviceExpanded by remember { mutableStateOf(false) }

    Scaffold(
        topBar = {
            CenterAlignedTopAppBar(
                title = { Text("Settings", maxLines = 1, overflow = TextOverflow.Ellipsis) },
                navigationIcon = {
                    IconButton(onClick = onBack) {
                        Icon(
                            painter = painterResource(R.drawable.arrow_back_40px),
                            contentDescription = "Go Back",
                            modifier = Modifier.size(40.dp),
                        )
                    }
                }
            )
        }
    ) { innerPadding ->
        LazyColumn(
            modifier = Modifier
                .fillMaxSize()
                .padding(innerPadding),
            contentPadding = PaddingValues(vertical = 8.dp)
        ) {
            // Region
            item {
                Text(
                    "Region",
                    style = MaterialTheme.typography.titleMedium,
                    modifier = Modifier.padding(horizontal = 16.dp, vertical = 8.dp)
                )
                ExposedDropdownMenuBox(
                    expanded = regionExpanded,
                    onExpandedChange = { regionExpanded = !regionExpanded },
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(horizontal = 16.dp)
                ) {
                    OutlinedTextField(
                        value = settings.region.name,
                        onValueChange = {},
                        readOnly = true,
                        label = { Text("Traffic sign set") },
                        trailingIcon = { ExposedDropdownMenuDefaults.TrailingIcon(expanded = regionExpanded) },
                        modifier = Modifier
                            .menuAnchor(ExposedDropdownMenuAnchorType.PrimaryNotEditable)
                            .fillMaxWidth()
                    )
                    ExposedDropdownMenu(
                        expanded = regionExpanded,
                        onDismissRequest = { regionExpanded = false }
                    ) {
                        Region.entries.forEach { option ->
                            DropdownMenuItem(
                                text = { Text(option.name) },
                                onClick = {
                                    onSettingsChange(settings.copy(region = option))
                                    regionExpanded = false
                                }
                            )
                        }
                    }
                }
                Spacer(Modifier.height(8.dp))
            }

            // Dark theme toggle
            item {
                ListItem(
                    headlineContent = { Text("Dark theme") },
                    supportingContent = { Text("Use dark colors throughout the app") },
                    trailingContent = {
                        Switch(
                            checked = settings.darkTheme,
                            onCheckedChange = { onSettingsChange(settings.copy(darkTheme = it)) }
                        )
                    },
                    modifier = Modifier.clickable {
                        onSettingsChange(settings.copy(darkTheme = !settings.darkTheme))
                    }
                )
            }

            // Sign boxes overlay
            item {
                ListItem(
                    headlineContent = { Text("Sign boxes") },
                    supportingContent = { Text("Draw detection boxes on signs") },
                    trailingContent = {
                        Switch(
                            checked = settings.showSignBoxes,
                            onCheckedChange = { onSettingsChange(settings.copy(showSignBoxes = it)) }
                        )
                    },
                    modifier = Modifier.clickable {
                        onSettingsChange(settings.copy(showSignBoxes = !settings.showSignBoxes))
                    }
                )
            }

            // Sound alerts
            item {
                ListItem(
                    headlineContent = { Text("Sound alerts") },
                    supportingContent = { Text("Play a brief alert when a sign is recognized") },
                    trailingContent = {
                        Switch(
                            checked = settings.soundAlerts,
                            onCheckedChange = { onSettingsChange(settings.copy(soundAlerts = it)) }
                        )
                    },
                    modifier = Modifier.clickable {
                        onSettingsChange(settings.copy(soundAlerts = !settings.soundAlerts))
                    }
                )
            }

            // --- Recording device (dynamic) ---
            item {
                Text(
                    "Recording device",
                    style = MaterialTheme.typography.titleMedium,
                    modifier = Modifier.padding(horizontal = 16.dp, vertical = 8.dp)
                )

                val hasCameras = cameraOptions.isNotEmpty()
                var deviceExpanded by remember { mutableStateOf(false) }

                ExposedDropdownMenuBox(
                    expanded = deviceExpanded,
                    onExpandedChange = { if (hasCameras) deviceExpanded = !deviceExpanded },
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(horizontal = 16.dp)
                ) {
                    val selectedIdx = settings.selectedCameraIndex ?: 0
                    val selectedLabel = if (hasCameras)
                        cameraOptions.getOrNull(selectedIdx)?.label ?: "Auto"
                    else
                        "No cameras found"

                    OutlinedTextField(
                        value = selectedLabel,
                        onValueChange = {},
                        readOnly = true,
                        enabled = hasCameras,
                        label = { Text("Camera") },
                        trailingIcon = { ExposedDropdownMenuDefaults.TrailingIcon(expanded = deviceExpanded) },
                        modifier = Modifier
                            .menuAnchor(ExposedDropdownMenuAnchorType.PrimaryNotEditable)
                            .fillMaxWidth()
                    )

                    ExposedDropdownMenu(
                        expanded = deviceExpanded,
                        onDismissRequest = { deviceExpanded = false }
                    ) {
                        cameraOptions.forEachIndexed { index, option ->
                            DropdownMenuItem(
                                text = { Text(option.label) },
                                onClick = {
                                    onSettingsChange(settings.copy(selectedCameraIndex = index))
                                    deviceExpanded = false
                                }
                            )
                        }
                    }
                }
                Spacer(Modifier.height(12.dp))
            }


        }
    }
}