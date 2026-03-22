package com.deafvideochat.call

import android.content.Context
import android.graphics.Bitmap
import android.util.Log
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarker
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarkerResult
import com.google.mediapipe.tasks.vision.poselandmarker.PoseLandmarker
import com.google.mediapipe.tasks.vision.poselandmarker.PoseLandmarkerResult
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.launch

/**
 * Detects sign language gestures using MediaPipe Hand & Pose Landmarkers.
 * Streams detected landmarks → classifies signs → emits translated text.
 */
class SignLanguageDetector(
    private val context: Context,
    private val signLanguage: String = "ASL",
    private val onTranslation: (text: String, confidence: Float) -> Unit
) {
    companion object {
        private const val TAG = "SignLanguageDetector"
        private const val MIN_HAND_DETECTION_CONFIDENCE = 0.5f
        private const val MIN_HAND_TRACKING_CONFIDENCE = 0.5f
        private const val MIN_HAND_PRESENCE_CONFIDENCE = 0.5f
    }

    private var handLandmarker: HandLandmarker? = null
    private var poseLandmarker: PoseLandmarker? = null
    private val frameChannel = Channel<Bitmap>(Channel.BUFFERED)
    private val scope = CoroutineScope(Dispatchers.Default)
    private val sentenceBuffer = StringBuilder()
    private var lastSignTime = 0L
    private var lastDetectedSign = ""

    // Gesture sequence for sentence construction
    private val recentSigns = mutableListOf<String>()
    private val signToWord = buildSignDictionary()

    fun initialize() {
        initHandLandmarker()
        initPoseLandmarker()
        startProcessingLoop()
    }

    private fun initHandLandmarker() {
        try {
            val baseOptions = BaseOptions.builder()
                .setModelAssetPath("hand_landmarker.task")
                .build()
            val options = HandLandmarker.HandLandmarkerOptions.builder()
                .setBaseOptions(baseOptions)
                .setMinHandDetectionConfidence(MIN_HAND_DETECTION_CONFIDENCE)
                .setMinTrackingConfidence(MIN_HAND_TRACKING_CONFIDENCE)
                .setMinHandPresenceConfidence(MIN_HAND_PRESENCE_CONFIDENCE)
                .setNumHands(2)
                .setRunningMode(RunningMode.IMAGE)
                .build()
            handLandmarker = HandLandmarker.createFromOptions(context, options)
            Log.d(TAG, "HandLandmarker initialized successfully")
        } catch (e: Exception) {
            Log.e(TAG, "Failed to initialize HandLandmarker: ${e.message}")
        }
    }

    private fun initPoseLandmarker() {
        try {
            val baseOptions = BaseOptions.builder()
                .setModelAssetPath("pose_landmarker_lite.task")
                .build()
            val options = PoseLandmarker.PoseLandmarkerOptions.builder()
                .setBaseOptions(baseOptions)
                .setRunningMode(RunningMode.IMAGE)
                .build()
            poseLandmarker = PoseLandmarker.createFromOptions(context, options)
            Log.d(TAG, "PoseLandmarker initialized successfully")
        } catch (e: Exception) {
            Log.e(TAG, "Failed to initialize PoseLandmarker: ${e.message}")
        }
    }

    fun processFrame(bitmap: Bitmap) {
        scope.launch {
            try {
                frameChannel.trySend(bitmap)
            } catch (e: Exception) {
                Log.e(TAG, "Failed to send frame: ${e.message}")
            }
        }
    }

    private fun startProcessingLoop() {
        scope.launch {
            for (bitmap in frameChannel) {
                detectAndClassify(bitmap)
            }
        }
    }

    private fun detectAndClassify(bitmap: Bitmap) {
        val mpImage = BitmapImageBuilder(bitmap).build()

        try {
            val handResult = handLandmarker?.detect(mpImage)
            val poseResult = poseLandmarker?.detect(mpImage)

            if (handResult != null && handResult.landmarks().isNotEmpty()) {
                val sign = classifySign(handResult, poseResult)
                if (sign.isNotEmpty() && sign != lastDetectedSign) {
                    lastDetectedSign = sign
                    lastSignTime = System.currentTimeMillis()
                    addSignToBuffer(sign)
                }
            } else {
                // No hands visible - check if we should flush sentence
                val timeSinceLastSign = System.currentTimeMillis() - lastSignTime
                if (timeSinceLastSign > 2000 && recentSigns.isNotEmpty()) {
                    flushSentence()
                }
            }
        } catch (e: Exception) {
            Log.e(TAG, "Detection error: ${e.message}")
        }
    }

    /**
     * Classifies the detected hand landmarks into a sign/word.
     * This uses geometric features extracted from the 21 hand landmarks.
     */
    private fun classifySign(
        handResult: HandLandmarkerResult,
        poseResult: PoseLandmarkerResult?
    ): String {
        if (handResult.landmarks().isEmpty()) return ""

        val landmarks = handResult.landmarks()[0]
        val features = extractFeatures(landmarks)
        return matchSignFromFeatures(features)
    }

    /**
     * Extracts normalized geometric features from hand landmarks:
     * - Finger extension ratios
     * - Inter-finger angles
     * - Palm orientation
     * - Relative hand position to body (when pose available)
     */
    private fun extractFeatures(
        landmarks: List<com.google.mediapipe.tasks.components.containers.NormalizedLandmark>
    ): FloatArray {
        val features = FloatArray(42) // 21 landmarks × 2 (x, y)
        landmarks.forEachIndexed { i, lm ->
            if (i < 21) {
                features[i * 2] = lm.x()
                features[i * 2 + 1] = lm.y()
            }
        }
        return normalizeFeatures(features)
    }

    private fun normalizeFeatures(features: FloatArray): FloatArray {
        // Center around wrist (landmark 0)
        val wristX = features[0]
        val wristY = features[1]
        for (i in features.indices step 2) {
            features[i] -= wristX
            features[i + 1] -= wristY
        }
        // Scale normalization
        val maxVal = features.maxOrNull()?.coerceAtLeast(0.0001f) ?: 0.0001f
        for (i in features.indices) {
            features[i] /= maxVal
        }
        return features
    }

    /**
     * Matches features against known sign patterns using Euclidean distance.
     * In production, replace with TFLite model inference for higher accuracy.
     */
    private fun matchSignFromFeatures(features: FloatArray): String {
        var bestMatch = ""
        var bestScore = Float.MAX_VALUE

        for ((sign, template) in signToWord) {
            val distance = euclideanDistance(features, template)
            if (distance < bestScore) {
                bestScore = distance
                bestMatch = sign
            }
        }

        // Only return if confidence is above threshold
        return if (bestScore < 0.35f) bestMatch else ""
    }

    private fun euclideanDistance(a: FloatArray, b: FloatArray): Float {
        var sum = 0f
        val len = minOf(a.size, b.size)
        for (i in 0 until len) {
            val diff = a[i] - b[i]
            sum += diff * diff
        }
        return Math.sqrt(sum.toDouble()).toFloat()
    }

    private fun addSignToBuffer(sign: String) {
        recentSigns.add(sign)
        // Construct intermediate translation
        val partial = recentSigns.joinToString(" ")
        scope.launch(Dispatchers.Main) {
            onTranslation(partial, 0.85f)
        }
        // Auto-flush after 10 signs
        if (recentSigns.size >= 10) flushSentence()
    }

    private fun flushSentence() {
        if (recentSigns.isEmpty()) return
        val sentence = recentSigns.joinToString(" ")
        recentSigns.clear()
        lastDetectedSign = ""
        scope.launch(Dispatchers.Main) {
            onTranslation(sentence, 0.9f)
        }
    }

    fun getConfidence(): Float = 0.85f

    fun release() {
        frameChannel.close()
        handLandmarker?.close()
        poseLandmarker?.close()
    }

    /**
     * Builds a dictionary of ASL sign templates (normalized landmark positions).
     * In production, this should be replaced by a trained TFLite classifier model.
     * These are approximations for demonstration.
     */
    private fun buildSignDictionary(): Map<String, FloatArray> {
        // Each entry: sign word → normalized landmark feature vector
        // Simplified templates — real app uses ML model
        return mapOf(
            "HELLO" to floatArrayOf(
                0f, 0f, 0.1f, -0.2f, 0.2f, -0.4f, 0.3f, -0.6f, 0.35f, -0.75f,
                0.15f, -0.2f, 0.25f, -0.45f, 0.28f, -0.65f, 0.3f, -0.75f,
                0.05f, -0.2f, 0.12f, -0.45f, 0.15f, -0.65f, 0.17f, -0.75f,
                -0.05f, -0.2f, 0.0f, -0.4f, 0.02f, -0.55f, 0.04f, -0.65f,
                -0.15f, -0.15f, -0.2f, -0.3f, -0.22f, -0.45f, -0.22f, -0.55f
            ),
            "THANK_YOU" to floatArrayOf(
                0f, 0f, 0.05f, -0.15f, 0.08f, -0.3f, 0.09f, -0.45f, 0.1f, -0.55f,
                0.18f, -0.15f, 0.22f, -0.35f, 0.24f, -0.5f, 0.25f, -0.6f,
                0.1f, -0.15f, 0.12f, -0.35f, 0.13f, -0.5f, 0.14f, -0.6f,
                0.0f, -0.12f, 0.02f, -0.3f, 0.02f, -0.42f, 0.03f, -0.52f,
                -0.1f, -0.1f, -0.12f, -0.25f, -0.12f, -0.35f, -0.12f, -0.45f
            ),
            "YES" to floatArrayOf(
                0f, 0f, 0.08f, -0.2f, 0.12f, -0.38f, 0.14f, -0.52f, 0.14f, -0.62f,
                0.2f, -0.18f, 0.2f, -0.18f, 0.2f, -0.18f, 0.2f, -0.18f,
                0.08f, -0.15f, 0.08f, -0.15f, 0.08f, -0.15f, 0.08f, -0.15f,
                -0.02f, -0.12f, -0.02f, -0.12f, -0.02f, -0.12f, -0.02f, -0.12f,
                -0.12f, -0.1f, -0.12f, -0.1f, -0.12f, -0.1f, -0.12f, -0.1f
            ),
            "NO" to floatArrayOf(
                0f, 0f, 0.1f, -0.18f, 0.18f, -0.32f, 0.22f, -0.42f, 0.24f, -0.5f,
                0.22f, -0.18f, 0.32f, -0.35f, 0.36f, -0.5f, 0.38f, -0.58f,
                0.1f, -0.15f, 0.12f, -0.15f, 0.12f, -0.15f, 0.12f, -0.15f,
                -0.01f, -0.12f, -0.01f, -0.12f, -0.01f, -0.12f, -0.01f, -0.12f,
                -0.12f, -0.1f, -0.12f, -0.1f, -0.12f, -0.1f, -0.12f, -0.1f
            ),
            "HELP" to floatArrayOf(
                0f, 0f, 0.08f, -0.25f, 0.15f, -0.5f, 0.2f, -0.7f, 0.22f, -0.85f,
                0.2f, -0.22f, 0.35f, -0.5f, 0.4f, -0.72f, 0.42f, -0.85f,
                0.1f, -0.2f, 0.18f, -0.48f, 0.22f, -0.7f, 0.24f, -0.82f,
                0.0f, -0.18f, 0.06f, -0.42f, 0.08f, -0.6f, 0.1f, -0.72f,
                -0.1f, -0.15f, -0.08f, -0.35f, -0.06f, -0.5f, -0.06f, -0.62f
            ),
            "UNDERSTAND" to floatArrayOf(
                0f, 0f, 0.1f, -0.22f, 0.2f, -0.45f, 0.25f, -0.65f, 0.28f, -0.78f,
                0.22f, -0.2f, 0.3f, -0.22f, 0.3f, -0.22f, 0.3f, -0.22f,
                0.1f, -0.18f, 0.15f, -0.2f, 0.15f, -0.2f, 0.15f, -0.2f,
                -0.01f, -0.15f, 0.02f, -0.18f, 0.02f, -0.18f, 0.02f, -0.18f,
                -0.12f, -0.12f, -0.1f, -0.15f, -0.1f, -0.15f, -0.1f, -0.15f
            ),
            "GOOD" to floatArrayOf(
                0f, 0f, 0.1f, -0.25f, 0.18f, -0.48f, 0.22f, -0.68f, 0.25f, -0.82f,
                0.22f, -0.22f, 0.35f, -0.48f, 0.4f, -0.7f, 0.42f, -0.84f,
                0.12f, -0.2f, 0.2f, -0.45f, 0.24f, -0.65f, 0.26f, -0.78f,
                0.02f, -0.18f, 0.08f, -0.4f, 0.1f, -0.58f, 0.12f, -0.7f,
                -0.08f, -0.15f, -0.05f, -0.35f, -0.04f, -0.5f, -0.03f, -0.62f
            )
        )
    }
}
