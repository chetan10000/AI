package com.deafvideochat.avatar

import android.content.Context
import android.graphics.*
import android.os.Handler
import android.os.Looper
import android.util.AttributeSet
import android.view.View
import kotlin.math.*

/**
 * Custom view that renders an animated stick-figure avatar performing sign language.
 * Uses keyframe-based animation driven by sign word mappings.
 * Each sign is a sequence of keyframes describing joint angles and positions.
 */
class SignAvatarView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
    defStyle: Int = 0
) : View(context, attrs, defStyle) {

    // Body joint positions (normalized 0..1)
    data class Skeleton(
        val headX: Float = 0.5f, val headY: Float = 0.12f,
        val neckX: Float = 0.5f, val neckY: Float = 0.22f,
        val shoulderLX: Float = 0.35f, val shoulderLY: Float = 0.28f,
        val shoulderRX: Float = 0.65f, val shoulderRY: Float = 0.28f,
        val elbowLX: Float = 0.28f, val elbowLY: Float = 0.44f,
        val elbowRX: Float = 0.72f, val elbowRY: Float = 0.44f,
        val wristLX: Float = 0.22f, val wristLY: Float = 0.60f,
        val wristRX: Float = 0.78f, val wristRY: Float = 0.60f,
        val hipLX: Float = 0.42f, val hipLY: Float = 0.55f,
        val hipRX: Float = 0.58f, val hipRY: Float = 0.55f,
        // Hand finger tips (5 per hand)
        val leftFingers: List<Pair<Float, Float>> = defaultLeftFingers(),
        val rightFingers: List<Pair<Float, Float>> = defaultRightFingers()
    )

    data class SignKeyframe(
        val skeleton: Skeleton,
        val durationMs: Long = 400
    )

    private val bodyPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#4A90D9")
        strokeWidth = 8f
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
    }

    private val jointPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#2C5F8A")
        style = Paint.Style.FILL
    }

    private val headPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#F5CBA7")
        style = Paint.Style.FILL
    }

    private val headStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#E59866")
        strokeWidth = 4f
        style = Paint.Style.STROKE
    }

    private val bgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#1A1A2E")
        style = Paint.Style.FILL
    }

    private val fingerPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#5DADE2")
        strokeWidth = 5f
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
    }

    private val subtitlePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = 40f
        textAlign = Paint.Align.CENTER
        typeface = Typeface.DEFAULT_BOLD
    }

    private val subtitleBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#CC000000")
        style = Paint.Style.FILL
    }

    private var currentSkeleton = Skeleton()
    private var targetSkeleton = Skeleton()
    private var animationProgress = 1f
    private var currentText = ""
    private val handler = Handler(Looper.getMainLooper())
    private val signQueue = mutableListOf<Pair<String, List<SignKeyframe>>>()
    private var isAnimating = false

    private val signDictionary = buildSignAnimations()

    init {
        startRenderLoop()
    }

    fun speakText(text: String) {
        val words = text.uppercase().split(" ", ",", ".", "!", "?")
            .filter { it.isNotBlank() }
        currentText = text
        words.forEach { word ->
            val frames = signDictionary[word] ?: signDictionary["GENERIC"] ?: return@forEach
            signQueue.add(Pair(word, frames))
        }
        if (!isAnimating) playNextSign()
    }

    private fun playNextSign() {
        if (signQueue.isEmpty()) {
            isAnimating = false
            return
        }
        isAnimating = true
        val (word, frames) = signQueue.removeFirst()
        playFrameSequence(frames, 0)
    }

    private fun playFrameSequence(frames: List<SignKeyframe>, index: Int) {
        if (index >= frames.size) {
            handler.postDelayed({ playNextSign() }, 200)
            return
        }
        val frame = frames[index]
        animateTo(frame.skeleton, frame.durationMs) {
            playFrameSequence(frames, index + 1)
        }
    }

    private fun animateTo(target: Skeleton, durationMs: Long, onDone: () -> Unit) {
        val start = currentSkeleton
        val startTime = System.currentTimeMillis()
        handler.post(object : Runnable {
            override fun run() {
                val elapsed = System.currentTimeMillis() - startTime
                val t = (elapsed.toFloat() / durationMs).coerceIn(0f, 1f)
                val eased = easeInOut(t)
                currentSkeleton = lerpSkeleton(start, target, eased)
                invalidate()
                if (t < 1f) {
                    handler.postDelayed(this, 16)
                } else {
                    currentSkeleton = target
                    onDone()
                }
            }
        })
    }

    private fun easeInOut(t: Float): Float =
        if (t < 0.5f) 2f * t * t else -1f + (4f - 2f * t) * t

    private fun lerpSkeleton(a: Skeleton, b: Skeleton, t: Float): Skeleton {
        fun lerp(x: Float, y: Float) = x + (y - x) * t
        return Skeleton(
            headX = lerp(a.headX, b.headX), headY = lerp(a.headY, b.headY),
            neckX = lerp(a.neckX, b.neckX), neckY = lerp(a.neckY, b.neckY),
            shoulderLX = lerp(a.shoulderLX, b.shoulderLX), shoulderLY = lerp(a.shoulderLY, b.shoulderLY),
            shoulderRX = lerp(a.shoulderRX, b.shoulderRX), shoulderRY = lerp(a.shoulderRY, b.shoulderRY),
            elbowLX = lerp(a.elbowLX, b.elbowLX), elbowLY = lerp(a.elbowLY, b.elbowLY),
            elbowRX = lerp(a.elbowRX, b.elbowRX), elbowRY = lerp(a.elbowRY, b.elbowRY),
            wristLX = lerp(a.wristLX, b.wristLX), wristLY = lerp(a.wristLY, b.wristLY),
            wristRX = lerp(a.wristRX, b.wristRX), wristRY = lerp(a.wristRY, b.wristRY),
            hipLX = lerp(a.hipLX, b.hipLX), hipLY = lerp(a.hipLY, b.hipLY),
            hipRX = lerp(a.hipRX, b.hipRX), hipRY = lerp(a.hipRY, b.hipRY),
            leftFingers = a.leftFingers.zip(b.leftFingers).map { (af, bf) ->
                Pair(lerp(af.first, bf.first), lerp(af.second, bf.second))
            },
            rightFingers = a.rightFingers.zip(b.rightFingers).map { (af, bf) ->
                Pair(lerp(af.first, bf.first), lerp(af.second, bf.second))
            }
        )
    }

    private fun startRenderLoop() {
        handler.post(object : Runnable {
            override fun run() {
                invalidate()
                handler.postDelayed(this, 32)
            }
        })
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val w = width.toFloat()
        val h = height.toFloat()

        // Background
        canvas.drawRect(0f, 0f, w, h, bgPaint)

        fun px(nx: Float) = nx * w
        fun py(ny: Float) = ny * h

        val s = currentSkeleton

        // Draw body segments
        bodyPaint.strokeWidth = w * 0.025f

        // Torso
        canvas.drawLine(px(s.neckX), py(s.neckY), px(s.hipLX), py(s.hipLY), bodyPaint)
        canvas.drawLine(px(s.neckX), py(s.neckY), px(s.hipRX), py(s.hipRY), bodyPaint)
        canvas.drawLine(px(s.hipLX), py(s.hipLY), px(s.hipRX), py(s.hipRY), bodyPaint)

        // Shoulders
        canvas.drawLine(px(s.shoulderLX), py(s.shoulderLY), px(s.shoulderRX), py(s.shoulderRY), bodyPaint)

        // Left arm
        canvas.drawLine(px(s.shoulderLX), py(s.shoulderLY), px(s.elbowLX), py(s.elbowLY), bodyPaint)
        canvas.drawLine(px(s.elbowLX), py(s.elbowLY), px(s.wristLX), py(s.wristLY), bodyPaint)

        // Right arm
        canvas.drawLine(px(s.shoulderRX), py(s.shoulderRY), px(s.elbowRX), py(s.elbowRY), bodyPaint)
        canvas.drawLine(px(s.elbowRX), py(s.elbowRY), px(s.wristRX), py(s.wristRY), bodyPaint)

        // Draw fingers (left hand)
        fingerPaint.strokeWidth = w * 0.015f
        s.leftFingers.forEach { (fx, fy) ->
            canvas.drawLine(px(s.wristLX), py(s.wristLY), px(fx), py(fy), fingerPaint)
        }

        // Draw fingers (right hand)
        s.rightFingers.forEach { (fx, fy) ->
            canvas.drawLine(px(s.wristRX), py(s.wristRY), px(fx), py(fy), fingerPaint)
        }

        // Draw joints
        jointPaint.color = Color.parseColor("#2C5F8A")
        val jointRadius = w * 0.022f
        listOf(
            Pair(s.shoulderLX, s.shoulderLY), Pair(s.shoulderRX, s.shoulderRY),
            Pair(s.elbowLX, s.elbowLY), Pair(s.elbowRX, s.elbowRY),
            Pair(s.wristLX, s.wristLY), Pair(s.wristRX, s.wristRY)
        ).forEach { (nx, ny) ->
            canvas.drawCircle(px(nx), py(ny), jointRadius, jointPaint)
        }

        // Head
        val headRadius = w * 0.08f
        canvas.drawCircle(px(s.headX), py(s.headY), headRadius, headPaint)
        canvas.drawCircle(px(s.headX), py(s.headY), headRadius, headStrokePaint)

        // Face features
        val eyeSize = headRadius * 0.2f
        canvas.drawCircle(px(s.headX) - headRadius * 0.3f, py(s.headY) - headRadius * 0.15f, eyeSize, jointPaint)
        canvas.drawCircle(px(s.headX) + headRadius * 0.3f, py(s.headY) - headRadius * 0.15f, eyeSize, jointPaint)

        // Neck
        canvas.drawLine(px(s.headX), py(s.headY) + headRadius, px(s.neckX), py(s.neckY), bodyPaint)

        // Subtitle
        if (currentText.isNotEmpty()) {
            val textY = h * 0.88f
            val textBounds = Rect()
            subtitlePaint.getTextBounds(currentText, 0, currentText.length, textBounds)
            canvas.drawRoundRect(
                w * 0.05f, textY - textBounds.height() - 16f,
                w * 0.95f, textY + 16f,
                16f, 16f, subtitleBgPaint
            )
            canvas.drawText(currentText, w * 0.5f, textY, subtitlePaint)
        }
    }

    private fun buildSignAnimations(): Map<String, List<SignKeyframe>> {
        val restPose = Skeleton()
        return mapOf(
            "HELLO" to listOf(
                SignKeyframe(Skeleton(
                    wristRX = 0.72f, wristRY = 0.25f,
                    elbowRX = 0.78f, elbowRY = 0.40f,
                    rightFingers = listOf(
                        0.65f to 0.12f, 0.68f to 0.10f, 0.70f to 0.09f,
                        0.72f to 0.10f, 0.74f to 0.13f
                    )
                ), 500),
                SignKeyframe(Skeleton(
                    wristRX = 0.82f, wristRY = 0.22f,
                    elbowRX = 0.80f, elbowRY = 0.38f,
                    rightFingers = listOf(
                        0.75f to 0.10f, 0.78f to 0.08f, 0.80f to 0.07f,
                        0.82f to 0.08f, 0.84f to 0.11f
                    )
                ), 500),
                SignKeyframe(restPose, 300)
            ),
            "THANK_YOU" to listOf(
                SignKeyframe(Skeleton(
                    wristRX = 0.58f, wristRY = 0.28f,
                    elbowRX = 0.68f, elbowRY = 0.35f,
                    rightFingers = listOf(
                        0.52f to 0.22f, 0.54f to 0.20f, 0.56f to 0.19f,
                        0.58f to 0.20f, 0.60f to 0.23f
                    )
                ), 600),
                SignKeyframe(Skeleton(
                    wristRX = 0.60f, wristRY = 0.38f,
                    elbowRX = 0.70f, elbowRY = 0.40f
                ), 400),
                SignKeyframe(restPose, 300)
            ),
            "YES" to listOf(
                SignKeyframe(Skeleton(
                    wristRX = 0.62f, wristRY = 0.30f,
                    elbowRX = 0.70f, elbowRY = 0.38f
                ), 300),
                SignKeyframe(Skeleton(
                    wristRX = 0.62f, wristRY = 0.38f,
                    elbowRX = 0.70f, elbowRY = 0.42f
                ), 300),
                SignKeyframe(Skeleton(
                    wristRX = 0.62f, wristRY = 0.30f,
                    elbowRX = 0.70f, elbowRY = 0.38f
                ), 300),
                SignKeyframe(restPose, 300)
            ),
            "NO" to listOf(
                SignKeyframe(Skeleton(
                    wristRX = 0.72f, wristRY = 0.30f,
                    elbowRX = 0.75f, elbowRY = 0.38f,
                    rightFingers = listOf(
                        0.68f to 0.23f, 0.70f to 0.22f, 0.72f to 0.25f,
                        0.74f to 0.28f, 0.76f to 0.30f
                    )
                ), 350),
                SignKeyframe(Skeleton(
                    wristRX = 0.62f, wristRY = 0.30f,
                    elbowRX = 0.70f, elbowRY = 0.38f,
                    rightFingers = listOf(
                        0.58f to 0.23f, 0.60f to 0.22f, 0.62f to 0.25f,
                        0.64f to 0.28f, 0.66f to 0.30f
                    )
                ), 350),
                SignKeyframe(restPose, 300)
            ),
            "HELP" to listOf(
                SignKeyframe(Skeleton(
                    wristLX = 0.42f, wristLY = 0.40f,
                    wristRX = 0.60f, wristRY = 0.35f,
                    elbowLX = 0.36f, elbowLY = 0.45f,
                    elbowRX = 0.68f, elbowRY = 0.42f
                ), 500),
                SignKeyframe(Skeleton(
                    wristLX = 0.42f, wristLY = 0.32f,
                    wristRX = 0.60f, wristRY = 0.27f,
                    elbowLX = 0.36f, elbowLY = 0.40f,
                    elbowRX = 0.68f, elbowRY = 0.36f
                ), 500),
                SignKeyframe(restPose, 300)
            ),
            "GENERIC" to listOf(
                SignKeyframe(Skeleton(
                    wristRX = 0.65f, wristRY = 0.35f,
                    elbowRX = 0.72f, elbowRY = 0.42f
                ), 400),
                SignKeyframe(restPose, 400)
            )
        )
    }

    override fun onDetachedFromWindow() {
        super.onDetachedFromWindow()
        handler.removeCallbacksAndMessages(null)
    }

    companion object {
        fun defaultLeftFingers() = listOf(
            0.17f to 0.62f, 0.16f to 0.58f, 0.15f to 0.55f,
            0.14f to 0.57f, 0.13f to 0.60f
        )
        fun defaultRightFingers() = listOf(
            0.83f to 0.62f, 0.84f to 0.58f, 0.85f to 0.55f,
            0.86f to 0.57f, 0.87f to 0.60f
        )
    }
}
