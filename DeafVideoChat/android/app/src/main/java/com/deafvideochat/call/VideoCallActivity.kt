package com.deafvideochat.call

import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.os.Bundle
import android.os.SystemClock
import android.util.Log
import android.view.View
import android.view.WindowManager
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import com.deafvideochat.R
import com.deafvideochat.databinding.ActivityVideoCallBinding
import com.deafvideochat.models.CallSession
import com.deafvideochat.models.CallStatus
import com.deafvideochat.models.User
import com.deafvideochat.utils.showSnackbar
import com.google.firebase.auth.FirebaseAuth
import com.google.firebase.database.*
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import org.webrtc.PeerConnection
import org.webrtc.VideoTrack

class VideoCallActivity : AppCompatActivity() {

    companion object {
        private const val TAG = "VideoCallActivity"
        private const val EXTRA_CALL_ID = "call_id"
        private const val EXTRA_TARGET_USER = "target_user"
        private const val EXTRA_IS_OUTGOING = "is_outgoing"
        private const val EXTRA_IS_DEAF = "is_deaf"

        fun newIntent(
            context: Context,
            callId: String,
            targetUser: User,
            isOutgoing: Boolean,
            isDeaf: Boolean
        ) = Intent(context, VideoCallActivity::class.java).apply {
            putExtra(EXTRA_CALL_ID, callId)
            putExtra(EXTRA_TARGET_USER, targetUser)
            putExtra(EXTRA_IS_OUTGOING, isOutgoing)
            putExtra(EXTRA_IS_DEAF, isDeaf)
        }
    }

    private lateinit var binding: ActivityVideoCallBinding

    private lateinit var callId: String
    private lateinit var targetUser: User
    private var isOutgoing = false
    private var isDeaf = false
    private var isMuted = false
    private var isCameraOff = false
    private var callStartTime = 0L
    private var isCallConnected = false

    private val auth by lazy { FirebaseAuth.getInstance() }
    private val db by lazy { FirebaseDatabase.getInstance().reference }

    private var webRTCManager: WebRTCManager? = null
    private var signDetector: SignLanguageDetector? = null
    private var speechManager: SpeechRecognitionManager? = null

    private var callStatusListener: ValueEventListener? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(
            WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON or
            WindowManager.LayoutParams.FLAG_SHOW_WHEN_LOCKED or
            WindowManager.LayoutParams.FLAG_TURN_SCREEN_ON
        )
        binding = ActivityVideoCallBinding.inflate(layoutInflater)
        setContentView(binding.root)

        callId = intent.getStringExtra(EXTRA_CALL_ID) ?: run { finish(); return }
        targetUser = intent.getParcelableExtra(EXTRA_TARGET_USER) ?: run { finish(); return }
        isOutgoing = intent.getBooleanExtra(EXTRA_IS_OUTGOING, false)
        isDeaf = intent.getBooleanExtra(EXTRA_IS_DEAF, false)

        setupUI()
        initializeWebRTC()
        initializeAI()
        listenForCallStatus()
        startCallTimer()
    }

    private fun setupUI() {
        binding.tvCalleeName.text = targetUser.name
        binding.tvCallStatus.text = if (isOutgoing)
            getString(R.string.calling) else getString(R.string.connecting)

        // Show/hide views based on user type
        if (isDeaf) {
            // Deaf user: show sign avatar for remote (hearing person speaking)
            //            show their own camera in PiP
            binding.signAvatarView.visibility = View.VISIBLE
            binding.remoteVideoView.visibility = View.GONE
            binding.tvTranslatedText.visibility = View.VISIBLE  // shows what they signed
        } else {
            // Hearing user: show remote camera (deaf person signing)
            //               show caption bar for sign-to-text translation
            binding.signAvatarView.visibility = View.GONE
            binding.remoteVideoView.visibility = View.VISIBLE
            binding.tvTranslatedText.visibility = View.VISIBLE  // shows sign translation
        }

        setupControlButtons()
    }

    private fun setupControlButtons() {
        binding.btnEndCall.setOnClickListener { endCall() }

        binding.btnMute.setOnClickListener {
            isMuted = !isMuted
            webRTCManager?.toggleMute(isMuted)
            binding.btnMute.setImageResource(
                if (isMuted) R.drawable.ic_mic_off else R.drawable.ic_mic
            )
        }

        binding.btnCamera.setOnClickListener {
            isCameraOff = !isCameraOff
            webRTCManager?.toggleCamera(!isCameraOff)
            binding.btnCamera.setImageResource(
                if (isCameraOff) R.drawable.ic_camera_off else R.drawable.ic_camera
            )
        }

        binding.btnSwitchCamera.setOnClickListener {
            webRTCManager?.switchCamera()
        }

        // Translation speed control (for avatar)
        binding.btnSlowSign.setOnClickListener {
            // Decrease avatar animation speed
            binding.root.showSnackbar(getString(R.string.avatar_slowed))
        }
    }

    private fun initializeWebRTC() {
        val myUserId = auth.currentUser?.uid ?: return
        webRTCManager = WebRTCManager(
            context = this,
            callId = callId,
            myUserId = myUserId,
            isOutgoing = isOutgoing,
            listener = object : WebRTCManager.WebRTCListener {
                override fun onLocalVideoTrackReady(videoTrack: VideoTrack) {
                    runOnUiThread {
                        videoTrack.addSink(binding.localVideoView)
                    }
                }

                override fun onRemoteVideoTrackReady(videoTrack: VideoTrack) {
                    runOnUiThread {
                        if (!isDeaf) {
                            videoTrack.addSink(binding.remoteVideoView)
                        }
                        // For deaf user, remote video feeds into sign detector
                    }
                }

                override fun onConnectionStateChanged(state: PeerConnection.IceConnectionState) {
                    runOnUiThread {
                        when (state) {
                            PeerConnection.IceConnectionState.CHECKING ->
                                binding.tvCallStatus.text = getString(R.string.connecting)
                            PeerConnection.IceConnectionState.CONNECTED ->
                                binding.tvCallStatus.text = getString(R.string.connected)
                            PeerConnection.IceConnectionState.DISCONNECTED ->
                                binding.tvCallStatus.text = getString(R.string.reconnecting)
                            else -> {}
                        }
                    }
                }

                override fun onError(message: String) {
                    Log.e(TAG, "WebRTC error: $message")
                    runOnUiThread {
                        binding.root.showSnackbar(message)
                    }
                }

                override fun onCallConnected() {
                    runOnUiThread {
                        isCallConnected = true
                        callStartTime = SystemClock.elapsedRealtime()
                        binding.tvCallStatus.visibility = View.GONE
                        binding.tvCallDuration.visibility = View.VISIBLE
                        binding.controlsLayout.visibility = View.VISIBLE
                        if (!isDeaf) speechManager?.startListening()
                    }
                }

                override fun onCallEnded() {
                    runOnUiThread { endCall() }
                }
            }
        )
        webRTCManager?.initialize()

        // Initialize SurfaceViewRenderers with EGL context
        val eglContext = webRTCManager?.getSurfaceViewRenderer()
        eglContext?.let {
            binding.localVideoView.init(it, null)
            binding.localVideoView.setMirror(true)
            binding.localVideoView.setZOrderMediaOverlay(true)
            if (!isDeaf) {
                binding.remoteVideoView.init(it, null)
                binding.remoteVideoView.setMirror(false)
            }
        }
    }

    private fun initializeAI() {
        if (isDeaf) {
            // Deaf user: sign language detection on outgoing video
            signDetector = SignLanguageDetector(
                context = this,
                signLanguage = "ASL",
                onTranslation = { text, confidence ->
                    runOnUiThread {
                        binding.tvTranslatedText.text = text
                        // Send translation to remote peer via Firebase data channel
                        sendTranslationToRemote(text, confidence)
                    }
                }
            )
            signDetector?.initialize()
        } else {
            // Hearing user: speech recognition → send to deaf user as text
            speechManager = SpeechRecognitionManager(
                context = this,
                languageCode = "${targetUser.preferredSpokenLanguage}-${targetUser.preferredSpokenLanguage.uppercase()}",
                onResult = { text ->
                    runOnUiThread {
                        sendSpeechToDeafUser(text)
                    }
                },
                onPartialResult = { partial ->
                    runOnUiThread {
                        binding.tvTranslatedText.text = partial
                    }
                },
                onError = { error ->
                    Log.w(TAG, "Speech error: $error")
                }
            )
            speechManager?.initialize()

            // Listen for sign translations from deaf user
            listenForSignTranslations()
        }
    }

    private fun sendTranslationToRemote(text: String, confidence: Float) {
        val data = mapOf(
            "text" to text,
            "confidence" to confidence,
            "timestamp" to System.currentTimeMillis()
        )
        db.child("calls").child(callId).child("signTranslation").setValue(data)
    }

    private fun sendSpeechToDeafUser(text: String) {
        val data = mapOf(
            "text" to text,
            "timestamp" to System.currentTimeMillis()
        )
        db.child("calls").child(callId).child("speechTranslation").setValue(data)
        binding.tvTranslatedText.text = getString(R.string.you_said, text)
    }

    private fun listenForSignTranslations() {
        db.child("calls").child(callId).child("signTranslation")
            .addValueEventListener(object : ValueEventListener {
                override fun onDataChange(snapshot: DataSnapshot) {
                    val text = snapshot.child("text").getValue(String::class.java) ?: return
                    runOnUiThread {
                        binding.tvTranslatedText.text = getString(R.string.they_signed, text)
                    }
                }
                override fun onCancelled(error: DatabaseError) {}
            })
    }

    private fun listenForSpeechTranslations() {
        db.child("calls").child(callId).child("speechTranslation")
            .addValueEventListener(object : ValueEventListener {
                override fun onDataChange(snapshot: DataSnapshot) {
                    val text = snapshot.child("text").getValue(String::class.java) ?: return
                    runOnUiThread {
                        // Drive the sign avatar with the received speech text
                        binding.signAvatarView.speakText(text)
                    }
                }
                override fun onCancelled(error: DatabaseError) {}
            })
    }

    private fun listenForCallStatus() {
        callStatusListener = db.child("calls").child(callId).child("status")
            .addValueEventListener(object : ValueEventListener {
                override fun onDataChange(snapshot: DataSnapshot) {
                    val status = snapshot.getValue(String::class.java) ?: return
                    if (status == CallStatus.ENDED.name || status == CallStatus.DECLINED.name) {
                        runOnUiThread { finishCall() }
                    }
                }
                override fun onCancelled(error: DatabaseError) {}
            })

        // Deaf user: listen for incoming speech translations
        if (isDeaf) listenForSpeechTranslations()
    }

    private fun startCallTimer() {
        lifecycleScope.launch {
            while (true) {
                delay(1000)
                if (isCallConnected && callStartTime > 0) {
                    val elapsed = (SystemClock.elapsedRealtime() - callStartTime) / 1000
                    val minutes = elapsed / 60
                    val seconds = elapsed % 60
                    runOnUiThread {
                        binding.tvCallDuration.text = String.format("%02d:%02d", minutes, seconds)
                    }
                }
            }
        }
    }

    private fun endCall() {
        lifecycleScope.launch {
            try {
                db.child("calls").child(callId).child("status")
                    .setValue(CallStatus.ENDED.name)
                db.child("calls").child(callId).child("endTime")
                    .setValue(System.currentTimeMillis())
            } catch (e: Exception) {
                Log.e(TAG, "Failed to update call status: ${e.message}")
            }
            finishCall()
        }
    }

    private fun finishCall() {
        cleanup()
        finish()
    }

    private fun cleanup() {
        callStatusListener?.let {
            db.child("calls").child(callId).removeEventListener(it)
        }
        speechManager?.stopListening()
        speechManager?.release()
        signDetector?.release()
        webRTCManager?.release()

        try {
            binding.localVideoView.release()
            if (!isDeaf) binding.remoteVideoView.release()
        } catch (e: Exception) {
            Log.e(TAG, "Error releasing video views: ${e.message}")
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        cleanup()
    }

    override fun onBackPressed() {
        endCall()
    }
}
