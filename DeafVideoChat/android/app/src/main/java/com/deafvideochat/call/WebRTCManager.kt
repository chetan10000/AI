package com.deafvideochat.call

import android.content.Context
import android.util.Log
import com.deafvideochat.models.IceCandidate
import com.google.firebase.database.DataSnapshot
import com.google.firebase.database.DatabaseError
import com.google.firebase.database.FirebaseDatabase
import com.google.firebase.database.ValueEventListener
import com.google.gson.Gson
import org.webrtc.*
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch

/**
 * Manages WebRTC peer-to-peer video/audio connection.
 * Uses Firebase Realtime Database as the signaling channel.
 */
class WebRTCManager(
    private val context: Context,
    private val callId: String,
    private val myUserId: String,
    private val isOutgoing: Boolean,
    private val listener: WebRTCListener
) {
    interface WebRTCListener {
        fun onLocalVideoTrackReady(videoTrack: VideoTrack)
        fun onRemoteVideoTrackReady(videoTrack: VideoTrack)
        fun onConnectionStateChanged(state: PeerConnection.IceConnectionState)
        fun onError(message: String)
        fun onCallConnected()
        fun onCallEnded()
    }

    companion object {
        private const val TAG = "WebRTCManager"
        private val ICE_SERVERS = listOf(
            PeerConnection.IceServer.builder("stun:stun.l.google.com:19302").createIceServer(),
            PeerConnection.IceServer.builder("stun:stun1.l.google.com:19302").createIceServer(),
            PeerConnection.IceServer.builder("turn:openrelay.metered.ca:80")
                .setUsername("openrelayproject")
                .setPassword("openrelayproject")
                .createIceServer()
        )
    }

    private val db = FirebaseDatabase.getInstance().reference
    private val gson = Gson()
    private val scope = CoroutineScope(Dispatchers.IO)

    private var peerConnectionFactory: PeerConnectionFactory? = null
    private var peerConnection: PeerConnection? = null
    private var localVideoTrack: VideoTrack? = null
    private var localAudioTrack: AudioTrack? = null
    private var videoCapturer: CameraVideoCapturer? = null
    private var localVideoSource: VideoSource? = null
    private var surfaceTextureHelper: SurfaceTextureHelper? = null
    private var eglBase: EglBase? = null

    private var iceCandidateListener: ValueEventListener? = null
    private var answerListener: ValueEventListener? = null

    fun initialize() {
        eglBase = EglBase.create()
        initializePeerConnectionFactory()
        createLocalMediaTracks()
        createPeerConnection()
        listenForSignalingMessages()

        if (isOutgoing) {
            createAndSendOffer()
        }
    }

    private fun initializePeerConnectionFactory() {
        val options = PeerConnectionFactory.InitializationOptions.builder(context)
            .setEnableInternalTracer(true)
            .createInitializationOptions()
        PeerConnectionFactory.initialize(options)

        val videoEncoderFactory = DefaultVideoEncoderFactory(
            eglBase!!.eglBaseContext, true, true
        )
        val videoDecoderFactory = DefaultVideoDecoderFactory(eglBase!!.eglBaseContext)

        peerConnectionFactory = PeerConnectionFactory.builder()
            .setVideoEncoderFactory(videoEncoderFactory)
            .setVideoDecoderFactory(videoDecoderFactory)
            .createPeerConnectionFactory()
    }

    private fun createLocalMediaTracks() {
        val factory = peerConnectionFactory ?: return

        // Video
        videoCapturer = createCameraCapturer()
        surfaceTextureHelper = SurfaceTextureHelper.create(
            "CaptureThread", eglBase!!.eglBaseContext
        )
        localVideoSource = factory.createVideoSource(videoCapturer?.isScreencast ?: false)
        videoCapturer?.initialize(surfaceTextureHelper, context, localVideoSource!!.capturerObserver)
        videoCapturer?.startCapture(1280, 720, 30)
        localVideoTrack = factory.createVideoTrack("ARDAMSv0", localVideoSource)
        localVideoTrack?.setEnabled(true)
        localVideoTrack?.let { listener.onLocalVideoTrackReady(it) }

        // Audio
        val audioConstraints = MediaConstraints()
        audioConstraints.mandatory.add(
            MediaConstraints.KeyValuePair("googNoiseSuppression", "true")
        )
        audioConstraints.mandatory.add(
            MediaConstraints.KeyValuePair("googEchoCancellation", "true")
        )
        val audioSource = factory.createAudioSource(audioConstraints)
        localAudioTrack = factory.createAudioTrack("ARDAMSa0", audioSource)
        localAudioTrack?.setEnabled(true)
    }

    private fun createCameraCapturer(): CameraVideoCapturer? {
        val enumerator = Camera2Enumerator(context)
        // Prefer front camera
        for (deviceName in enumerator.deviceNames) {
            if (enumerator.isFrontFacing(deviceName)) {
                return enumerator.createCapturer(deviceName, null)
            }
        }
        // Fallback to back camera
        for (deviceName in enumerator.deviceNames) {
            if (enumerator.isBackFacing(deviceName)) {
                return enumerator.createCapturer(deviceName, null)
            }
        }
        return null
    }

    private fun createPeerConnection() {
        val rtcConfig = PeerConnection.RTCConfiguration(ICE_SERVERS).apply {
            iceTransportsType = PeerConnection.IceTransportsType.ALL
            bundlePolicy = PeerConnection.BundlePolicy.MAXBUNDLE
            rtcpMuxPolicy = PeerConnection.RtcpMuxPolicy.REQUIRE
            sdpSemantics = PeerConnection.SdpSemantics.UNIFIED_PLAN
        }

        peerConnection = peerConnectionFactory?.createPeerConnection(
            rtcConfig, createPeerConnectionObserver()
        )

        // Add local tracks
        val streamIds = listOf("ARDAMS")
        localVideoTrack?.let {
            peerConnection?.addTrack(it, streamIds)
        }
        localAudioTrack?.let {
            peerConnection?.addTrack(it, streamIds)
        }
    }

    private fun createPeerConnectionObserver() = object : PeerConnection.Observer {
        override fun onSignalingChange(state: PeerConnection.SignalingState?) {
            Log.d(TAG, "Signaling state: $state")
        }

        override fun onIceConnectionChange(state: PeerConnection.IceConnectionState?) {
            state?.let {
                listener.onConnectionStateChanged(it)
                when (it) {
                    PeerConnection.IceConnectionState.CONNECTED -> listener.onCallConnected()
                    PeerConnection.IceConnectionState.DISCONNECTED,
                    PeerConnection.IceConnectionState.FAILED,
                    PeerConnection.IceConnectionState.CLOSED -> listener.onCallEnded()
                    else -> {}
                }
            }
        }

        override fun onIceConnectionReceivingChange(receiving: Boolean) {}

        override fun onIceGatheringChange(state: PeerConnection.IceGatheringState?) {}

        override fun onIceCandidate(candidate: IceCandidate?) {
            candidate?.let { sendIceCandidate(it) }
        }

        override fun onIceCandidatesRemoved(candidates: Array<out IceCandidate>?) {}

        override fun onAddStream(stream: MediaStream?) {}

        override fun onRemoveStream(stream: MediaStream?) {}

        override fun onDataChannel(channel: DataChannel?) {}

        override fun onRenegotiationNeeded() {}

        override fun onAddTrack(receiver: RtpReceiver?, streams: Array<out MediaStream>?) {
            val track = receiver?.track()
            if (track is VideoTrack) {
                scope.launch(Dispatchers.Main) {
                    listener.onRemoteVideoTrackReady(track)
                }
            }
        }
    }

    private fun createAndSendOffer() {
        val mediaConstraints = MediaConstraints().apply {
            mandatory.add(MediaConstraints.KeyValuePair("OfferToReceiveAudio", "true"))
            mandatory.add(MediaConstraints.KeyValuePair("OfferToReceiveVideo", "true"))
        }

        peerConnection?.createOffer(object : SdpObserver {
            override fun onCreateSuccess(sdp: SessionDescription?) {
                sdp?.let { offer ->
                    peerConnection?.setLocalDescription(object : SdpObserver {
                        override fun onCreateSuccess(sdp: SessionDescription?) {}
                        override fun onSetSuccess() {
                            db.child("calls").child(callId).child("offer")
                                .setValue(offer.description)
                        }
                        override fun onCreateFailure(error: String?) {}
                        override fun onSetFailure(error: String?) {}
                    }, offer)
                }
            }
            override fun onSetSuccess() {}
            override fun onCreateFailure(error: String?) {
                listener.onError("Failed to create offer: $error")
            }
            override fun onSetFailure(error: String?) {}
        }, mediaConstraints)
    }

    private fun handleReceivedOffer(offerSdp: String) {
        val offer = SessionDescription(SessionDescription.Type.OFFER, offerSdp)
        peerConnection?.setRemoteDescription(object : SdpObserver {
            override fun onCreateSuccess(sdp: SessionDescription?) {}
            override fun onSetSuccess() { createAndSendAnswer() }
            override fun onCreateFailure(error: String?) {}
            override fun onSetFailure(error: String?) {
                listener.onError("Failed to set remote description: $error")
            }
        }, offer)
    }

    private fun createAndSendAnswer() {
        val mediaConstraints = MediaConstraints().apply {
            mandatory.add(MediaConstraints.KeyValuePair("OfferToReceiveAudio", "true"))
            mandatory.add(MediaConstraints.KeyValuePair("OfferToReceiveVideo", "true"))
        }

        peerConnection?.createAnswer(object : SdpObserver {
            override fun onCreateSuccess(sdp: SessionDescription?) {
                sdp?.let { answer ->
                    peerConnection?.setLocalDescription(object : SdpObserver {
                        override fun onCreateSuccess(sdp: SessionDescription?) {}
                        override fun onSetSuccess() {
                            db.child("calls").child(callId).child("answer")
                                .setValue(answer.description)
                        }
                        override fun onCreateFailure(error: String?) {}
                        override fun onSetFailure(error: String?) {}
                    }, answer)
                }
            }
            override fun onSetSuccess() {}
            override fun onCreateFailure(error: String?) {
                listener.onError("Failed to create answer: $error")
            }
            override fun onSetFailure(error: String?) {}
        }, mediaConstraints)
    }

    private fun sendIceCandidate(candidate: IceCandidate) {
        val candidateData = mapOf(
            "sdp" to candidate.sdp,
            "sdpMid" to candidate.sdpMid,
            "sdpMLineIndex" to candidate.sdpMLineIndex,
            "userId" to myUserId
        )
        db.child("calls").child(callId).child("iceCandidates").push()
            .setValue(candidateData)
    }

    private fun listenForSignalingMessages() {
        val callRef = db.child("calls").child(callId)

        if (!isOutgoing) {
            // Incoming: listen for offer
            callRef.child("offer").addValueEventListener(object : ValueEventListener {
                override fun onDataChange(snapshot: DataSnapshot) {
                    val offerSdp = snapshot.getValue(String::class.java) ?: return
                    if (offerSdp.isNotEmpty()) handleReceivedOffer(offerSdp)
                }
                override fun onCancelled(error: DatabaseError) {}
            })
        } else {
            // Outgoing: listen for answer
            answerListener = callRef.child("answer").addValueEventListener(object : ValueEventListener {
                override fun onDataChange(snapshot: DataSnapshot) {
                    val answerSdp = snapshot.getValue(String::class.java) ?: return
                    if (answerSdp.isNotEmpty()) {
                        val answer = SessionDescription(SessionDescription.Type.ANSWER, answerSdp)
                        peerConnection?.setRemoteDescription(object : SdpObserver {
                            override fun onCreateSuccess(sdp: SessionDescription?) {}
                            override fun onSetSuccess() {}
                            override fun onCreateFailure(error: String?) {}
                            override fun onSetFailure(error: String?) {}
                        }, answer)
                    }
                }
                override fun onCancelled(error: DatabaseError) {}
            })
        }

        // Listen for ICE candidates
        iceCandidateListener = callRef.child("iceCandidates")
            .addValueEventListener(object : ValueEventListener {
                override fun onDataChange(snapshot: DataSnapshot) {
                    for (child in snapshot.children) {
                        val userId = child.child("userId").getValue(String::class.java) ?: continue
                        if (userId == myUserId) continue  // Skip own candidates
                        val sdp = child.child("sdp").getValue(String::class.java) ?: continue
                        val sdpMid = child.child("sdpMid").getValue(String::class.java) ?: continue
                        val sdpMLineIndex = child.child("sdpMLineIndex").getValue(Int::class.java) ?: continue
                        val iceCandidate = IceCandidate(sdpMid, sdpMLineIndex, sdp)
                        peerConnection?.addIceCandidate(iceCandidate)
                    }
                }
                override fun onCancelled(error: DatabaseError) {}
            })
    }

    fun toggleMute(mute: Boolean) {
        localAudioTrack?.setEnabled(!mute)
    }

    fun toggleCamera(enable: Boolean) {
        localVideoTrack?.setEnabled(enable)
    }

    fun switchCamera() {
        (videoCapturer as? CameraVideoCapturer)?.switchCamera(null)
    }

    fun getSurfaceViewRenderer(): EglBase.Context? = eglBase?.eglBaseContext

    fun release() {
        iceCandidateListener?.let {
            db.child("calls").child(callId).child("iceCandidates").removeEventListener(it)
        }
        answerListener?.let {
            db.child("calls").child(callId).child("answer").removeEventListener(it)
        }
        videoCapturer?.stopCapture()
        videoCapturer?.dispose()
        localVideoSource?.dispose()
        surfaceTextureHelper?.dispose()
        localVideoTrack?.dispose()
        localAudioTrack?.dispose()
        peerConnection?.close()
        peerConnectionFactory?.dispose()
        eglBase?.release()
    }
}
