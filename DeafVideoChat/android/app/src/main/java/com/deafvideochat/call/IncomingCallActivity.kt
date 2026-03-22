package com.deafvideochat.call

import android.content.Intent
import android.os.Bundle
import android.os.VibrationEffect
import android.os.Vibrator
import android.view.WindowManager
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import com.bumptech.glide.Glide
import com.deafvideochat.R
import com.deafvideochat.databinding.ActivityIncomingCallBinding
import com.deafvideochat.models.CallSession
import com.deafvideochat.models.CallStatus
import com.deafvideochat.models.User
import com.google.firebase.auth.FirebaseAuth
import com.google.firebase.database.DataSnapshot
import com.google.firebase.database.DatabaseError
import com.google.firebase.database.FirebaseDatabase
import com.google.firebase.database.ValueEventListener
import kotlinx.coroutines.launch
import kotlinx.coroutines.tasks.await

class IncomingCallActivity : AppCompatActivity() {

    private lateinit var binding: ActivityIncomingCallBinding
    private lateinit var callSession: CallSession
    private val auth by lazy { FirebaseAuth.getInstance() }
    private val db by lazy { FirebaseDatabase.getInstance().reference }
    private var vibrator: Vibrator? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(
            WindowManager.LayoutParams.FLAG_SHOW_WHEN_LOCKED or
            WindowManager.LayoutParams.FLAG_TURN_SCREEN_ON or
            WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON
        )
        binding = ActivityIncomingCallBinding.inflate(layoutInflater)
        setContentView(binding.root)

        callSession = intent.getParcelableExtra("callSession") ?: run { finish(); return }
        setupUI()
        startVibration()
        listenForCallCancelled()
    }

    private fun setupUI() {
        binding.tvCallerName.text = callSession.callerName
        binding.tvCallType.text = if (callSession.callerIsDeaf)
            getString(R.string.deaf_video_call) else getString(R.string.video_call)

        if (callSession.callerPhoto.isNotEmpty()) {
            Glide.with(this)
                .load(callSession.callerPhoto)
                .placeholder(R.drawable.ic_person_placeholder)
                .circleCrop()
                .into(binding.ivCallerPhoto)
        }

        binding.btnAccept.setOnClickListener { acceptCall() }
        binding.btnDecline.setOnClickListener { declineCall() }
    }

    private fun acceptCall() {
        stopVibration()
        lifecycleScope.launch {
            try {
                db.child("calls").child(callSession.callId).child("status")
                    .setValue(CallStatus.ACTIVE.name).await()

                val myUser = loadCurrentUser()
                val intent = VideoCallActivity.newIntent(
                    context = this@IncomingCallActivity,
                    callId = callSession.callId,
                    targetUser = User(
                        uid = callSession.callerId,
                        name = callSession.callerName,
                        photoUrl = callSession.callerPhoto,
                        isDeaf = callSession.callerIsDeaf
                    ),
                    isOutgoing = false,
                    isDeaf = myUser?.isDeaf ?: false
                )
                startActivity(intent)
                finish()
            } catch (e: Exception) {
                finish()
            }
        }
    }

    private fun declineCall() {
        stopVibration()
        lifecycleScope.launch {
            try {
                db.child("calls").child(callSession.callId).child("status")
                    .setValue(CallStatus.DECLINED.name).await()
            } catch (e: Exception) {}
            finish()
        }
    }

    private suspend fun loadCurrentUser(): User? {
        val uid = auth.currentUser?.uid ?: return null
        return try {
            val snapshot = db.child("users").child(uid).get().await()
            snapshot.getValue(User::class.java)
        } catch (e: Exception) {
            null
        }
    }

    private fun listenForCallCancelled() {
        db.child("calls").child(callSession.callId).child("status")
            .addValueEventListener(object : ValueEventListener {
                override fun onDataChange(snapshot: DataSnapshot) {
                    val status = snapshot.getValue(String::class.java)
                    if (status == CallStatus.ENDED.name || status == CallStatus.DECLINED.name) {
                        stopVibration()
                        finish()
                    }
                }
                override fun onCancelled(error: DatabaseError) {}
            })
    }

    private fun startVibration() {
        vibrator = getSystemService(Vibrator::class.java)
        vibrator?.vibrate(
            VibrationEffect.createWaveform(
                longArrayOf(0, 500, 500, 500),
                intArrayOf(0, 255, 0, 255),
                1
            )
        )
    }

    private fun stopVibration() {
        vibrator?.cancel()
    }

    override fun onDestroy() {
        super.onDestroy()
        stopVibration()
    }
}
