package com.deafvideochat.services

import android.app.NotificationManager
import android.app.PendingIntent
import android.content.Intent
import android.util.Log
import androidx.core.app.NotificationCompat
import com.deafvideochat.DeafVideoChatApp
import com.deafvideochat.R
import com.deafvideochat.call.IncomingCallActivity
import com.deafvideochat.models.CallSession
import com.google.firebase.auth.FirebaseAuth
import com.google.firebase.database.FirebaseDatabase
import com.google.firebase.messaging.FirebaseMessagingService
import com.google.firebase.messaging.RemoteMessage

class FCMService : FirebaseMessagingService() {

    companion object {
        private const val TAG = "FCMService"
    }

    override fun onNewToken(token: String) {
        super.onNewToken(token)
        Log.d(TAG, "New FCM token: $token")
        val uid = FirebaseAuth.getInstance().currentUser?.uid ?: return
        FirebaseDatabase.getInstance().reference
            .child("users").child(uid).child("fcmToken").setValue(token)
    }

    override fun onMessageReceived(message: RemoteMessage) {
        super.onMessageReceived(message)
        Log.d(TAG, "FCM message received: ${message.data}")

        when (message.data["type"]) {
            "incoming_call" -> handleIncomingCall(message.data)
            "call_ended" -> handleCallEnded()
            else -> showGenericNotification(message)
        }
    }

    private fun handleIncomingCall(data: Map<String, String>) {
        val callId = data["callId"] ?: return
        val callerName = data["callerName"] ?: "Unknown"
        val callerId = data["callerId"] ?: return
        val callerIsDeaf = data["callerIsDeaf"]?.toBoolean() ?: false

        val callSession = CallSession(
            callId = callId,
            callerId = callerId,
            callerName = callerName,
            callerIsDeaf = callerIsDeaf
        )

        val intent = Intent(this, IncomingCallActivity::class.java).apply {
            putExtra("callSession", callSession)
            flags = Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_CLEAR_TOP
        }

        val pendingIntent = PendingIntent.getActivity(
            this, 0, intent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )

        val notification = NotificationCompat.Builder(this, DeafVideoChatApp.CHANNEL_CALL)
            .setSmallIcon(R.drawable.ic_video_call)
            .setContentTitle(getString(R.string.incoming_call))
            .setContentText(getString(R.string.calling_you, callerName))
            .setPriority(NotificationCompat.PRIORITY_MAX)
            .setCategory(NotificationCompat.CATEGORY_CALL)
            .setFullScreenIntent(pendingIntent, true)
            .setAutoCancel(true)
            .build()

        val manager = getSystemService(NotificationManager::class.java)
        manager.notify(1001, notification)

        // Also start the activity directly
        startActivity(intent)
    }

    private fun handleCallEnded() {
        val manager = getSystemService(NotificationManager::class.java)
        manager.cancel(1001)
    }

    private fun showGenericNotification(message: RemoteMessage) {
        val notification = NotificationCompat.Builder(this, DeafVideoChatApp.CHANNEL_MESSAGES)
            .setSmallIcon(R.drawable.ic_notification)
            .setContentTitle(message.notification?.title ?: getString(R.string.app_name))
            .setContentText(message.notification?.body ?: "")
            .setPriority(NotificationCompat.PRIORITY_DEFAULT)
            .setAutoCancel(true)
            .build()

        val manager = getSystemService(NotificationManager::class.java)
        manager.notify(System.currentTimeMillis().toInt(), notification)
    }
}
