package com.deafvideochat.services

import android.app.Notification
import android.app.PendingIntent
import android.app.Service
import android.content.Intent
import android.os.IBinder
import androidx.core.app.NotificationCompat
import com.deafvideochat.DeafVideoChatApp
import com.deafvideochat.R
import com.deafvideochat.call.VideoCallActivity

/**
 * Foreground service to keep video call alive when app is backgrounded.
 */
class CallService : Service() {

    companion object {
        const val ACTION_START = "action_start_call"
        const val ACTION_STOP = "action_stop_call"
        const val EXTRA_CALL_ID = "call_id"
        private const val NOTIFICATION_ID = 2001
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_START -> {
                val callId = intent.getStringExtra(EXTRA_CALL_ID) ?: ""
                startForeground(NOTIFICATION_ID, buildNotification(callId))
            }
            ACTION_STOP -> {
                stopForeground(STOP_FOREGROUND_REMOVE)
                stopSelf()
            }
        }
        return START_STICKY
    }

    private fun buildNotification(callId: String): Notification {
        val callIntent = Intent(this, VideoCallActivity::class.java).apply {
            flags = Intent.FLAG_ACTIVITY_SINGLE_TOP
        }
        val pendingIntent = PendingIntent.getActivity(
            this, 0, callIntent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )

        return NotificationCompat.Builder(this, DeafVideoChatApp.CHANNEL_CALL)
            .setSmallIcon(R.drawable.ic_video_call)
            .setContentTitle(getString(R.string.call_in_progress))
            .setContentText(getString(R.string.tap_to_return))
            .setContentIntent(pendingIntent)
            .setOngoing(true)
            .setPriority(NotificationCompat.PRIORITY_LOW)
            .build()
    }
}
