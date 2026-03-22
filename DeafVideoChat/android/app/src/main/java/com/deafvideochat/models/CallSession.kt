package com.deafvideochat.models

import android.os.Parcelable
import kotlinx.parcelize.Parcelize

enum class CallStatus {
    IDLE, CALLING, INCOMING, ACTIVE, ENDED, DECLINED, MISSED
}

enum class CallType {
    OUTGOING, INCOMING
}

@Parcelize
data class CallSession(
    val callId: String = "",
    val callerId: String = "",
    val callerName: String = "",
    val callerPhoto: String = "",
    val receiverId: String = "",
    val receiverName: String = "",
    val receiverPhoto: String = "",
    val status: String = CallStatus.IDLE.name,
    val startTime: Long = 0L,
    val endTime: Long = 0L,
    val offer: String = "",
    val answer: String = "",
    val callerIsDeaf: Boolean = false,
    val receiverIsDeaf: Boolean = false
) : Parcelable

data class IceCandidate(
    val sdp: String = "",
    val sdpMid: String = "",
    val sdpMLineIndex: Int = 0,
    val userId: String = ""
)

data class SignTranslation(
    val text: String = "",
    val confidence: Float = 0f,
    val timestamp: Long = System.currentTimeMillis(),
    val signs: List<String> = emptyList()
)

data class Language(
    val code: String,
    val name: String,
    val nativeName: String
)

object SupportedLanguages {
    val list = listOf(
        Language("en", "English", "English"),
        Language("hi", "Hindi", "हिन्दी"),
        Language("es", "Spanish", "Español"),
        Language("fr", "French", "Français"),
        Language("de", "German", "Deutsch"),
        Language("ja", "Japanese", "日本語"),
        Language("zh", "Chinese", "中文"),
        Language("ar", "Arabic", "العربية"),
        Language("pt", "Portuguese", "Português"),
        Language("ru", "Russian", "Русский")
    )
}

object SupportedSignLanguages {
    val list = listOf(
        Language("ASL", "American Sign Language", "ASL"),
        Language("BSL", "British Sign Language", "BSL"),
        Language("ISL", "Indian Sign Language", "ISL"),
        Language("JSL", "Japanese Sign Language", "JSL"),
        Language("LSF", "French Sign Language", "LSF"),
        Language("DGS", "German Sign Language", "DGS")
    )
}
